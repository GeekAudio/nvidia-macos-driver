#!/bin/bash
# Usage: link_selftest.sh <patched Mesa tree> [--require-call-relocs] <cubin>...
# Cubins may be extracted from CUDA fatbins; the ELF linker runs offline.
set -euo pipefail

if [[ $# -lt 2 ]]; then
   echo "usage: $0 <patched Mesa tree> <cubin>..." >&2
   exit 2
fi

mesa_root=$1
shift
require_call_relocs=0
if [[ $# -gt 0 && $1 == --require-call-relocs ]]; then
   require_call_relocs=1
   shift
fi
if [[ $# -lt 1 ]]; then
   echo "usage: $0 <patched Mesa tree> [--require-call-relocs] <cubin>..." >&2
   exit 2
fi
mesa_source="$mesa_root/src/nouveau/vulkan/nvk_cubin.c"
if [[ ! -f "$mesa_source" ]]; then
   echo "patched Mesa source not found: $mesa_source" >&2
   exit 2
fi

tmp_dir=$(mktemp -d "/tmp/nvk-link-selftest.XXXXXX")
cleanup() {
   python3 -c 'import shutil,sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' \
      "$tmp_dir"
}
trap cleanup EXIT

python3 -I - "$mesa_source" "$tmp_dir/link_fn.inc" <<'PY'
import pathlib
import sys

source_path = pathlib.Path(sys.argv[1])
output_path = pathlib.Path(sys.argv[2])
source = source_path.read_text()
start_marker = "/* Raw ELF64 reads"
end_marker = "static bool\nnvk_cubin_link_find"
start = source.find(start_marker)
end = source.find(end_marker, start)
if start < 0 or end < 0:
    raise SystemExit(
        f"{source_path} does not contain the expected cubin linker block"
    )
output_path.write_text(source[start:end])
PY

cp "$(dirname "$0")/link_selftest.c" "$tmp_dir/link_selftest.c"
clang -std=c11 -O1 -g -fno-omit-frame-pointer \
   -fsanitize=address,undefined -Wall -Wextra -Werror \
   -Wno-unused-parameter -Wno-unused-function \
   -o "$tmp_dir/selftest" "$tmp_dir/link_selftest.c"

# The ordinary CLI stays generic. In strict call-relocation mode, seed type 75
# from a real REL-58 cubin. The first cubin must contain an aligned REL-58 text
# relocation; the CUDA regression command passes the split-PTX cubin first.
if [[ $require_call_relocs -eq 1 ]]; then
python3 -I - "$1" "$tmp_dir/type75-rel.cubin" <<'PY'
import pathlib
import struct
import sys

source_path = pathlib.Path(sys.argv[1])
output_path = pathlib.Path(sys.argv[2])
image = bytearray(source_path.read_bytes())
if len(image) < 64 or image[:4] != b"\x7fELF":
    raise SystemExit(f"not a cubin ELF image: {source_path}")

shoff = struct.unpack_from("<Q", image, 0x28)[0]
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", image, 0x3A)
if shentsize != 64 or shnum == 0 or shstrndx >= shnum:
    raise SystemExit(f"invalid ELF section table: {source_path}")

sections = [
    struct.unpack_from("<IIQQQQIIQQ", image, shoff + i * shentsize)
    for i in range(shnum)
]
string_section = sections[shstrndx]
string_offset, string_size = string_section[4], string_section[5]

def section_name(index):
    name_offset = sections[index][0]
    start = string_offset + name_offset
    end = image.find(b"\0", start, string_offset + string_size)
    if name_offset >= string_size or end < 0:
        return ""
    return image[start:end].decode("ascii", errors="replace")

def put_bits(byte_offset, low_bit, bit_count, value):
    for i in range(bit_count):
        bit = low_bit + i
        offset = byte_offset + bit // 8
        mask = 1 << (bit % 8)
        image[offset] = (image[offset] & ~mask) | (((value >> i) & 1) * mask)

addend = 0x12345678
payload = addend >> 2
for relocation in sections:
    rel_type, rel_offset, rel_size, target_index = (
        relocation[1], relocation[4], relocation[5], relocation[7]
    )
    if rel_type != 9 or target_index >= shnum or rel_size % 16:
        continue
    target = sections[target_index]
    if target[1] != 1 or not (target[2] & 4) or not section_name(target_index).startswith(".text"):
        continue
    for record_offset in range(0, rel_size, 16):
        record = rel_offset + record_offset
        instruction_offset, info = struct.unpack_from("<QQ", image, record)
        if info & 0xFFFFFFFF != 58 or instruction_offset % 16:
            continue
        if instruction_offset + 16 > target[5]:
            raise SystemExit(f"REL-58 instruction is out of bounds: {source_path}")
        struct.pack_into("<Q", image, record + 8,
                         (info & 0xFFFFFFFF00000000) | 75)
        instruction = target[4] + instruction_offset
        put_bits(instruction, 32, 2, 3)
        put_bits(instruction, 16, 8, payload & 0xFF)
        put_bits(instruction, 34, 47, payload >> 8)
        output_path.write_bytes(image)
        print(f"created synthetic REL-75 fixture (A=0x{addend:x}) from {source_path}")
        break
    else:
        continue
    break
else:
    raise SystemExit(
        f"no aligned REL-58 text relocation to synthesize type 75: {source_path}"
    )
PY

   "$tmp_dir/selftest" --require-call-relocs "$@" "$tmp_dir/type75-rel.cubin"
else
   "$tmp_dir/selftest" "$@"
fi
