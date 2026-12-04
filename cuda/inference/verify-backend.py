#!/usr/bin/env python3
"""Check the native CUDA images embedded by the llama.cpp build."""

import re
import struct
import subprocess
import sys
from pathlib import Path


def verify(path, expected):
    commands = subprocess.check_output(["otool", "-l", path], text=True)
    sections = re.findall(
        r"sectname __nv_fatbin\s+segname __NV_CUDA\s+addr \S+\s+"
        r"size (0x[\da-fA-F]+)\s+offset (\d+)", commands
    )
    if len(sections) != 1:
        raise ValueError("expected one Mach-O CUDA image section")
    size, offset = int(sections[0][0], 16), int(sections[0][1])
    data = Path(path).read_bytes()
    limit = offset + size
    if size == 0 or limit > len(data):
        raise ValueError("invalid CUDA image section bounds")

    images = 0
    while offset < limit:
        header_end = offset + 16
        if header_end > limit:
            raise ValueError("truncated fatbin header")
        magic, version, header_size, payload = struct.unpack_from("<IHHQ", data, offset)
        end = header_end + payload
        if (magic, version, header_size) != (0xBA55ED50, 1, 16) or not offset < header_end < end <= limit:
            raise ValueError("invalid native fatbin container")

        entry = header_end
        while entry < end:
            if entry + 64 > end:
                raise ValueError("truncated fatbin object")
            kind, _, header_size, stored_size = struct.unpack_from("<HHIQ", data, entry)
            outer_sm, = struct.unpack_from("<I", data, entry + 28)
            elf = entry + header_size
            entry_end = elf + stored_size
            if kind != 2 or header_size < 64 or stored_size < 64 or entry_end > end:
                raise ValueError("expected a native CUDA ELF object")
            if data[elf:elf + 7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<HH", data, elf + 16) != (2, 190):
                raise ValueError("invalid embedded CUDA ELF")
            abi = data[elf + 8]
            flags, = struct.unpack_from("<I", data, elf + 48)
            if abi not in (7, 8):
                raise ValueError(f"unknown CUDA ELF ABI {abi}")
            physical_sm = (flags >> (8 if abi == 8 else 0)) & 255
            if outer_sm != expected or physical_sm != expected:
                raise ValueError(f"expected sm_{expected}, found entry sm_{outer_sm} / ELF sm_{physical_sm}")
            images += 1
            entry = entry_end

        offset = min((end + 7) & ~7, limit)
        if any(data[end:offset]):
            raise ValueError("nonzero padding between native fatbins")
    if not images:
        raise ValueError("no CUDA images found")
    print(f"{Path(path).name}: {images} native sm_{expected} images")


if __name__ == "__main__":
    try:
        verify(sys.argv[1], int(sys.argv[2]))
    except (IndexError, ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"verify-backend: {error}")
