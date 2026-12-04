#!/usr/bin/env python3
"""Copy or decode a standalone cubin and report its native CUDA target."""

import argparse
import base64
import binascii
import hashlib
from pathlib import Path
import re
import struct


ELF_MAGIC = b"\x7fELF"
SECTION = struct.Struct("<IIQQQQIIQQ")


def read_cubin(path):
    image = path.read_bytes()
    if not image.startswith(ELF_MAGIC) and path.suffix.lower() == ".b64":
        image = base64.b64decode(b"".join(image.split()), validate=True)
    if (len(image) < 64 or image[:7] != ELF_MAGIC + b"\x02\x01\x01"
            or struct.unpack_from("<HH", image, 16) != (2, 190)):
        raise ValueError("expected a 64-bit little-endian NVIDIA cubin")

    flags = struct.unpack_from("<I", image, 48)[0]
    abi = image[8]
    if abi not in (7, 8):
        raise ValueError(f"ELF ABI {abi} has no supported physical-SM layout")
    sm = (flags >> (8 if abi == 8 else 0)) & 0xff
    if not sm:
        raise ValueError("ELF flags do not declare a physical target")

    offset = struct.unpack_from("<Q", image, 40)[0]
    stride, count, names_index = struct.unpack_from("<HHH", image, 58)
    if (stride < SECTION.size or not count or names_index >= count
            or offset < 64 or offset + stride * count > len(image)):
        raise ValueError("invalid ELF section table")
    sections = [SECTION.unpack_from(image, offset + index * stride) for index in range(count)]
    _, kind, _, _, start, size, *_ = sections[names_index]
    if kind != 3 or not size or start + size > len(image):
        raise ValueError("invalid ELF section name table")

    entries = []
    for name_offset, kind, flags, _, start_section, size_section, *_ in sections:
        end = image.find(b"\0", start + name_offset, start + size)
        if name_offset >= size or end < 0:
            raise ValueError("invalid ELF section name")
        if kind != 8 and start_section + size_section > len(image):
            raise ValueError("ELF section extends past the end of the image")
        name = image[start + name_offset:end]
        if kind == 1 and flags & 4 and name.startswith(b".text.") and len(name) > 6:
            entries.append(name[6:].decode("ascii"))
    if not entries:
        raise ValueError("cubin contains no named executable sections")
    return image, abi, sm, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="cubin, .b64 download, or cubin directory")
    parser.add_argument("--sm", help="require a native target such as sm_89")
    parser.add_argument("--entry", help="require this named device code section")
    parser.add_argument("--sha256", help="require this SHA-256 of the decoded cubin")
    parser.add_argument("-o", "--output", type=Path, help="write the single matching cubin to a new file")
    args = parser.parse_args()
    if args.sm and not re.fullmatch(r"sm_[0-9]{2,3}", args.sm):
        parser.error("--sm must use the sm_NN form")
    if args.sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        parser.error("--sha256 must contain 64 hexadecimal digits")

    directory = args.source.is_dir()
    candidates = (
        sorted(path for path in args.source.iterdir() if path.is_file()
               and path.suffix.lower() in (".cubin", ".b64"))
        if directory else [args.source]
    )
    selected = None
    found = False
    for path in candidates:
        try:
            data, abi, sm, entries = read_cubin(path)
        except (OSError, ValueError, binascii.Error) as error:
            if directory:
                continue
            parser.exit(1, f"{path.name}: {error}\n")
        digest = hashlib.sha256(data).hexdigest()
        target = f"sm_{sm}"
        if ((args.sm and args.sm != target)
                or (args.entry and args.entry not in entries)
                or (args.sha256 and args.sha256.lower() != digest)):
            continue
        print(f"{path.name}\t{target}\tELF ABI {abi}\t{len(data)} bytes\tsha256={digest}")
        print(f"  entries: {', '.join(entries)}")
        found = True
        if args.output:
            if selected is not None:
                parser.exit(1, "Several cubins match. Select one file or specify --sha256.\n")
            selected = data
    if not found:
        parser.exit(1, "No cubin matched the requested architecture, entry and SHA-256.\n")
    if args.output:
        try:
            with args.output.open("xb") as output:
                output.write(selected)
        except OSError as error:
            parser.exit(1, f"Cannot write {args.output}: {error}\n")


if __name__ == "__main__":
    main()
