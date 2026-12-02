#!/usr/bin/env python3
"""Verify Clang CUDA registration names against PTX entries and cubin text.

The host IR is the evidence for what the object will register at runtime. PTX
defines the kernel-entry set; the cubin must contain a corresponding .text
section for every entry. CUBINs can also contain non-entry device functions,
so additional .text sections are not treated as kernels.
"""

from __future__ import annotations

import argparse
import re
import struct
from collections import Counter
from pathlib import Path


class VerificationError(Exception):
    """A host/device registration mismatch or malformed input."""


_LLVM_GLOBAL = r'@(?:"(?:\\[0-9A-Fa-f]{2}|[^"])*"|[-A-Za-z$._0-9]+)'
_GLOBAL_DEFINITION = re.compile(rf"(?m)^\s*({_LLVM_GLOBAL})\s*=")
_GLOBAL_REFERENCE = re.compile(_LLVM_GLOBAL)
_LLVM_C_STRING = re.compile(r'\bc"((?:[^"\\]|\\[0-9A-Fa-f]{2})*)"')
_REGISTER_CALL = re.compile(r'@(?:__cudaRegisterFunction|"__cudaRegisterFunction")\s*\(')
_PTX_ENTRY = re.compile(
    r'^\s*(?:\.visible\s+)?\.entry\s+(?:"([^"]+)"|([^\s(]+))\s*\(',
    re.MULTILINE,
)


def _decode_llvm_bytes(encoded: str, where: str) -> bytes:
    result = bytearray()
    index = 0
    while index < len(encoded):
        char = encoded[index]
        if char != "\\":
            result.extend(char.encode("utf-8"))
            index += 1
            continue
        escape = encoded[index + 1 : index + 3]
        if len(escape) != 2 or not re.fullmatch(r"[0-9A-Fa-f]{2}", escape):
            raise VerificationError(f"unsupported LLVM string escape in {where}")
        result.append(int(escape, 16))
        index += 3
    return bytes(result)


def _llvm_string_globals(ir: str) -> dict[str, bytes]:
    """Read byte-string globals by symbol, without scanning their contents as names."""
    strings: dict[str, bytes] = {}
    lines = ir.splitlines()
    for line in lines:
        definition = _GLOBAL_DEFINITION.match(line)
        if not definition:
            continue
        literal = _LLVM_C_STRING.search(line, definition.end())
        if literal:
            name = definition.group(1)
            if name in strings:
                raise VerificationError(f"duplicate LLVM global definition {name}")
            strings[name] = _decode_llvm_bytes(literal.group(1), name)
    return strings


def _split_call_arguments(line: str, open_paren: int) -> list[str]:
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    closing = {value: key for key, value in pairs.items()}
    stack = ["("]
    arguments: list[str] = []
    start = open_paren + 1
    in_string = False
    escaped = False

    for index in range(open_paren + 1, len(line)):
        char = line[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in pairs:
            stack.append(char)
        elif char in closing:
            if not stack or stack[-1] != closing[char]:
                raise VerificationError("unbalanced __cudaRegisterFunction arguments")
            stack.pop()
            if not stack:
                tail = line[start:index].strip()
                if tail:
                    arguments.append(tail)
                return arguments
        elif char == "," and len(stack) == 1:
            arguments.append(line[start:index].strip())
            start = index + 1
    raise VerificationError("unterminated __cudaRegisterFunction call")


def _c_string_argument(argument: str,
                       strings: dict[str, bytes],
                       label: str) -> str | None:
    references = _GLOBAL_REFERENCE.findall(argument)
    if not references and re.search(r"\bnull\b", argument):
        return None
    unique = set(references)
    if len(unique) != 1:
        raise VerificationError(f"{label} is not a single static C string")
    symbol = next(iter(unique))
    if symbol not in strings:
        raise VerificationError(f"{label} references non-string LLVM global {symbol}")
    raw = strings[symbol].split(b"\0", 1)[0]
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError as error:
        raise VerificationError(f"{label} is not an ASCII kernel name") from error


def registered_kernel_names(host_ir: str) -> list[str]:
    """Extract effective runtime names from actual Clang registration calls.

    CUDA's runtime prefers the device_name argument (argument 3) and falls
    back to device_function (argument 2) only when device_name is null/empty.
    The host function pointer and unrelated IR string globals are ignored.
    """
    strings = _llvm_string_globals(host_ir)
    registered: list[str] = []
    for line_number, line in enumerate(host_ir.splitlines(), 1):
        match = _REGISTER_CALL.search(line)
        if not match or not re.search(r"\bcall\b", line[: match.start()]):
            continue
        arguments = _split_call_arguments(line, match.end() - 1)
        if len(arguments) < 4:
            raise VerificationError(
                f"line {line_number}: __cudaRegisterFunction has {len(arguments)} arguments, expected at least 4"
            )
        device_function = _c_string_argument(arguments[2], strings,
                                             f"line {line_number} device_function")
        device_name = _c_string_argument(arguments[3], strings,
                                         f"line {line_number} device_name")
        name = device_name if device_name else device_function
        if not name:
            raise VerificationError(
                f"line {line_number}: registration has neither a device_name nor a device_function string"
            )
        registered.append(name)
    return registered


def ptx_kernel_entries(ptx: str) -> list[str]:
    entries = [match.group(1) or match.group(2) for match in _PTX_ENTRY.finditer(ptx)]
    duplicates = sorted(name for name, count in Counter(entries).items() if count > 1)
    if duplicates:
        raise VerificationError(f"PTX contains duplicate .entry names: {', '.join(duplicates)}")
    return entries


def cubin_text_names(cubin: bytes) -> set[str]:
    if len(cubin) < 64 or cubin[:6] != b"\x7fELF\x02\x01":
        raise VerificationError("cubin is not little-endian ELF64")
    if struct.unpack_from("<H", cubin, 18)[0] != 190:
        raise VerificationError("ELF machine is not NVIDIA CUDA (EM_CUDA=190)")

    section_offset = struct.unpack_from("<Q", cubin, 40)[0]
    section_entry_size, section_count, strings_index = struct.unpack_from("<HHH", cubin, 58)
    if section_entry_size < 64 or section_count == 0 or strings_index >= section_count:
        raise VerificationError("invalid ELF section table")
    if section_offset > len(cubin) or section_count > (len(cubin) - section_offset) // section_entry_size:
        raise VerificationError("ELF section table exceeds file bounds")

    def section_header(index: int) -> tuple[int, ...]:
        offset = section_offset + index * section_entry_size
        return struct.unpack_from("<IIQQQQIIQQ", cubin, offset)

    string_header = section_header(strings_index)
    if string_header[1] != 3:
        raise VerificationError("ELF section-name table is not SHT_STRTAB")
    string_offset, string_size = string_header[4], string_header[5]
    if string_offset > len(cubin) or string_size > len(cubin) - string_offset:
        raise VerificationError("ELF section-name table exceeds file bounds")
    section_names = cubin[string_offset : string_offset + string_size]

    text_names: set[str] = set()
    for index in range(section_count):
        header = section_header(index)
        name_offset, section_type, offset, size = header[0], header[1], header[4], header[5]
        if name_offset >= len(section_names):
            if name_offset == 0:
                continue
            raise VerificationError(f"ELF section {index} has an invalid name offset")
        name_end = section_names.find(b"\0", name_offset)
        if name_end < 0:
            raise VerificationError(f"ELF section {index} name is not terminated")
        name_bytes = section_names[name_offset:name_end]
        if not name_bytes.startswith(b".text."):
            continue
        try:
            name = name_bytes.decode("ascii")
        except UnicodeDecodeError as error:
            raise VerificationError("cubin .text section name is not ASCII") from error
        if section_type != 1 or size == 0:
            raise VerificationError(f"cubin {name} is not a non-empty SHT_PROGBITS section")
        if offset > len(cubin) or size > len(cubin) - offset:
            raise VerificationError(f"cubin {name} exceeds file bounds")
        entry_name = name[len(".text."):]
        if not entry_name:
            raise VerificationError("cubin contains an empty .text entry name")
        if entry_name in text_names:
            raise VerificationError(f"cubin contains duplicate .text.{entry_name} sections")
        text_names.add(entry_name)
    return text_names


def verify_entries(host_ir: str,
                   ptx: str | None = None,
                   cubin: bytes | None = None,
                   require_exact: bool = False) -> tuple[int, int, int]:
    host_entries = registered_kernel_names(host_ir)
    host_counts = Counter(host_entries)
    duplicate_host = sorted(name for name, count in host_counts.items() if count > 1)
    if duplicate_host:
        raise VerificationError(
            "host IR registers duplicate device names: " + ", ".join(duplicate_host)
        )

    if ptx is None and cubin is None:
        if host_entries:
            raise VerificationError(
                f"host IR has {len(host_entries)} kernel registration(s), but no device PTX/cubin was supplied"
            )
        return 0, 0, 0
    if ptx is None or cubin is None:
        raise VerificationError("provide both --ptx and --cubin for a device translation unit")

    device_entries = ptx_kernel_entries(ptx)
    device_set = set(device_entries)
    unexpected_host = sorted(set(host_entries) - device_set)
    if unexpected_host:
        raise VerificationError(
            "host registrations absent from PTX entries: " + ", ".join(unexpected_host)
        )
    device_only = sorted(device_set - set(host_entries))
    if require_exact and device_only:
        raise VerificationError(
            "PTX entries without host registration (--require-exact): " + ", ".join(device_only)
        )

    text_names = cubin_text_names(cubin)
    missing_text = sorted(device_set - text_names)
    if missing_text:
        raise VerificationError(
            "PTX entries missing cubin .text sections: " + ", ".join(missing_text)
        )
    return len(host_entries), len(device_entries), len(device_only)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-ir", required=True, help="Darwin-target Clang host LLVM IR")
    parser.add_argument("--ptx", help="device PTX generated from the same .cu source")
    parser.add_argument("--cubin", help="linked CUDA ELF cubin generated from that PTX")
    parser.add_argument("--require-exact", action="store_true",
                        help="also reject PTX entries without host registration (strict smoke mode)")
    args = parser.parse_args()

    try:
        host_ir = Path(args.host_ir).read_text(encoding="utf-8")
        ptx = Path(args.ptx).read_text(encoding="utf-8") if args.ptx else None
        cubin = Path(args.cubin).read_bytes() if args.cubin else None
        host_count, device_count, device_only = verify_entries(
            host_ir, ptx, cubin, require_exact=args.require_exact
        )
    except (OSError, UnicodeError, VerificationError) as error:
        parser.exit(1, f"verify_host_entries: {error}\n")

    if args.ptx is None:
        print("PASS: host-only translation unit has no CUDA kernel registrations")
    else:
        print(
            f"PASS: {host_count} host registrations match PTX entries; "
            f"{device_count} PTX entries have cubin .text sections; "
            f"{device_only} device-only PTX entries"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
