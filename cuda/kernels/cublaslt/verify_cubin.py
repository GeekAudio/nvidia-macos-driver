#!/usr/bin/env python3
"""Check the generated PTX and CUDA ELF parameter ABI without a GPU."""

import argparse
import re
import struct
from pathlib import Path

ENTRY = "nvk_cublaslt_gemm"
PARAM_SIZE = 192


def fail(message):
    raise SystemExit(f"verify_cubin: {message}")


def verify_ptx(path, entry=ENTRY, parameter_size=PARAM_SIZE, scalar_widths=()):
    text = re.sub(r"//[^\n]*", "", Path(path).read_text())
    if not re.search(r"^\s*\.target\s+sm_86\s*$", text, re.MULTILINE):
        fail("PTX target is not sm_86")
    match = re.search(
        rf"(?s)^\s*\.visible\s+\.entry\s+{re.escape(entry)}\s*\((.*?)\)\s*\{{",
        text,
        re.MULTILINE,
    )
    if not match:
        fail(f"PTX entry {entry} is missing")
    if scalar_widths:
        declaration = re.compile(
            r"\.param\s+\.[busf](32|64)"
            r"(?:\s+\.ptr(?:\s+\.(?:global|const|local|shared))?(?:\s+\.align\s+\d+)?)?"
            r"\s+[A-Za-z0-9_$]+"
        )
        parameters = match.group(1).split(",")
        widths = []
        for parameter in parameters:
            scalar = declaration.fullmatch(parameter.strip())
            if not scalar:
                fail(f"unsupported scalar parameter declaration: {parameter.strip()}")
            widths.append(int(scalar[1]) // 8)
        if tuple(widths) != scalar_widths:
            fail(f"PTX entry widths are {widths}, expected {scalar_widths}")
        print(f"PTX: {entry}, sm_86, scalar parameter widths {widths}")
        return
    parameter_sizes = [
        int(value)
        for value in re.findall(r"\.b8\s+[A-Za-z0-9_$]+\s*\[\s*(\d+)\s*\]", match.group(1))
    ]
    if parameter_sizes != [parameter_size]:
        fail(f"PTX entry parameters are {parameter_sizes}, expected one {parameter_size}-byte struct")
    print(f"PTX: {entry}, sm_86, one {parameter_size}-byte parameter")


def verify_cubin(path, entry=ENTRY, parameter_size=PARAM_SIZE, scalar_widths=()):
    data = Path(path).read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        fail("not little-endian ELF64")
    if struct.unpack_from("<H", data, 18)[0] != 190:
        fail("ELF machine is not NVIDIA CUDA (190)")
    if data[48] != 0x56:
        fail(f"ELF does not carry EF_CUDA_SM86 (e_flags byte={data[48]:#x})")

    section_offset = struct.unpack_from("<Q", data, 40)[0]
    section_entry_size, section_count, strings_index = struct.unpack_from("<HHH", data, 58)
    if section_entry_size < 64 or strings_index >= section_count:
        fail("invalid ELF section table")
    if section_offset > len(data) or section_count > (len(data) - section_offset) // section_entry_size:
        fail("ELF section table exceeds file bounds")

    def section_header(index):
        offset = section_offset + index * section_entry_size
        return struct.unpack_from("<IIQQQQIIQQ", data, offset)

    string_header = section_header(strings_index)
    string_offset, string_size = string_header[4], string_header[5]
    if string_offset > len(data) or string_size > len(data) - string_offset:
        fail("ELF section-name table exceeds file bounds")
    strings = data[string_offset : string_offset + string_size]
    sections = {}
    for index in range(section_count):
        header = section_header(index)
        name_offset, section_type = header[0], header[1]
        offset, size = header[4], header[5]
        if name_offset >= len(strings):
            continue
        end = strings.find(b"\0", name_offset)
        if end < 0:
            continue
        name = strings[name_offset:end].decode("ascii", errors="strict")
        if section_type != 8 and (offset > len(data) or size > len(data) - offset):
            fail(f"section {name} exceeds file bounds")
        sections[name] = (section_type, data[offset : offset + size] if section_type != 8 else b"")

    if f".text.{entry}" not in sections:
        fail(f".text.{entry} is missing")
    info_name = f".nv.info.{entry}"
    if info_name not in sections or sections[info_name][0] != 0x70000000:
        fail(f"{info_name} is missing or has the wrong section type")

    info = sections[info_name][1]
    offset = 0
    parameters = []
    while offset + 4 <= len(info):
        record_format, attribute, payload_size = struct.unpack_from("<BBH", info, offset)
        offset += 4
        if record_format == 0x04:
            if payload_size > len(info) - offset:
                fail("truncated extended .nv.info record")
            payload = info[offset : offset + payload_size]
            if attribute == 0x17:
                if payload_size != 12:
                    fail(f"EIATTR_KPARAM_INFO payload size is {payload_size}, expected 12")
                ordinal, param_offset, flags = struct.unpack_from("<HHI", payload, 4)
                size_bytes = (flags >> 18) & 0x3FFF
                if size_bytes == 0:
                    fail("EIATTR_KPARAM_INFO has no decodable parameter size")
                parameters.append((ordinal, param_offset, size_bytes))
            offset += payload_size
        elif record_format in (0x01, 0x02, 0x03):
            continue
        else:
            fail(f"unsupported .nv.info record format {record_format:#x}")
    if offset != len(info):
        fail("trailing bytes in .nv.info section")
    expected = [(0, 0, parameter_size)]
    if scalar_widths:
        expected = []
        start = 0
        for ordinal, width in enumerate(scalar_widths):
            start = (start + width - 1) // width * width
            expected.append((ordinal, start, width))
            start += width
    if sorted(parameters) != expected:
        fail(f"EIATTR_KPARAM_INFO is {parameters}, expected {expected}")
    if scalar_widths:
        print(f"ELF: sm_86 cubin, .text.{entry}, scalar KPARAM_INFO={expected}")
    else:
        print(f"ELF: sm_86 cubin, .text.{entry}, KPARAM_INFO={parameters[0][2]} bytes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", default=ENTRY)
    parser.add_argument("--parameter-size", type=int, default=PARAM_SIZE)
    parser.add_argument("--scalar-widths",
                        help="comma-separated byte widths of individual 4- or 8-byte parameters")
    parser.add_argument("--ptx")
    parser.add_argument("--cubin")
    args = parser.parse_args()
    if not args.ptx and not args.cubin:
        parser.error("provide --ptx and/or --cubin")
    widths = ()
    if args.scalar_widths:
        tokens = args.scalar_widths.split(",")
        if any(token not in ("4", "8") for token in tokens):
            parser.error("--scalar-widths accepts only 4 and 8")
        widths = tuple(map(int, tokens))
    if args.ptx:
        verify_ptx(args.ptx, args.entry, args.parameter_size, widths)
    if args.cubin:
        verify_cubin(args.cubin, args.entry, args.parameter_size, widths)


if __name__ == "__main__":
    main()
