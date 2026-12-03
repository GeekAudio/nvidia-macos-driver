#!/usr/bin/env python3
"""Check the NWH causal cubin ABI and absence of local stack storage."""

import argparse
import struct
import sys
from pathlib import Path

VERIFY_DIR = Path(__file__).resolve().parents[1] / "cublaslt"
sys.path.insert(0, str(VERIFY_DIR))
from verify_cubin import verify_cubin, verify_ptx  # noqa: E402

ENTRIES = (
    "nvk_cudnn_causal_conv1d_nwh_forward_f32_v1",
    "nvk_cudnn_causal_conv1d_nwh_backward_dx_f32_v1",
    "nvk_cudnn_causal_conv1d_nwh_backward_dweight_f32_v1",
    "nvk_cudnn_causal_conv1d_nwh_backward_dbias_f32_v1",
)
PARAM_SIZE = 88


def fail(message):
    raise SystemExit(f"verify causal NWH no-stack: {message}")


def section_table(path):
    data = Path(path).read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        fail("not little-endian ELF64")
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    entry_size, section_count, strings_index = struct.unpack_from("<HHH", data, 58)
    if entry_size < 64 or strings_index >= section_count:
        fail("invalid ELF section table")
    if section_offset > len(data) or section_count > (len(data) - section_offset) // entry_size:
        fail("ELF section table is out of bounds")

    def header(index):
        return struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * entry_size)

    names_header = header(strings_index)
    names = data[names_header[4] : names_header[4] + names_header[5]]
    sections = {}
    for index in range(section_count):
        item = header(index)
        start, size, section_type = item[4], item[5], item[1]
        name_end = names.find(b"\0", item[0])
        if name_end < 0:
            continue
        name = names[item[0] : name_end].decode("ascii", errors="strict")
        if section_type == 8:
            payload = b""
        else:
            if start > len(data) or size > len(data) - start:
                fail(f"section {name} exceeds file bounds")
            payload = data[start : start + size]
        sections[name] = payload
    return sections


def verify_ptx_no_stack(path):
    text = "\n".join(line.split("//", 1)[0] for line in Path(path).read_text().splitlines())
    for entry in ENTRIES:
        verify_ptx(path, entry, PARAM_SIZE)
    import re

    if re.search(r"(?m)^\s*\.local(?:\s|$)|\b(?:ld|st|cvta)\.local\b", text):
        fail("PTX uses local-memory or stack storage")
    print("PTX: no .local declarations or local-memory instructions")


def verify_cubin_no_stack(path):
    sections = section_table(path)
    for entry in ENTRIES:
        verify_cubin(path, entry, PARAM_SIZE)
    local_sections = [name for name in sections if name == ".nv.local" or name.startswith(".nv.local.")]
    if local_sections:
        fail(f"cubin contains local-memory sections: {local_sections}")

    for entry in ENTRIES:
        info = sections.get(f".nv.info.{entry}")
        if info is None:
            fail(f"missing .nv.info.{entry}")
        offset = 0
        while offset + 4 <= len(info):
            record_format, attribute, payload_size = struct.unpack_from("<BBH", info, offset)
            offset += 4
            if record_format == 0x04:
                if payload_size > len(info) - offset:
                    fail(f"truncated .nv.info.{entry}")
                payload = info[offset : offset + payload_size]
                # NVIDIA EIATTR_FRAME_SIZE and EIATTR_MIN_STACK_SIZE.
                if attribute in (0x11, 0x12) and any(payload):
                    fail(f"{entry} advertises nonzero frame/stack size")
                offset += payload_size
            elif record_format not in (0x01, 0x02, 0x03):
                fail(f"unsupported .nv.info record format {record_format:#x}")
        if offset != len(info):
            fail(f"trailing .nv.info bytes for {entry}")
    print("ELF: no local-memory sections or nonzero frame/stack-size attributes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptx", required=True)
    parser.add_argument("--cubin", required=True)
    args = parser.parse_args()
    verify_ptx_no_stack(args.ptx)
    verify_cubin_no_stack(args.cubin)


if __name__ == "__main__":
    main()
