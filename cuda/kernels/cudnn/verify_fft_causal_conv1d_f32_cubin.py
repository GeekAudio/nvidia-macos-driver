#!/usr/bin/env python3
"""Verify FFT causal-forward PTX/cubin ABI and stack-free device code."""

import argparse
import re
import struct
import sys
from pathlib import Path

VERIFY_DIR = Path(__file__).resolve().parents[1] / "cublaslt"
sys.path.insert(0, str(VERIFY_DIR))
from verify_cubin import verify_cubin, verify_ptx  # noqa: E402

PARAM_SIZE = 96
ENTRIES = (
    "nvk_cudnn_fft_causal_conv1d_prepare_filter_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_prepare_tiles_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_multiply_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_combine_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_prepare_filter_f64_v1",
    "nvk_cudnn_fft_causal_conv1d_prepare_tiles_f64_v1",
    "nvk_cudnn_fft_causal_conv1d_multiply_f64_v1",
    "nvk_cudnn_fft_causal_conv1d_combine_f64_v1",
)


def fail(message):
    raise SystemExit(f"verify FFT causal convolution: {message}")


def verify_no_stack_ptx(path):
    text = "\n".join(
        line.split("//", 1)[0] for line in Path(path).read_text().splitlines()
    )
    if not re.search(r"(?m)^\s*\.target\s+sm_86\s*$", text):
        fail("PTX target is not sm_86")
    for entry in ENTRIES:
        verify_ptx(path, entry, PARAM_SIZE)
    if re.search(r"(?m)^\s*\.local(?:\s|$)|\b(?:ld|st|cvta)\.local\b", text):
        fail("PTX contains local-memory or stack storage")
    print(f"PTX: sm_86, {len(ENTRIES)} entries, each one 96-byte parameter")
    print("PTX: no .local declarations or local-memory instructions")


def verify_no_stack_cubin(path):
    data = Path(path).read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        fail("not little-endian ELF64")
    if struct.unpack_from("<H", data, 18)[0] != 190:
        fail("ELF machine is not NVIDIA CUDA")
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    entry_size, section_count, strings_index = struct.unpack_from("<HHH", data, 58)
    if entry_size < 64 or strings_index >= section_count:
        fail("invalid ELF section table")
    if section_offset > len(data) or section_count > (len(data) - section_offset) // entry_size:
        fail("ELF section table is out of bounds")

    def header(index):
        return struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * entry_size)

    strings_header = header(strings_index)
    strings = data[strings_header[4] : strings_header[4] + strings_header[5]]
    sections = {}
    for index in range(section_count):
        item = header(index)
        name_end = strings.find(b"\0", item[0])
        if name_end < 0:
            continue
        name = strings[item[0] : name_end].decode("ascii", errors="strict")
        offset, size, section_type = item[4], item[5], item[1]
        if section_type == 8:
            payload = b""
        else:
            if offset > len(data) or size > len(data) - offset:
                fail(f"section {name} is out of bounds")
            payload = data[offset : offset + size]
        sections[name] = payload

    for entry in ENTRIES:
        if f".text.{entry}" not in sections or f".nv.info.{entry}" not in sections:
            fail(f"kernel text or metadata missing for {entry}")
    local_sections = [
        name for name in sections if name == ".nv.local" or name.startswith(".nv.local.")
    ]
    if local_sections:
        fail(f"cubin contains local-memory sections: {local_sections}")

    for entry in ENTRIES:
        info = sections[f".nv.info.{entry}"]
        cursor = 0
        param_records = []
        while cursor + 4 <= len(info):
            record_format, attribute, payload_size = struct.unpack_from("<BBH", info, cursor)
            cursor += 4
            if record_format == 0x04:
                if payload_size > len(info) - cursor:
                    fail(f"truncated kernel metadata for {entry}")
                payload = info[cursor : cursor + payload_size]
                if attribute == 0x17:
                    if payload_size != 12:
                        fail(f"malformed KPARAM_INFO metadata for {entry}")
                    ordinal, offset, flags = struct.unpack_from("<HHI", payload, 4)
                    size = (flags >> 18) & 0x3FFF
                    param_records.append((ordinal, offset, size))
                if attribute in (0x11, 0x12) and any(payload):
                    fail(f"nonzero frame/stack size for {entry}")
                cursor += payload_size
            elif record_format not in (0x01, 0x02, 0x03):
                fail(f"unsupported metadata record format {record_format:#x}")
        if cursor != len(info) or param_records != [(0, 0, PARAM_SIZE)]:
            fail(f"bad parameter ABI metadata for {entry}: {param_records}")
        verify_cubin(path, entry, PARAM_SIZE)
    print("ELF: sm_86 kernel ABI verified for all eight entries")
    print("ELF: no local-memory sections or nonzero frame/stack metadata")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptx", required=True)
    parser.add_argument("--cubin")
    args = parser.parse_args()
    verify_no_stack_ptx(args.ptx)
    if args.cubin:
        verify_no_stack_cubin(args.cubin)


if __name__ == "__main__":
    main()
