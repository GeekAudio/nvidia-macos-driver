#!/usr/bin/env python3
"""Verify the FFT causal-convolution backward device ABI and no-stack code."""

import argparse
import re
import struct
import sys
from pathlib import Path

VERIFY_DIR = Path(__file__).resolve().parents[1] / "cublaslt"
sys.path.insert(0, str(VERIFY_DIR))
from verify_cubin import verify_cubin, verify_ptx  # noqa: E402

PARAM_SIZE = 136
ENTRIES = (
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_filter_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_dx_window_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_multiply_dx_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_write_dx_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_dw_x_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_dw_dy_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_multiply_dw_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_store_dw_partial_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_reduce_dw_f32_v1",
)


def verify_no_stack_cubin(path):
    data = Path(path).read_bytes()
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    entry_size, section_count, strings_index = struct.unpack_from("<HHH", data, 58)
    if entry_size < 64 or strings_index >= section_count:
        raise SystemExit("invalid CUDA cubin section table")

    def header(index):
        return struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * entry_size)

    names_header = header(strings_index)
    names = data[names_header[4] : names_header[4] + names_header[5]]
    sections = {}
    for index in range(section_count):
        item = header(index)
        end = names.find(b"\0", item[0])
        if end < 0:
            continue
        name = names[item[0] : end].decode("ascii", errors="strict")
        offset, size = item[4], item[5]
        if item[1] == 8:
            payload = b""
        else:
            if offset > len(data) or size > len(data) - offset:
                raise SystemExit(f"cubin section {name} is out of bounds")
            payload = data[offset : offset + size]
        sections[name] = payload

    local_sections = [
        name for name in sections if name == ".nv.local" or name.startswith(".nv.local.")
    ]
    if local_sections:
        raise SystemExit(f"cubin contains local-memory sections: {local_sections}")
    for entry in ENTRIES:
        info = sections.get(f".nv.info.{entry}")
        if info is None:
            raise SystemExit(f"cubin metadata missing for {entry}")
        cursor = 0
        while cursor + 4 <= len(info):
            record_format, attribute, payload_size = struct.unpack_from("<BBH", info, cursor)
            cursor += 4
            if record_format == 0x04:
                if payload_size > len(info) - cursor:
                    raise SystemExit(f"truncated cubin metadata for {entry}")
                payload = info[cursor : cursor + payload_size]
                if attribute in (0x11, 0x12) and any(payload):
                    raise SystemExit(f"nonzero frame or stack metadata for {entry}")
                cursor += payload_size
            elif record_format not in (0x01, 0x02, 0x03):
                raise SystemExit(f"unknown cubin metadata record {record_format:#x}")
        if cursor != len(info):
            raise SystemExit(f"trailing cubin metadata for {entry}")
    print("cubin: no local-memory sections or nonzero stack metadata")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptx", required=True)
    parser.add_argument("--cubin")
    args = parser.parse_args()
    ptx = Path(args.ptx).read_text()
    if not re.search(r"(?m)^\s*\.target\s+sm_86\s*$", ptx):
        raise SystemExit("backward FFT PTX target is not sm_86")
    for entry in ENTRIES:
        verify_ptx(args.ptx, entry, PARAM_SIZE)
    if re.search(r"(?m)^\s*\.local(?:\s|$)|\b(?:ld|st|cvta)\.local\b", ptx):
        raise SystemExit("backward FFT PTX contains local-memory code")
    print(f"PTX: sm_86, {len(ENTRIES)} entries, {PARAM_SIZE}-byte parameters")
    if args.cubin:
        for entry in ENTRIES:
            verify_cubin(args.cubin, entry, PARAM_SIZE)
        print(f"cubin: ABI verified for all {len(ENTRIES)} entries")
        verify_no_stack_cubin(args.cubin)


if __name__ == "__main__":
    main()
