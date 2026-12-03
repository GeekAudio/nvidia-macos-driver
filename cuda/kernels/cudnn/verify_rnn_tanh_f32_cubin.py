#!/usr/bin/env python3
"""Verify TANH RNN training kernel ABI and absence of device local stack."""

import argparse
import re
import struct
import sys
from pathlib import Path

VERIFY_DIR = Path(__file__).resolve().parents[1] / "cublaslt"
sys.path.insert(0, str(VERIFY_DIR))
from verify_cubin import verify_cubin, verify_ptx  # noqa: E402

ENTRIES = {
    "nvk_cudnn_rnn_tanh_init_f32_v1": 48,
    "nvk_cudnn_rnn_tanh_step_f32_v1": 80,
    "nvk_cudnn_rnn_tanh_training_init_f32_v1": 56,
    "nvk_cudnn_rnn_tanh_training_lengths_f32_v1": 32,
    "nvk_cudnn_rnn_tanh_training_lengths_full_f32_v1": 32,
    "nvk_cudnn_rnn_tanh_training_step_f32_v1": 88,
    "nvk_cudnn_rnn_tanh_backward_delta_f32_v1": 80,
    "nvk_cudnn_rnn_tanh_backward_dx_f32_v1": 48,
    "nvk_cudnn_rnn_tanh_backward_dhx_f32_v1": 64,
    "nvk_cudnn_rnn_tanh_backward_weights_f32_v1": 64,
}


def fail(message):
    raise SystemExit(f"verify TANH RNN cubin: {message}")


def section_table(path):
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
    return sections


def verify_ptx_no_stack(path):
    text = "\n".join(line.split("//", 1)[0] for line in Path(path).read_text().splitlines())
    if not re.search(r"(?m)^\s*\.target\s+sm_86\s*$", text):
        fail("PTX target is not sm_86")
    for entry, size in ENTRIES.items():
        verify_ptx(path, entry, size)
    if re.search(r"(?m)^\s*\.local(?:\s|$)|\b(?:ld|st|cvta)\.local\b|%SP(?:\W|$)", text):
        fail("PTX contains local-memory or stack storage")
    print(f"PTX: {len(ENTRIES)} sm_86 entries; no local-memory or stack storage")


def verify_cubin_no_stack(path):
    sections = section_table(path)
    local_sections = [name for name in sections if name == ".nv.local" or name.startswith(".nv.local.")]
    if local_sections:
        fail(f"cubin contains local-memory sections: {local_sections}")
    for entry, size in ENTRIES.items():
        if f".text.{entry}" not in sections or f".nv.info.{entry}" not in sections:
            fail(f"missing cubin text/metadata for {entry}")
        info = sections[f".nv.info.{entry}"]
        offset = 0
        while offset + 4 <= len(info):
            record_format, attribute, payload_size = struct.unpack_from("<BBH", info, offset)
            offset += 4
            if record_format == 0x04:
                if payload_size > len(info) - offset:
                    fail(f"truncated .nv.info.{entry}")
                payload = info[offset : offset + payload_size]
                if attribute in (0x11, 0x12) and any(payload):
                    fail(f"{entry} advertises a nonzero frame/stack size")
                offset += payload_size
            elif record_format not in (0x01, 0x02, 0x03):
                fail(f"unsupported .nv.info record format {record_format:#x}")
        if offset != len(info):
            fail(f"trailing .nv.info bytes for {entry}")
        verify_cubin(path, entry, size)
    print("ELF: no .nv.local sections or nonzero frame/stack metadata")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptx", required=True)
    parser.add_argument("--cubin")
    args = parser.parse_args()
    verify_ptx_no_stack(args.ptx)
    if args.cubin:
        verify_cubin_no_stack(args.cubin)


if __name__ == "__main__":
    main()
