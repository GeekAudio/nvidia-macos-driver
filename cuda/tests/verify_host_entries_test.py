#!/usr/bin/env python3
"""Offline tests for the CUDA host-registration verifier."""

import importlib.util
import struct
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "kernels" / "verify_host_entries.py"
if not TOOL.is_file():
    TOOL = ROOT / "bin" / "verify_host_entries.py"
SPEC = importlib.util.spec_from_file_location("verify_host_entries", TOOL)
VERIFY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VERIFY
SPEC.loader.exec_module(VERIFY)


def llvm_string(value):
    encoded = value.encode("ascii") + b"\0"
    return "".join(chr(byte) if 0x20 <= byte < 0x7f and byte not in (0x22, 0x5c)
                   else f"\\{byte:02X}" for byte in encoded)


def host_ir(registrations, decoy_names=()):
    fatbin_decoy = ".text.norm .text.scale"
    lines = [
        f"@fatbin.decoy = private constant [{len(fatbin_decoy) + 1} x i8] "
        f"c\"{llvm_string(fatbin_decoy)}\", align 1",
        "declare i32 @__cudaRegisterFunction(ptr, ptr, ptr, ptr, i32, ptr, ptr, ptr, ptr, ptr)",
    ]
    for index, (device_function, device_name) in enumerate(registrations):
        lines.append(f"@stub{index} = external global i8")
        for suffix, value in (("function", device_function), ("name", device_name)):
            if value is not None:
                literal = llvm_string(value)
                lines.append(
                    f"@.{suffix}{index} = private unnamed_addr constant "
                    f"[{len(value.encode('ascii')) + 1} x i8] c\"{literal}\", align 1"
                )
    for index, value in enumerate(decoy_names):
        literal = llvm_string(value)
        lines.append(
            f"@.unreferenced{index} = private unnamed_addr constant "
            f"[{len(value.encode('ascii')) + 1} x i8] c\"{literal}\", align 1"
        )
    lines.extend(("define void @register_kernels() {", "entry:"))
    for index, (device_function, device_name) in enumerate(registrations):
        function_arg = f"ptr @.function{index}" if device_function is not None else "ptr null"
        name_arg = f"ptr @.name{index}" if device_name is not None else "ptr null"
        lines.append(
            "  call i32 @__cudaRegisterFunction(ptr null, ptr @stub{}, {}, {}, "
            "i32 -1, ptr null, ptr null, ptr null, ptr null, ptr null)".format(
                index, function_arg, name_arg
            )
        )
    lines.extend(("  ret void", "}"))
    return "\n".join(lines) + "\n"


def ptx(entries):
    return "\n".join(f".visible .entry {entry}() {{ ret; }}" for entry in entries) + "\n"


def fake_cubin(text_names):
    section_names = [".shstrtab"] + [f".text.{name}" for name in text_names]
    strings = bytearray(b"\0")
    name_offsets = {}
    for name in section_names:
        name_offsets[name] = len(strings)
        strings.extend(name.encode("ascii") + b"\0")

    section_count = 1 + len(section_names)
    section_offset = 64
    payload_offset = section_offset + section_count * 64
    shstr_offset = payload_offset
    cursor = shstr_offset + len(strings)
    if cursor % 8:
        cursor += 8 - cursor % 8
    text_offsets = []
    for _ in text_names:
        text_offsets.append(cursor)
        cursor += 1

    ident = bytearray(16)
    ident[:6] = b"\x7fELF\x02\x01"
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", bytes(ident), 1, 190, 1, 0, 0,
        section_offset, 0, 64, 0, 0, 64, section_count, 1
    )
    sections = [bytes(64)]
    sections.append(struct.pack(
        "<IIQQQQIIQQ", name_offsets[".shstrtab"], 3, 0, 0,
        shstr_offset, len(strings), 0, 0, 1, 0
    ))
    for name, offset in zip(section_names[1:], text_offsets):
        sections.append(struct.pack(
            "<IIQQQQIIQQ", name_offsets[name], 1, 0, 0,
            offset, 1, 0, 0, 1, 0
        ))
    output = bytearray(header + b"".join(sections))
    output.extend(b"\0" * (shstr_offset - len(output)))
    output.extend(strings)
    output.extend(b"\0" * (text_offsets[0] - len(output)))
    output.extend(b"\x01" * len(text_offsets))
    return bytes(output)


class VerifyHostEntriesTests(unittest.TestCase):
    def test_device_only_templates_are_counted_and_exact_mode_can_reject(self):
        ir = host_ir([("norm", "norm"), ("scale", "scale")])
        result = VERIFY.verify_entries(
            ir, ptx(["norm", "scale", "device_only"]),
            fake_cubin(["norm", "scale", "device_only", "device_helper"])
        )
        self.assertEqual(result, (2, 3, 1))
        with self.assertRaisesRegex(VERIFY.VerificationError, "device_only"):
            VERIFY.verify_entries(
                ir, ptx(["norm", "scale", "device_only"]),
                fake_cubin(["norm", "scale", "device_only"]), require_exact=True
            )

    def test_wrong_norm_is_rejected_even_when_scale_matches(self):
        ir = host_ir([("norm", "norm_wrong"), ("scale", "scale")])
        with self.assertRaisesRegex(VERIFY.VerificationError, "norm_wrong"):
            VERIFY.verify_entries(ir, ptx(["norm", "scale"]),
                                  fake_cubin(["norm", "scale"]))

    def test_same_width_long_overloads_match_only_by_exact_mangled_name(self):
        long_name = "_Z5scalel"       # scale(long), 64-bit long on x86_64
        long_long_name = "_Z5scalex"   # scale(long long), also 64-bit
        self.assertEqual(len(long_name), len(long_long_name))
        exact_ir = host_ir([(long_name, long_name), (long_long_name, long_long_name)])
        self.assertEqual(
            VERIFY.verify_entries(exact_ir, ptx([long_name, long_long_name]),
                                  fake_cubin([long_name, long_long_name]), require_exact=True),
            (2, 2, 0)
        )

        aliased_ir = host_ir([(long_name, long_name), (long_long_name, long_name)])
        with self.assertRaisesRegex(VERIFY.VerificationError, "duplicate device names"):
            VERIFY.verify_entries(aliased_ir, ptx([long_name, long_long_name]),
                                  fake_cubin([long_name, long_long_name]))

    def test_device_function_fallback_and_unreferenced_strings(self):
        ir = host_ir([("fallback_kernel", None)], decoy_names=[".text.not_a_registration"])
        self.assertEqual(
            VERIFY.verify_entries(ir, ptx(["fallback_kernel"]),
                                  fake_cubin(["fallback_kernel", "device_helper"]),
                                  require_exact=True),
            (1, 1, 0)
        )

    def test_host_only_translation_unit_ignores_embedded_name_decoys(self):
        ir = host_ir([], decoy_names=["norm", "scale", ".text.kernel"])
        self.assertEqual(VERIFY.verify_entries(ir), (0, 0, 0))

    def test_each_ptx_entry_must_have_cubin_text(self):
        ir = host_ir([("norm", "norm"), ("scale", "scale")])
        with self.assertRaisesRegex(VERIFY.VerificationError, "missing cubin .text.*scale"):
            VERIFY.verify_entries(ir, ptx(["norm", "scale"]), fake_cubin(["norm"]))


if __name__ == "__main__":
    unittest.main()
