#!/usr/bin/env python3
"""Validate and assemble the pinned b12921 quantize.cu split images."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import struct
import subprocess
import sys
from pathlib import Path


ROUTE_REGISTER = "nvk_quantize_route_register_function"
ROUTE_UNREGISTER = "nvk_quantize_route_unregister_fatbinary"
Q8_FATBIN = "nvk_quantize_q8_fatbin"
Q8_WRAPPER = "nvk_quantize_q8_fatbin_wrapper"
FATBIN_MAGIC = 0x466243B1


def fail(message: str) -> None:
    raise SystemExit(f"assemble-quantize-split: {message}")


def load_checker(path: Path):
    spec = importlib.util.spec_from_file_location("nvk_verify_host_entries", path)
    if spec is None or spec.loader is None:
        fail(f"cannot load entry checker {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_manifest(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(names) != len(set(names)):
        fail("registration ABI manifest has duplicate names")
    if names != sorted(names):
        fail("registration ABI manifest must be sorted")
    return names


def parse_sections(cubin: bytes) -> tuple[dict[str, tuple[int, bytes]], set[str]]:
    if len(cubin) < 64 or cubin[:6] != b"\x7fELF\x02\x01":
        fail("input is not little-endian ELF64 CUDA cubin")
    if struct.unpack_from("<H", cubin, 18)[0] != 190:
        fail("input ELF machine is not NVIDIA CUDA (EM_CUDA=190)")
    shoff = struct.unpack_from("<Q", cubin, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", cubin, 58)
    if shentsize < 64 or shstrndx >= shnum or shoff > len(cubin) or shnum > (len(cubin)-shoff)//shentsize:
        fail("invalid cubin section table")
    headers = [struct.unpack_from("<IIQQQQIIQQ", cubin, shoff+i*shentsize) for i in range(shnum)]
    shstr = headers[shstrndx]
    if shstr[1] != 3 or shstr[4]+shstr[5] > len(cubin):
        fail("invalid cubin section-name table")
    names = cubin[shstr[4]:shstr[4]+shstr[5]]
    sections: dict[str, tuple[int, bytes]] = {}
    for header in headers:
        nameoff, kind, _flags, _addr, offset, size, _link, _info, _align, _entsize = header
        end = names.find(b"\0", nameoff) if nameoff < len(names) else -1
        if end < 0:
            fail("invalid cubin section name")
        name = names[nameoff:end].decode("ascii", errors="strict")
        if kind != 8:
            if offset > len(cubin) or size > len(cubin)-offset:
                fail(f"cubin section {name} exceeds file bounds")
            sections[name] = (kind, cubin[offset:offset+size])
        else:
            sections[name] = (kind, b"")
    return sections, {name[6:] for name in sections if name.startswith(".text.")}


def physical_sm(cubin: bytes) -> int:
    if len(cubin) < 64 or cubin[:7] != b"\x7fELF\x02\x01\x01":
        fail("input is not a little-endian ELF64 CUDA cubin")
    flags = struct.unpack_from("<I", cubin, 48)[0]
    abi = cubin[8]
    if abi == 7:
        return flags & 0xFF
    if abi == 8:
        return (flags >> 8) & 0xFF
    fail(f"unsupported CUDA ELF ABI version {abi}")


def undefined_symbols(cubin: bytes) -> set[str]:
    _sections, _text = parse_sections(cubin)
    shoff = struct.unpack_from("<Q", cubin, 40)[0]
    shentsize, shnum, _ = struct.unpack_from("<HHH", cubin, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", cubin, shoff+i*shentsize) for i in range(shnum)]
    undefined: set[str] = set()
    for _nameoff, kind, _flags, _addr, offset, size, link, _info, _align, entsize in headers:
        if kind not in (2, 11) or not entsize or link >= shnum:
            continue
        strings_header = headers[link]
        strings = cubin[strings_header[4]:strings_header[4]+strings_header[5]]
        for pos in range(offset, offset+size, entsize):
            if pos+24 > len(cubin):
                break
            nameoff, _info, _other, shndx, _value, _size = struct.unpack_from("<IBBHQQ", cubin, pos)
            if shndx != 0 or nameoff >= len(strings):
                continue
            end = strings.find(b"\0", nameoff)
            if end >= 0 and end > nameoff:
                undefined.add(strings[nameoff:end].decode("ascii", errors="strict"))
    return undefined


def global_state_proof(ptx: str) -> str:
    global_lines = [line for line in ptx.splitlines()
                    if re.match(r"^\s*\.global\b", line)]
    extern_globals = re.findall(r"(?m)^\s*\.extern\s+\.global\b", ptx)
    if extern_globals:
        fail("PTX contains external mutable device globals")
    globals_ = []
    for line in global_lines:
        match = re.search(r"\.global\s+.*?\.b\d+\s+([^\s\[]+)\s*\[[^]]+\]\s*=\s*\{", line)
        if not match:
            fail("PTX global is not an initialized private constant candidate: " + line[:100])
        globals_.append(match.group(1))
    helper_match = re.search(
        r"(?s)(\.func\s+_ZL14no_device_codePKciS0_iS0_\(\).*?// -- End function)", ptx)
    if not helper_match:
        fail("PTX no longer has the expected pinned no_device_code helper")
    helper = helper_match.group(1)
    helper_start, helper_end = helper_match.span(1)
    for name in globals_:
        token = re.compile(re.escape(name) + r"(?![A-Za-z0-9_$])")
        refs = [m.start() for m in token.finditer(ptx)]
        declarations = list(re.finditer(r"(?m)^\s*\.global\s+.*?"+re.escape(name)+r"(?=\[)", ptx))
        if len(declarations) != 1:
            fail(f"expected one definition for PTX global {name}")
        refs = [pos for pos in refs
                if not re.match(r"(?m)^\s*\.global\b", ptx[ptx.rfind("\n", 0, pos)+1:pos+1])]
        if not refs or any(not (helper_start <= pos < helper_end) for pos in refs):
            fail(f"device global {name} is referenced outside no_device_code")
    return (f"PTX declares {len(globals_)} initialized string globals; all references are confined to "
            "the no_device_code diagnostic helper, with no external device globals. "
            "The selected Q8 cubin omits that helper and its strings; no mutable module state is shared.")


def split_wrapper_ir(host_ir: str, q8_fatbin: bytes) -> str:
    wrapper_lines = [line for line in host_ir.splitlines()
                     if line.startswith("@__cuda_fatbin_wrapper =")]
    if len(wrapper_lines) != 1:
        fail("host IR must have exactly one original fatbin wrapper")
    original_wrapper = wrapper_lines[0]
    if f"i32 {FATBIN_MAGIC}" not in original_wrapper:
        fail("original host fatbin wrapper magic/version ABI changed")
    if host_ir.count("@__cudaRegisterFunction(") != 39:
        fail("expected one declaration plus 38 host registration calls")
    if host_ir.count("@__cudaUnregisterFatBinary(") != 2:
        fail("expected one declaration plus one fatbin unregister call")

    escaped = "".join(f"\\{byte:02X}" for byte in q8_fatbin)
    extra = (
        f"@{Q8_FATBIN} = private unnamed_addr constant [{len(q8_fatbin)} x i8] c\"{escaped}\", "
        'section "__NV_CUDA,__nv_fatbin", align 8\n'
        f"@{Q8_WRAPPER} = hidden constant {{ i32, i32, ptr, ptr }} "
        f"{{ i32 {FATBIN_MAGIC}, i32 1, ptr @{Q8_FATBIN}, ptr null }}, "
        'section "__NV_CUDA,__fatbin", align 8\n'
    )
    split = host_ir.replace(original_wrapper, original_wrapper+"\n"+extra, 1)
    split = split.replace("@__cudaRegisterFunction(", f"@{ROUTE_REGISTER}(")
    split = split.replace("@__cudaUnregisterFatBinary(", f"@{ROUTE_UNREGISTER}(")
    if f"@{Q8_WRAPPER} = hidden constant" not in split:
        fail("the second fatbin wrapper must have hidden visibility")
    if split.count(f"@{ROUTE_REGISTER}(") != 39 or split.count(f"@{ROUTE_UNREGISTER}(") != 2:
        fail("host IR registration retarget did not preserve the expected call count")
    if "@__cudaRegisterFunction(" in split or "@__cudaUnregisterFatBinary(" in split:
        fail("host IR still has an un-routed registration callback")
    if original_wrapper not in split:
        fail("the original full fatbin wrapper changed")
    return split


def load_inputs(args):
    checker = load_checker(args.entry_checker)
    host_ir = Path(args.host_ir).read_text()
    ptx = Path(args.ptx).read_text()
    full_cubin = Path(args.full_cubin).read_bytes()
    expected = read_manifest(Path(args.abi_manifest))
    host_names = checker.registered_kernel_names(host_ir)
    ptx_names = checker.ptx_kernel_entries(ptx)
    if sorted(host_names) != expected:
        fail(f"host registration ABI differs from pinned manifest: got {len(host_names)}, expected {len(expected)}")
    if len(set(host_names)) != len(host_names):
        fail("host IR registers duplicate device names")
    if set(ptx_names) != set(expected) or len(ptx_names) != len(expected):
        fail("PTX entries differ from the pinned host registration ABI")
    full_text = checker.cubin_text_names(full_cubin)
    if set(expected)-full_text:
        fail("full nvJitLink image is missing pinned host entries")
    if not any("no_device_code" in name for name in full_text) or b"vprintf" not in full_cubin:
        fail("full image no longer preserves the source's no_device_code/vprintf path")
    q8_names = sorted(name for name in expected if "_q8_1" in name)
    non_q8_names = sorted(set(expected)-set(q8_names))
    if len(q8_names) != 26 or len(non_q8_names) != 12:
        fail(f"pinned entry grouping changed: Q8={len(q8_names)}, remaining={len(non_q8_names)}")
    state_proof = global_state_proof(ptx)
    return checker, host_ir, ptx, full_cubin, expected, q8_names, non_q8_names, full_text, state_proof


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("select", "prepare", "verify"), required=True)
    parser.add_argument("--host-ir", required=True)
    parser.add_argument("--ptx", required=True)
    parser.add_argument("--full-cubin", required=True)
    parser.add_argument("--target-arch", choices=("sm_86", "sm_89"), default="sm_86")
    parser.add_argument("--abi-manifest", required=True)
    parser.add_argument("--entry-checker", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--q8-cubin")
    parser.add_argument("--q8-fatbin")
    parser.add_argument("--glue-template")
    parser.add_argument("--host-object")
    parser.add_argument("--glue-object")
    parser.add_argument("--full-fatbin")
    args = parser.parse_args()

    try:
        checker, host_ir, ptx, full_cubin, expected, q8_names, non_q8, full_text, proof = load_inputs(args)
        expected_sm = int(args.target_arch.removeprefix("sm_"))
        ptx_target = re.findall(r"(?m)^\s*\.target\s+sm_(\d+)\b", ptx)
        if ptx_target != [str(expected_sm)]:
            fail(f"PTX must declare exactly one .target {args.target_arch}")
        if physical_sm(full_cubin) != expected_sm:
            fail(f"full cubin does not target {args.target_arch}")
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if args.mode == "select":
            list_path = output/"q8-kernels.txt"
            atomic_write(list_path, "\n".join(q8_names)+"\n")
            print(f"PASS pinned host ABI: 38 entries, selected Q8_1 group: {len(q8_names)}, retained in full: {len(non_q8)}")
            return 0

        if not args.q8_cubin or not args.q8_fatbin:
            fail("prepare/verify require --q8-cubin and --q8-fatbin")
        q8_cubin = Path(args.q8_cubin).read_bytes()
        q8_fatbin = Path(args.q8_fatbin).read_bytes()
        if physical_sm(q8_cubin) != expected_sm:
            fail(f"Q8 cubin does not target {args.target_arch}")
        q8_text = checker.cubin_text_names(q8_cubin)
        entry_set = set(expected)
        if set(q8_text)&entry_set != set(q8_names):
            fail("filtered cubin entry .text set does not exactly match the Q8 host registration set")
        if set(non_q8)&q8_text:
            fail("filtered Q8 cubin unexpectedly retains a non-Q8 kernel entry")
        if any("no_device_code" in name for name in q8_text) or b"vprintf" in q8_cubin:
            fail("filtered Q8 image still has no_device_code/vprintf")
        if "vprintf" in undefined_symbols(q8_cubin):
            fail("filtered Q8 image has an unresolved vprintf import")
        if q8_cubin not in q8_fatbin:
            fail("official nvFatbin output does not contain the selected Q8 cubin")

        split_host = split_wrapper_ir(host_ir, q8_fatbin)
        if args.mode == "prepare":
            template = Path(args.glue_template).read_text()
            if template.count("@Q8_KERNEL_NAMES@") != 1:
                fail("glue template must contain one Q8 name-list placeholder")
            names_block = ",\n".join("    "+json.dumps(name) for name in q8_names)
            if "'" in "".join(q8_names):
                fail("unexpected quote in pinned mangled kernel name")
            glue = template.replace("@Q8_KERNEL_NAMES@", names_block)
            atomic_write(output/"quantize-split.host.ll", split_host)
            atomic_write(output/"quantize-split-glue.c", glue)
            atomic_write(output/"q8-kernels.txt", "\n".join(q8_names)+"\n")
            atomic_write(output/"global-state-proof.txt", proof+"\n")
            print("PASS prepare: preserved full 38-entry host module; Q8 registrations route to selected second fatbin")
            return 0

        if not all((args.host_object, args.glue_object, args.full_fatbin)):
            fail("verify requires --host-object, --glue-object, and --full-fatbin")
        host_object = Path(args.host_object).read_bytes()
        glue_object = Path(args.glue_object).read_bytes()
        full_fatbin = Path(args.full_fatbin).read_bytes()
        macho_magics = {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"}
        if host_object[:4] not in macho_magics or glue_object[:4] not in macho_magics:
            fail("split objects are not Mach-O 64-bit objects")
        if q8_fatbin not in host_object or full_fatbin not in host_object:
            fail("replacement object does not embed both original and Q8-only fatbins")
        routed_names = checker.registered_kernel_names(
            split_host.replace(f"@{ROUTE_REGISTER}(", "@__cudaRegisterFunction("))
        if sorted(routed_names) != expected:
            fail("retargeted host IR lost or changed one of the 38 registrations")
        glue_source = (output/"quantize-split-glue.c").read_text()
        for symbol in (ROUTE_REGISTER, ROUTE_UNREGISTER):
            if f'__attribute__((visibility("hidden")))\n' not in glue_source:
                fail("glue callbacks must have hidden visibility")
        nm_host = subprocess.run(["nm", "-m", args.host_object], check=True,
                                 capture_output=True, text=True).stdout
        nm_glue = subprocess.run(["nm", "-m", args.glue_object], check=True,
                                 capture_output=True, text=True).stdout
        if "private external _nvk_quantize_q8_fatbin_wrapper" not in nm_host:
            fail("second fatbin wrapper is not hidden from the app ABI")
        if ("private external _nvk_quantize_route_register_function" not in nm_glue or
                "private external _nvk_quantize_route_unregister_fatbinary" not in nm_glue):
            fail("registration glue callbacks are not hidden from the app ABI")
        if any(name not in glue_source for name in q8_names):
            fail("glue source does not contain every exact Q8 registration name")
        if f"@{ROUTE_UNREGISTER}" in split_host and "__cudaUnregisterFatBinary(subset_handle)" not in glue_source:
            fail("glue source does not unregister the second module handle")
        report = (
            f"PASS source/host ABI: {len(expected)} host registrations exactly match the pinned manifest and PTX entries\n"
            f"PASS split images: {len(q8_names)} Q8 entries route to the selected image; {len(non_q8)} remain in the original full image\n"
            "PASS imports: Q8 image has no no_device_code text or unresolved vprintf; original full image retains the source diagnostic path\n"
            f"PASS module globals: {proof}\n"
            f"PASS objects: host={len(host_object)} bytes, glue={len(glue_object)} bytes, Q8 fatbin={len(q8_fatbin)} bytes\n"
        )
        atomic_write(output/"split-selfcheck.log", report)
        print(report, end="")
        return 0
    except (OSError, UnicodeError, ValueError, struct.error) as error:
        fail(str(error))
    except Exception as error:
        if error.__class__.__module__ == "nvk_verify_host_entries":
            fail(str(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
