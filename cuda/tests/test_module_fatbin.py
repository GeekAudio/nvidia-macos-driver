#!/usr/bin/env python3
"""Run CPU-only parser and Driver module-loading tests using NVIDIA fatbins."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvfatbin", type=Path, help="x86-64 Linux libnvfatbin.so.12 (12.9)")
    parser.add_argument("--nvjitlink", type=Path, help="x86-64 Linux libnvJitLink.so.12 (12.9)")
    parser.add_argument("--fixtures-dir", type=Path, help="keep generated fixtures in this directory")
    args = parser.parse_args()
    cuda = Path(__file__).resolve().parents[1]
    compiler = ["clang", "-std=c11", "-Wall", "-Wextra", "-Werror"]
    sanitized = [*compiler, "-g", "-fsanitize=address,undefined", "-I."]
    cubin = "kernels/vector_add.sm_86.cubin"

    def run(*command, env=None):
        subprocess.run(command, cwd=cuda, env=env, check=True)

    with tempfile.TemporaryDirectory(prefix="nvk-module-fatbin.") as directory:
        out = Path(directory)
        fixtures = args.fixtures_dir.resolve() if args.fixtures_dir else out
        fixtures.mkdir(parents=True, exist_ok=True)
        generator = out / "make_module_fatbin"
        parser_test = out / "fatbin_image_test"
        loader_test = out / "module_fatbin_test"
        helper = out / "ptxjit"

        run(*compiler, "-I../dlss", "tests/make_module_fatbin.c", "../dlss/elfhost.c",
            "../dlss/lnxlibc.c", "-liconv", "-pthread", "-o", generator)
        run(generator, args.nvfatbin.resolve(), "kernels/vector_add.ptx", cubin, fixtures)
        run(*sanitized, "tests/fatbin_image.c", "fatbin_image.c", "-o", parser_test)
        run(parser_test)
        run(*sanitized, "tests/module_fatbin.c", "module_image.c", "fatbin_image.c",
            "ptx_loader.c", "-o", loader_test)

        env = os.environ.copy()
        env.pop("NVK_CUDA_NVJITLINK", None)
        run(loader_test, fixtures, cubin, env=env)
        if args.nvjitlink:
            run("make", f"OUT={out}", helper)
            env["NVK_CUDA_PTXJIT"] = str(helper)
            env["NVK_CUDA_NVJITLINK"] = str(args.nvjitlink.resolve())
            run(loader_test, fixtures, cubin, env=env)


if __name__ == "__main__":
    main()
