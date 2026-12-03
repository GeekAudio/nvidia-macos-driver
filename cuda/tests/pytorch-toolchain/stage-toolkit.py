#!/usr/bin/env python3
"""Stage the official CUDA includes and libdevice for a Darwin CMake build."""

import argparse
import filecmp
import shutil
import tempfile
from pathlib import Path


HEADER_SUFFIXES = {".h", ".hpp", ".inl", ".cuh"}
REQUIRED_HEADERS = (
    "cuda.h", "cuda_runtime_api.h", "crt/host_config.h", "nv/target",
    "cublas_v2.h", "curand.h", "cufft.h", "cusparse.h", "cusolverDn.h",
    "nvrtc.h", "cudnn.h", "cudnn_version.h",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--libdevice", type=Path, required=True)
    parser.add_argument("--include", type=Path, action="append", required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"toolkit destination already exists: {output}")
    if not args.libdevice.is_file():
        parser.error(f"missing libdevice file: {args.libdevice}")
    sdk_libraries = (args.sdk / "bin").resolve()
    if not (sdk_libraries / "libcudart_nvk.dylib").is_file():
        parser.error(f"missing NVK CUDA Runtime library: {sdk_libraries}")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".cuda-toolkit-", dir=output.parent))
    try:
        include = stage / "include"
        include.mkdir()
        for directory in args.include:
            if not directory.is_dir():
                parser.error(f"missing header directory: {directory}")
            for entry in sorted(directory.iterdir()):
                if not entry.is_dir() and entry.suffix not in HEADER_SUFFIXES:
                    continue
                link = include / entry.name
                source = entry.resolve(strict=True)
                if link.is_symlink():
                    if link.resolve() == source or (
                        link.is_file() and entry.is_file()
                        and filecmp.cmp(link, entry, shallow=False)
                    ):
                        continue
                    parser.error(f"conflicting CUDA include: {entry} and {link.resolve()}")
                link.symlink_to(source)

        for header in REQUIRED_HEADERS:
            if not (include / header).is_file():
                parser.error(f"missing required CUDA header: {header}")
        libdevice_dir = stage / "nvvm/libdevice"
        libdevice_dir.mkdir(parents=True)
        (libdevice_dir / "libdevice.10.bc").symlink_to(args.libdevice.resolve())
        (stage / "lib").symlink_to(sdk_libraries, target_is_directory=True)
        stage.rename(output)
    finally:
        if stage.is_dir():
            shutil.rmtree(stage)


if __name__ == "__main__":
    main()
