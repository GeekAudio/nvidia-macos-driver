"""Compile and launch a CUDA C++ kernel with upstream Numba 0.59.1 NVRTC.

Run through ``bin/numba-cuda-python`` or an isolated Numba 0.59.1 environment.
The test loads the SDK NVRTC library through Numba's normal CUDA_HOME search,
compiles the source with Numba's unmodified ``numba.cuda.cudadrv.nvrtc`` API,
then loads the resulting PTX through Numba's CUDA Driver module API.
"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path


KERNEL_SOURCE = r"""
#include <cuda_runtime.h>

extern "C" __global__ void numba_nvrtc_affine(
    const float *input_a, const float *input_b, float *output, int count)
{
    const int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        output[index + 1] = input_a[index] * 1.25f + input_b[index] - 0.5f;
    }
}
"""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk-bin",
        type=Path,
        default=os.environ.get("NVK_CUDA_SDK_BIN"),
        help="SDK directory containing libcuda_nvk.dylib and libnvrtc_nvk.dylib",
    )
    parser.add_argument(
        "--include",
        type=Path,
        default=os.environ.get("NUMBA_CUDA_INCLUDE_PATH"),
        help="CUDA SDK include directory (defaults to ../include from --sdk-bin)",
    )
    return parser.parse_args()


def _prepare_environment(args: argparse.Namespace):
    if args.sdk_bin is None:
        raise RuntimeError("Set NVK_CUDA_SDK_BIN or pass --sdk-bin")
    sdk_bin = args.sdk_bin.expanduser().resolve()
    if not sdk_bin.is_dir():
        raise FileNotFoundError(f"SDK directory does not exist: {sdk_bin}")

    nvrtc = sdk_bin / "libnvrtc_nvk.dylib"
    if not nvrtc.is_file():
        raise FileNotFoundError(f"SDK NVRTC library does not exist: {nvrtc}")
    nvrtc = nvrtc.resolve()

    include_candidates = (
        sdk_bin / "include",
        sdk_bin.parent / "include",
        sdk_bin.parent.parent / "include",
        Path(__file__).resolve().parents[1] / "include",
    )
    include = (
        args.include.expanduser().resolve()
        if args.include is not None
        else next(
            (candidate.resolve() for candidate in include_candidates
             if (candidate / "cuda_runtime.h").is_file()),
            None,
        )
    )
    if include is None:
        raise FileNotFoundError(
            "CUDA include directory containing cuda_runtime.h was not found; "
            "pass --include or set NUMBA_CUDA_INCLUDE_PATH"
        )
    if not (include / "cuda_runtime.h").is_file():
        raise FileNotFoundError(f"cuda_runtime.h is missing under {include}")

    driver = os.environ.get("NUMBA_CUDA_DRIVER")
    if driver:
        driver_path = Path(driver).expanduser().resolve()
    else:
        driver_path = sdk_bin / "libcuda_nvk.dylib"
        if not driver_path.is_file():
            driver_path = sdk_bin / "libcuda.dylib"
        if not driver_path.is_file():
            raise FileNotFoundError(f"CUDA Driver library not found in {sdk_bin}")
        driver_path = driver_path.resolve()
        os.environ["NUMBA_CUDA_DRIVER"] = str(driver_path)
    if not driver_path.is_file():
        raise FileNotFoundError(f"CUDA Driver library does not exist: {driver_path}")

    if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        raise RuntimeError("NUMBA_ENABLE_CUDASIM=1 selects the CPU simulator")
    os.environ["NUMBA_ENABLE_CUDASIM"] = "0"
    os.environ["NUMBA_CUDA_INCLUDE_PATH"] = str(include)

    cuda_home_value = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home_value:
        raise RuntimeError(
            "Run through bin/numba-cuda-python so its temporary CUDA_HOME "
            "contains the SDK NVRTC alias"
        )
    cuda_home = Path(cuda_home_value).expanduser().resolve()
    if not cuda_home.is_dir():
        raise FileNotFoundError(f"CUDA_HOME is not a directory: {cuda_home}")
    nvrtc_alias = cuda_home / "lib64" / "libnvrtc.dylib"
    if not nvrtc_alias.is_file() or nvrtc_alias.resolve() != nvrtc:
        raise RuntimeError(
            f"CUDA_HOME NVRTC alias must resolve to the SDK library: "
            f"{nvrtc_alias} -> {nvrtc}"
        )

    return sdk_bin, nvrtc, include, driver_path, cuda_home


def _run(args: argparse.Namespace) -> None:
    _, nvrtc_path, include_path, driver_path, cuda_home = _prepare_environment(args)
    import numpy as np
    from numba import __version__ as numba_version
    from numba import config, cuda
    from numba.cuda.cudadrv import nvrtc as numba_nvrtc
    from numba.cuda.cudadrv import driver as numba_driver
    from numba.cuda.cudadrv.libs import get_cudalib
    from numba.cuda.cudadrv.nvrtc import NVRTC, compile as nvrtc_compile

    if numba_version != "0.59.1":
        raise RuntimeError(
            f"Expected upstream Numba 0.59.1, found {numba_version}"
        )
    if config.ENABLE_CUDASIM:
        raise RuntimeError("Numba CUDA simulator must be disabled")
    if Path(config.CUDA_INCLUDE_PATH).resolve() != include_path:
        raise RuntimeError(
            "Numba resolved an unexpected CUDA include directory: "
            f"{config.CUDA_INCLUDE_PATH}"
        )

    resolved_nvrtc = Path(get_cudalib("nvrtc")).resolve()
    if resolved_nvrtc != nvrtc_path:
        raise RuntimeError(
            f"Numba resolved NVRTC to {resolved_nvrtc}, expected {nvrtc_path}"
        )

    count = 257
    indexes = np.arange(count, dtype=np.int32)
    host_a = (((indexes * 13) % 37) - 18).astype(np.float32) * np.float32(0.125)
    host_b = (((indexes * 7) % 29) - 14).astype(np.float32) * np.float32(0.25)
    expected = host_a * np.float32(1.25) + host_b - np.float32(0.5)
    sentinel = np.float32(-9137.375)

    context = cuda.current_context()
    cc = context.device.compute_capability
    ptx, log = nvrtc_compile(KERNEL_SOURCE, "numba_nvrtc_affine.cu", cc)
    if not ptx or ".entry numba_nvrtc_affine" not in ptx:
        raise RuntimeError("NVRTC returned PTX without the expected kernel entry")
    numba_cuda_include = Path(numba_nvrtc.__file__).resolve().parent.parent

    # Confirm Numba's normal library API opened this configured SDK NVRTC.
    nvrtc_version = NVRTC().get_version()
    stream = cuda.stream()
    device_a = cuda.to_device(host_a, stream=stream)
    device_b = cuda.to_device(host_b, stream=stream)
    device_output = cuda.to_device(
        np.full(count + 2, sentinel, dtype=np.float32), stream=stream
    )

    module = context.create_module_ptx(ptx)
    try:
        function = module.get_function("numba_nvrtc_affine")
        threads = 64
        blocks = (count + threads - 1) // threads
        numba_driver.launch_kernel(
            function.handle,
            blocks,
            1,
            1,
            threads,
            1,
            1,
            0,
            stream.handle,
            (
                device_a.device_ctypes_pointer,
                device_b.device_ctypes_pointer,
                device_output.device_ctypes_pointer,
                ctypes.c_int(count),
            ),
        )
        result = device_output.copy_to_host(stream=stream)
        completion = cuda.event(timing=False)
        completion.record(stream)
        completion.synchronize()

        np.testing.assert_array_equal(
            result[[0, -1]], np.array([sentinel, sentinel], dtype=np.float32)
        )
        np.testing.assert_array_equal(result[1:-1], expected)
        device_name = context.device.name
        if isinstance(device_name, bytes):
            device_name = device_name.decode("utf-8", errors="replace")
        print(f"Numba {numba_version}, {device_name}")
        print(f"NVRTC {nvrtc_version[0]}.{nvrtc_version[1]} from {nvrtc_path}")
        print(
            f"CUDA include={include_path}; CUDA_HOME={cuda_home}; "
            f"NUMBA_CUDA_DRIVER={driver_path}"
        )
        print(
            "Numba NVRTC defaults: "
            f"--gpu-architecture=compute_{cc[0]}{cc[1]} "
            f"-I{include_path} -I{numba_cuda_include} -rdc true"
        )
        if log.strip():
            print(f"NVRTC compile log: {log.strip()}")
        print(
            "PASS upstream Numba NVRTC C++ compile + PTX module launch "
            f"count={count} guards=2 max_error=0 "
            f"arch=compute_{cc[0]}{cc[1]} stream=event-verified"
        )
    finally:
        module.unload()


if __name__ == "__main__":
    _run(_parse_args())
