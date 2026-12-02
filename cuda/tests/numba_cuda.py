"""Run a precompiled sm_86 cubin through Numba's CUDA Driver APIs.

Requires Numba 0.59.1 and NumPy in an isolated Python environment. Point
NUMBA_CUDA_DRIVER at the SDK's libcuda_nvk.dylib and run this file with
NUMBA_ENABLE_CUDASIM=0. The kernel is the checked-in vector_add cubin. This
exercises Numba device arrays, transfers, driver module/function lookup, and
kernel launch. Python @cuda.jit compilation additionally requires NVIDIA
libNVVM, which is not supplied by the macOS SDK.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import numpy as np
from numba import __version__ as numba_version
from numba import config, cuda
from numba.cuda.cudadrv import driver as numba_driver


def parse_args() -> argparse.Namespace:
    source_root = Path(__file__).resolve().parents[1]
    cubin_candidates = (
        source_root / "kernels" / "vector_add.sm_86.cubin",
        source_root / "cuda" / "kernels" / "vector_add.sm_86.cubin",
    )
    default_cubin = next(
        (candidate for candidate in cubin_candidates if candidate.is_file()),
        cubin_candidates[0],
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cubin",
        type=Path,
        default=default_cubin,
        help="sm_86 vector_add cubin to load",
    )
    return parser.parse_args()


def run(cubin: Path) -> None:
    if config.ENABLE_CUDASIM:
        raise RuntimeError("Disable the Numba CUDA simulator to test the GPU driver")
    if not cubin.is_file():
        raise FileNotFoundError(cubin)

    count = 257
    sentinel = np.uint32(0xA55AA55A)
    host_a = np.arange(count, dtype=np.uint32) * 3
    host_b = np.arange(count, dtype=np.uint32) * 5 + 7

    context = cuda.current_context()
    stream = cuda.stream()
    device_a = cuda.device_array(count, dtype=np.uint32)
    device_b = cuda.device_array(count, dtype=np.uint32)
    device_out = cuda.device_array(count + 4, dtype=np.uint32)
    device_a.copy_to_device(host_a, stream=stream)
    device_b.copy_to_device(host_b, stream=stream)
    device_out.copy_to_device(
        np.full(count + 4, sentinel, dtype=np.uint32), stream=stream
    )
    module_image = ctypes.c_char_p(cubin.read_bytes())
    module = context.create_module_image(module_image)

    try:
        function = module.get_function("vector_add")
        arguments = (
            device_a.device_ctypes_pointer,
            device_b.device_ctypes_pointer,
            device_out.device_ctypes_pointer,
            ctypes.c_uint(count),
        )
        numba_driver.launch_kernel(
            function.handle,
            (count + 63) // 64,
            1,
            1,
            64,
            1,
            1,
            0,
            stream.handle,
            arguments,
        )
        result = device_out.copy_to_host(stream=stream)
        completion = cuda.event(timing=False)
        completion.record(stream)
        completion.synchronize()

        np.testing.assert_array_equal(result[:count], host_a + host_b)
        np.testing.assert_array_equal(
            result[count:], np.full(4, sentinel, dtype=np.uint32)
        )
        device_name = context.device.name
        if isinstance(device_name, bytes):
            device_name = device_name.decode("utf-8", errors="replace")
        print(f"Numba {numba_version}, {device_name}")
        print(
            "PASS Numba DeviceNDArray + CUDA Driver module launch "
            f"count={count} guards=4 max_error=0 stream=event-verified"
        )
    finally:
        module.unload()


if __name__ == "__main__":
    run(parse_args().cubin)
