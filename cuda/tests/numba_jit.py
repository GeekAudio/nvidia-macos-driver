"""Opt-in upstream Numba ``@cuda.jit`` execution through the NVK CUDA SDK.

Run with Numba 0.59.1, NumPy, and CUDA_HOME pointing to a CUDA_HOME-style tree
containing the SDK's NVVM API provider as nvvm/lib64/libnvvm.dylib, an NVIDIA
libdevice.10.bc at nvvm/libdevice/libdevice.10.bc, and the SDK Runtime library
at lib64/libcudart.dylib. Set NUMBA_CUDA_DRIVER to the SDK's libcuda dylib and
NUMBA_ENABLE_CUDASIM=0. The optional --libdevice case explicitly calls
CUDA's double-precision sin implementation from the supplied libdevice. The
opt-in --nextafter case checks public double-precision libdevice.nextafter
against NumPy bit-for-bit across signed zeros, normal and subnormal values.

This checks unmodified upstream Numba compilation and launch. It does not
modify Numba package code or runtime state.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from numba import __version__ as numba_version
from numba import cuda
from numba.cuda import libdevice


@cuda.jit(cache=False)
def _mixed_numeric_kernel(values_f32, values_i32, offsets_f64, output, count):
    index = cuda.grid(1)
    if index < count:
        output[index + 1] = (
            float(values_f32[index]) * float(values_i32[index])
            + offsets_f64[index]
            + 0.125
        )


@cuda.jit(cache=False)
def _libdevice_sin_kernel(values, output, count):
    index = cuda.grid(1)
    if index < count:
        output[index + 1] = libdevice.sin(values[index])


@cuda.jit(cache=False)
def _libdevice_nextafter_kernel(values, directions, output, count):
    index = cuda.grid(1)
    if index < count:
        output[index + 1] = libdevice.nextafter(
            values[index], directions[index]
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--libdevice",
        action="store_true",
        help="also compile and run an explicit libdevice sin kernel",
    )
    parser.add_argument(
        "--nextafter",
        action="store_true",
        help="also run bit-exact double-precision libdevice nextafter cases",
    )
    return parser.parse_args()


def _require_environment() -> tuple[str, str]:
    if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        raise RuntimeError("NUMBA_ENABLE_CUDASIM=1 selects the CPU simulator")

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home:
        raise RuntimeError("Set CUDA_HOME to the isolated toolkit fixture")
    cuda_home_path = Path(cuda_home)
    if not cuda_home_path.is_dir():
        raise FileNotFoundError(f"CUDA_HOME is not a directory: {cuda_home_path}")

    driver_path = os.environ.get("NUMBA_CUDA_DRIVER")
    if not driver_path:
        raise RuntimeError("Set NUMBA_CUDA_DRIVER to the SDK libcuda dylib")
    if not Path(driver_path).is_file():
        raise FileNotFoundError(f"CUDA driver library does not exist: {driver_path}")

    from numba.cuda.cuda_paths import get_cuda_paths

    paths = get_cuda_paths()
    cuda_home_abs = os.path.abspath(cuda_home)
    for component in ("nvvm", "libdevice", "cudalib_dir"):
        entry = paths[component]
        if entry.info is None:
            raise FileNotFoundError(
                f"Numba could not discover {component} under CUDA_HOME={cuda_home}"
            )
        info_abs = os.path.abspath(entry.info)
        if os.path.commonpath((cuda_home_abs, info_abs)) != cuda_home_abs:
            raise RuntimeError(
                f"Numba selected {component} outside CUDA_HOME: "
                f"{entry.by} -> {entry.info}"
            )

    return str(cuda_home_path), driver_path


def _print_toolkit_resolution(cuda_home: str, driver_path: str) -> None:
    from numba.cuda.cuda_paths import get_cuda_paths

    paths = get_cuda_paths()
    print(f"Numba {numba_version}")
    print(f"CUDA_HOME={cuda_home}")
    print(f"NUMBA_CUDA_DRIVER={driver_path}")
    for component in ("nvvm", "libdevice", "cudalib_dir"):
        entry = paths[component]
        print(f"Numba {component} ({entry.by}): {entry.info}")


def _device_name(context) -> str:
    name = context.device.name
    if isinstance(name, bytes):
        return name.decode("utf-8", errors="replace")
    return str(name)


def _run_mixed_numeric() -> None:
    count = 259
    index = np.arange(count, dtype=np.int32)
    values_f32 = (((index * 7) % 31) - 15).astype(np.float32) / 8.0
    values_i32 = ((index * 11) % 37 - 18).astype(np.int32)
    offsets_f64 = (((index * 5) % 29) - 14).astype(np.float64) / 16.0
    expected = (
        values_f32.astype(np.float64) * values_i32.astype(np.float64)
        + offsets_f64
        + np.float64(0.125)
    )

    sentinel = np.float64(-8123.5)
    stream = cuda.stream()
    device_f32 = cuda.to_device(values_f32, stream=stream)
    device_i32 = cuda.to_device(values_i32, stream=stream)
    device_f64 = cuda.to_device(offsets_f64, stream=stream)
    device_output = cuda.to_device(
        np.full(count + 2, sentinel, dtype=np.float64), stream=stream
    )

    threads = 128
    blocks = (count + threads - 1) // threads
    _mixed_numeric_kernel[blocks, threads, stream](
        device_f32,
        device_i32,
        device_f64,
        device_output,
        np.int32(count),
    )
    result = device_output.copy_to_host(stream=stream)
    completion = cuda.event(timing=False)
    completion.record(stream)
    completion.synchronize()

    np.testing.assert_array_equal(result[[0, -1]], np.array([sentinel, sentinel]))
    np.testing.assert_array_equal(result[1:-1], expected)
    print(
        "PASS upstream @cuda.jit mixed float32/int32/float64 arrays "
        f"count={count} guards=2 max_error=0 stream=event-verified"
    )


def _run_libdevice_sin() -> None:
    count = 259
    values = np.linspace(-3.0, 3.0, count, dtype=np.float64)
    # Cover libdevice's large-angle reduction as well as its fast path.
    boundary = np.float64(2**29)
    extremes = [0.0, -0.0, np.nextafter(boundary, 0), boundary,
                np.nextafter(boundary, np.inf), -boundary, 1e20, -1e100,
                1e300, -1e300, np.finfo(np.float64).max, -np.finfo(np.float64).max]
    values[:len(extremes)] = extremes
    expected = np.sin(values)
    sentinel = np.float64(-4567.25)

    stream = cuda.stream()
    device_values = cuda.to_device(values, stream=stream)
    device_output = cuda.to_device(
        np.full(count + 2, sentinel, dtype=np.float64), stream=stream
    )
    threads = 128
    blocks = (count + threads - 1) // threads
    _libdevice_sin_kernel[blocks, threads, stream](
        device_values, device_output, np.int32(count)
    )
    result = device_output.copy_to_host(stream=stream)
    completion = cuda.event(timing=False)
    completion.record(stream)
    completion.synchronize()

    np.testing.assert_array_equal(result[[0, -1]], np.array([sentinel, sentinel]))
    np.testing.assert_allclose(result[1:-1], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.signbit(result[1:3]), np.signbit(values[:2]))
    max_error = np.max(np.abs(result[1:-1] - expected))
    print(
        "PASS upstream @cuda.jit CUDA libdevice sin "
        f"count={count} guards=2 max_error={max_error:.3g} stream=event-verified"
    )


def _nextafter_cases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive_zero = np.float64(0.0)
    negative_zero = np.copysign(np.float64(0.0), np.float64(-1.0))
    positive_min_subnormal = np.nextafter(positive_zero, np.float64(1.0))
    negative_min_subnormal = np.nextafter(negative_zero, np.float64(-1.0))
    smallest_normal = np.finfo(np.float64).tiny
    largest_subnormal = np.nextafter(smallest_normal, positive_zero)
    negative_largest_subnormal = -largest_subnormal
    largest_finite = np.finfo(np.float64).max

    values = np.array(
        [
            positive_zero, positive_zero, negative_zero, negative_zero,
            positive_zero, negative_zero, positive_zero, negative_zero,
            positive_min_subnormal, positive_min_subnormal,
            negative_min_subnormal, negative_min_subnormal,
            largest_subnormal, largest_subnormal,
            negative_largest_subnormal, negative_largest_subnormal,
            smallest_normal, smallest_normal,
            -smallest_normal, -smallest_normal,
            1.0, 1.0, -1.0, -1.0,
            largest_finite, -largest_finite,
        ],
        dtype=np.float64,
    )
    directions = np.array(
        [
            1.0, -1.0, 1.0, -1.0,
            positive_zero, negative_zero, negative_zero, positive_zero,
            1.0, positive_zero, -1.0, positive_zero,
            smallest_normal, positive_zero,
            -smallest_normal, positive_zero,
            positive_zero, 1.0, positive_zero, -1.0,
            2.0, positive_zero, -2.0, positive_zero,
            positive_zero, positive_zero,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(values).all() or not np.isfinite(directions).all():
        raise AssertionError("nextafter fixture inputs must all be finite")

    expected = np.nextafter(values, directions)
    if not np.isfinite(expected).all():
        raise AssertionError("nextafter fixture outputs must all be finite")
    return values, directions, expected


def _run_libdevice_nextafter() -> None:
    values, directions, expected = _nextafter_cases()
    count = values.size
    sentinel = np.float64(-6789.125)
    stream = cuda.stream()
    device_values = cuda.to_device(values, stream=stream)
    device_directions = cuda.to_device(directions, stream=stream)
    device_output = cuda.to_device(
        np.full(count + 2, sentinel, dtype=np.float64), stream=stream
    )
    threads = 32
    blocks = (count + threads - 1) // threads
    _libdevice_nextafter_kernel[blocks, threads, stream](
        device_values, device_directions, device_output, np.int32(count)
    )
    result = device_output.copy_to_host(stream=stream)
    completion = cuda.event(timing=False)
    completion.record(stream)
    completion.synchronize()

    expected_bits = expected.view(np.uint64)
    actual_bits = result[1:-1].view(np.uint64)
    guard_bits = np.full(2, sentinel, dtype=np.float64).view(np.uint64)
    np.testing.assert_array_equal(actual_bits, expected_bits)
    np.testing.assert_array_equal(result[[0, -1]].view(np.uint64), guard_bits)
    print(
        "PASS upstream @cuda.jit CUDA libdevice nextafter "
        f"count={count} guards=2 bitwise=exact stream=event-verified"
    )


def main() -> None:
    args = _parse_args()
    cuda_home, driver_path = _require_environment()
    _print_toolkit_resolution(cuda_home, driver_path)
    context = cuda.current_context()
    print(
        f"Device: {_device_name(context)} "
        f"compute_capability={context.device.compute_capability}"
    )

    _run_mixed_numeric()
    if args.libdevice:
        _run_libdevice_sin()
    if args.nextafter:
        _run_libdevice_nextafter()


if __name__ == "__main__":
    main()
