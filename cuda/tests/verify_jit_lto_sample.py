"""Build NVIDIA's unmodified CUDA Samples v12.9 jitLto and check every printed SAXPY result."""

import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile


SOURCE_SHA256 = "e2a627cb0d5ac6c90b0f69e5879a55f4f17c10a4f27710549cc675734193e49b"


def fp32(value):
    return struct.unpack("=f", struct.pack("=f", value))[0]


def verify_output(output):
    # The sample returns success even when its final-element comparison fails.
    lines = output.splitlines()
    if "PASSED!" not in lines:
        raise ValueError("upstream jitLto failed its last-element check")
    equations = [line for line in lines if " = " in line]
    if len(equations) != 4096:
        raise ValueError(f"expected 4096 equations, got {len(equations)}")
    for index, equation in enumerate(equations):
        # All operands fit exactly in double for a single-rounding FP32 reference.
        result = fp32(fp32(5.1) * index + 2 * index)
        expected = f"5.1 * {index} + {2 * index} = {result:.6g}"
        if equation != expected:
            raise ValueError(f"element {index}: expected {expected!r}, got {equation!r}")


def main():
    sdk = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original v12.9 jitLto.cpp")
    parser.add_argument("--include-dir", type=Path, action="append", help="header directory (repeatable)")
    parser.add_argument("--library-dir", type=Path, default=sdk / "bin")
    args = parser.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error("source digest differs from NVIDIA CUDA Samples v12.9 jitLto.cpp")

    headers = args.include_dir or [sdk / "include"]
    libraries = args.library_dir.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="cuda-sample-jit-lto-") as tmp:
        client = Path(tmp) / "jitLto"
        command = [os.environ.get("CXX", "clang++"), "-std=c++17"]
        for directory in headers:
            command.extend(("-isystem", str(directory.resolve(strict=True))))
        command.extend([str(args.source.resolve()), "-L", str(libraries),
                        "-lnvrtc", "-lnvJitLink", "-lcuda",
                        "-Xlinker", "-rpath", "-Xlinker", str(libraries), "-o", str(client)])
        subprocess.run(command, check=True)
        environment = dict(os.environ, DYLD_PRINT_LIBRARIES="1")
        run = subprocess.run([client], cwd=tmp, env=environment,
                             capture_output=True, text=True, timeout=120)
        if run.returncode:
            raise SystemExit(f"jitLto exit {run.returncode}\n{run.stderr[-2000:]}\n{run.stdout[-1000:]}")
        loaded = {line.partition("> ")[2] for line in run.stderr.splitlines()
                  if line.startswith("dyld[") and "> " in line}
        for name in ("libnvrtc.dylib", "libnvJitLink.dylib", "libcuda.dylib"):
            path = (libraries / name).resolve(strict=True)
            if str(path) not in loaded:
                raise ValueError(f"dyld did not report loading {path}")
        verify_output(run.stdout)
    print("PASS NVIDIA CUDA Samples v12.9 jitLto: two CUDA C++ units, 4096 printed FP32 results")


if __name__ == "__main__":
    main()
