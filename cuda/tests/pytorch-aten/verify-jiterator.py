#!/usr/bin/env python3
"""Exercise cold ATen JIT compilation and warm cubin-cache reuse."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def cache_identity(directory: Path) -> dict[str, tuple[int, str]]:
    artifacts = {}
    for path in directory.iterdir():
        data = path.read_bytes()
        if (not path.name.startswith(("nvk_aten_jit_add_scaled", "nvk_aten_jit_pair")) or
                data[:6] != b"\x7fELF\x02\x01" or
                int.from_bytes(data[18:20], "little") != 190 or
                int.from_bytes(data[48:52], "little") & 255 != 86):
            raise RuntimeError(f"{path.name} is not the expected sm_86 cache artifact")
        artifacts[path.name] = (path.stat().st_mtime_ns, hashlib.sha256(data).hexdigest())
    if len(artifacts) != 3:
        raise RuntimeError(f"expected contiguous, pitched and multi-output cubins, got {len(artifacts)}")
    return artifacts


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify-jiterator.py PATH_TO_JITERATOR_SMOKE")
    binary = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="nvk-aten-jiterator.") as location:
        # Each executable starts with an empty in-memory cache.
        env = os.environ | {"PYTORCH_KERNEL_CACHE_PATH": location, "USE_PYTORCH_KERNEL_CACHE": "1"}
        subprocess.run([binary], env=env, check=True)
        cold = cache_identity(Path(location))
        subprocess.run([binary], env=env, check=True)
        if cold != cache_identity(Path(location)):
            raise RuntimeError("warm Jiterator launch rewrote the cache")
    print("PASS ATen Jiterator reloaded all three sm_86 cubins from the persistent cache")


if __name__ == "__main__":
    main()
