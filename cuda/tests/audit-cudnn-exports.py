#!/usr/bin/env python3
"""Compare CUDA SDK cuDNN exports with the public NVIDIA cuDNN 9 headers."""

import argparse
from pathlib import Path
import re
import subprocess


COMPONENTS = ("adv", "cnn", "gnn_ops", "graph", "ops", "subquadratic_ops")
DECLARATION = re.compile(r"\bCUDNNWINAPI\s+(cudnn[A-Za-z0-9_]+)\s*\(")
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headers", type=Path, help="NVIDIA cuDNN include directory")
    parser.add_argument("library", type=Path, help="SDK libcudnn Mach-O library")
    parser.add_argument("--list-missing", action="store_true")
    args = parser.parse_args()

    symbols = subprocess.check_output(["nm", "-gUj", args.library], text=True)
    exports = {name.removeprefix("_") for name in symbols.splitlines()}
    all_declared = set()
    print(f"{'Component':20} {'Declared':>8} {'Exported':>8} {'Missing':>8}")
    for component in COMPONENTS:
        header = args.headers / f"cudnn_{component}_v9.h"
        declared = set(DECLARATION.findall(COMMENT.sub(" ", header.read_text())))
        if not declared:
            parser.error(f"no public declarations found in {header}")
        all_declared.update(declared)
        missing = declared - exports
        print(f"{component:20} {len(declared):8} {len(declared - missing):8} {len(missing):8}")
        if args.list_missing:
            for name in sorted(missing):
                print(f"  {name}")

    print(f"{'Total':20} {len(all_declared):8} {len(all_declared & exports):8} "
          f"{len(all_declared - exports):8}")


if __name__ == "__main__":
    main()
