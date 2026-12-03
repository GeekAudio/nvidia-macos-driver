#!/usr/bin/env python3
"""Select operator wrappers and CUDA registration from PyTorch 2.8 torchgen output."""

import argparse
from pathlib import Path
import re


def print_hardshrink_registration(generated_aten: Path) -> None:
    marker = "struct structured_hardshrink_out_functional final"
    shards = (path.read_text() for path in sorted(generated_aten.glob("RegisterCUDA_[0-9].cpp")))
    matches = [shard for shard in shards if marker in shard]
    if len(matches) != 1:
        raise ValueError("expected Hardshrink in exactly one generated CUDA shard")

    shard = matches[0]
    includes_end = shard.index("#include <ATen/ops/_adaptive_avg_pool2d")
    helpers_start = shard.index('namespace at {\nnamespace {\nC10_DIAGNOSTIC')
    helpers_end = shard.index("// See template file RegisterDispatchDefinitions.ini", helpers_start)
    operator = shard.index(marker, helpers_end)
    operator_start = shard.rindex("namespace at {", helpers_end, operator)
    operator_end = shard.index("namespace at {", operator)
    registration = shard[operator_start:operator_end]
    if 'm.impl("hardshrink.out", TORCH_FN(wrapper_CUDA_hardshrink_out_out));' not in registration:
        raise ValueError("missing generated CUDA registration for aten::hardshrink.out")

    print(shard[:includes_end], end="")
    print("#include <ATen/ops/hardshrink_cuda_dispatch.h>")
    print("#include <ATen/ops/hardshrink_native.h>\n")
    print(shard[helpers_start:helpers_end], end="")
    print(registration, end="")


def print_operator_wrappers(generated_aten: Path, wanted: set[str]) -> None:

    # Each wrapper has a typed-handle helper, call, and redispatch. Keep the
    # complete emitted definitions, including the overload-specific schema.
    wrapper = re.compile(
        r"^// aten::(\w+)[^\n]*\n"
        r"static C10_NOINLINE c10::TypedOperatorHandle<(\w+)::schema>.*?^\}\n\n"
        r"^// aten::[^\n]+\n.*?^\}\n\n"
        r"^// aten::[^\n]+\n.*?^\}\n",
        re.MULTILINE | re.DOTALL,
    )
    definitions = {}
    headers = set()
    for source in sorted(generated_aten.glob("Operators_[0-9].cpp")):
        for match in wrapper.finditer(source.read_text()):
            operator, name = match.groups()
            if name not in wanted:
                continue
            if name in definitions:
                raise ValueError(f"duplicate generated wrapper for {name}")
            definitions[name] = match[0]
            header = f"{operator}.h"
            if not (generated_aten / "ops" / header).is_file():
                header = f"{operator.rstrip('_')}.h"
            if not (generated_aten / "ops" / header).is_file():
                raise ValueError(f"missing generated header for {name}")
            headers.add(header)

    if missing := wanted - definitions.keys():
        raise ValueError(f"missing generated wrappers: {', '.join(sorted(missing))}")

    print("#include <ATen/Tensor.h>")
    print("#include <ATen/core/dispatch/Dispatcher.h>")
    for header in sorted(headers):
        print(f"#include <ATen/ops/{header}>")
    print("\nnamespace at::_ops {")
    for name in sorted(definitions):
        print(definitions[name])
    print("} // namespace at::_ops")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated_aten", type=Path)
    parser.add_argument("operators", nargs="*", help="C++ wrapper names in at::_ops")
    parser.add_argument("--hardshrink-cuda", action="store_true", help="emit the CUDA registration")
    args = parser.parse_args()
    if args.hardshrink_cuda == bool(args.operators):
        parser.error("supply operator wrapper names or --hardshrink-cuda")
    try:
        if args.hardshrink_cuda:
            print_hardshrink_registration(args.generated_aten)
        else:
            print_operator_wrappers(args.generated_aten, set(args.operators))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
