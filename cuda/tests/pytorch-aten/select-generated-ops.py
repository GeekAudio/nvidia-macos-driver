#!/usr/bin/env python3
"""Select operator wrappers and CUDA registration from PyTorch 2.8 torchgen output."""

import argparse
from pathlib import Path
import re


def print_cuda_registrations(generated_aten: Path, operators: list[str]) -> None:
    unstructured_wrappers = {
        "empty": "wrapper_CUDA_memory_format_empty",
        "empty_strided": "wrapper_CUDA__empty_strided",
    }
    markers = {
        operator: (f"at::Tensor {unstructured_wrappers[operator]}("
                   if operator in unstructured_wrappers
                   else f"struct structured_{operator}_out_functional final")
        for operator in operators
    }
    shards = [
        path.read_text()
        for path in sorted(generated_aten.glob("RegisterCUDA_[0-9].cpp"))
    ]
    matches = {
        operator: [shard for shard in shards if marker in shard]
        for operator, marker in markers.items()
    }
    missing = [operator for operator, found in matches.items() if len(found) != 1]
    if missing:
        raise ValueError(
            "expected each CUDA operation in exactly one generated shard: "
            + ", ".join(missing)
        )
    source_shards = {matches[operator][0] for operator in operators}
    if len(source_shards) != 1:
        raise ValueError("selected CUDA operations are in different generated shards")

    shard = source_shards.pop()
    includes_end = shard.index("#include <ATen/ops/_adaptive_avg_pool2d")
    helpers_start = shard.index('namespace at {\nnamespace {\nC10_DIAGNOSTIC')
    helpers_end = shard.index("// See template file RegisterDispatchDefinitions.ini", helpers_start)
    print(shard[:includes_end], end="")
    for operation in operators:
        print(f"#include <ATen/ops/{operation}_cuda_dispatch.h>")
        print(f"#include <ATen/ops/{operation}_native.h>")
    print()
    print(shard[helpers_start:helpers_end], end="")
    for operation in operators:
        marker = markers[operation]
        operator = shard.index(marker, helpers_end)
        operator_start = shard.rindex("namespace at {", helpers_end, operator)
        operator_end = shard.index("namespace at {", operator)
        registration = shard[operator_start:operator_end]
        wrapper_name = unstructured_wrappers.get(operation, f"wrapper_CUDA_{operation}")
        if wrapper_name not in registration or "TORCH_LIBRARY_IMPL(" not in registration:
            raise ValueError(f"missing generated CUDA registration for aten::{operation}")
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
    parser.add_argument(
        "--cuda-registration",
        nargs="+",
        metavar="OPERATOR",
        help="emit generated CUDA registrations for these operator names",
    )
    args = parser.parse_args()
    registration_requested = args.hardshrink_cuda or args.cuda_registration is not None
    if registration_requested == bool(args.operators):
        parser.error("supply operator wrapper names or a CUDA registration option")
    if args.hardshrink_cuda and args.cuda_registration is not None:
        parser.error("use only one CUDA registration option")
    try:
        if args.cuda_registration is not None:
            print_cuda_registrations(args.generated_aten, args.cuda_registration)
        elif args.hardshrink_cuda:
            print_cuda_registrations(args.generated_aten, ["hardshrink"])
        else:
            print_operator_wrappers(args.generated_aten, set(args.operators))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
