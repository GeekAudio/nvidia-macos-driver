#!/usr/bin/env bash
set -euo pipefail

# Build the pinned b12921 quantize.cu host object with all registrations intact,
# routing its Q8_1 entries to a separately linked native image.
: "${GGML_SOURCE_DIR:?set to the pinned llama.cpp ggml directory}"
: "${NVK_CUDA_SDK_BIN:?set to the compatible CUDA SDK bin directory}"
: "${NVML_INCLUDE:?set to official headers containing nvml.h}"
: "${CUBLAS_INCLUDE:?set to official headers containing cublas_v2.h}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
sdk_bin=$(cd -- "$NVK_CUDA_SDK_BIN" && pwd -P)
sdk_include=$(cd -- "$script_dir/../../include" && pwd -P)
source_root=$(cd -- "$GGML_SOURCE_DIR" && pwd -P)
cuda_src="$source_root/src/ggml-cuda"
output_root=${QUANTIZE_SPLIT_OUT:?set QUANTIZE_SPLIT_OUT to the CMake object directory}
mkdir -p -- "$output_root"
output_root=$(cd -- "$output_root" && pwd -P)

compiler_env=${NVK_CUDA_COMPILER_ENV:-}
if [[ -n "$compiler_env" ]]; then
    [[ -f "$compiler_env" ]] || { echo "build-quantize-split: compiler environment file missing: $compiler_env" >&2; exit 2; }
    # The selected file supplies the same inputs used by compile-cu-object.
    # shellcheck disable=SC1090
    source "$compiler_env"
fi

compile=${COMPILE_CU_OBJECT:-$sdk_bin/compile-cu-object}
ptxjit=${PTXJIT:-$sdk_bin/ptxjit}
make_nvfatbin=${MAKE_NVFATBIN:-$sdk_bin/make_nvfatbin}
entry_checker=${ENTRY_CHECKER:-$sdk_bin/verify_host_entries.py}
cuda_gpu_arch=${NVK_CUDA_GPU_ARCH:-sm_86}
nvjitlink=${NVJITLINK:-}
nvfatbin=${NVFATBIN:-}
clang=${CLANG:-clang}
host_target=${HOST_TARGET:-$("$clang" -dumpmachine)}
macos_sysroot=${MACOS_SYSROOT:-$(xcrun --sdk macosx --show-sdk-path)}

case "$cuda_gpu_arch" in
    sm_86|sm_89) ;;
    *)
        echo "build-quantize-split: NVK_CUDA_GPU_ARCH must be sm_86 or sm_89" >&2
        exit 2
        ;;
esac

for required in "$cuda_src/quantize.cu" "$script_dir/source.sha256" \
    "$script_dir/quantize-registration-abi.txt" "$script_dir/quantize-split-glue.c.in" \
    "$script_dir/assemble-quantize-split.py" "$compile" "$ptxjit" \
    "$make_nvfatbin" "$entry_checker" "$nvjitlink" "$nvfatbin" \
    "$sdk_include/cuda_runtime.h" \
    "$NVML_INCLUDE/nvml.h" "$CUBLAS_INCLUDE/cublas_v2.h" \
    "$macos_sysroot/usr/include/c++/v1/cmath"; do
    [[ -e "$required" ]] || { echo "build-quantize-split: missing input: $required" >&2; exit 2; }
done
[[ -x "$compile" && -x "$ptxjit" && -x "$make_nvfatbin" ]] || {
    echo "build-quantize-split: compiler, ptxjit, and make_nvfatbin must be executable" >&2
    exit 2
}

expected_sha=$(awk '$2 == "quantize.cu" { print $1; count++ } END { if (count != 1) exit 1 }' \
    "$script_dir/source.sha256")
actual_sha=$(shasum -a 256 "$cuda_src/quantize.cu" | awk '{print $1}')
[[ "$actual_sha" == "$expected_sha" ]] || {
    echo "build-quantize-split: quantize.cu source SHA mismatch: $actual_sha" >&2
    exit 2
}

flags=()
while (($#)); do
    if [[ "$1" == "--" ]]; then
        shift
        flags=("$@")
        break
    fi
    echo "build-quantize-split: unexpected argument: $1" >&2
    exit 2
done

generation_parent="$output_root/generations"
mkdir -p -- "$generation_parent"
stage=$(mktemp -d "$output_root/.quantize-split.XXXXXX")
cleanup() {
    if [[ -n "${stage:-}" && -d "$stage" ]]; then
        rm -rf -- "$stage"
    fi
}
trap cleanup EXIT
temps="$stage/compiler-temps"
mkdir -p -- "$temps"

echo "Compiling pinned quantize.cu with $compile"
compile_arch_flags=()
if [[ "$cuda_gpu_arch" == sm_89 ]]; then
    compile_arch_flags=(--cuda-gpu-arch=sm_89)
fi
NVK_SAVE_COMPILE_TEMPS="$temps" "$compile" "${flags[@]}" \
    "${compile_arch_flags[@]}" -c \
    "$cuda_src/quantize.cu" -o "$stage/original-quantize.cu.o"

ptx="$temps/device.ptx"
full_cubin="$temps/device.$cuda_gpu_arch.cubin"
if [[ "$cuda_gpu_arch" == sm_86 ]]; then
    full_fatbin="$temps/device.fatbin"
else
    full_fatbin="$temps/device.sm_89.fatbin"
fi
host_ir="$temps/host.ll"
for generated in "$ptx" "$full_cubin" "$full_fatbin" "$host_ir"; do
    [[ -s "$generated" ]] || { echo "build-quantize-split: compiler did not preserve $generated" >&2; exit 1; }
done

assembler=(python3 "$script_dir/assemble-quantize-split.py"
    --host-ir "$host_ir" --ptx "$ptx" --full-cubin "$full_cubin"
    --target-arch "$cuda_gpu_arch"
    --abi-manifest "$script_dir/quantize-registration-abi.txt"
    --entry-checker "$entry_checker" --output-dir "$stage")
"${assembler[@]}" --mode select

echo "Linking the selected Q8_1 entries with the official nvJitLink library"
if [[ "$cuda_gpu_arch" == sm_86 ]]; then
    "$ptxjit" --kernels-used "$nvjitlink" "$ptx" "$stage/q8-only.cubin" \
        "$stage/q8-kernels.txt"
else
    "$ptxjit" --arch="$cuda_gpu_arch" --kernels-used "$nvjitlink" "$ptx" \
        "$stage/q8-only.cubin" "$stage/q8-kernels.txt"
fi
metadata_name="nvk_quantize_q8_subset_${cuda_gpu_arch//_/}"
"$make_nvfatbin" "$nvfatbin" "$stage/q8-only.cubin" "$stage/q8-only.fatbin" \
    "$metadata_name"

"${assembler[@]}" --mode prepare --q8-cubin "$stage/q8-only.cubin" \
    --q8-fatbin "$stage/q8-only.fatbin" --glue-template "$script_dir/quantize-split-glue.c.in"

[[ -n "$macos_sysroot" && -d "$macos_sysroot" ]] || {
    echo "build-quantize-split: set MACOS_SYSROOT to an Apple SDK" >&2
    exit 2
}
"$clang" "--target=$host_target" --sysroot="$macos_sysroot" -O2 \
    -c "$stage/quantize-split.host.ll" -o "$stage/quantize.cu.o"
"$clang" "--target=$host_target" --sysroot="$macos_sysroot" -std=c11 \
    -O2 -I "$sdk_include" -c "$stage/quantize-split-glue.c" \
    -o "$stage/quantize-split-glue.o"

"${assembler[@]}" --mode verify --q8-cubin "$stage/q8-only.cubin" \
    --q8-fatbin "$stage/q8-only.fatbin" --host-object "$stage/quantize.cu.o" \
    --glue-object "$stage/quantize-split-glue.o" --full-fatbin "$full_fatbin"

generation_name="generation-$(basename -- "$stage" | sed 's/^\.quantize-split\.//')"
generation="$generation_parent/$generation_name"
mv -- "$stage" "$generation"
stage=

python3 - "$output_root/current" "generations/$generation_name" <<'PY'
import os
import sys
from pathlib import Path

destination = Path(sys.argv[1])
target = sys.argv[2]
temporary = destination.with_name(f".current.{os.getpid()}")
try:
    temporary.unlink()
except FileNotFoundError:
    pass
os.symlink(target, temporary)
os.replace(temporary, destination)
PY

printf 'Published complete quantize split generation: %s\n' "$generation"
printf '  object: %s/current/quantize.cu.o\n' "$output_root"
printf '  glue:   %s/current/quantize-split-glue.o\n' "$output_root"
