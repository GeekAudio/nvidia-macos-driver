#!/usr/bin/env bash
set -euo pipefail

# Compile stock and adapted ggml-cuda.cu, proving the host callback does not
# change the upstream GPU PTX or cubin.
: "${GGML_SOURCE_DIR:?set to the pinned llama.cpp ggml directory}"
: "${NVK_CUDA_SDK_BIN:?set to the compatible CUDA SDK bin directory}"
: "${NVML_INCLUDE:?set to official headers containing nvml.h}"
: "${CUBLAS_INCLUDE:?set to official headers containing cublas_v2.h}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
sdk_bin=$(cd -- "$NVK_CUDA_SDK_BIN" && pwd -P)
source_root=$(cd -- "$GGML_SOURCE_DIR" && pwd -P)
cuda_src="$source_root/src/ggml-cuda"
output_root=${MAX_ALLOC_ADAPTER_OUT:?set MAX_ALLOC_ADAPTER_OUT to the CMake object directory}
mkdir -p -- "$output_root"
output_root=$(cd -- "$output_root" && pwd -P)

compiler_env=${NVK_CUDA_COMPILER_ENV:-}
if [[ -n "$compiler_env" ]]; then
    [[ -f "$compiler_env" ]] || { echo "build-cuda-max-allocation-adapter: compiler environment file missing: $compiler_env" >&2; exit 2; }
    # The selected file supplies the same inputs used by compile-cu-object.
    # shellcheck disable=SC1090
    source "$compiler_env"
fi

compile=${COMPILE_CU_OBJECT:-$sdk_bin/compile-cu-object}
ptxjit=${PTXJIT:-$sdk_bin/ptxjit}
make_nvfatbin=${MAKE_NVFATBIN:-$sdk_bin/make_nvfatbin}
entry_checker=${ENTRY_CHECKER:-$sdk_bin/verify_host_entries.py}
nvjitlink=${NVJITLINK:-}
nvfatbin=${NVFATBIN:-}
gpu_arch=${NVK_CUDA_GPU_ARCH:-sm_86}
case "$gpu_arch" in
    sm_86|sm_89|sm_120) ;;
    *) echo "build-cuda-max-allocation-adapter: unsupported GPU target $gpu_arch" >&2; exit 2 ;;
esac
device_cubin="device.$gpu_arch.cubin"

for required in "$cuda_src/ggml-cuda.cu" "$script_dir/source.sha256" \
    "$script_dir/prepare-cuda-max-allocation-adapter.py" "$compile" "$ptxjit" \
    "$make_nvfatbin" "$entry_checker" "$nvjitlink" "$nvfatbin" \
    "$NVML_INCLUDE/nvml.h" "$CUBLAS_INCLUDE/cublas_v2.h"; do
    [[ -e "$required" ]] || { echo "build-cuda-max-allocation-adapter: missing input: $required" >&2; exit 2; }
done
[[ -x "$compile" && -x "$ptxjit" && -x "$make_nvfatbin" ]] || {
    echo "build-cuda-max-allocation-adapter: compiler, ptxjit, and make_nvfatbin must be executable" >&2
    exit 2
}

expected_sha=$(awk '$2 == "ggml-cuda.cu" { print $1; count++ } END { if (count != 1) exit 1 }' \
    "$script_dir/source.sha256")
actual_sha=$(shasum -a 256 "$cuda_src/ggml-cuda.cu" | awk '{print $1}')
[[ "$actual_sha" == "$expected_sha" ]] || {
    echo "build-cuda-max-allocation-adapter: ggml-cuda.cu source SHA mismatch: $actual_sha" >&2
    exit 2
}

flags=()
while (($#)); do
    if [[ "$1" == "--" ]]; then
        shift
        flags=("$@")
        break
    fi
    echo "build-cuda-max-allocation-adapter: unexpected argument: $1" >&2
    exit 2
done

generation_parent="$output_root/generations"
mkdir -p -- "$generation_parent"
stage=$(mktemp -d "$output_root/.cuda-max-allocation.XXXXXX")
cleanup() {
    if [[ -n "${stage:-}" && -d "$stage" ]]; then
        rm -rf -- "$stage"
    fi
}
trap cleanup EXIT
mkdir -p -- "$stage/stock" "$stage/adapted" "$stage/patched-source"

python3 "$script_dir/prepare-cuda-max-allocation-adapter.py" \
    --source "$cuda_src/ggml-cuda.cu" --manifest "$script_dir/source.sha256" \
    --output "$stage/patched-source/ggml-cuda.cu"

echo "Compiling the pinned stock ggml-cuda.cu for kernel-image comparison"
NVK_SAVE_COMPILE_TEMPS="$stage/stock/temps" "$compile" "--cuda-gpu-arch=$gpu_arch" "${flags[@]}" -c \
    "$cuda_src/ggml-cuda.cu" -o "$stage/stock/ggml-cuda.cu.o"

echo "Compiling the host max-allocation adapter from a temporary source copy"
NVK_SAVE_COMPILE_TEMPS="$stage/adapted/temps" "$compile" "--cuda-gpu-arch=$gpu_arch" "${flags[@]}" -c \
    "$stage/patched-source/ggml-cuda.cu" -o "$stage/ggml-cuda.cu.o"

for artifact in device.ptx "$device_cubin"; do
    stock="$stage/stock/temps/$artifact"
    adapted="$stage/adapted/temps/$artifact"
    [[ -s "$stock" && -s "$adapted" ]] || {
        echo "build-cuda-max-allocation-adapter: compiler did not preserve $artifact" >&2
        exit 1
    }
    if ! cmp -s "$stock" "$adapted"; then
        echo "build-cuda-max-allocation-adapter: host adapter changed GPU $artifact" >&2
        shasum -a 256 "$stock" "$adapted" >&2
        exit 1
    fi
done

undefined_symbols=$(nm -u "$stage/ggml-cuda.cu.o")
if ! grep -q '_nvkCudaDeviceGetMaxAllocationSize' <<< "$undefined_symbols"; then
    echo "build-cuda-max-allocation-adapter: generated host object does not import the private query" >&2
    exit 1
fi

stock_ptx_sha=$(shasum -a 256 "$stage/stock/temps/device.ptx" | awk '{print $1}')
stock_cubin_sha=$(shasum -a 256 "$stage/stock/temps/$device_cubin" | awk '{print $1}')
adapter_source_sha=$(shasum -a 256 "$stage/patched-source/ggml-cuda.cu" | awk '{print $1}')
cat > "$stage/max-allocation-adapter-proof.txt" <<EOF
Upstream llama.cpp b12921 ggml-cuda.cu SHA-256: $actual_sha
Generated host-adapter source SHA-256: $adapter_source_sha
Stock and adapted $gpu_arch PTX SHA-256: $stock_ptx_sha
Stock and adapted $gpu_arch cubin SHA-256: $stock_cubin_sha
Host adapter imports: nvkCudaDeviceGetMaxAllocationSize(CUdevice)
Buffer limit: queried min(maxBufferSize, maxMemoryAllocationSize, SIZE_MAX)
Upstream GPU kernels and cubin bytes: identical
EOF
cp "$stage/patched-source/ggml-cuda.cu.provenance.txt" "$stage/source-provenance.txt"

generation_name="generation-$(basename -- "$stage" | sed 's/^\.cuda-max-allocation\.//')"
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

printf 'Published complete max-allocation adapter generation: %s\n' "$generation"
printf '  object: %s/current/ggml-cuda.cu.o\n' "$output_root"
