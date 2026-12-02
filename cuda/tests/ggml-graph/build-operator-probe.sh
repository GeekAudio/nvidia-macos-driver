#!/usr/bin/env bash
set -euo pipefail

# Builds a diagnostic subset from the original b12921 CUDA backend sources.
# Ordinary full-backend builds use upstream's normal build and link settings.
: "${GGML_SOURCE_DIR:?set to the pinned llama.cpp ggml directory}"
: "${GGML_BASE_DYLIB:?set to the matching libggml-base.dylib}"
: "${NVK_CUDA_SDK_BIN:?set to the CUDA SDK binary directory}"
: "${CUBLAS_INCLUDE:?set to the official headers containing cublas_v2.h}"
: "${NVML_INCLUDE:?set to the official header directory containing nvml.h}"
: "${BUILD_OUT:?set to a scratch output directory}"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
sdk_bin=$(cd -- "$NVK_CUDA_SDK_BIN" && pwd -P)
source_root=$(cd -- "$GGML_SOURCE_DIR" && pwd -P)
cuda_src="$source_root/src/ggml-cuda"
(cd "$cuda_src" && shasum -a 256 -c "$script_dir/source.sha256")
compile="${COMPILE_CU_OBJECT:-$sdk_bin/compile-cu-object}"
[[ -x "$compile" && -f "$GGML_BASE_DYLIB" && -f "$NVML_INCLUDE/nvml.h" &&
   -f "$CUBLAS_INCLUDE/cublas_v2.h" ]] || { echo "Missing compiler, base library, or headers" >&2; exit 2; }
mkdir -p "$BUILD_OUT"
out=$(cd -- "$BUILD_OUT" && pwd -P)
work=$(mktemp -d "$out/.ggml-probe.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
flags=(-O2 -DNDEBUG -DGGML_CUDA_NO_VMM -DGGML_CUDA_NO_FA -DGGML_CUDA_NO_PEER_COPY
       -I "$source_root/include" -I "$source_root/src" -I "$cuda_src"
       -I "$NVML_INCLUDE" -I "$CUBLAS_INCLUDE")
objects=()
for unit in ggml-cuda fusion scale softmax norm binbcast; do
    object="$work/$unit.o"
    "$compile" "${flags[@]}" -c "$cuda_src/$unit.cu" -o "$object"
    objects+=("$object")
done
ggml_libdir=$(cd -- "$(dirname -- "$GGML_BASE_DYLIB")" && pwd -P)
"${CXX:-clang++}" -arch x86_64 -dynamiclib -Wl,-no_fixup_chains \
    -Wl,-undefined,dynamic_lookup -Wl,-install_name,@rpath/libggml-cuda-probe.dylib \
    "${objects[@]}" "$GGML_BASE_DYLIB" -L"$sdk_bin" -lcudart -lcuda -lcublas -lcublasLt \
    -Wl,-rpath,"$ggml_libdir" -Wl,-rpath,"$sdk_bin" -o "$work/libggml-cuda-probe.dylib"
mv -f "$work/libggml-cuda-probe.dylib" "$out/"
printf 'Built diagnostic partial backend: %s/libggml-cuda-probe.dylib\n' "$out"
