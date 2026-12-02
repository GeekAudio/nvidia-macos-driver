#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: build-cu-app.sh <source.cu> <output> [fatbin-metadata-name]

Build one CUDA C source into an x86_64 macOS executable using the NVK CUDA
prototype. Device and host compilation both use <source.cu>. The optional
metadata name defaults to vector_add to preserve the checked-in fixture.

Required environment:
  NVK_CUDA_NVJITLINK   compatible x86_64 Linux libnvJitLink.so.12
  NVK_CUDA_NVFATBIN    NVIDIA libnvfatbin.so.12

Optional environment:
  NVK_CUDA_SDK         SDK root or source-tree root to prefer
  NVK_CUDA_MAKE_NVFATBIN  path to the make_nvfatbin helper
  NVK_CUDA_PTXJIT      path to the ptxjit helper
  CLANG                LLVM Clang with NVPTX support (device compilation)
  LLC                  LLVM llc with NVPTX support
  HOST_CLANG           macOS host Clang++ (defaults to clang++)
  HOST_ARCH            host architecture (defaults to x86_64)
EOF
}

fail() {
    printf 'build-cu-app.sh: %s\n' "$*" >&2
    exit 1
}

if (($# == 1)) && [[ $1 == -h || $1 == --help ]]; then
    usage
    exit 0
fi
if (($# < 2 || $# > 3)); then
    usage >&2
    exit 64
fi

source_arg=$1
output_arg=$2
metadata_name=${3:-${NVK_CUDA_FATBIN_NAME:-}}
[[ -f $source_arg ]] || fail "CUDA source not found: $source_arg"

source_dir=$(cd -- "$(dirname -- "$source_arg")" && pwd -P)
source_path="$source_dir/$(basename -- "$source_arg")"
if [[ -z $metadata_name ]]; then
    metadata_name=${source_path##*/}
    metadata_name=${metadata_name%.*}
fi
[[ -n $metadata_name ]] || fail 'fatbin metadata name must not be empty'
if [[ $output_arg == /* ]]; then
    output_parent=$(dirname -- "$output_arg")
else
    output_parent="$PWD/$(dirname -- "$output_arg")"
fi
mkdir -p -- "$output_parent"
output_parent=$(cd -- "$output_parent" && pwd -P)
output_path="$output_parent/$(basename -- "$output_arg")"
[[ $source_path != "$output_path" ]] || fail 'output must not overwrite the CUDA source'

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PTX_COMPILER="$SCRIPT_DIR/compile-cu-sm86-ptx.sh"
[[ -x $PTX_COMPILER ]] || fail "missing PTX compile helper: $PTX_COMPILER"

layout=
sdk_root=
cuda_dir=
select_layout() {
    local root=$1
    [[ $root == /* ]] || root="$PWD/$root"
    [[ -d $root ]] || return 1
    root=$(cd -- "$root" && pwd -P) || return 1

    if [[ -x $root/cuda/build/ptxjit && -f $root/cuda/include/cuda_runtime.h ]]; then
        layout=source
        sdk_root=$root
        cuda_dir="$root/cuda"
        return 0
    fi
    if [[ -x $root/build/ptxjit && -f $root/include/cuda_runtime.h ]]; then
        layout=source
        sdk_root=$(cd -- "$root/.." && pwd -P)
        cuda_dir=$root
        return 0
    fi
    if [[ -x $root/bin/ptxjit && -f $root/include/cuda_runtime.h &&
          -f $root/tests/clang_host_compat.h ]]; then
        layout=sdk
        sdk_root=$root
        cuda_dir=
        return 0
    fi
    return 1
}

if [[ -n ${NVK_CUDA_SDK:-} ]]; then
    select_layout "$NVK_CUDA_SDK" || fail "NVK_CUDA_SDK has no supported build layout: $NVK_CUDA_SDK"
elif select_layout "$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"; then
    :
else
    fail 'could not find build tools and headers; set NVK_CUDA_SDK to a source-tree or SDK root'
fi

if [[ $layout == source ]]; then
    BIN_DIR="$cuda_dir/build"
    INCLUDE_DIR="$cuda_dir/include"
    TEST_DIR="$cuda_dir/tests"
    PTXJIT=${NVK_CUDA_PTXJIT:-$BIN_DIR/ptxjit}
    MAKE_NVFATBIN=${NVK_CUDA_MAKE_NVFATBIN:-$BIN_DIR/make_nvfatbin}
else
    BIN_DIR="$sdk_root/bin"
    INCLUDE_DIR="$sdk_root/include"
    TEST_DIR="$sdk_root/tests"
    PTXJIT=${NVK_CUDA_PTXJIT:-$BIN_DIR/ptxjit}
    MAKE_NVFATBIN=${NVK_CUDA_MAKE_NVFATBIN:-$BIN_DIR/make_nvfatbin}
fi
COMPAT_HEADER="$TEST_DIR/clang_host_compat.h"
RUNTIME="$BIN_DIR/libcudart_nvk.dylib"
NVJITLINK=${NVK_CUDA_NVJITLINK:-}
NVFATBIN=${NVK_CUDA_NVFATBIN:-}
DEVICE_CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
HOST_CLANG=${HOST_CLANG:-${CLANGXX:-clang++}}
HOST_ARCH=${HOST_ARCH:-x86_64}

[[ -x $PTXJIT ]] || fail "ptxjit helper not found or not executable: $PTXJIT"
[[ -x $MAKE_NVFATBIN ]] || fail "make_nvfatbin helper not found or not executable: $MAKE_NVFATBIN (set NVK_CUDA_MAKE_NVFATBIN)"
[[ -f $RUNTIME ]] || fail "CUDA Runtime library not found: $RUNTIME"
[[ -f $COMPAT_HEADER ]] || fail "host compatibility header not found: $COMPAT_HEADER"
[[ -f $INCLUDE_DIR/cuda_runtime.h ]] || fail "CUDA Runtime header not found: $INCLUDE_DIR/cuda_runtime.h"
[[ -f $NVJITLINK ]] || fail 'set NVK_CUDA_NVJITLINK to a compatible libnvJitLink.so.12'
[[ -f $NVFATBIN ]] || fail 'set NVK_CUDA_NVFATBIN to NVIDIA libnvfatbin.so.12'
command -v "$DEVICE_CLANG" >/dev/null 2>&1 || fail "device Clang not found: $DEVICE_CLANG"
command -v "$LLC" >/dev/null 2>&1 || fail "LLVM llc not found: $LLC"
command -v "$HOST_CLANG" >/dev/null 2>&1 || fail "host Clang not found: $HOST_CLANG"

tmp_root=${TMPDIR:-/tmp}
tmp_root=${tmp_root%/}
[[ -n $tmp_root ]] || tmp_root=/
[[ -d $tmp_root ]] || fail "temporary directory does not exist: $tmp_root"
work_dir=$(mktemp -d "$tmp_root/nvk-cu-app.XXXXXX")
cleanup() { rm -rf -- "$work_dir"; }
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

ptx_path="$work_dir/device.ptx"
cubin_path="$work_dir/device.sm_86.cubin"
fatbin_path="$work_dir/device.sm_86.nvfatbin"
object_path="$work_dir/host.o"
app_path="$work_dir/application"

printf 'Compiling device code from %s\n' "$source_path"
CLANG="$DEVICE_CLANG" LLC="$LLC" "$PTX_COMPILER" \
    "$source_path" "$ptx_path" -I "$INCLUDE_DIR" -I "$TEST_DIR" \
    -include "$COMPAT_HEADER" -I "$source_dir"

printf 'Linking sm_86 cubin with nvJitLink\n'
"$PTXJIT" "$NVJITLINK" "$ptx_path" "$cubin_path"

printf 'Packaging cubin with NVIDIA nvFatbin\n'
"$MAKE_NVFATBIN" "$NVFATBIN" "$cubin_path" "$fatbin_path" "$metadata_name"

printf 'Compiling host launch stubs from %s\n' "$source_path"
"$HOST_CLANG" -arch "$HOST_ARCH" -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
    -nocudainc -nocudalib -I "$INCLUDE_DIR" -I "$TEST_DIR" -I "$source_dir" \
    -include "$COMPAT_HEADER" \
    -Xclang -fcuda-include-gpubinary -Xclang "$fatbin_path" \
    -c "$source_path" -o "$object_path"

printf 'Linking host application with %s\n' "$RUNTIME"
"$HOST_CLANG" -arch "$HOST_ARCH" "$object_path" \
    -L"$BIN_DIR" -lcudart_nvk \
    -Wl,-rpath,"$BIN_DIR" -Wl,-rpath,@loader_path \
    -o "$app_path"

chmod 755 "$app_path"
mv -f -- "$app_path" "$output_path"
printf 'Built %s\n' "$output_path"
