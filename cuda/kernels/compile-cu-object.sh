#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<'EOF'
Usage: compile-cu-object.sh [clang flags] [-c] [-o output.o] source.cu

Compile one CUDA translation unit into an x86_64 macOS Mach-O object. Device
entries default to sm_86; pass --cuda-gpu-arch=sm_89 for Ada or
--cuda-gpu-arch=sm_120 for Blackwell. Device
code is linked with NVIDIA nvJitLink, packaged into an NVIDIA fatbin, and
embedded in the object. A translation unit with no PTX .entry is compiled as
host-only and receives no fabricated GPU image.

Environment:
  CLANG                    LLVM Clang with CUDA and NVPTX support (default: clang)
  LLC                      LLVM llc with NVPTX support (default: llc)
  HOST_TARGET              x86_64-apple-darwin... target (default: clang -dumpmachine)
  NVK_CUDA_HOST_ABI_COMPAT_VERSION
                           Clang C++ ABI version used by the host compiler
                           (default: use the compiler's ABI)
  MACOS_SYSROOT            Apple SDK used by the host and device frontend
  CUDA_RUNTIME_INCLUDE     Official CUDA Runtime include directory
  CUDA_CRT_INCLUDE         Official NVCC include directory containing crt/
  CCCL_INCLUDE             Official CCCL include directory containing nv/target
  CURAND_INCLUDE           Header directory containing Clang wrapper's
                           curand_mtgp32_kernel.h include
  CUDA_LIBDEVICE           Optional libdevice.10.bc; required for device entries
  PTXJIT                   NVJitLink bridge (default: same directory, then cuda/build)
  NVJITLINK                Official libnvJitLink.so.12
  MAKE_NVFATBIN            nvFatbin bridge (default: same directory, then cuda/build)
  NVFATBIN                 Official libnvfatbin.so.12
  ENTRY_CHECKER            Required host/PTX/cubin verifier (default: same directory)
  NVK_SAVE_COMPILE_TEMPS   Optional directory for host IR, device PTX/cubin and fatbin

Flags such as -I, -D, -U, -include, -isystem, -std= and -O are forwarded to
both Clang passes. The -MD/-MMD, -MF, -MT and -MQ options emit a single
dependency file that includes headers from both passes.
Clang's CUDA runtime wrapper unconditionally includes
curand_mtgp32_kernel.h, so CURAND_INCLUDE is required. cuBLAS headers are not
a global dependency; pass their include directory with -I when needed.
EOF
}

fail() {
    printf 'compile-cu-object: %s\n' "$*" >&2
    exit 1
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"

for arg in "$@"; do
    if [[ "$arg" == --help || "$arg" == -h ]]; then
        usage
        exit 0
    fi
done

CLANG="${CLANG:-clang}"
LLC="${LLC:-llc}"

if ! command -v "$CLANG" >/dev/null 2>&1; then
    fail "Clang not found: $CLANG (set CLANG to an LLVM Clang executable)"
fi
if ! command -v "$LLC" >/dev/null 2>&1; then
    fail "llc not found: $LLC (set LLC to an LLVM llc executable with NVPTX support)"
fi

CLANG_RESOURCE_DIR="$("$CLANG" -print-resource-dir)"
CLANG_CUDA_RUNTIME_WRAPPER="$CLANG_RESOURCE_DIR/include/__clang_cuda_runtime_wrapper.h"
[[ -f "$CLANG_CUDA_RUNTIME_WRAPPER" ]] ||
    fail "Clang resource header is missing: $CLANG_CUDA_RUNTIME_WRAPPER"

HOST_TARGET="${HOST_TARGET:-$("$CLANG" -dumpmachine)}"
case "$HOST_TARGET" in
    x86_64-apple-darwin*|x86_64-apple-macosx*) ;;
    *) fail "host target must be x86_64 macOS, got: $HOST_TARGET" ;;
esac
HOST_ABI_COMPAT_VERSION="${NVK_CUDA_HOST_ABI_COMPAT_VERSION:-}"

MACOS_SYSROOT="${MACOS_SYSROOT:-}"
if [[ -z "$MACOS_SYSROOT" ]] && command -v xcrun >/dev/null 2>&1; then
    MACOS_SYSROOT="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
fi
[[ -n "$MACOS_SYSROOT" && -d "$MACOS_SYSROOT" ]] ||
    fail "set MACOS_SYSROOT to an Apple SDK with libc++ headers"
[[ -f "$MACOS_SYSROOT/usr/include/c++/v1/cmath" ]] ||
    fail "MACOS_SYSROOT does not contain libc++ headers: $MACOS_SYSROOT"

CUDA_HOME="${CUDA_HOME:-${CUDA_PATH:-}}"
CUDA_RUNTIME_INCLUDE="${CUDA_RUNTIME_INCLUDE:-${CUDA_INCLUDE_DIR:-}}"
CUDA_CRT_INCLUDE="${CUDA_CRT_INCLUDE:-}"
CCCL_INCLUDE="${CCCL_INCLUDE:-}"
CURAND_INCLUDE="${CURAND_INCLUDE:-}"
if [[ -n "$CUDA_HOME" ]]; then
    CUDA_RUNTIME_INCLUDE="${CUDA_RUNTIME_INCLUDE:-$CUDA_HOME/include}"
    CUDA_CRT_INCLUDE="${CUDA_CRT_INCLUDE:-$CUDA_HOME/include}"
    CCCL_INCLUDE="${CCCL_INCLUDE:-$CUDA_HOME/include}"
    CURAND_INCLUDE="${CURAND_INCLUDE:-$CUDA_HOME/include}"
    if [[ -z "${CUDA_LIBDEVICE:-}" && -f "$CUDA_HOME/nvvm/libdevice/libdevice.10.bc" ]]; then
        CUDA_LIBDEVICE="$CUDA_HOME/nvvm/libdevice/libdevice.10.bc"
    fi
fi
CUDA_LIBDEVICE="${CUDA_LIBDEVICE:-}"

if [[ -z "$CUDA_RUNTIME_INCLUDE" ]]; then
    fail "set CUDA_RUNTIME_INCLUDE to the official CUDA Runtime include directory"
fi
if [[ -z "$CUDA_CRT_INCLUDE" ]]; then
    fail "set CUDA_CRT_INCLUDE to the official NVCC include directory"
fi
if [[ -z "$CCCL_INCLUDE" ]]; then
    fail "set CCCL_INCLUDE to the official CCCL include directory"
fi
if [[ -z "$CURAND_INCLUDE" ]]; then
    fail "set CURAND_INCLUDE to the directory containing curand_mtgp32_kernel.h"
fi

for path in \
    "$MACOS_SYSROOT/usr/include/c++/v1" \
    "$CUDA_RUNTIME_INCLUDE/cuda_runtime.h" \
    "$CUDA_RUNTIME_INCLUDE/cuda_runtime_api.h" \
    "$CUDA_CRT_INCLUDE/crt/host_config.h" \
    "$CCCL_INCLUDE/nv/target" \
    "$CURAND_INCLUDE/curand_mtgp32_kernel.h"; do
    [[ -e "$path" ]] || fail "required compiler input is missing: $path"
done

if ! grep -Eq '^[[:space:]]*#define[[:space:]]+CUDART_VERSION[[:space:]]+12090([[:space:]]|$)' \
    "$CUDA_RUNTIME_INCLUDE/cuda_runtime_api.h"; then
    fail "CUDA_RUNTIME_INCLUDE must contain official CUDA 12.9 headers"
fi

if [[ -x "$SCRIPT_DIR/ptxjit" ]]; then
    DEFAULT_PTXJIT="$SCRIPT_DIR/ptxjit"
elif [[ -x "$SCRIPT_DIR/../build/ptxjit" ]]; then
    DEFAULT_PTXJIT="$SCRIPT_DIR/../build/ptxjit"
else
    DEFAULT_PTXJIT="$REPO_ROOT/cuda/build/ptxjit"
fi
if [[ -x "$SCRIPT_DIR/make_nvfatbin" ]]; then
    DEFAULT_MAKE_NVFATBIN="$SCRIPT_DIR/make_nvfatbin"
elif [[ -x "$SCRIPT_DIR/../build/make_nvfatbin" ]]; then
    DEFAULT_MAKE_NVFATBIN="$SCRIPT_DIR/../build/make_nvfatbin"
else
    DEFAULT_MAKE_NVFATBIN="$REPO_ROOT/cuda/build/make_nvfatbin"
fi
PTXJIT="${PTXJIT:-$DEFAULT_PTXJIT}"
MAKE_NVFATBIN="${MAKE_NVFATBIN:-$DEFAULT_MAKE_NVFATBIN}"
NVJITLINK="${NVJITLINK:-}"
NVFATBIN="${NVFATBIN:-}"
if [[ -n "$CUDA_HOME" ]]; then
    [[ -n "$NVJITLINK" || ! -f "$CUDA_HOME/lib64/libnvJitLink.so.12" ]] ||
        NVJITLINK="$CUDA_HOME/lib64/libnvJitLink.so.12"
    [[ -n "$NVFATBIN" || ! -f "$CUDA_HOME/lib64/libnvfatbin.so.12" ]] ||
        NVFATBIN="$CUDA_HOME/lib64/libnvfatbin.so.12"
fi

COMMON_FLAGS=()
SOURCE_ARG=""
OUTPUT_ARG=""
DEP_MODE=""
DEP_FILE=""
DEP_TARGETS=()
END_OPTIONS=0
CUDA_GPU_ARCH="sm_86"
CUDA_ARCH_EXPLICIT=0

while (($#)); do
    arg="$1"
    shift

    if ((END_OPTIONS)); then
        if [[ -n "$SOURCE_ARG" ]]; then
            fail "only one source file is accepted: $SOURCE_ARG and $arg"
        fi
        SOURCE_ARG="$arg"
        continue
    fi

    case "$arg" in
        --help|-h)
            usage
            exit 0
            ;;
        --)
            END_OPTIONS=1
            ;;
        -c)
            ;;
        -o)
            (($#)) || fail "-o requires an output path"
            [[ -z "$OUTPUT_ARG" ]] || fail "output path specified more than once"
            OUTPUT_ARG="$1"
            shift
            ;;
        -rdc|-rdc=true|--relocatable-device-code=true|-dc|--device-c|-dlink|--device-link|-dlto|--dlto|-fgpu-rdc|-fcuda-rdc)
            fail "relocatable device code is not supported by this single-translation-unit tool: $arg"
            ;;
        --relocatable-device-code)
            (($#)) || fail "$arg requires true or false"
            case "$1" in
                true|1) fail "relocatable device code is not supported by this single-translation-unit tool: $arg $1" ;;
                false|0) shift ;;
                *) fail "expected true or false after $arg, got: $1" ;;
            esac
            ;;
        -rdc=false|--relocatable-device-code=false|-fno-gpu-rdc)
            ;;
        --output=*)
            [[ -z "$OUTPUT_ARG" ]] || fail "output path specified more than once"
            OUTPUT_ARG="${arg#--output=}"
            [[ -n "$OUTPUT_ARG" ]] || fail "--output path is empty"
            ;;
        -MD|-MMD)
            DEP_MODE="$arg"
            ;;
        -MF|-MT|-MQ)
            (($#)) || fail "$arg requires an argument"
            if [[ "$arg" == -MF ]]; then
                DEP_FILE="$1"
            else
                DEP_TARGETS+=("$arg" "$1")
            fi
            shift
            ;;
        --cuda-gpu-arch=sm_86|--cuda-gpu-arch=sm_89|--cuda-gpu-arch=sm_120)
            requested_arch="${arg#*=}"
            if ((CUDA_ARCH_EXPLICIT)) && [[ "$requested_arch" != "$CUDA_GPU_ARCH" ]]; then
                fail "conflicting CUDA GPU architectures: $CUDA_GPU_ARCH and $requested_arch"
            fi
            CUDA_GPU_ARCH="$requested_arch"
            CUDA_ARCH_EXPLICIT=1
            ;;
        --cuda-gpu-arch=*)
            fail "this SDK compiler supports sm_86, sm_89 and sm_120: $arg"
            ;;
        -x)
            (($#)) || fail "$arg requires an argument"
            [[ "$1" == cuda ]] || fail "expected -x cuda, got -x $1"
            shift
            ;;
        -I|-D|-U|-isystem|-iquote|-idirafter|-include|-imacros|-ivfsoverlay|-Xclang|-Xpreprocessor|-Xassembler|-mllvm|-std|-arch|-isysroot)
            (($#)) || fail "$arg requires an argument"
            if [[ "$arg" == -Xclang && ( "$1" == -fgpu-rdc || "$1" == -fcuda-rdc ) ]]; then
                fail "relocatable device code is not supported by this single-translation-unit tool: -Xclang $1"
            fi
            COMMON_FLAGS+=("$arg" "$1")
            shift
            ;;
        -* )
            COMMON_FLAGS+=("$arg")
            ;;
        *)
            if [[ -n "$SOURCE_ARG" ]]; then
                fail "only one source file is accepted: $SOURCE_ARG and $arg"
            fi
            SOURCE_ARG="$arg"
            ;;
    esac
done

case "$CUDA_GPU_ARCH" in
    sm_86)
        CUDA_PTX_FEATURE="+ptx70"
        DEVICE_CUBIN_NAME="device.sm_86.cubin"
        DEVICE_FATBIN_NAME="device.fatbin"
        FATBIN_MODULE_SUFFIX="sm86"
        PTXJIT_ARCH_FLAGS=()
        ;;
    sm_89|sm_120)
        # GGML's Ada FP8 conversions use .e4m3x2/.e5m2x2, which need PTX 8.1+.
        # LLVM 21 and CUDA 12.9 nvJitLink both support PTX 8.7.
        CUDA_PTX_FEATURE="+ptx87"
        DEVICE_CUBIN_NAME="device.$CUDA_GPU_ARCH.cubin"
        DEVICE_FATBIN_NAME="device.$CUDA_GPU_ARCH.fatbin"
        FATBIN_MODULE_SUFFIX="${CUDA_GPU_ARCH//_/}"
        PTXJIT_ARCH_FLAGS=("--arch=$CUDA_GPU_ARCH")
        ;;
    *)
        fail "unsupported CUDA GPU architecture: $CUDA_GPU_ARCH"
        ;;
esac

[[ -n "$SOURCE_ARG" ]] || { usage >&2; exit 64; }
[[ "$SOURCE_ARG" == *.cu ]] || fail "input must be a .cu translation unit: $SOURCE_ARG"
[[ -f "$SOURCE_ARG" ]] || fail "CUDA source not found: $SOURCE_ARG"

SOURCE_DIR="$(cd -- "$(dirname -- "$SOURCE_ARG")" && pwd -P)"
SOURCE_PATH="$SOURCE_DIR/$(basename -- "$SOURCE_ARG")"

if [[ -z "$OUTPUT_ARG" ]]; then
    OUTPUT_ARG="${SOURCE_ARG##*/}"
    OUTPUT_ARG="${OUTPUT_ARG%.cu}.o"
fi
[[ -n "$OUTPUT_ARG" && "$OUTPUT_ARG" != */ ]] || fail "invalid output path: $OUTPUT_ARG"

ENTRY_CHECKER="${ENTRY_CHECKER:-$SCRIPT_DIR/verify_host_entries.py}"
[[ -f "$ENTRY_CHECKER" && ! -L "$ENTRY_CHECKER" ]] ||
    fail "required host-entry verifier is missing or not a regular file: $ENTRY_CHECKER"
command -v python3 >/dev/null 2>&1 || fail "python3 is required for entry verification: $ENTRY_CHECKER"

OUTPUT_DIR_ARG="$(dirname -- "$OUTPUT_ARG")"
OUTPUT_BASE="$(basename -- "$OUTPUT_ARG")"
mkdir -p -- "$OUTPUT_DIR_ARG"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR_ARG" && pwd -P)"
OUTPUT_PATH="$OUTPUT_DIR/$OUTPUT_BASE"
[[ ! -d "$OUTPUT_PATH" ]] || fail "output path is a directory: $OUTPUT_PATH"
if [[ "$OUTPUT_PATH" == "$SOURCE_PATH" ||
      ( -e "$OUTPUT_PATH" && "$OUTPUT_PATH" -ef "$SOURCE_PATH" ) ]]; then
    fail "output path would replace the input source: $OUTPUT_PATH"
fi

WORK_DIR="$(mktemp -d "$OUTPUT_DIR/.${OUTPUT_BASE}.compile-cu-object.XXXXXX")"
cleanup() {
    rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

DEVICE_DEP_FLAGS=()
HOST_DEP_FLAGS=()
if [[ -n "$DEP_MODE" ]]; then
    DEP_FILE="${DEP_FILE:-$OUTPUT_DIR/${OUTPUT_BASE%.*}.d}"
    DEP_DIR="$(cd -- "$(dirname -- "$DEP_FILE")" && pwd -P)" ||
        fail "dependency file directory does not exist: $DEP_FILE"
    DEP_FILE="$DEP_DIR/$(basename -- "$DEP_FILE")"
    if [[ "$DEP_FILE" == "$OUTPUT_PATH" || "$DEP_FILE" == "$SOURCE_PATH" ||
          ( -e "$DEP_FILE" && ( "$DEP_FILE" -ef "$OUTPUT_PATH" || "$DEP_FILE" -ef "$SOURCE_PATH" ) ) ]]; then
        fail "dependency file would replace the input source or output object: $DEP_FILE"
    fi
    if ((${#DEP_TARGETS[@]} == 0)); then
        DEP_TARGETS=(-MQ "$OUTPUT_ARG")
    fi
    DEVICE_DEP_FLAGS=("$DEP_MODE" -MF "$WORK_DIR/device.d" "${DEP_TARGETS[@]}")
    HOST_DEP_FLAGS=("$DEP_MODE" -MF "$WORK_DIR/host.d" "${DEP_TARGETS[@]}")
elif [[ -n "$DEP_FILE" ]] || ((${#DEP_TARGETS[@]})); then
    fail "dependency file options require -MD or -MMD"
fi

DEVICE_PRELUDE="$WORK_DIR/device-prelude.h"
HOST_PRELUDE="$WORK_DIR/host-prelude.h"
cat > "$DEVICE_PRELUDE" <<'EOF'
#undef __noinline__
#include <cuda_runtime.h>
#include <new>
__device__ inline void *operator new(size_t, void *place) noexcept { return place; }
__device__ inline void *operator new[](size_t, void *place) noexcept { return place; }
__device__ inline void operator delete(void *, void *) noexcept {}
__device__ inline void operator delete[](void *, void *) noexcept {}
extern "C" cudaError_t CUDARTAPI cudaConfigureCall(dim3 grid, dim3 block,
                                                   size_t shared_memory_bytes = 0,
                                                   cudaStream_t stream = nullptr);
EOF
cat > "$HOST_PRELUDE" <<'EOF'
extern "C" cudaError_t CUDARTAPI cudaConfigureCall(dim3 grid, dim3 block,
                                                   size_t shared_memory_bytes = 0,
                                                   cudaStream_t stream = nullptr);
EOF

DEVICE_FLAGS=(
    "--target=$HOST_TARGET"
    "--sysroot=$MACOS_SYSROOT"
    -nostdinc++
    -isystem "$MACOS_SYSROOT/usr/include/c++/v1"
    --cuda-device-only
    "--cuda-gpu-arch=$CUDA_GPU_ARCH"
    -Xclang -target-feature -Xclang "$CUDA_PTX_FEATURE"
    -Xclang -fcuda-allow-variadic-functions
    -nocudainc
    -nocudalib
    -include "$CLANG_CUDA_RUNTIME_WRAPPER"
    -include "$DEVICE_PRELUDE"
    -std=c++17
    -O2
    -D_ALLOW_UNSUPPORTED_LIBCPP
    "${COMMON_FLAGS[@]}"
    -I "$CUDA_RUNTIME_INCLUDE"
    -I "$CUDA_CRT_INCLUDE"
    -I "$CCCL_INCLUDE"
    -I "$CURAND_INCLUDE"
)
if [[ -n "$CUDA_LIBDEVICE" ]]; then
    [[ -f "$CUDA_LIBDEVICE" ]] || fail "libdevice not found: $CUDA_LIBDEVICE"
    DEVICE_FLAGS+=(-Xclang -mlink-builtin-bitcode -Xclang "$CUDA_LIBDEVICE")
fi

printf 'Clang: %s\nHost target: %s\nCUDA target: %s (%s)\n' \
    "$CLANG" "$HOST_TARGET" "$CUDA_GPU_ARCH" "$CUDA_PTX_FEATURE"
printf 'macOS SDK: %s\nCUDA runtime: %s\nCUDA CRT: %s\nCCCL: %s\n' \
    "$MACOS_SYSROOT" "$CUDA_RUNTIME_INCLUDE" "$CUDA_CRT_INCLUDE" "$CCCL_INCLUDE"
printf 'Clang CUDA wrapper: %s\nWrapper-required cuRAND headers: %s\n' \
    "$CLANG_CUDA_RUNTIME_WRAPPER" "$CURAND_INCLUDE"

"$CLANG" "${DEVICE_FLAGS[@]}" "${DEVICE_DEP_FLAGS[@]}" -S -emit-llvm "$SOURCE_PATH" -o "$WORK_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu="$CUDA_GPU_ARCH" -mattr="$CUDA_PTX_FEATURE" -O=2 \
    -o "$WORK_DIR/device.ptx" "$WORK_DIR/device.ll"
grep -Fqx ".target $CUDA_GPU_ARCH" "$WORK_DIR/device.ptx" ||
    fail "device PTX does not declare .target $CUDA_GPU_ARCH"

HAS_DEVICE_ENTRY=0
if grep -Eq '^[[:space:]]*(\.visible[[:space:]]+)?\.entry[[:space:]]' "$WORK_DIR/device.ptx"; then
    HAS_DEVICE_ENTRY=1
fi
if ((!HAS_DEVICE_ENTRY)) && grep -Eq '^[[:space:]]*(\.extern[[:space:]]+|\.visible[[:space:]]+|\.weak[[:space:]]+)*\.(func|global|const|shared)([[:space:]]|$)' "$WORK_DIR/device.ptx"; then
    fail "device PTX contains symbols but no kernel entry; relocatable device units are not supported, refusing to emit a host-only object"
fi

HOST_FLAGS=(
    "--target=$HOST_TARGET"
    --cuda-host-only
    "--cuda-gpu-arch=$CUDA_GPU_ARCH"
    -Xclang -fcuda-allow-variadic-functions
    -nocudainc
    -nocudalib
    -include "$CLANG_CUDA_RUNTIME_WRAPPER"
    -include "$HOST_PRELUDE"
    -D_ALLOW_UNSUPPORTED_LIBCPP
    -std=c++17
    -O2
    "${COMMON_FLAGS[@]}"
    -I "$CUDA_RUNTIME_INCLUDE"
    -I "$CUDA_CRT_INCLUDE"
    -I "$CCCL_INCLUDE"
    -I "$CURAND_INCLUDE"
)
HOST_FLAGS+=( -isysroot "$MACOS_SYSROOT" )
if [[ -n "$HOST_ABI_COMPAT_VERSION" ]]; then
    HOST_FLAGS+=( "-fclang-abi-compat=$HOST_ABI_COMPAT_VERSION" )
fi

if ((HAS_DEVICE_ENTRY)); then
    [[ -n "$CUDA_LIBDEVICE" && -f "$CUDA_LIBDEVICE" ]] ||
        fail "device entries require CUDA_LIBDEVICE pointing to libdevice.10.bc"
    [[ -f "$NVJITLINK" ]] || fail "device entries require NVJITLINK: $NVJITLINK"
    [[ -f "$NVFATBIN" ]] || fail "device entries require NVFATBIN: $NVFATBIN"
    [[ -x "$PTXJIT" ]] || fail "device entries require executable PTXJIT: $PTXJIT"
    [[ -x "$MAKE_NVFATBIN" ]] || fail "device entries require executable MAKE_NVFATBIN: $MAKE_NVFATBIN"

    "$PTXJIT" "${PTXJIT_ARCH_FLAGS[@]}" \
        "$NVJITLINK" "$WORK_DIR/device.ptx" "$WORK_DIR/$DEVICE_CUBIN_NAME"
    MODULE_NAME="$(basename -- "${SOURCE_PATH%.cu}")"
    MODULE_NAME="$(printf '%s' "$MODULE_NAME" | LC_ALL=C tr -c '[:alnum:]_' '_')"
    [[ -n "$MODULE_NAME" ]] || MODULE_NAME="translation_unit"
    "$MAKE_NVFATBIN" "$NVFATBIN" "$WORK_DIR/$DEVICE_CUBIN_NAME" \
        "$WORK_DIR/$DEVICE_FATBIN_NAME" "nvk_${MODULE_NAME}_${FATBIN_MODULE_SUFFIX}"
    HOST_FLAGS+=( -Xclang -fcuda-include-gpubinary -Xclang "$WORK_DIR/$DEVICE_FATBIN_NAME" )
    printf 'Embedded %s device entries from %s\n' "$CUDA_GPU_ARCH" "$SOURCE_PATH"
else
    printf 'No PTX .entry found; emitting a host-only object without an embedded GPU image.\n'
fi

"$CLANG" "${HOST_FLAGS[@]}" "${HOST_DEP_FLAGS[@]}" -S -emit-llvm "$SOURCE_PATH" -o "$WORK_DIR/host.ll"

if ((HAS_DEVICE_ENTRY)); then
    python3 "$ENTRY_CHECKER" --host-ir "$WORK_DIR/host.ll" \
        --ptx "$WORK_DIR/device.ptx" \
        --cubin "$WORK_DIR/$DEVICE_CUBIN_NAME"
else
    python3 "$ENTRY_CHECKER" --host-ir "$WORK_DIR/host.ll"
fi

"$CLANG" "--target=$HOST_TARGET" --sysroot="$MACOS_SYSROOT" -O2 \
    -c "$WORK_DIR/host.ll" -o "$WORK_DIR/translation-unit.o"
[[ -s "$WORK_DIR/translation-unit.o" ]] || fail "Clang did not produce an object file"
OBJECT_DESCRIPTION="$(file -b "$WORK_DIR/translation-unit.o")"
case "$OBJECT_DESCRIPTION" in
    "Mach-O 64-bit object x86_64"*) ;;
    *) fail "expected x86_64 macOS Mach-O object, got: $OBJECT_DESCRIPTION" ;;
esac

if [[ -n "${NVK_SAVE_COMPILE_TEMPS:-}" ]]; then
    mkdir -p -- "$NVK_SAVE_COMPILE_TEMPS"
    cp -- "$WORK_DIR/host.ll" "$NVK_SAVE_COMPILE_TEMPS/host.ll"
    cp -- "$WORK_DIR/device.ll" "$NVK_SAVE_COMPILE_TEMPS/device.ll"
    cp -- "$WORK_DIR/device.ptx" "$NVK_SAVE_COMPILE_TEMPS/device.ptx"
    if ((HAS_DEVICE_ENTRY)); then
        cp -- "$WORK_DIR/$DEVICE_CUBIN_NAME" "$NVK_SAVE_COMPILE_TEMPS/$DEVICE_CUBIN_NAME"
        cp -- "$WORK_DIR/$DEVICE_FATBIN_NAME" "$NVK_SAVE_COMPILE_TEMPS/$DEVICE_FATBIN_NAME"
    fi
fi

if [[ -n "$DEP_MODE" ]]; then
    python3 - "$WORK_DIR" "$DEVICE_PRELUDE" "$HOST_PRELUDE" <<'PY'
import os
import re
import sys
from pathlib import Path

work_dir = Path(sys.argv[1])

def escape_prerequisite(path):
    return re.sub(rb"[ #\t]", lambda match: b"\\" + match[0], os.fsencode(path).replace(b"$", b"$$"))

# Clang emits escaped Make prerequisites, potentially continued on new lines.
# Preserve their spelling and omit the two headers regenerated on every compile.
generated = {escape_prerequisite(path) for path in sys.argv[2:]}
dependencies = {}
target = None
for filename in ("device.d", "host.d"):
    rule = (work_dir / filename).read_bytes().replace(b"\\\n", b" ")
    dependency_target, colon, inputs = rule.partition(b": ")
    if not colon or (target is not None and dependency_target != target):
        sys.exit("compile-cu-object: inconsistent Clang dependency targets")
    target = dependency_target
    for path in re.findall(rb"(?:\\.|[^\\\s])+", inputs):
        if path not in generated:
            dependencies[path] = None

(work_dir / "dependencies.d").write_bytes(target + b": " + b" ".join(dependencies) + b"\n")
PY
    mv -f -- "$WORK_DIR/dependencies.d" "$DEP_FILE"
fi

mv -f -- "$WORK_DIR/translation-unit.o" "$OUTPUT_PATH"
printf 'Wrote %s (%s)\n' "$OUTPUT_PATH" "$OBJECT_DESCRIPTION"
