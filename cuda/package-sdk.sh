#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
BUILD_DIR="$REPO_ROOT/cuda/build"
OUTPUT_DIR="$REPO_ROOT/cuda/build/out"
ALLOW_DIRTY=0

usage() {
    cat <<'EOF'
Usage: cuda/package-sdk.sh [--build-dir DIR] [--output-dir DIR] [--allow-dirty]

Package an already-built x86_64 NVK CUDA compatibility SDK without building
the driver, fetching tools, or running GPU tests. Dirty SDK inputs need the
explicit --allow-dirty option and receive a unique dirty revision suffix.
EOF
}

while (($#)); do
    case "$1" in
        --build-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            BUILD_DIR=$2
            shift 2
            ;;
        --output-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            OUTPUT_DIR=$2
            shift 2
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'package-sdk.sh: unknown argument: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

resolve_directory() {
    local requested=$1
    if [[ $requested != /* ]]; then
        requested="$PWD/$requested"
    fi
    (CDPATH='' cd -- "$requested" && pwd -P)
}

fail() {
    printf 'package-sdk.sh: %s\n' "$*" >&2
    exit 1
}

BUILD_DIR=$(resolve_directory "$BUILD_DIR") || fail 'build directory does not exist'
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(resolve_directory "$OUTPUT_DIR") || fail 'cannot resolve output directory'

git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)
[[ $git_commit =~ ^[0-9a-f]{40}$ ]] || fail 'cannot determine the source commit'
git_short=${git_commit:0:12}

# Track the source and packaging inputs for this SDK.
git_input_paths=(
    LICENSE
    cuda/
    dlss/elfhost.c
    dlss/elfhost.h
    dlss/lnxlibc.c
    dlss/lnxlibc.h
)
dirty_inputs=$(git -C "$REPO_ROOT" status --porcelain=v1 --untracked-files=all \
    --ignore-submodules=all -- "${git_input_paths[@]}")
git_dirty=0
[[ -z $dirty_inputs ]] || git_dirty=1

if ((git_dirty && !ALLOW_DIRTY)); then
    printf 'Dirty SDK inputs:\n%s\n' "$dirty_inputs" >&2
    fail 'SDK inputs are dirty; commit them or pass --allow-dirty for a clearly labeled local snapshot'
fi

if ((git_dirty)); then
    dirty_suffix="$(date -u '+dirty-%Y%m%dT%H%M%SZ')-pid$$"
    revision="$git_short-$dirty_suffix"
    tree_state=dirty
else
    revision=$git_short
    tree_state=clean
fi

package_name="nvk-cuda-sdk-sm86-macos-x86_64-$revision"
archive_name="$package_name.tar.gz"
archive_path="$OUTPUT_DIR/$archive_name"
checksum_path="$archive_path.sha256"
[[ ! -e $archive_path && ! -L $archive_path ]] || fail "refusing to replace $archive_path"
[[ ! -e $checksum_path && ! -L $checksum_path ]] || fail "refusing to replace $checksum_path"

for tool in clang codesign lipo otool shasum sort tar; do
    command -v "$tool" >/dev/null 2>&1 || fail "required macOS tool is missing: $tool"
done

required_build_files=(
    libcuda_nvk.dylib
    libcudart_nvk.dylib
    libcublas_nvk.dylib
    libcudnn_nvk.dylib
    libcufft_nvk.dylib
    libnvvm_nvk.dylib
    ptxjit
    nvvm_compile
    nvvm_abi
    nvvm_vector
    driver_link
    vector_add
    function_resources
    matmul
    runtime_matmul
    gemm_ex
    runtime_vector_add
    cudnn_forward
    cudnn_backward
    cudnn_graph
    clang_host_vector_add
    stream_events
    library_streams
    async_memory
    fft
    make_nvfatbin
)
for name in "${required_build_files[@]}"; do
    [[ -f $BUILD_DIR/$name && ! -L $BUILD_DIR/$name ]] || fail "missing built file: $BUILD_DIR/$name"
done

stage=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cuda-sdk-stage.XXXXXX")
temporary_archive="$OUTPUT_DIR/.$archive_name.tmp.$$"
temporary_checksum="$OUTPUT_DIR/.$archive_name.sha256.tmp.$$"
published_archive=

cleanup() {
    rm -rf "$stage"
    rm -f "$temporary_archive" "$temporary_checksum"
    if [[ -n $published_archive && -e $published_archive && ! -e $checksum_path ]]; then
        rm -f "$published_archive"
    fi
}
trap cleanup EXIT

package_root="$stage/$package_name"
mkdir -p \
    "$package_root/bin" \
    "$package_root/include" \
    "$package_root/examples" \
    "$package_root/tests" \
    "$package_root/dlss" \
    "$package_root/cuda/kernels/macuda" \
    "$package_root/cuda/kernels/cudnn" \
    "$package_root/cuda/kernels/cufft" \
    "$package_root/licenses/macuda"

copy_built() {
    local name=$1
    install -m 755 "$BUILD_DIR/$name" "$package_root/bin/$name"
}

copy_source() {
    local source=$1
    local destination=$2
    local mode=${3:-644}
    [[ -f $REPO_ROOT/$source && ! -L $REPO_ROOT/$source ]] ||
        fail "missing or non-regular SDK input: $source"
    install -m "$mode" "$REPO_ROOT/$source" "$package_root/$destination"
}

for name in "${required_build_files[@]}"; do
    copy_built "$name"
done

for link in libcuda libcudart libcublas libcudnn libcufft libnvvm; do
    ln -s "${link}_nvk.dylib" "$package_root/bin/$link.dylib"
    [[ $(readlink "$package_root/bin/$link.dylib") == "${link}_nvk.dylib" &&
        -e $package_root/bin/$link.dylib ]] || fail "invalid compatibility symlink: $link.dylib"
done

copy_source cuda/cuda_subset.h include/cuda_subset.h
copy_source cuda/cuda_subset.h include/cuda.h
copy_source cuda/include/cuda_runtime.h include/cuda_runtime.h
copy_source cuda/include/cuda_runtime_api.h include/cuda_runtime_api.h
copy_source cuda/include/cublas_v2.h include/cublas_v2.h
copy_source cuda/include/cudnn.h include/cudnn.h
copy_source cuda/include/cudnn_graph.h include/cudnn_graph.h
copy_source cuda/include/cudnn_backend.h include/cudnn_backend.h
copy_source cuda/include/cufft.h include/cufft.h
copy_source cuda/include/nvvm.h include/nvvm.h

copy_source cuda/vector_add.c examples/vector_add.c
copy_source cuda/matmul.c examples/matmul.c
copy_source cuda/runtime_vector_add.cpp examples/runtime_vector_add.cpp
copy_source cuda/tests/runtime_matmul.c tests/runtime_matmul.c
copy_source cuda/tests/gemm_ex.c tests/gemm_ex.c
copy_source cuda/tests/function_resources.c tests/function_resources.c
copy_source cuda/tests/cudnn_forward.c tests/cudnn_forward.c
copy_source cuda/tests/cudnn_backward.c tests/cudnn_backward.c
copy_source cuda/tests/cudnn_graph.c tests/cudnn_graph.c
copy_source cuda/tests/cudnn_frontend.cpp tests/cudnn_frontend.cpp
copy_source cuda/tests/numba_cuda.py tests/numba_cuda.py
copy_source cuda/tests/numba_jit.py tests/numba_jit.py
copy_source cuda/tests/nvvm_compile.c tests/nvvm_compile.c
copy_source cuda/tests/nvvm_vector.c tests/nvvm_vector.c
copy_source cuda/tests/driver_link.c tests/driver_link.c
copy_source cuda/tests/clang_host_stub.cu tests/clang_host_stub.cu
copy_source cuda/tests/stream_events.cu tests/stream_events.cu
copy_source cuda/tests/library_streams.c tests/library_streams.c
copy_source cuda/tests/async_memory.cu tests/async_memory.cu
copy_source cuda/tests/fft.c tests/fft.c
copy_source cuda/tests/clang_host_compat.h tests/clang_host_compat.h
copy_source cuda/tests/make_nvfatbin.c tests/make_nvfatbin.c

copy_source cuda/kernels/README.md cuda/kernels/README.md
copy_source cuda/kernels/ptxjit.c cuda/kernels/ptxjit.c
copy_source cuda/cubin_elf.h cuda/cubin_elf.h
copy_source cuda/numba-cuda-python bin/numba-cuda-python 755
[[ -x $package_root/bin/numba-cuda-python ]] || fail 'Numba runner is not executable'
copy_source cuda/kernels/rebuild-fixture-nvjitlink.sh cuda/kernels/rebuild-fixture-nvjitlink.sh 755
copy_source cuda/kernels/vector_add.cu cuda/kernels/vector_add.cu
copy_source cuda/kernels/vector_add.ptx cuda/kernels/vector_add.ptx
copy_source cuda/kernels/vector_add.clang.ptx cuda/kernels/vector_add.clang.ptx
copy_source cuda/kernels/compile-cu-sm86-ptx.sh cuda/kernels/compile-cu-sm86-ptx.sh 755
copy_source cuda/kernels/build-cu-app.sh cuda/kernels/build-cu-app.sh 755
copy_source cuda/kernels/vector_add.sm_86.cubin cuda/kernels/vector_add.sm_86.cubin
copy_source cuda/kernels/vector_add.sm_86.nvfatbin cuda/kernels/vector_add.sm_86.nvfatbin
copy_source cuda/kernels/macuda/LICENSE licenses/macuda/LICENSE
copy_source cuda/kernels/macuda/README.md cuda/kernels/macuda/README.md
copy_source cuda/kernels/macuda/gemm.sm_86.cubin cuda/kernels/macuda/gemm.sm_86.cubin
copy_source cuda/kernels/macuda/tinyblas_gemm_f32.cu cuda/kernels/macuda/tinyblas_gemm_f32.cu
copy_source cuda/kernels/cudnn/README.md cuda/kernels/cudnn/README.md
copy_source cuda/kernels/cudnn/build_cubin.sh cuda/kernels/cudnn/build_cubin.sh 755
copy_source cuda/kernels/cudnn/build_ptx.sh cuda/kernels/cudnn/build_ptx.sh 755
copy_source cuda/kernels/cudnn/conv2d_f32.cu cuda/kernels/cudnn/conv2d_f32.cu
copy_source cuda/kernels/cudnn/conv2d_f32.ptx cuda/kernels/cudnn/conv2d_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/conv2d_f32_abi.h cuda/kernels/cudnn/conv2d_f32_abi.h
copy_source cuda/kernels/cudnn/conv2d_backward_f32.cu cuda/kernels/cudnn/conv2d_backward_f32.cu
copy_source cuda/kernels/cudnn/conv2d_backward_f32.ptx cuda/kernels/cudnn/conv2d_backward_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin
for pointwise_file in pointwise_f32.cu pointwise_f32.ptx pointwise_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$pointwise_file" "cuda/kernels/cudnn/$pointwise_file"
done
for pointwise_script in build_pointwise_ptx.sh build_pointwise_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$pointwise_script" "cuda/kernels/cudnn/$pointwise_script" 755
done
for fft_file in fft32_abi.h fft_kernels.cu fft_kernels.ptx fft_kernels.sm_86.cubin README.md; do
    copy_source "cuda/kernels/cufft/$fft_file" "cuda/kernels/cufft/$fft_file"
done
for fft_script in build_cubin.sh build_ptx.sh; do
    copy_source "cuda/kernels/cufft/$fft_script" "cuda/kernels/cufft/$fft_script" 755
done
copy_source dlss/elfhost.c dlss/elfhost.c
copy_source dlss/elfhost.h dlss/elfhost.h
copy_source dlss/lnxlibc.c dlss/lnxlibc.c
copy_source dlss/lnxlibc.h dlss/lnxlibc.h
copy_source LICENSE LICENSE

verify_sha256() {
    local path=$1
    local expected=$2
    local actual
    [[ -f $path && ! -L $path ]] || fail "missing fixture: $path"
    actual=$(shasum -a 256 "$path" | awk '{print $1}')
    [[ $actual == "$expected" ]] || fail "fixture SHA-256 mismatch: $path ($actual)"
}

verify_nvptx_fixture() {
    local path=$1
    local kernel=$2
    grep -Fqx '.target sm_86' "$path" || fail "fixture is not targeted at sm_86: $path"
    grep -Eq '^\.version 7\.[0-9]+$' "$path" || fail "fixture has no supported PTX version: $path"
    grep -Fq ".visible .entry $kernel(" "$path" || fail "fixture is missing kernel entry $kernel: $path"
}

verify_sha256 "$REPO_ROOT/cuda/kernels/vector_add.clang.ptx" \
    4c2b8926166d29acd648e3cc6ea9bff06a26d94edc2c400baec8db0fb80474e6
verify_sha256 "$REPO_ROOT/cuda/kernels/vector_add.sm_86.nvfatbin" \
    343cbe0dbc4ce0e84d7cad4952cc3cf20882d16915feb4410c56a1cd678b096a
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/vector_add.clang.ptx" vector_add
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/conv2d_f32.ptx" nvk_cudnn_conv2d_f32
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_f32.ptx" nvk_cudnn_conv2d_backward_f32

verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/pointwise_f32.ptx" nvk_cudnn_pointwise_f32
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pointwise_f32.sm_86.cubin" \
    4773b3579c13348ff10f35015cdd70b22ad06a890408459d362f91641933b542
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cufft/fft_kernels.ptx" nvk_cufft_radix2_stage
verify_sha256 "$REPO_ROOT/cuda/kernels/cufft/fft_kernels.sm_86.cubin" \
    35542b0494b8a64eb71912d033ddd3ea67e3b04ef95d179b7a744246d6b6bc4b

cat > "$package_root/VERSION" <<EOF
package=NVK CUDA compatibility SDK
source_commit=$git_commit
sdk_inputs=$tree_state
architecture=x86_64
target_gpu=RTX 3080 sm_86
EOF

cat > "$package_root/README.txt" <<'EOF'
NVK CUDA Compatibility SDK for Intel macOS

This experimental SDK provides a limited CUDA Driver API, CUDA Runtime API,
cuBLAS matrix multiplication, cuFFT single-precision 1D transforms, and
cuDNN-compatible FP32 convolution and operation graphs. It is for native
x86_64 macOS host programs that load compatible NVIDIA sm_86 cubins. Its GPU
backend is the NVIDIA NVK Vulkan ICD supplied by the installed GeekAudio /
HighDelay driver. It is not an NVIDIA CUDA Toolkit and does not include NVCC,
NVRTC, NVIDIA driver libraries, or a model.

Requirements

- Intel x86_64 macOS.
- An installed NVK driver with a compatible NVIDIA GPU and
  VK_NVX_binary_import. RTX 3080 / GA102 sm_86 is the tested configuration.
- Xcode Command Line Tools to compile native macOS host programs.

Use the test programs

From this extracted directory, run:

  ./bin/vector_add ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/function_resources ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/matmul ./cuda/kernels/macuda/gemm.sm_86.cubin
  ./bin/runtime_vector_add ./cuda/kernels/vector_add.sm_86.cubin
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin ./bin/runtime_matmul
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin ./bin/gemm_ex
  NVK_CUDNN_CUBIN=./cuda/kernels/cudnn/conv2d_f32.sm_86.cubin ./bin/cudnn_forward
  NVK_CUDNN_CUBIN=./cuda/kernels/cudnn/conv2d_f32.sm_86.cubin \
    NVK_CUDNN_BACKWARD_CUBIN=./cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
    ./bin/cudnn_backward
  ./bin/cudnn_graph
  ./bin/clang_host_vector_add
  ./bin/stream_events
  ./bin/library_streams
  ./bin/async_memory
  ./bin/fft

Each executable has an @loader_path runpath to the libraries in ./bin.
The cuBLAS, cuDNN and cuFFT libraries locate their default fixtures relative
to the installed libraries. NVK_CUFFT_CUBIN overrides the cuFFT image path.
The driver library opens the installed NVK ICD directly. It uses
/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib by default; set
CUDA_VK_ICD_LIBRARY to another installed NVK library when needed. VK_DRIVER_FILES
does not select the ICD for this direct library lookup.

The Clang host-launch sample embeds the checked-in NVIDIA-generated fatbin and
submits its kernel through the Runtime API. cuda/kernels/vector_add.clang.ptx
is a separate PTX image generated from vector_add.cu for inspection; the sample
uses the prebuilt cubin embedded in the fatbin. The package includes build
scripts and sources, but no LLVM toolchain or NVIDIA .so files.

Build one CUDA source into an executable

The optional script compiles the supplied .cu device source with Clang/LLVM,
links its sm_86 PTX using nvJitLink, wraps the cubin with NVIDIA nvFatbin, and
builds a macOS host executable. It needs an LLVM build with NVPTX support plus
compatible Linux x86_64 libnvJitLink.so.12 and libnvfatbin.so.12 files supplied
by you. The SDK does not download or bundle those tools or libraries.

  OUTPUT_DIR=$(mktemp -d)
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  NVK_CUDA_NVFATBIN=/path/to/libnvfatbin.so.12 \
  CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  HOST_CLANG=clang++ \
    ./cuda/kernels/build-cu-app.sh \
    ./tests/clang_host_stub.cu "$OUTPUT_DIR/vector_add"

To create a fatbin directly from an existing cubin, provide NVIDIA's
libnvfatbin.so.12 to the small helper. The shared library remains external:

  ./bin/make_nvfatbin /path/to/libnvfatbin.so.12 \
    ./cuda/kernels/vector_add.sm_86.cubin \
    "$OUTPUT_DIR/vector_add.sm_86.nvfatbin" vector_add

Link a native host application

Use these headers with the matching libraries in ./bin. Keep the SDK at its
final location before compiling, then embed that location as an rpath. For
example:

  clang++ -I/path/to/sdk/include app.cpp \
    -L/path/to/sdk/bin -lcudart -lcublas -lcuda \
    -Wl,-rpath,/path/to/sdk/bin -o app

The implementation supports one owner thread. Explicit streams queue kernels
on one NVK compute queue and support event-based ordering and completion.
Pinned host transfers, device copies and fills can be submitted on streams.
Use an event or synchronize before accessing their results. Ordinary pageable
host downloads complete before the call returns. The cuFFT subset executes
batched, contiguous FP32 1D transforms on the GPU, including in-place real
transforms with cuFFT padding. The cuBLAS subset provides FP32, FP16, and
BF16 GEMM, including strided batches. The cuDNN subset
provides FP32 NCHW/OIHW forward convolution and backward-data / backward-filter
operations using ALGO_1. The Backend API executes FP32 convolution, matrix
multiplication and pointwise operation graphs. See tests/cudnn_graph.c for
examples of batch broadcasting, pitched matrices and virtual intermediates.
The optional C++ example uses NVIDIA cuDNN Frontend v1.33.0 headers with
cuDNN 9.28.1 and CUDA 12.9 headers, including CRT, CCCL and NVRTC headers.
From the extracted SDK, set FRONTEND_INCLUDE, CUDNN_INCLUDE and CUDA_INCLUDE
to those official include directories. Add -isystem for any separate CUDA
component include directories, then build and run:

  clang++ -std=c++17 -O2 tests/cudnn_frontend.cpp \
    -isystem "$FRONTEND_INCLUDE" -isystem "$CUDNN_INCLUDE" -isystem "$CUDA_INCLUDE" \
    -L"$PWD/bin" -lcudnn -lcudart -Wl,-rpath,@executable_path/bin -o frontend-example
  ./frontend-example

The version queries identify this SDK's reference ABIs. The bundled headers
declare its supported entry points.

Optional Numba 0.59.1 @cuda.jit compilation

The SDK includes a limited libNVVM-compatible ABI adapter and the nvvm_compile
worker. Numba's LLVM NVVM IR is compiled with a native LLVM 21.1.8 build that
has NVPTX support, then the CUDA Driver linker uses NVIDIA nvJitLink 12.9.86
to produce an sm_86 cubin. The SDK does not bundle LLVM, NVIDIA's official
libdevice, nvJitLink, or Python packages. Use an isolated Python environment
with Numba 0.59.1 and NumPy, and supply these external paths:

- NVK_CUDA_LLVM_BIN: native LLVM 21.1.8 bin directory containing llvm-link, opt, and llc.
- NVK_CUDA_LIBDEVICE: official CUDA libdevice.10.bc.
- NVK_CUDA_NVJITLINK: compatible Linux x86_64 nvJitLink 12.9.86 library.
- NVK_CUDA_PYTHON: Python executable from the environment containing Numba 0.59.1.

From the extracted SDK directory, install Numba and run the mixed-type and
explicit libdevice tests:

  python3.9 -m venv .venv
  .venv/bin/python -m pip install 'numba==0.59.1' 'numpy<1.27'
  NVK_CUDA_LLVM_BIN="/path/to/llvm-21.1.8/bin" \
  NVK_CUDA_LIBDEVICE="/path/to/cuda/nvvm/libdevice/libdevice.10.bc" \
  NVK_CUDA_NVJITLINK="/path/to/libnvJitLink.so.12" \
  NVK_CUDA_PYTHON="$PWD/.venv/bin/python" \
    ./bin/numba-cuda-python tests/numba_jit.py --libdevice --nextafter

The test compiles and launches Numba kernels, checks a mixed float32/int32/
float64 CPU reference and guards, then exercises an explicit libdevice sin
call. Run the NVVM ABI smoke test with the same official libdevice file:

  NVK_CUDA_LLVM_BIN=/path/to/llvm/bin \
    ./bin/nvvm_abi --libdevice /path/to/cuda/nvvm/libdevice/libdevice.10.bc

To run the vector kernel through NVIDIA's original Linux x86_64 libNVVM,
provide the CUDA 12.9.86 library separately. The isolated worker loads it
through the SDK's ELF bridge. Select the virtual architecture before compiling
the IR and verify the original PTX target before submitting it to nvJitLink:

  NVK_CUDA_LIBNVVM=/path/to/libnvvm.so \
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./bin/nvvm_vector --arch compute_86 --expect-target sm_86

The installed driver accepts the explicit compute_86 target. It rejects the
vendor compiler's default virtual sm_52 cubin and cubins requiring the
R_CUDA_ABS47_34 out-of-line device call relocation. The latter affects FP64
sin through the original compiler. To run Numba with the original compiler,
reuse the external paths above and select --nextafter:

  export NVK_CUDA_LIBNVVM=/path/to/libnvvm.so
  ./bin/numba-cuda-python tests/numba_jit.py --nextafter

The split PTX linker test loads and launches the composed module, and checks
malformed input and bounded logs:

  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/driver_link
  env -u NVK_CUDA_NVJITLINK ./bin/driver_link --expect-no-compiler

The separate `tests/numba_cuda.py` check still exercises Numba device arrays
with a prebuilt vector-add cubin and does not need the LLVM or NVVM compile
path. PTX module loading and driver linking need the separately supplied
NVK_CUDA_NVJITLINK library; these optional paths do not bundle or install
NVIDIA software.

Build and licensing

This archive contains built libraries, matching headers, examples, tests,
fixtures, and checksums. It does not contain the driver source or CUDA compiler
toolchain. The root LICENSE governs this repository component.
licenses/macuda/LICENSE covers the separately identified macuda GEMM fixture.
See cuda/kernels/README.md and cuda/kernels/macuda/README.md for fixture
provenance and source details. tests/clang_host_stub.cu and
tests/clang_host_compat.h are the Clang host-launch source. tests/make_nvfatbin.c
and dlss/ contain the small helper's source; the NVIDIA fatbin and Clang PTX
fixtures are under cuda/kernels/.

Verify file integrity with:

  shasum -a 256 -c SHA256SUMS
EOF

for name in "${required_build_files[@]}"; do
    case "$name" in
        libcuda_nvk.dylib) component=libcuda ;;
        lib*_nvk.dylib) component=${name#lib}; component=${component%_nvk.dylib} ;;
        *) component=$name ;;
    esac
    codesign --force --sign - --identifier "org.geekaudio.nvk-cuda.$component" \
        "$package_root/bin/$name" >/dev/null
done

for name in "${required_build_files[@]}"; do
    path="$package_root/bin/$name"
    lipo "$path" -verify_arch x86_64 >/dev/null || fail "$name is not an x86_64 Mach-O file"
    codesign --verify --strict "$path" >/dev/null || fail "signature verification failed: $name"
    install_name=$(otool -D "$path" 2>/dev/null | sed -n '2s/^[[:space:]]*//p' || true)
    case "$name" in
        lib*_nvk.dylib)
            [[ $install_name == "@rpath/$name" ]] ||
                fail "$name has an unexpected install_name: ${install_name:-<none>}"
            ;;
    esac
    dependency_list=$(otool -L "$path" |
        sed -n '2,$s/^[[:space:]]*\([^ ]*\) .*/\1/p' |
        awk -v own="$install_name" '$1 != own { print $1 }')
    if printf '%s\n' "$dependency_list" | grep -q '@rpath/'; then
        otool -l "$path" | grep -q '@loader_path' ||
            fail "$name has @rpath dependencies but no relocatable @loader_path runpath"
    fi

    while IFS= read -r dependency; do
        case "$dependency" in
            /usr/lib/*|/System/Library/*)
                ;;
            @rpath/*)
                dependency_name=${dependency##*/}
                [[ -e $package_root/bin/$dependency_name ]] ||
                    fail "$name refers to an unbundled dylib: $dependency"
                ;;
            *)
                fail "$name has a non-portable dependency: $dependency"
                ;;
        esac
    done < <(otool -L "$path" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')
done

(
    cd "$package_root"
    find . -type f ! -name SHA256SUMS -print | LC_ALL=C sort |
        while IFS= read -r relative_file; do
            shasum -a 256 "${relative_file#./}"
        done
) > "$package_root/SHA256SUMS"

(
    cd "$package_root"
    shasum -a 256 -c SHA256SUMS
) >/dev/null || fail 'staged content checksum verification failed'

COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata \
    -czf "$temporary_archive" -C "$stage" "$package_name"
tar -tzf "$temporary_archive" > "$stage/archive-files.txt" || fail 'cannot read generated archive'
if grep -E '(^|/)\._|(^|/)\.DS_Store$' "$stage/archive-files.txt" >/dev/null; then
    fail 'archive contains AppleDouble or Finder metadata'
fi
if ! grep -q "^$package_name/SHA256SUMS$" "$stage/archive-files.txt"; then
    fail 'archive is missing SHA256SUMS'
fi
for relative_file in \
    bin/libnvvm_nvk.dylib \
    bin/libnvvm.dylib \
    bin/nvvm_compile \
    bin/nvvm_abi \
    bin/nvvm_vector \
    bin/driver_link \
    bin/cudnn_backward \
    bin/cudnn_graph \
    include/cudnn_graph.h \
    include/cudnn_backend.h \
    include/nvvm.h \
    bin/numba-cuda-python \
    tests/numba_jit.py \
    tests/nvvm_compile.c \
    tests/nvvm_vector.c \
    tests/driver_link.c \
    tests/cudnn_graph.c \
    tests/cudnn_frontend.cpp \
    tests/numba_cuda.py \
    cuda/kernels/cudnn/pointwise_f32.sm_86.cubin \
    bin/clang_host_vector_add \
    bin/make_nvfatbin \
    tests/clang_host_stub.cu \
    tests/clang_host_compat.h \
    tests/cudnn_backward.c \
    cuda/kernels/vector_add.clang.ptx \
    cuda/kernels/vector_add.sm_86.nvfatbin \
    cuda/kernels/build-cu-app.sh \
    cuda/kernels/rebuild-fixture-nvjitlink.sh \
    cuda/kernels/ptxjit.c \
    cuda/cubin_elf.h \
    dlss/elfhost.c \
    dlss/elfhost.h \
    dlss/lnxlibc.c \
    dlss/lnxlibc.h \
    cuda/kernels/cudnn/conv2d_backward_f32.cu \
    cuda/kernels/cudnn/conv2d_backward_f32.ptx \
    cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin; do
    if ! grep -Fqx "$package_name/$relative_file" "$stage/archive-files.txt"; then
        fail "archive is missing required SDK input: $relative_file"
    fi
done

shasum -a 256 "$temporary_archive" | sed "s|$temporary_archive|$archive_name|" > "$temporary_checksum"
mv "$temporary_archive" "$archive_path"
published_archive=$archive_path
mv "$temporary_checksum" "$checksum_path"
published_archive=

printf 'Created %s\n' "$archive_path"
printf 'SHA-256 %s\n' "$(awk '{print $1}' "$checksum_path")"
