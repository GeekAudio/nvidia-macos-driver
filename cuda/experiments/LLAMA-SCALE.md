# Upstream ggml CUDA scale acceptance

[简体中文](LLAMA-SCALE.zh-CN.md)

Archived experiment. Commands in this record that use fixture-relative paths run from [the original fixture directory](../tests/llama-scale/).

These fixtures verify the llama.cpp scale operator at revision
`08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d`.

- scale_driver.c loads the original sm_86 FP32 cubin through the CUDA Driver
  API and checks its output directly.
- scale_ggml_wrapper.cpp calls the original ggml_cuda_op_scale host function
  emitted from upstream scale.cu. It creates real ggml tensors and
  ggml_scale_bias operations using libggml-base, then compares FP32 and BF16
  GPU results with CPU references.

The upstream MIT license is included. The upstream source tree and
libggml-base binary are not bundled. The wrapper fixture links a minimal test
context and helper shims for this operator. Its
strict PDL helper requires cudaFuncGetAttributes to report ptxVersion=86 and
binaryVersion=86. Runtime launch and device kernel calls come from the SDK.

## Rebuild and run

Use a checkout of the pinned llama.cpp revision, official CUDA headers and
NVIDIA nvJitLink/nvFatbin, the SDK CUDA-capable LLVM toolchain, and an SDK with
the NVK CUDA Runtime, Driver and renderer. Set the variables documented by
rebuild-scale.sh and use an absolute scratch output directory outside the
extracted SDK. From the directory containing this README, run

    export BUILD_OUT=/tmp/llama-scale-sm86
    export LLAMA_SOURCE_DIR=/path/to/llama.cpp
    ./rebuild-scale.sh

Build ggml-base from that same checkout with CUDA disabled, then set the exact
library path and the SDK paths.

    cmake -S "$LLAMA_SOURCE_DIR/ggml" -B "$BUILD_OUT/ggml-base" \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF
    cmake --build "$BUILD_OUT/ggml-base" --target ggml-base --parallel
    export GGML_BASE_DYLIB=/path/to/libggml-base.dylib
    export NVK_CUDA_SDK_BIN=/path/to/nvk-cuda-sdk/bin
    export CUDA_VK_ICD_LIBRARY=/path/to/nvk-cuda-sdk/renderer/libvulkan_nouveau.dylib
    export SCALE_OBJ="$BUILD_OUT/scale.host.fatbin.o"
    ./run_ggml_wrapper.sh

The runner requires absolute BUILD_OUT and SCALE_OBJ paths. It compiles into
BUILD_OUT, creates its host-launch prelude there, records the object/cubin and
SDK library hashes, enables DYLD_PRINT_LIBRARIES, and fails unless dyld loads
the requested SDK Runtime, Driver and renderer. Logs remain with the local
build output.

## Reference result and limits

The optimized sm_86 scale.host.fatbin.o from upstream scale.cu has SHA-256
441013db0836b83eb4aa1c5136defb4e38dc446950e4a542acac2ea98228020e. Its
embedded cubin has SHA-256
357a202a6c39136e39a60dddbd587899a8c4e0f106af56ff5ec3d3b48e0b57ec.
The selected SDK Runtime and Driver plus renderer
481660c17917b5552cf5c06d51f2bafa694797709596d389eedb2bffb51d9b55 passed
all 11 host-wrapper cases. FP32 matched the oracle exactly in these cases.
The 257-element BF16 case matched exact rounded bits. Tail sizes, padded
views, in-place operation, guards, a non-default stream/event and strict
function attributes were covered.

This verifies one upstream operator path on the tested sm_86 renderer. It
does not verify full llama.cpp inference or complete CUDA compatibility.
Compiling the CUDA host wrapper on macOS uses NVIDIA's unsupported-libc++
header override. NVIDIA does not support this host compiler configuration.
