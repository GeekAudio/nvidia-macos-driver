# llama.cpp CUDA graph verification on macOS

[简体中文](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/tests/ggml-graph/README.zh-CN.md)

Use llama.cpp b12921, commit `08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d`, and a matching native x86_64 `libggml-base.dylib`. The client creates tensors and a two-node graph with ggml's public API, initializes CUDA device zero, uploads inputs, calls `ggml_backend_graph_compute`, downloads the output, and compares every element to a CPU reference. The client validates the selected backend name. Each run uses process-local memory.

Set `GGML_SOURCE_DIR` to the checkout's `ggml` directory and `GGML_BASE_DYLIB` to the matching library. Use a scratch directory for build output. From this guide's directory, build the client with:

```sh
cmake -S . -B build -DGGML_SOURCE_DIR="$GGML_SOURCE_DIR" -DGGML_BASE_DYLIB="$GGML_BASE_DYLIB"
cmake --build build --target ggml_graph_client
```

By default, the client uses eager symbol binding. Pass a native CUDA backend library to run a graph:

```sh
build/ggml_graph_client "$GGML_CUDA_LIBRARY"
build/ggml_graph_client --scale-softmax "$GGML_CUDA_LIBRARY"
build/ggml_graph_client --rms-scale-weight "$GGML_CUDA_LIBRARY"
```

The `ggml_q4k_preflight` target is a single-token matrix-vector check for the
upstream Q4_K path. It creates FP32 weights, quantizes them with
`ggml_quantize_chunk`, uploads the exact packed bytes to a CUDA backend buffer,
and compares the result with a CPU reference dequantized through ggml's public
Q4_K type trait. Each invocation checks two activation patterns. The first uses a scale
of 1/256 and a zero sum in each 32-value group. The second cycles through
scales of 1/128, 1/256 and 1/512 and alternates the sign of the group sum
to exercise Q4_K's minimum correction. Both patterns and their group sums
are exactly representable by Q8_1. The absolute plus relative tolerance is
2e-4 + 2e-4 × |reference|. It defaults to a 512-input by 384-output case; pass
`256` as the second argument for a 256-input case. The plugin is loaded with
`RTLD_NOW`.

```sh
cmake --build build --target ggml_q4k_preflight
build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" 256
build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" 512
```

This synthetic preflight exercises one `GGML_OP_MUL_MAT` graph and does not run a model.

An optional `--gguf <model> <tensor-name>` mode reads the selected tensor's
metadata through upstream `gguf.h`, validates that it is a Q4_K matrix, then
reads only that tensor's packed byte range. The CPU reference uses ggml's public
Q4_K `to_float` trait and a double-precision dot product against the generated
activation vector. It runs balanced and varied Q8_1-compatible activation
patterns; the varied pattern asserts that every 32-value group has a nonzero
sum. It does not load the rest of the model or perform inference.

For a local Qwen3-8B Q4_K_M file, set `QWEN_GGUF` to its path,
`GGML_CUDA_LIBRARY` to the selected CUDA backend, and `NVK_CUDA_RENDERER` to
the SDK's `renderer/libvulkan_nouveau.dylib`. Then check the first-layer
attention query weight:

```sh
CUDA_VK_ICD_LIBRARY="$NVK_CUDA_RENDERER" GGML_CUDA_PDL=0 \
  build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" --gguf "$QWEN_GGUF" \
  blk.0.attn_q.weight
```

The recorded run used the full b12921 sm_86 plugin built by the CMake target
below, with PDL disabled and eager symbol resolution (`RTLD_NOW`). On the RTX 3080,
`blk.0.attn_q.weight` passed at shape 4096 × 4096 using its
9,437,184 packed bytes. The balanced activation run had maximum absolute and
relative errors of 1.26194209e-7 and 1.71696013e-4; the varied run had 128/128
nonzero group sums and maximum absolute and relative errors of 1.54133886e-7
and 8.90217058e-4. These are single-tensor operator checks, not a Qwen model
or whole-backend inference result.

SCALE → SCALE and SCALE → SOFT_MAX use a 17 × 3 FP32 tensor. RMS_NORM → MUL uses four rows of 4096 FP32 values and 4096 distinct column weights with epsilon 1e−6. A symbol-only check with `--lazy-probe` stops before initialization or GPU computation.

## Building the upstream backend

Set `NVK_CUDA_SDK_BIN` to the SDK's `bin` directory. Follow `compile-cu-object --help` for the external LLVM, Xcode SDK, CUDA 12.9 headers, libdevice, nvJitLink and nvFatbin inputs. Also set `CUBLAS_INCLUDE` and `NVML_INCLUDE` to the official header directories containing `cublas_v2.h` and `nvml.h`. Only the NVML header is required at build time.

```sh
cmake -S . -B full-build -DBUILD_GGML_CUDA_PLUGIN=ON \
    -DGGML_SOURCE_DIR="$GGML_SOURCE_DIR" -DGGML_BASE_DYLIB="$GGML_BASE_DYLIB"
cmake --build full-build --target ggml-cuda --parallel 2
```

This target selects all 152 translation units for the pinned upstream configuration, including the chosen template instances. It builds for sm_86 with VMM, peer copy and Flash Attention disabled. Pass `-DGGML_CUDA_GRAPHS=ON` at configuration time to enable the upstream CUDA Graph execution path. A strict link diagnoses missing imports before application startup. A successful link establishes that the symbols resolve. Run the graph client against `full-build/libggml-cuda.dylib` to check numerical execution.

The `quantize.cu` build rule uses a source-pinned multi-image recipe for llama.cpp b12921. It requires the exact upstream `quantize.cu` SHA recorded in `source.sha256` and the 38-name Darwin host-registration ABI in `quantize-registration-abi.txt`. The compiler-generated host module keeps all 38 registrations and the complete original sm_86 image. The recipe uses the official `ptxjit --kernels-used` path to link the 26 Q8_1 entries into a second image; the other 12 registrations continue to use the original image. It does not remove an upstream registration or provide a substitute kernel. The generated proof checks that the four initialized PTX string globals belong only to `no_device_code`, so the two modules do not share mutable device globals.

This path is specific to the pinned source, its host-registration ABI and sm_86. It is not a general multi-architecture split. Set `NVK_CUDA_SDK_BIN`, `CUBLAS_INCLUDE`, `NVML_INCLUDE`, `NVJITLINK` and `NVFATBIN` as for `compile-cu-object`; the selected SDK `bin/ptxjit` and `bin/make_nvfatbin` are dependencies of the quantize object rule. The recipe retains the full PTX/cubin/fatbin, selected Q8 image, object files and self-check report in a generation directory, then atomically switches the `current` symlink after all validations pass. For Ampere Q4 graph checks, use `GGML_CUDA_PDL=0`.

The same target builds a host-only max-allocation adapter for the pinned `ggml-cuda.cu`. It checks the upstream file hash, changes only the device buffer type's `get_max_size` callback, and calls the private `nvkCudaDeviceGetMaxAllocationSize` query from `libcuda_nvk`. A successful query reports the Vulkan `maxBufferSize` and `maxMemoryAllocationSize` minimum; a transient query failure logs a warning and retains ggml's original `SIZE_MAX` behavior. The recipe builds stock and adapted source copies and requires byte-identical sm_86 PTX and cubin before publishing the adapted object. The pinned ggml allocator then groups tensors into buffers within the reported limit.

Build and run the capacity preflight after the backend target:

```sh
cmake --build full-build --target ggml_cuda_max_allocation_preflight
full-build/ggml_cuda_max_allocation_preflight full-build/libggml-cuda.dylib "$NVK_CUDA_SDK_BIN/libcuda.dylib"
```

The preflight compares the ggml buffer type limit with the driver's physical-device query. It does not allocate a multi-gigabyte buffer or launch a kernel; full model allocation and inference remain separate runtime checks.

## Running a model with the packaged renderer

For the tested Intel macOS RTX 3080 configuration, reserve CPU virtual addresses
before the GGUF is mapped. The SDK leaves the reserved pages inaccessible and
checks that the complete GPU address range of each buffer falls inside this
window. It consumes virtual address space only. An occupied window makes
initialization fail without replacing existing mappings. The window below
matches the tested private NVK renderer's 8 GiB GPU address-space base.

```sh
NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 GGML_CUDA_PDL=0 \
  "$LLAMA_BIN/llama-completion" -m "$QWEN_GGUF" --device CUDA0 -ngl 37 \
  -c 256 -b 1 -ub 1 -t 4 -n 6 --temp 0 --no-conversation --no-warmup \
  --no-display-prompt -p "The capital of France is"
```

Here `LLAMA_BIN` is the staged tools directory containing the CPU and CUDA
plugins. On Qwen3-8B Q4_K_M, `-ngl 37` assigns all 36 transformer blocks
and the output layer to CUDA0. The input embedding remains CPU-mapped.
The tested renderer's 2 GiB limit allows ggml to distribute the 4455.34 MiB
of GPU weights across multiple allocations. See the [model-level comparisons](../../COMPATIBILITY.md#evidence-and-how-to-verify).

## Verifying CUDA Graph replay

The staged framework's VERSION file records whether its backend was built
with CUDA Graph enabled. The trace program counts capture, instantiation,
update and launch calls on a graph-enabled build. Build the trace against
the SDK on the test machine and attach it only for the validation runs.

```sh
clang -std=c11 -dynamiclib -I"$NVK_CUDA_SDK/include" trace-graph-replay.c \
    -L"$NVK_CUDA_SDK/bin" -lcudart -Wl,-rpath,"$NVK_CUDA_SDK/bin" -o "$TRACE_DYLIB"
```

Use the model command above with 20 generated tokens and set
DYLD_INSERT_LIBRARIES to TRACE_DYLIB for that command. Use the same
prompt and settings with GGML_CUDA_DISABLE_GRAPHS=1 for the control.
Compare the generated text and the CUDA GRAPH TRACE summaries.
The trace reports successful calls followed by total calls for each API.

## Testing individual operator paths

To exercise supported paths during development, set `BUILD_OUT` to a writable scratch directory and run:

```sh
./build-operator-probe.sh
build/ggml_graph_client --run-partial-backend "$BUILD_OUT/libggml-cuda-probe.dylib"
build/ggml_graph_client --run-partial-backend --scale-softmax "$BUILD_OUT/libggml-cuda-probe.dylib"
build/ggml_graph_client --run-partial-backend --rms-scale-weight "$BUILD_OUT/libggml-cuda-probe.dylib"
```

This recipe verifies the source hashes and compiles six original upstream translation units, including the backend initializer, fusion code and selected operators. Its library and client opt into lazy binding for this diagnostic. A passing result applies to the graph, shapes and data type shown in the output. Model inference requires a separate run with the model and backend under test.

## Staging the optional local llama backend

`stage-llama-framework.py` takes the llama.cpp tools, strict-linked backend,
versioned CUDA SDK and matching source tree. It creates a new
`llama-cuda-b12921-<sdk-root-name>` directory beside the SDK and refuses to
replace an existing directory. Keep the staged directory and SDK together when
moving them; the backend uses a relative SDK rpath.

For a verified b12921 source archive built outside its own Git checkout,
configure the tools with `-DLLAMA_BUILD_NUMBER=12921 -DLLAMA_BUILD_COMMIT=08dc1cea
-DGGML_BUILD_COMMIT=08dc1cea -DGIT_EXE:FILEPATH=` to preserve the source identity.
The staging command checks both relocated executables against that identity.

Run the staging command with the matching local build inputs:

```sh
python3 stage-llama-framework.py \
  --tools-bin "$LLAMA_TOOLS_BIN" \
  --backend-build "$CUDA_BACKEND_BUILD" \
  --sdk "$CUDA_SDK_VERSION_ROOT" \
  --upstream "$LLAMA_CPP_SOURCE" \
  --output "$CUDA_SDK_PARENT"
```

The command stages only after all checks pass: three graph cases and Q4_K
one-token matmuls at widths 256 and 512, each with balanced and varied
Q8_1-compatible inputs. Checks run from `/` with loader/backend overrides
cleared. `llama-bench --list-devices` runs without a backend-path override and
discovers `libggml-cuda.so` beside itself. `VERSION` records the SDK identity,
build identity, checked allocation limit, Q4_K PDL setting and numerical results; `SHA256SUMS`
covers staged regular files. The `.so` link targets the staged `.dylib`, and
the llama.cpp license is included.

If Q4_K requires the current PDL workaround, add `--q4-disable-pdl`. This sets
`GGML_CUDA_PDL=0` only for the two Q4_K checks and records it in `VERSION`.
Graph checks and llama-bench do not receive that override. These checks validate
the staged operators and device discovery; they do not run model inference.

Pinned sources and build rules are in [llama.cpp b12921](https://github.com/ggml-org/llama.cpp/tree/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/ggml/src/ggml-cuda).
