# llama.cpp CUDA graph verification on macOS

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
Q4_K type trait. The nonuniform token values lie on the 1/256 grid; every
32-value Q8_1 group contains +127/256 and -127/256 and sums to zero. This makes
the upstream Q8_1 activation quantization exact and cancels the Q4_K minimum
correction term, so the 2e-4 absolute plus relative tolerance covers floating
point accumulation order. It defaults to a 512-input by 384-output case; pass
`256` as the second argument for a 256-input case. The plugin is loaded with
`RTLD_NOW`.

```sh
cmake --build build --target ggml_q4k_preflight
build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" 256
build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" 512
```

This preflight exercises one `GGML_OP_MUL_MAT` graph and does not run a model.

SCALE → SCALE and SCALE → SOFT_MAX use a 17 × 3 FP32 tensor. RMS_NORM → MUL uses four rows of 4096 FP32 values and 4096 distinct column weights with epsilon 1e−6. A symbol-only check with `--lazy-probe` stops before initialization or GPU computation.

## Building the upstream backend

Set `NVK_CUDA_SDK_BIN` to the SDK's `bin` directory. Follow `compile-cu-object --help` for the external LLVM, Xcode SDK, CUDA 12.9 headers, libdevice, nvJitLink and nvFatbin inputs. Also set `CUBLAS_INCLUDE` and `NVML_INCLUDE` to the official header directories containing `cublas_v2.h` and `nvml.h`. Only the NVML header is required at build time.

```sh
cmake -S . -B full-build -DBUILD_GGML_CUDA_PLUGIN=ON \
    -DGGML_SOURCE_DIR="$GGML_SOURCE_DIR" -DGGML_BASE_DYLIB="$GGML_BASE_DYLIB"
cmake --build full-build --target ggml-cuda --parallel 2
```

This target selects all 152 translation units for the pinned upstream configuration, including the chosen template instances. It builds for sm_86 with VMM, peer copy, flash attention and CUDA Graph capture disabled. A strict link diagnoses missing imports before application startup. A successful link establishes that the symbols resolve. Run the graph client against `full-build/libggml-cuda.dylib` to check numerical execution.

## Testing individual operator paths

To exercise supported paths during development, set `BUILD_OUT` to a writable scratch directory and run:

```sh
./build-operator-probe.sh
build/ggml_graph_client --run-partial-backend "$BUILD_OUT/libggml-cuda-probe.dylib"
build/ggml_graph_client --run-partial-backend --scale-softmax "$BUILD_OUT/libggml-cuda-probe.dylib"
build/ggml_graph_client --run-partial-backend --rms-scale-weight "$BUILD_OUT/libggml-cuda-probe.dylib"
```

This recipe verifies the source hashes and compiles six original upstream translation units, including the backend initializer, fusion code and selected operators. Its library and client opt into lazy binding for this diagnostic. A passing result applies to the graph, shapes and data type shown in the output. Model inference requires a separate run with the model and backend under test.

Pinned sources and build rules are in [llama.cpp b12921](https://github.com/ggml-org/llama.cpp/tree/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/ggml/src/ggml-cuda).
