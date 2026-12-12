# NVK-backed CUDA Compatibility SDK for Intel macOS

[简体中文](SDK-GUIDE.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

The project prioritizes local LLM inference, including GPU offload,
correctness and inference throughput. See the [inference release guide](../inference/README.md)
and [supported configurations](../INFERENCE-COMPATIBILITY.md). Training and fine-tuning
are outside the release support scope. Their source and tests remain experimental.

This experimental SDK lets native x86-64 macOS programs call a limited CUDA-compatible C API and run compatible NVIDIA `sm_86` cubins on the installed NVK driver. It builds host libraries with Apple Clang. It is not the NVIDIA CUDA Toolkit, and an API symbol in the headers does not imply support for the full CUDA API.

See [COMPATIBILITY.md](SDK-API-VALIDATION.md) for the implemented API ranges, hardware evidence, and current validation limits.

The fixtures cover CUDA Graph node removal and executable child replacement,
real and complex Cholesky, and PyTorch CUDA compiler and cuDNN discovery.
The cuDNN 9.28.1 compatibility library covers selected legacy and Backend C
operations. A native PyTorch 2.8 Python extension initializes the RTX 3080 and
executes CUDA vector arithmetic, elementwise autograd, cross-stream event tests, graph replay,
classic cuBLAS matrix products and gradients across two host threads, real and
complex LU solves and gradients, selected SVD paths and FP32 cuDNN convolution
training. Use the compatibility
matrix to check framework coverage.

## Requirements

- Intel x86-64 macOS with Xcode Command Line Tools.
- The HighDelay/GeekAudio NVK driver and a compatible NVIDIA GPU. RTX 3080 / GA102 `sm_86` is the tested configuration.
- Khronos Vulkan-Headers, available at `~/Vulkan-Headers/include` by default. Set `VULKAN_HEADERS` to another checkout when needed.
- For the included binary fixtures, no CUDA Toolkit is needed. Device images are prebuilt and target `sm_86`.

The SDK loads its optional `renderer/libvulkan_nouveau.dylib` in the calling process. SDKs without that file use `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`. Set `CUDA_VK_ICD_LIBRARY` to an absolute dylib path to override either choice. The Vulkan implementation must expose an NVIDIA device, buffer device addresses, and `VK_NVX_binary_import`.

CUDA module-global address and symbol copies require the NVK module-global bridge. The [renderer patch](../renderer/nvk-module-globals.patch) applies to HighDelay/nvidia-macos-driver-nvk at `ba557f12bf1d53748a5167f1bdc46b970c906e74`. Build it from that driver checkout, then select the resulting renderer when running the [device-global regressions](../tests/device_globals/README.md).

The same renderer patch initializes the SM86 CUDA generic shared and local
address windows. Run `make -C cuda test-generic-address-spaces` with that
renderer selected to verify cross-lane shared memory and a local pointer passed
through a device function.

## Build and run

```sh
make -C cuda
make -C cuda probe
make -C cuda test
```

The build directory defaults to `cuda/build`; override it with `OUT=...`. `probe` reports the detected device. `test` runs vector, GEMM, Runtime launch-configuration, function-resource, cuBLAS/cuBLASLt, cuDNN, asynchronous-memory, cuFFT, cuSOLVER, cubin/fatbin/PTX-loading, and Clang host-launch checks and requires the NVK driver and GPU. The cuBLAS, cuBLASLt, cuDNN, cuFFT, and cuSOLVER libraries find their bundled cubin fixtures relative to the SDK by default. Override those paths with `NVK_CUDA_GEMM_CUBIN`, `NVK_CUBLASLT_GEMM_CUBIN`, `NVK_CUDNN_CUBIN`, `NVK_CUFFT_CUBIN`, `NVK_CUSOLVER_CUBIN` (Cholesky), or `NVK_CUSOLVER_LU_CUBIN` when storing images elsewhere.

## API coverage

CUPTI launch activities are available through `libcupti_nvk.dylib` and the
`libcupti.dylib` alias. The SDK ships local Activity headers. Run
`make -C cuda test-cupti-activity-gpu` to check Runtime, Driver and Kernel9
correlation with the selected NVK renderer.
[Supported CUPTI activities](SDK-API-VALIDATION.md#cupti-launch-activities)

| Library | Supported subset |
| --- | --- |
| `libcuda_nvk.dylib` | Device query and UUID, a refcounted primary context plus one explicit context at a time, a current-context stack, device and pinned-host allocation, synchronous and asynchronous copies, byte memset, PTX/cubin linking, module/function lookup, and kernel launch on the default stream or an explicit stream. See [`cuda_subset.h`](../cuda_subset.h). |
| `libcudart_nvk.dylib` | Basic device, device and pinned-host allocation, synchronous and asynchronous copy, memset, synchronization, error APIs, `cudaLaunchKernelExC`, `cudaFuncGetAttributes`, and Clang-generated launch stubs for registered prebuilt cubins. Includes a CUDA 12.9 `cudaDeviceProp` v2 ABI, selected device attributes, pointer classification, budget-backed `cudaMemGetInfo` when `VK_EXT_memory_budget` is available, and CUDA Graph stream capture and replay. |
| `libnvrtc_nvk.dylib` | A macOS client can compile CUDA C++ with NVIDIA NVRTC, query its supported architectures, and retrieve PTX, CUBIN, device LTO IR, logs and lowered template names. |
| `libnvJitLink_nvk.dylib` | A macOS client can link separately compiled GPU code with the NVIDIA 12.9 device linker. The public library and its worker run in user space. |
| `libnvvm_nvk.dylib` | Public NVVM program, module, verify, compile, result and diagnostic APIs. The default worker uses Darwin LLVM NVPTX. Setting `NVK_CUDA_LIBNVVM` selects NVIDIA's Linux x86-64 compiler. |
| `libcublas_nvk.dylib` | `cublasSgemm_v2`, `cublasGemmEx`, `cublasSgemmStridedBatched`, and `cublasGemmStridedBatchedEx` use the shared GEMM kernels. `GemmEx` supports FP32, FP16, and BF16 input storage with `CUBLAS_COMPUTE_32F` and limited output/algorithm combinations. `cublasStrsmBatched` supports FP32 left/right triangular solves, upper/lower matrices, N/T/C operations, unit/non-unit diagonals, device-resident pointer arrays and handle streams. |
| `libcublasLt_nvk.dylib` | 16 cuBLASLt entry points for handles, matrix layouts, matmul descriptors/preferences, one heuristic result, and `cublasLtMatmul`. Its GEMM path supports FP32, FP16, and BF16 matrices with FP32 compute, row/column-major layouts, transpose, and strided batches/broadcast. |
| `libcudnn_nvk.dylib` | cuDNN 9 legacy C subset plus a limited Backend C operation-graph path for FP32 batch normalization inference and training (forward and backward), convolution, matmul, and pointwise ADD, MUL, and ReLU. Convolution supports rank-4 and rank-5 FP32/FP16/BF16 data with independent positive strides and packed OIHW/OHWI or OIDHW/ODHWI filters; matmul supports ranks 2–4 with positive nonoverlapping padded/transposed matrix strides and broadcast batch axes. Forward convolution supports groups, both modes, stride, symmetric padding, dilation, alpha/beta, and implicit-GEMM with zero convolution workspace. Backward-data and backward-filter use `ALGO_1`. Legacy FP32 batch normalization supports inference, training and backward. Legacy FP32 activations and 2D pooling support strided rank-4 forward and backward calls, while the rank-5 activation regression covers FP32, FP16 and BF16 data for sigmoid, tanh, ReLU, clipped ReLU, ELU and Swish. Legacy FP32 Softmax supports forward and backward in INSTANCE and CHANNEL modes with FAST, ACCURATE, and LOG. Graph plans support virtual intermediates, engine/heuristic selection, workspace, and variant packs. |
| `libcufft_nvk.dylib` | FP32 and FP64 rank-1 and rank-2 transforms, single-device Xt plans and execution, caller-allocated work areas, and stream selection. Rank-1 supports strided batches. Rank-2 and rank-3 support packed or strided complex transforms and packed real transforms in FP32 and FP64. Rank-3 real plans also support in-place execution with padded rows. See the [work-area test](../tests/fft_xt_workarea.c) and the [compatibility matrix](SDK-API-VALIDATION.md). |
| `libcusolver_nvk.dylib` | Real FP32/FP64 dense Cholesky and LU for the typed, X, and deprecated generic APIs. LU supports rectangular factorization with optional 1-based pivots and square solves with multiple right-hand sides and N/T/C operations. Both use column-major matrices, handle streams, and zero external workspace. The GPU tests are `bin/cusolver_cholesky` and `bin/cusolver_lu`. |
| `libcusparse_nvk.dylib` | Generic real FP32/FP64 CSR and CSC SpMV and strided-batch SpMM, matrix and vector descriptors, host/device scalars and CUDA stream selection. Run `bin/cusparse_spmv` and `bin/cusparse_spmm` to check the hardware paths. |

CUDA Driver and Runtime calls work from multiple host threads sharing one primary context. Each thread's current-context stack can push and pop the primary and one explicit context. Stream, event, and context synchronization wait for submitted GPU work while other host threads can issue Driver calls. Classic cuBLAS permits multiple host threads to use a handle while its CUDA context is current on each thread. `cuDeviceGetUuid` reports the device UUID. The Runtime lazily retains and sets the device primary context, normally holding its reference for the process lifetime; it reuses the handle after `cuCtxSetCurrent(NULL)` and reacquires if an external release invalidates it. `cuDevicePrimaryCtxRelease_v2` releases primary contexts; `cuCtxDestroy_v2` destroys explicit contexts. A final primary release leaves a current context active until it is cleared or switched away. The Driver and Runtime entry-point resolvers select two-argument `cuStreamGetCtx` for requested CUDA API versions before 12.5 and three-argument `cuStreamGetCtx_v2` from 12.5 onward; green contexts are not implemented. `cudaMemGetInfo` queries live Vulkan heap budget and usage through `VK_EXT_memory_budget`; it is available only when the Vulkan device exposes that extension. Kernels, device copies, and byte fills on explicit streams are submitted asynchronously to one ordered Vulkan compute queue. Pinned-host transfers use coherent host allocations and can complete asynchronously. Pageable HtoD uses backend-owned staging, while pageable DtoH completes before the call returns. Stream and event queries report completion from GPU fences. Pinned-host allocation supports only the documented Runtime and Driver flags. cuBLAS, cuDNN, cuFFT, and cuSOLVER support stream selection. The shared queue serializes device execution. CUDA Graph supports stream capture, event-based forks and joins, event record and wait nodes, instantiation, compatible executable updates, and asynchronous replay. A cuDNN OperationGraph describes tensor operations and dependencies for a cuDNN execution plan. The headers under `include/` describe these subsets. They are not full NVIDIA SDK headers; unsupported API calls, data types, layouts, algorithms, and stream modes are outside the implementation. The available convolution routines can participate in a narrow training loop, but do not provide the complete cuDNN training ecosystem. The compatibility matrix tracks open API coverage in cuBLAS, cuDNN, cuSPARSE, cuSOLVER, and NVRTC, as well as CUDA-enabled PyTorch.

The legacy and versioned `cuDevicePrimaryCtxReset` entry points clear the
primary context's resources and preserve the caller's Driver retain references
for release. `cudaDeviceReset` and `cudaThreadExit` reinitialize the Runtime
on demand and preserve live stream-ordered pool allocations. If an explicit
Driver context is current, Runtime reset clears its internal launch state and
keeps its Driver resources available. See the [reset tests and scope](SDK-API-VALIDATION.md#device-reset-and-context-lifetimes).

CUDA 12.9 per-thread default-stream calls use the selected stream for linear and pitched memory copies, byte fills and kernel launches. See the [transfer completion rules and tests](SDK-API-VALIDATION.md#per-thread-default-stream-memory-and-launches).

Driver and Runtime elapsed-time calls read GPU timestamps recorded on the
shared NVK queue. Both the original and CUDA 12.8 versioned entry points return
milliseconds. Event creation supports blocking synchronization and disabled
timing. See the [event timing tests and limits](SDK-API-VALIDATION.md#cuda-event-timing).

### Compile CUDA C++ at runtime

Run `bin/cache-nvrtc` in the extracted SDK to cache NVIDIA NVRTC 12.9.86 and its matching builtins. Use `bin/cache-nvrtc --wheel /path/to/wheel.whl` for an offline installation. The helper checks the wheel and the extracted files against pinned SHA-256 digests. The SDK ships a Mach-O `libnvrtc.dylib` and an x86-64 worker. Each compilation loads the original compiler from the user cache. A custom cache can be selected with absolute paths in `NVK_CUDA_LIBNVRTC` and `NVK_CUDA_NVRTC_BUILTINS`.

Pass source and optional headers to `nvrtcCreateProgram`, then call `nvrtcCompileProgram`. The option `--gpu-architecture=sm_86` produces an image retrievable with `nvrtcGetCUBINSize` and `nvrtcGetCUBIN` and directly loadable with `cuModuleLoadData`. Use `--gpu-architecture=compute_86` for PTX. The Driver uses an external nvJitLink to load PTX on this GPU. For a C++ template kernel, register its expression before compilation and request its lowered name before loading the function.

From the extracted SDK, run the native client with a compatible nvJitLink library selected. The second command requires the Numba 0.59.1 environment described below.

```sh
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/nvrtc_compile_run
./bin/numba-cuda-python ./tests/numba_nvrtc.py
```

The native client source is in [the NVRTC example](../tests/nvrtc_compile_run.c). To build a client, add the SDK include directory and link with `-L"$SDK/bin" -lnvrtc -lcuda` and an appropriate runtime search path. The reference interface is documented in [NVIDIA NVRTC 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html).

### Link separately compiled CUDA device code

Install the two matching compiler components with `bin/cache-nvrtc` and `bin/cache-nvjitlink`. Each accepts `--verify` for a local check or `--wheel FILE` for an offline install. The SDK includes the macOS libraries and workers. The cache helpers install the original NVIDIA 12.9.86 x86-64 compiler libraries separately.

Compile each CUDA C++ translation unit with NVRTC using `-dlto` and `--relocatable-device-code=true`. Read each binary with `nvrtcGetLTOIRSize` and `nvrtcGetLTOIR`. Create an nvJitLink handle with `-lto` and `-arch=sm_86`, then add the units as `NVJITLINK_INPUT_LTOIR`. After `nvJitLinkComplete`, copy the linked cubin with `nvJitLinkGetLinkedCubin` and load it with `cuModuleLoadData`. A native client links with `-lnvrtc -lnvJitLink -lcuda`. [NVIDIA nvJitLink 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

From the extracted SDK, compile the two example translation units and pass them to the linker and GPU test.

```sh
./bin/nvrtc_lto --emit-dir ./nvrtc-lto
./bin/nvjitlink_public --lto-dir ./nvrtc-lto
```

To repeat the cross-module SAXPY check with NVIDIA's unmodified CUDA Samples v12.9, download the pinned sample and run the command below. The verifier compares all 4,096 values at the precision the sample prints. [NVIDIA jitLto source](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

```sh
python3 tests/verify_jit_lto_sample.py /path/to/jitLto.cpp
```

### Driver entry-point lookup

Applications can request a Driver function by its base name, API version and default-stream flags through `cuGetProcAddress`, `cuGetProcAddress_v2` or `cudaGetDriverEntryPointByVersion`. The four-argument Driver ABI starts at CUDA 11.3. The five-argument form adds a query status in CUDA 12.0. Lookup works before initialization. Ordinary context creation selects the 3-, 5- or 4-argument function according to the requested version. SM affinity and graphics-shared contexts are unsupported. The per-thread stream flag selects matching launch, transfer and event entry points where available. GPU work still uses one ordered compute queue. Run `bin/driver_proc_address cuda/kernels/vector_add.sm_86.cubin` from the SDK to exercise lookup and a guarded kernel launch.

### CUDA Runtime launch configuration and function attributes

`cudaLaunchKernelExC` launches a registered kernel through the ordinary Runtime stream path. It accepts a configuration with no attributes or `cudaLaunchAttributeIgnore`. Known CUDA launch attributes outside that no-op value return `cudaErrorNotSupported`; unknown IDs and malformed configurations return errors. Cluster launches, programmatic dependent launch, and CUDA Graph launches are not implemented.

`cuFuncGetAttribute` reads values established by loaded cubin metadata and device limits. This includes resource and image fields such as registers, shared/local/constant bytes, PTX/binary versions, and maximum threads when the resource scan can prove them. It returns `CUDA_ERROR_NOT_SUPPORTED` when an individual value is not established. Runtime `cudaFuncGetAttributes` gathers multiple fields together, so it can fail when a required field is unavailable. For cubins without recorded ptxas options, the individual cache-mode query returns `CUDA_ERROR_NOT_SUPPORTED` and the Runtime field `cacheModeCA` uses the SDK default of 0.

### cuBLASLt

The exported cuBLASLt API has 16 entry points: `cublasLtCreate`, `cublasLtDestroy`; `cublasLtMatrixLayoutCreate`, `cublasLtMatrixLayoutDestroy`, `cublasLtMatrixLayoutSetAttribute`, `cublasLtMatrixLayoutGetAttribute`; `cublasLtMatmulDescCreate`, `cublasLtMatmulDescDestroy`, `cublasLtMatmulDescSetAttribute`, `cublasLtMatmulDescGetAttribute`; `cublasLtMatmulPreferenceCreate`, `cublasLtMatmulPreferenceDestroy`, `cublasLtMatmulPreferenceSetAttribute`, `cublasLtMatmulPreferenceGetAttribute`; `cublasLtMatmulAlgoGetHeuristic`; and `cublasLtMatmul`.

The implemented GEMM requires A and B to share FP32, FP16, or BF16 type. C and D must share an output type matching A/B or FP32. It accumulates in FP32 and uses FP32 host alpha/beta scalars. Matrix layouts support row-major or column-major matrices, leading dimensions, and strided batches; A or B may broadcast from a single batch, and zero batch stride can broadcast. Output batches must not overlap. C and D may alias only with the same layout descriptor; a missing C descriptor defaults to D. The operation supports N/T/C transpose modes for real data, the default epilogue, host pointer mode, and one heuristic-selected algorithm with zero workspace. Complex data, other compute/scale types, other epilogues, device pointer mode, pointer-array/planar batches, extra heuristic algorithms, and unsupported preference modes are outside this subset. The bundled `sm_86` image can be overridden with `NVK_CUBLASLT_GEMM_CUBIN`.

### cuDNN Softmax

Use `cudnnSoftmaxForward` and `cudnnSoftmaxBackward` with rank-4 FP32 descriptors. CHANNEL normalizes the channels at each spatial position. INSTANCE normalizes all channels and spatial positions per batch item. The RTX 3080 tests cover NCHW, NHWC and padded NHWC strides, in-place forward (`x == y`), in-place gradient (`dy == dx`), and event ordering between streams. Backward requires matching strides for `y` and `dy`. FAST and ACCURATE currently share a max-subtracted implementation. Run `bin/cudnn_softmax` from the extracted SDK to compare GPU results with the CPU reference. Set `NVK_CUDNN_SOFTMAX_CUBIN` only to select a different kernel image.

### cuDNN Activation

Legacy BatchNorm inference and training support rank-4 and rank-5 data tensors. Inference accepts FP32 data with FP32 parameters, FP16 data with FP32 parameters, and BF16 data with BF16 parameters. Training uses on-device batch reductions. Spatial modes group by channel. Per-activation mode groups by channel and spatial coordinates. `cudnnDeriveBNTensorDescriptor` supplies the parameter shape. The training path supports optional running mean and sample variance, optional saved statistics and separate blending factors for input and parameter gradients. BatchNorm Ex accepts `CUDNN_BATCHNORM_OPS_BN` for the same ranks and data types, reports zero workspace and reserve space, and reuses the training kernels. The `bin/cudnn_batchnorm` test checks padded rank-4 tensors, aliases, CPU finite differences and synchronization between streams. The `bin/cudnn_batchnorm_rank5_gpu` test checks NCDHW FP32, FP16 and BF16 forward/backward and Ex calls. [Batch normalization coverage](SDK-API-VALIDATION.md#cudnn-api-coverage)

`cudnnActivationForward` and `cudnnActivationBackward` implement FP32 sigmoid, ReLU, tanh, clipped ReLU, ELU and Swish for positive-stride rank-4 and rank-5 tensors. Clipped ReLU uses the descriptor ceiling and ELU uses its alpha. Swish beta has separate getter and setter functions and defaults to 1. Both calls support alpha/beta accumulation and matching-layout in-place forward or dy/dx backward. Zero beta skips the destination read. Standalone IDENTITY is unsupported. The `bin/cudnn_activation` test checks mixed NCHW/NHWC strides, independent CPU forward values and finite-difference gradients. The `bin/cudnn_activation_rank5_gpu` test checks NCDHW forward and backward for all six modes in FP32, FP16 and BF16. `NVK_CUDNN_ACTIVATION_CUBIN` overrides the bundled sm_86 image.

### cuDNN Tensor Transform

`cudnnTransformTensor` supports rank-4 and rank-5 FP32, FP16 and BF16 tensors with independent positive strides and alpha/beta scaling. Rank-4 calls use the original 80-byte kernel ABI. Rank-5 calls use a 96-byte ABI and preserve source data while writing the destination layout. The `bin/cudnn_transform_tensor` and `bin/cudnn_transform_tensor_rank5_gpu` tests cover padded layouts, storage guards and beta-zero behavior. `NVK_CUDNN_TRANSFORM_TENSOR_CUBIN` overrides the bundled sm_86 image.

`cudnnTransformTensorEx` adds rank-4 and rank-5 zero-padding and cropping paths with alpha=1 and beta=0, plus rank-5 no-padding calls that reuse the Tensor Transform alpha/beta path. Rank-5 FP32, FP16 and BF16 D/H/W folding and unfolding support independent positive strides. The `bin/cudnn_transform_tensor_ex` regression covers both ranks, independent strides, guarded mixed padding/cropping and rank-5 D/H/W folding and unfolding in all three storage formats, and rejects invalid calls before writing.

Legacy `cudnnScaleTensor` performs in-place FP16 and BF16 scaling through the low-precision pointwise path. `cudnnSetTensor` fills strided FP16 and BF16 tensors from an FP32 host scalar through the pointwise host-value kernel. The Tensor Utilities regression checks both low-precision formats with untouched stride gaps and guards.

### cuDNN 2D pooling

For rank-4 FP32 tensors, `cudnnPoolingForward` and `cudnnPoolingBackward` support max, deterministic max and average pooling with padding included or excluded from the divisor. The SDK handles positive tensor strides, padding, overlapping windows and alpha/beta scaling. The packaged `bin/cudnn_pooling` test compares the results with a CPU reference and checks event ordering and guards. Use `NVK_CUDNN_POOLING_CUBIN` to override the kernel image.

### Legacy convolution algorithm queries

The v7 forward and backward algorithm queries return one deterministic FMA
candidate per direction with zero workspace. They cover the implemented 2D
and 3D legacy convolution paths. Find and FindEx time the available candidate
with GPU events and wait for the benchmark to finish. FindEx overwrites the
caller-provided destination. `cudnnConvolutionBackwardBias` reduces
per-channel gradients for FP32, FP16 and BF16 tensors and supports stream
capture. The packaged `bin/cudnn_graph` test exercises these calls with the
same descriptors used for the Backend examples.

### cuDNN Backend C operation graphs

The Backend C subset compiles operation descriptors into a UID-linked dependency graph, so callers may supply operations out of execution order. Supported nodes include FP32/FP16/BF16 convolution forward/backward-data/backward-filter, FP32 matmul, batch normalization inference and training (forward and backward), and pointwise ADD/MUL/ReLU. Convolution uses rank-4 and rank-5 data with positive nonoverlapping strides, packed OIHW/OHWI or OIDHW/ODHWI filters, FP32 accumulation, independent pre/post padding and groups inferred from shapes. The Backend API can write an FP32 output or gradient from FP16 or BF16 sources. Matmul accepts rank 2–4 FP32 tensors, row- or column-major last-two-axis layouts with positive strides and optional pitch, and batch broadcasting on leading axes. The actual tensor element spans and pointer ranges are checked; overlapping output layouts, unsupported shapes, aliases, and out-of-range spans are rejected. Pointwise ADD/MUL/ReLU supports rank-3 through rank-5 outputs with nonoverlapping strides, broadcast inputs and independently declared FP32, FP16 or BF16 storage. Heuristic A and INSTANT return the one implemented engine configuration (global index 0). Plans report workspace size and computed virtual intermediate UIDs; workspace holds aligned virtual-tensor storage, while operations needing additional scratch are not admitted. Variant packs map external UIDs to device pointers and supply workspace for virtual UIDs. Dynamic shapes and run-only intermediate plans are not supported.

### cuDNN LayerNorm and RMSNorm

The Backend C graph API supports LayerNorm and RMSNorm forward in inference
and training. The kernels use FP32 arithmetic and accept FP32, FP16, and
BF16 data. Training can return FP32 statistics. Each operation runs on the
cuDNN handle stream and can be captured into a CUDA Graph. Backward uses
the saved statistics to compute input gradients and optional affine
gradients. The forward and backward nodes can share virtual statistics
within one operation graph.

Use `make -C cuda test-cudnn-norm` or the SDK's `bin/cudnn_norm` to run the
Backend checks. The SDK loads the bundled norm cubin by default.
`NVK_CUDNN_NORM_FORWARD_CUBIN` overrides that image path. Use
`make -C cuda test-cudnn-norm-backward` or `bin/cudnn_norm_backward` for the
gradient checks. Its image override is `NVK_CUDNN_NORM_BACKWARD_CUBIN`.
[Normalization graph support](SDK-API-VALIDATION.md#cudnn-layernorm-and-rmsnorm-forward)

### cuDNN scaled dot-product attention

The unified SDPA forward operation uses FP32 accumulation with FP32, FP16,
or BF16 tensor storage. It supports dense and grouped-query attention,
optional device sequence lengths for padding, top-left and bottom-right
causal or sliding-window masks, a host or device attention scale, and FP32
softmax statistics. The Backend backward descriptor consumes the saved O and
natural-log LSE to produce dQ, dK and dV. Inputs and gradients use the
handle stream and support CUDA Graph capture.

Use `make -C cuda test-cudnn-sdpa` or the SDK's `bin/cudnn_sdpa` for the
Backend test. Use `make -C cuda test-cudnn-sdpa-frontend` with the official
include flags below for forward and backward tests through NVIDIA Frontend.
[SDPA graph coverage](SDK-API-VALIDATION.md#cudnn-scaled-dot-product-attention-forward)

### Using the NVIDIA cuDNN C++ Frontend

The [native C++ example](../tests/cudnn_frontend.cpp) uses NVIDIA cuDNN Frontend v1.33.0 to validate and execute FP32 convolution+bias+ReLU, FP16/BF16 2D and 3D convolution forward and gradients, and FP32 batched matmul+bias+ReLU through heuristic plans. It selects the macOS Runtime and cuDNN libraries linked to the application through the Frontend's dynamic-loading interface. The CUDA Runtime and cuDNN version queries identify the reference ABIs (12.9 and 9.28.1). Supported features are listed in [the compatibility matrix](SDK-API-VALIDATION.md). It also captures mixed precision convolution, bias ADD, broadcast MUL and ReLU as four CUDA Graph nodes. The same client exercises `Graph::batchnorm_inference` with four-dimensional FP32 data feeding ReLU and standalone five-dimensional FP32 data. It also verifies `Graph::batchnorm` training forward, optional running statistics and `Graph::batchnorm_backward` consuming saved statistics in the same plan.

To build the example from this checkout, point the following variables at the official Frontend, cuDNN and CUDA **include directories**. The CUDA include directory needs the CUDA Runtime, CRT, CCCL and NVRTC headers. Add another `-isystem` argument for each component installed in a separate directory.

```sh
make -C cuda test-cudnn-frontend \
  CUDNN_FRONTEND_CPPFLAGS="-isystem $FRONTEND_INCLUDE -isystem $CUDNN_INCLUDE -isystem $CUDA_INCLUDE"
```

The relocatable SDK ships the same example under `tests/`. Its README includes the standalone link command. The example uses the CUDA Runtime for device allocation and copies, and the SDK's cuDNN Backend for GPU execution.

### Numba CUDA on the RTX 3080

[`tests/numba_cuda.py`](../tests/numba_cuda.py) exercises Numba 0.59.1 device arrays and Driver API module launch with the checked-in `sm_86` vector-add cubin. From an isolated Python environment with Numba 0.59.1 and NumPy installed, run:

```sh
SDK=/path/to/extracted/sdk
NUMBA_CUDA_DRIVER="$SDK/bin/libcuda_nvk.dylib" \
  NUMBA_ENABLE_CUDASIM=0 python tests/numba_cuda.py
```

The precompiled example checks device arrays, transfers, launch and completion without a compiler. To compile Python kernels, use the SDK launcher with Numba 0.59.1, Darwin LLVM 21.1.8 built with NVPTX, and the external NVIDIA CUDA 12.9.86 libdevice and nvJitLink. The launcher supplies the library layout Numba expects for each Python process.

```sh
export NVK_CUDA_PYTHON=/path/to/venv/bin/python
export NVK_CUDA_LLVM_BIN=/path/to/llvm/bin
export NVK_CUDA_LIBDEVICE=/path/to/libdevice.10.bc
export NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

Numba emits LLVM IR from the Python function. The SDK's Mach-O NVVM adapter passes the modules to native LLVM for linking, verification and PTX generation. NVIDIA nvJitLink turns the PTX into an `sm_86` cubin, which the installed NVK driver executes on the RTX. The mixed float32/int32/float64 example matched all 259 CPU reference values in an explicit stream, including checks for out-of-range writes and event completion. [NVVM API](https://docs.nvidia.com/cuda/archive/12.9.1/libnvvm-api/index.html) · [nvJitLink](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

To select NVIDIA's original CUDA 12.9.86 x86-64 Linux compiler, set `NVK_CUDA_LIBNVVM` to its absolute path. A separate macOS worker loads the unmodified library and supplies its C/POSIX locale ABI. Compilation options go to the vendor compiler. Its `compute_86` output was tested unchanged with nvJitLink on the RTX 3080 through both a C client and Numba. LLVM tools are optional in this mode.

```sh
export NVK_CUDA_LIBNVVM=/path/to/libnvvm.so
"$SDK/bin/nvvm_vector" --arch compute_86 --expect-target sm_86
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

Both compilers passed the 26-case double-precision `libdevice.nextafter` test bit for bit, including signed zeros and subnormal inputs. With CUDA 12.9.86 libdevice, both compilers also passed 259 double-precision sine values through ±DBL_MAX with maximum absolute error 1.11e−16 and two intact guard values. Native LLVM inlines the large-angle reduction. The original NVIDIA compiler emits an out-of-line device call, tested on the 3.1 renderer and on NVK built from this fork.

NVIDIA libNVVM 12.9.86 defaults to virtual `sm_52`. nvJitLink compiles that PTX to physical `sm_86` instructions for the RTX 3080. The renderer built from this fork reads the physical architecture from the cubin ELF header. The default compile-and-launch test passed all 259 values and both guards.

| Tested RTX 3080 renderer | Vendor default target with `nvvm_vector --expect-target sm_52` | Separate PTX device function with `driver_link --require-external-call` |
| --- | --- | --- |
| Fork build with the cubin architecture and call-relocation fixes | Executed | Executed, 67 values and both guards matched |
| NullMoth 3.1 | Module import failed. Use `--arch compute_86` for this compiler | Executed, 67 values and both guards matched |
| Installed 3.0.5 build tested here | Module import failed. Use `--arch compute_86` for this compiler | Module import failed on relocation 58 |

Use these commands from `bin/` with the external NVIDIA libraries configured as shown above. The fork build also ran an unchanged physical `sm_86` / virtual `sm_52` cubin at lengths 1, 64, 65 and 4,099.


## Link a native host program

Use `cuda_subset.h` for Driver API declarations, or the matching headers under `include/` for Runtime, cuBLAS, cuDNN, cuFFT, cuSPARSE, and cuSOLVER. Link only the libraries the application uses. The package builds versioned `*_nvk.dylib` files plus conventional compatibility symlinks such as `libcuda.dylib`.

```sh
SDK=/path/to/app/SDK
mkdir -p app/bin
clang -I"$SDK/include" app.c \
  -L"$SDK/bin" -lcudart -lcublasLt -lcublas -lcudnn -lcuda \
  -Wl,-rpath,@executable_path/../SDK/bin -o app/bin/app
```

This runpath example assumes the extracted SDK is at `app/SDK`, beside the application's `bin/` directory. The app and SDK can move together as one folder: libraries resolve sibling dependencies and default kernel fixtures relative to the SDK's `bin/` location. Set an explicit kernel environment override only when the cubin is outside that package layout.

## Build and use GPU images

The normal path is to load a compatible prebuilt `sm_86` cubin with `cuModuleLoad`. For ordinary CUDA source, a CUDA Toolkit on Linux can build device code with `nvcc -arch=sm_86 --cubin ...`; build the macOS host program separately with Clang. Checked-in fixtures and build provenance are documented in [`kernels/README.md`](../kernels/README.md), [`kernels/macuda/README.md`](../kernels/macuda/README.md), and [`kernels/cudnn/README.md`](CUDNN-KERNELS.md).

Optional Clang routes are documented for development:

- The [`kernels/compile-cu-sm86-ptx.sh`](../kernels/compile-cu-sm86-ptx.sh) script uses a Clang/LLVM build with NVPTX support to compile selected `.cu` device sources to PTX. It uses Clang's CUDA builtins; it does not supply CUDA headers, `libdevice`, host compilation, `ptxas`, or general CUDA Toolkit behavior. A separate `nvJitLink` 12.9 step can turn that PTX into an `sm_86` cubin. Kernel-specific regeneration instructions are in [`kernels/cudnn/README.md`](CUDNN-KERNELS.md).
- `kernels/README.md` shows how to compile a Clang CUDA host-only `<<< >>>` stub against an embedded prebuilt NVIDIA cubin fatbin. This compiles the host launch wrapper; it does not compile the device kernel.
- [`kernels/build-cu-app.sh`](../kernels/build-cu-app.sh) builds one `.cu` source into an executable by compiling its device code with Clang/LLVM, linking the cubin with nvJitLink, packaging it with NVIDIA nvFatbin, and compiling the host launch stub. It requires explicitly supplied `libnvJitLink.so.12` and `libnvfatbin.so.12`; neither those libraries nor the LLVM toolchain are bundled.

The Driver loads fatbins from files or memory. The compiler's v1 host wrapper
also works with Driver memory loading and Runtime registration. A fatbin can
contain plain, raw-LZ4 or Zstandard-compressed entries. The loader prefers an
`sm_86` cubin and can fall back to compatible PTX. Runtime registration owns
the selected image and loads it in the current context on first use.

Optional PTX loading uses the `ptxjit` helper beside `libcuda_nvk.dylib`. Set
`NVK_CUDA_NVJITLINK` to a compatible x86-64 Linux `libnvJitLink.so.12`. The helper
runs offline, targets `sm_86` and limits each compilation to 64 MiB of PTX,
256 MiB of output cubin and 60 seconds. Driver and Runtime library loads
and `cuModuleLoadDataEx` forward the debug and line-information options as
nvJitLink `-g` and `-lineinfo`. For PTX inputs, `cuLinkCreate` accepts
`CU_JIT_GENERATE_DEBUG_INFO` and `CU_JIT_MAX_REGISTERS`, forwarded as
`-g` and `-maxrregcount`. The PTX module loader and Driver/Runtime library
loaders also accept the register limit. nvJitLink applies its architecture-specific minimum
register allowance. CUDA 12.9 treats line information as a compiler option.
The original cubin keeps its debug records. The NVK import view skips
relocations targeting the non-loadable NVIDIA line table.
Use `make -C cuda test-ptx-jit-flags` to load and run the compiled kernels
with these options. `cuModuleLoadDataEx` also supports diagnostic log buffers
and verbose logging. The Driver linker accepts PTX
and cubin inputs through `cuLinkAddData` and `cuLinkAddFile`. Load the linked
image before releasing the state with `cuLinkDestroy`.

`cuLibraryLoadData` and `cuLibraryLoadFromFile` accept the same supported
code formats without a current context. A `CUlibrary` owns the imported modules.
`cuLibraryGetKernel` returns a library-owned handle, and `cuKernelGetFunction`
resolves it to a function in the current context. The default loading mode is
`LAZY`. Set `CUDA_MODULE_LOADING=EAGER` before using the Driver's loading APIs
to import libraries into existing and newly created contexts. Run both modes
with the public [Driver library fixture](../tests/driver_library.c).

To rebuild the optional PTX fixture and run both loading paths:

```sh
cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu cuda/kernels/vector_add.clang.ptx
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

## Hardware validation

On Intel x86-64 macOS 26.7.4 with an RTX 3080 (`sm_86`), the recorded Driver API and Runtime vector-add checks passed at 1, 64, 65, and 4099 elements. The Driver API also passed those lengths with a memory-loaded ELF cubin, uncompressed cubin fatbin, and Clang-generated PTX. The imported GEMM matched its CPU reference exactly for all four transpose pairs. Runtime plus cuBLAS SGEMM passed nine N/T/C pairs and bounds/error checks; `cublasGemmEx` passed FP32, FP16, and BF16 input/output combinations with guarded outputs. cuDNN 9 forward passed three CPU-reference comparisons and its negative/error checks, and compiled against official cuDNN 9.28.1 headers. Backward-data and backward-filter `ALGO_1` each passed two shapes against a CPU reference with max absolute error 0, also with official headers. The cases include batch/grouping, filter flip, beta-zero with NaN initial output, stride, padding, and dilation. A 1x1 FP32 convolution learned y = 3x on four samples. Training loss reached exact zero after 25 GPU weight updates in each of three runs. The host calculated the loss and output gradients. The Clang-generated host launch stub passed at 65 elements.

The cuDNN Backend C path was compiled against official cuDNN 9.28.1.4 headers and passed RTX 3080 hardware checks: a shuffled convolution → broadcast bias ADD → ReLU graph matched its CPU reference for 90 outputs through heuristic A and explicit engine index 0. Standalone backward-data (32 outputs) and backward-filter (54 outputs) graphs matched CPU references. Matmul checks covered standalone rank 2 (4 outputs), rank 3 with batch broadcast, transposed/pitched inputs and pitched output (8 outputs), rank 3 with interleaved output batches (12 outputs), and rank 4 with two broadcast batch axes followed by bias and ReLU (24 outputs, 11 zero). Negative checks rejected shape and compute-type mismatches, nonzero padding, undersized spans, input/output aliasing, arithmetic overflow, invalid pointer ranges, and colliding output batches before writes. Guards, virtual intermediates, workspaces, shuffled UIDs, and no-partial-write validation were also checked. NVIDIA cuDNN Frontend v1.33.0 clients executed both convolution+bias+ReLU (24 outputs) and batched matmul+bias+ReLU (18 outputs, 9 nonzero); the latter matched its independent FP32 CPU reference with max absolute error 0 and used 512 bytes of workspace. cuBLAS `GemmEx` supports the documented mixed input storage types with FP32 accumulation, and cuDNN matmul supports FP32 only; both paths reuse the shared macuda GEMM cubin. These are separate CPU-reference checks, not a cross-API accuracy test.

The Runtime header declares the CUDA 12.9 x86-64 `cudaDeviceProp` v2 layout (1032 bytes, 8-byte alignment); its ABI has compile-time size/offset assertions. On this RTX 3080, SM count is read from Vulkan `VK_NV_shader_sm_builtins` (68 SMs), and PCI bus-ID lookup roundtrips to device 0. If the Vulkan SM-count property is unavailable, the Driver attribute is unsupported and Runtime `multiProcessorCount` remains zero. Pitched allocation and 2D row-copy checks passed with row guards. The device reports live free/total memory through Vulkan `VK_EXT_memory_budget`; `cudaMemGetInfo` is unavailable on devices without that extension. Context push/pop, `cuDeviceGetUuid`, context IDs, GetDevice, duplicate/destroy handling were also exercised. The CUDA Graph replay test takes the bundled vector-add cubin as its argument. The compatibility matrix lists the supported nodes and operations.

The function-resource probe checked metadata-derived attributes on the RTX 3080 `sm_86` fixtures. The vector kernel reports 12 registers per thread, 380 constant bytes, zero static shared/local bytes, and a 1,024-thread maximum. A linked NVIDIA-compiled sine entry reports 44 registers, 500 constant bytes, a 40-byte per-thread stack footprint, and a 1,024-thread maximum. Numba's local-array probe reports 4,000 and 8,000 local bytes for int32 and float64 arrays of length 1,000. These values are cubin/backend evidence; native NVIDIA-driver parity has not been established for every image or attribute.

The llama.cpp b12921 CUDA backend builds for native x86_64 macOS with all 152 translation units selected by the sm_86 configuration. The original `llama-bench` enumerated the RTX 3080 as `CUDA0`. With a host adapter for the Vulkan allocation limit, `llama-completion` generated text with all 37 Qwen3-8B Q4_K_M layers offloaded. Hardware checks also cover FP32 SCALE, SOFT_MAX, fused RMS_NORM with weights, and single-token Q4_K matrix-vector multiplication. [Build and test the backend](../tests/ggml-graph/README.md) · [Numerical results and model status](SDK-API-VALIDATION.md#evidence-and-how-to-verify)

The asynchronous-memory suite passed pinned HtoD, DtoD, and DtoH around a real `vector_add` kernel, unaligned byte fills, ordering, pageable copies, bounds and guard checks, and freeing pinned memory while work was queued. An ABI test built against NVIDIA CUDA 12.9 headers verified 4,194,304 values and event ordering on the RTX 3080. The cuFFT suite passed FP32 C2C, R2C, and C2R against CPU references for odd and even lengths, batches, in-place padded real transforms, stream selection, interior pointers, and guards. A 65,536-point shifted-impulse transform passed an analytic phase comparison and inverse error bound. cuFFT was also built and run against NVIDIA CUDA 12.9 Runtime and cuFFT 11.4.1.4 headers. These checks cover the documented one-dimensional subset only.

## Package a relocatable SDK

Build first, then package the matching libraries, headers, examples, tests, and kernel fixtures:

```sh
make -C cuda
cuda/package-sdk.sh --output-dir ./dist
```

Package a tested renderer with `--renderer-build-dir <build_nvk.sh-output> --renderer-provenance <validation-report>`. Use `--renderer-source-dir <driver-checkout>` if the renderer was built from a separate Git checkout. The packager checks the recorded revision, source hashes and hardware test report. The extracted SDK includes that evidence under `renderer/`. To include the previously tested NullMoth 3.1 renderer instead, add `--renderer-archive /path/to/nullmoth-nvidia-3.1.tar.gz`. The packager checks the release archive and extracted library. The SDK still uses the locally installed kernel driver. [NullMoth 3.1 release](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.1)

The archive includes asynchronous-memory and cuFFT test programs, the FP32 FFT cubin and rebuild sources, `bin/clang_host_vector_add`, `bin/make_nvfatbin`, their source/header files, the official NVIDIA nvFatbin fixture, the Clang-generated `vector_add.clang.ptx`, and the cuDNN convolution and Softmax forward/backward cubins and tests. It also includes the optional `kernels/build-cu-app.sh` workflow. The SDK does not bundle LLVM or NVIDIA shared libraries.

The package script checks the fixed fixture hashes and PTX targets/entries, then validates staged Mach-O architectures, signatures, dylib dependencies, archive paths, and the SHA-256 manifest. It does not build the SDK or run GPU tests. Its dirty check covers SDK input paths; use `--allow-dirty` for a clearly labeled local snapshot when those inputs are modified. The extracted SDK uses relative library and kernel paths and still requires the installed NVK driver and a supported NVIDIA GPU.

### Publish a validated SDK round

From the full driver checkout, the maintainer deployment workflow calls `bash cuda/push-validated-sdk.sh "$commit" "$active_sdk"` after hardware regressions and post-activation checks succeed. The script checks the active package identity and checksums, then exports the committed CUDA sources and required dependencies to `GeekAudio/Hackintosh-cude` using the authenticated GitHub CLI. It requires the `hackintosh-cude` remote and verifies the resulting `main` revision. The `CUDA-Source-Commit` trailer records the validated source. An interrupted push can be retried with the same commit and SDK directory.

Edit `cuda/HACKINTOSH-CUDE.md` in the driver checkout to update the public repository's root README. For a documentation-only update, pass the descendant documentation commit as the optional third argument while retaining the validated SDK commit and active package directory.
