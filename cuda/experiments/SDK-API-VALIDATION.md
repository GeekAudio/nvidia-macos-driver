# CUDA Compatibility Status

[简体中文](SDK-API-VALIDATION.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

The public runtime supports local LLM inference. This document records SDK
development and API test coverage, including experimental training work.
See [inference compatibility](../INFERENCE-COMPATIBILITY.md) for release support.

This report describes the experimental SDK in this directory. It is a narrow CUDA-compatible interface backed by the project's NVK Vulkan driver; it is not the NVIDIA CUDA Toolkit or a complete implementation of its APIs and libraries.

The recorded hardware evidence is from an Intel x86-64 macOS 26.7.4 system with a GeForce RTX 3080 (`sm_86`). Other macOS releases, Apple Silicon, other GPU vendors, and other NVIDIA architectures have no result recorded here.

NVIDIA identifies CUDA 10.2 as the final CUDA Toolkit release with macOS as a CUDA target. NVIDIA also distributes Nsight Systems and Nsight Compute as macOS host applications for viewing reports and profiling supported remote targets. This SDK builds its host libraries with the macOS toolchain and runs CUDA device images through NVK. [CUDA 10.2 release notes](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/index.html) · [CUDA 13.4 macOS host tools](https://developer.nvidia.com/nvidia-cuda-toolkit-13_4_0-developer-tools-mac-hosts)

## Implemented interface

| Component | Current scope | Limits |
| --- | --- | --- |
| GPU and device images | NVK imports compatible CUDA ELF cubins through `VK_NVX_binary_import`. Checked-in fixtures target `sm_86`. | Only the RTX 3080 `sm_86` path is hardware-tested. This Vulkan extension is not ratified, and cubin compatibility is specific to the image, NVK build, and GPU. |
| CUDA Driver API (`libcuda_nvk.dylib`) | Device queries and UUID, one explicit context with supported scheduling flags plus the refcounted device primary context, current-context stack push/pop, `cuCtxGetId`, versioned Driver/Runtime lookup, ordinary context creation through three ABIs, both `cuStreamGetCtx` ABIs, metadata-backed `cuFuncGetAttribute`, module/function lookup, memory operations, and kernel launch using `kernelParams`. Explicit streams submit asynchronously; events track ordering and completion and can record GPU timestamps. The reported SM count comes from Vulkan `VK_NV_shader_sm_builtins` when available; PCI bus-ID lookup/roundtrip is supported. See [`cuda_subset.h`](../cuda_subset.h). | Host threads can share the primary context and issue Driver calls concurrently. They maintain separate current-context stacks and per-thread default streams. Stream, event, and context synchronization release Driver state while waiting for their GPU fence. One explicit context can coexist with the primary context. Function attributes require supported cubin metadata and device-limit evidence; unavailable fields return `CUDA_ERROR_NOT_SUPPORTED`. If Vulkan cannot establish the SM count, the Driver attribute is unsupported and Runtime `multiProcessorCount` remains zero. `cuCtxDestroy_v2` destroys explicit contexts; Primary context flags and release support the CUDA 7 and CUDA 11 ABIs. The CUDA 7 flags call rejects an active context, and the last CUDA 7 release destroys the context even when it is current. The CUDA 11 release keeps a current context active until it is cleared or switched away. All streams share one hardware queue. Pinned-host allocation supports default, portable and mapped flags with GPU aliases validated through the mapped-host regression. Write-combined mode remains outside the implemented surface. This is not the complete Driver API. |
| CUDA Runtime API (`libcudart_nvk.dylib`) | Basic device selection/query, device and pinned-host allocation/free, synchronous and asynchronous copies including 2D row copies, byte memset, synchronization, error queries, host launch stubs for registered prebuilt fatbins, `cudaLaunchKernelExC`, and `cudaFuncGetAttributes`. `cudaGetDeviceProperties_v2` uses the CUDA 12.9 x86-64 `cudaDeviceProp` ABI (1032 bytes, 8-byte alignment); selected fields are populated, including the Vulkan-reported SM count, and fields without an established value are zero. Selected `cudaDeviceGetAttribute` values, PCI bus-ID roundtrip, pointer classification, and CUDA Graph capture-state queries are available. `cudaMemGetInfo` queries live Vulkan heap budget/usage through `VK_EXT_memory_budget` on devices that expose the extension. | Lazy Runtime initialization retains and sets the primary context; its Runtime reference normally lasts for the process lifetime. The Runtime reuses the retained handle after `cuCtxSetCurrent(NULL)` and reacquires the primary context if an external release invalidates that handle. The entry-point resolver selects the two-argument `cuStreamGetCtx` ABI for requested CUDA API versions before 12.5 and the three-argument `cuStreamGetCtx_v2` ABI from 12.5 onward; green contexts are unsupported. `cudaLaunchKernelExC` accepts no attributes or `cudaLaunchAttributeIgnore`; other known launch attributes return `cudaErrorNotSupported`, and unknown IDs are invalid. Runtime function attributes aggregate metadata-backed Driver queries and may fail when a required field is unavailable. Explicit streams support kernels, device copies, byte fills, event recording, dependency waits and completion queries. Pageable HtoD uses backend staging; pageable DtoH completes before return. Pinned-host transfers are asynchronous. CUDA Graph captures kernels, supported asynchronous copies and fills, and dependencies recorded with CUDA events. `cudaMemGetInfo` is unavailable if the Vulkan memory-budget extension is missing. |
| PTX, fatbins and Clang | `cuModuleLoad` accepts cubin, fatbin and PTX files. `cuModuleLoadData` and `cuModuleLoadDataEx` accept raw fatbins and v1 compiler wrappers. The same wrapper works with Runtime registration. Supported entries include plain, raw-LZ4 and Zstandard sm_86 cubins and compatible 64-bit PTX. Module and Driver/Runtime library PTX loading forward debug and line-information flags to nvJitLink. The Driver linker, module loader and Driver/Runtime library loaders accept per-thread register limits for PTX inputs. The Driver linker can also generate debug information. CUDA 12.9 treats line information as a compiler option. | PTX JIT requires the sidecar `ptxjit` helper and a compatible x86-64 Linux `libnvJitLink.so.12`. Limits are 64 MiB PTX, 256 MiB output and 60 seconds. Original cubins retain their debug records. The NVK import view skips relocations for the non-loadable NVIDIA line table. RTX 3080 tests run JIT kernels with debug and line information through the Driver and Runtime. Debugger integration remains open. Fatbin LTO-IR and per-entry PTXAS options are outside this coverage. See [compiler support](../kernels/README.md). |
| CUDA C++ / NVRTC | A native Mach-O client passes CUDA C++ source, headers, options and name expressions to NVIDIA NVRTC 12.9.86. It can query compiler architectures and retrieve PTX, CUBIN or device LTO IR, including through the deprecated NVVM getters. | Requires the matching NVIDIA compiler and builtins in the user cache. The compiler advertises 19 target architectures. Hardware execution has been tested on sm_86. The SDK exposes OptiX IR and PCH heap queries. Explicit PCH artifact creation and reuse are verified within one process. Flow callbacks and in-flight cancellation are supported. Vendor PCH lifecycle parity beyond the tested reuse remains open. |
| Device linking / nvJitLink | A macOS client uses the CUDA 12.9 nvJitLink ABI to link separately compiled inputs. The original NVIDIA x86-64 linker performs device link-time optimization. Its output cubin is loadable through the CUDA Driver API. | Requires the NVIDIA 12.9.86 linker in the user cache. Other header-version ABIs and input formats need separate coverage. |
| NVVM and Numba | The Mach-O NVVM API accepts eager and lazy IR modules, verifies them, and returns PTX and diagnostics through the public C ABI. Numba 0.59.1 uses this path to compile `@cuda.jit` device code on demand. | Select Darwin LLVM 21 with NVPTX or NVIDIA's original Linux x86-64 libNVVM 12.9.86 through the isolated ELF worker. Both compiled a Python kernel for the RTX 3080. Both accept external NVIDIA libdevice. Python source execution also requires external nvJitLink. CUDA C++ compilation uses the separate NVRTC library. Other Python frameworks require individual validation. |
| cuBLAS-compatible library (`libcublas_nvk.dylib`) | `cublasSgemm_v2`, `cublasGemmEx`, `cublasSgemmStridedBatched`, and `cublasGemmStridedBatchedEx` use the shared GEMM kernels. `GemmEx` accepts FP32, FP16, or BF16 input storage with `CUBLAS_COMPUTE_32F`, host scalars, and the default algorithm; output storage combinations are limited. `cublasStrsmBatched` supports FP32 left/right, upper/lower, N/T/C, unit/non-unit solves with GPU-resident pointer arrays. | This is a small cuBLAS subset. Other routines, compute modes, algorithms, pointer modes, and general library compatibility are not implemented. |
| cuBLASLt-compatible library (`libcublasLt_nvk.dylib`) | 16 exported cuBLASLt entry points for handles, matrix layouts, matmul descriptors/preferences, one heuristic candidate, and matrix multiplication. The GEMM path uses a dedicated `sm_86` image. | A/B must share FP32, FP16, or BF16 type; C/D must share a type that matches A/B or is FP32. It supports FP32 compute/scale, row/column-major 2D layouts, transpose, strided batches and documented broadcasting, default, bias, ReLU, GELU and their bias epilogues, host scalar mode, and one zero-workspace algorithm. Other compute/scale modes, types, epilogues, pointer modes, batch modes, preferences, and algorithms are unsupported. |
| cuDNN-compatible library (`libcudnn_nvk.dylib`) | Legacy cuDNN 9 C subset for FP32/FP16/BF16 convolution forward, backward-data, backward-filter and backward-bias, with v7 algorithm queries and timed Find and FindEx; FP32/FP16/BF16 Softmax forward/backward; FP32/FP16/BF16 rank-4 and rank-5 activations for the six implemented modes, FP32/FP16/BF16 2D and 3D pooling forward/backward, and rank-4/rank-5 FP32/FP16/BF16 batch normalization inference, training, backward, and BatchNorm Ex with `CUDNN_BATCHNORM_OPS_BN`. A limited Backend C graph path supports convolution, matmul, pointwise ADD, SUB, MUL, DIV, EXP, LOG, ABS, NEG, IDENTITY, SQRT, RSQRT, RECIPROCAL, MIN, MAX and ReLU, 2D and 3D resample pooling, batch normalization inference and training forward/backward, LayerNorm and RMSNorm forward and backward, and unified SDPA forward and backward. Convolution uses rank-4 or rank-5 data with positive nonoverlapping strides and packed OIHW/OHWI or OIDHW/ODHWI filters. Legacy descriptors use symmetric padding. Backend plans support distinct pre/post padding and infer groups from tensor shapes. Matmul supports FP32, FP16 or BF16 storage with matching input types, FP32 compute and matching or FP32 output. It supports ranks 2–4, row- or column-major final matrix axes with positive nonoverlapping strides and optional pitch, and broadcast leading batch axes. Pointwise supports rank-3 through rank-5 outputs with nonoverlapping strides, broadcast inputs and independent FP32, FP16 or BF16 storage. Binary pointwise operations accept FP32 host scalars. Backend ADD, MIN, and MAX reductions accept FP32, FP16, and BF16 input with FP32 compute and output. Virtual reduction outputs use graph workspace. Heuristic A/INSTANT and engine index 0 produce plans with virtual intermediates, aligned workspace, and variant packs. | Backend C hardware checks covered a shuffled conv+bias+ReLU graph (90 outputs), standalone backward-data (32), backward-filter (54), rank-2 matmul (4), rank-3 broadcast/transposed/pitched matmul (8), rank-3 interleaved output batches (12), and rank-4 two-axis broadcast matmul+bias+ReLU (24). Mismatched shapes/types, nonzero matmul padding, undersized spans, aliasing, pointer-range errors, and colliding output batches were rejected. Legacy activation passed the RTX 3080 ReLU forward/backward tests for NCHW/NHWC rank-4 layouts and all six mode forward/backward tests for NCDHW rank-5 tensors in FP32, FP16 and BF16, including alpha/beta accumulation and storage-specific CPU-reference checks. Sigmoid, tanh, clipped ReLU, ELU and Swish passed the rank-4 forward and gradient cases below. For IDENTITY, cuDNN defines the fused convolution path described below. Matmul uses FP32 compute with the documented layouts and zero padding; dynamic shapes, run-only intermediates, other engine indices, and the full cuDNN training ecosystem are not implemented or established. |
| cuFFT-compatible library (`libcufft_nvk.dylib`) | FP32/FP64 `cufftPlan1d`, `cufftPlan2d`, `cufftSetStream`, `cufftDestroy`, `cufftGetVersion`, and `cufftGetProperty` for the pinned cuFFT 11.4.1 ABI, and the C2C/R2C/C2R and Z2Z/D2Z/Z2D execution APIs. Supports contiguous batches, in-place and out-of-place transforms, radix-2 lengths, and direct DFT for non-power-of-two lengths through 512. | Tested lengths include 1, 7, 15, 16, 511, and 65,536. Radix-2 plan sizes are bounded by device allocation, grid, and 32-bit kernel indexing limits. The FP64 RTX 3080 tests cover lengths 7, 8 and 16 and both in-place and out-of-place storage. Rank-1 PlanMany and MakePlanMany also use out-of-place strided batched layouts. Rank-2 complex and real transforms accept packed batches in PlanMany, MakePlanMany and Plan2d. The RTX 3080 tests cover odd and even axes, both precisions, and in-place FP32 real transforms with padded rows. Packed rank-3 C2C, Z2Z, and in-place and out-of-place FP32 and FP64 real transforms support caller workspace and CUDA Graph replay. Rank-2 and rank-3 C2C and Z2Z also support positive strides and embedded batches. Arbitrary real-transform strides and non-power-of-two axes above 512 remain open. [Version metadata test](../tests/cufft_library_metadata.c) · [FP64 test](../tests/fft_double.c) · [PlanMany test](../tests/fft_plan_many.c) |
| cuSOLVER-compatible library (`libcusolver_nvk.dylib`) | RTX 3080 tests cover real and complex Cholesky, LU, QR, symmetric and Hermitian eigenpairs, legacy S/D/C/Z `gesvd`, and strided-batched `gesvda`. | Legacy `gesvd` supports `0 <= n <= m`, `m <= 32`, and `n <= 16`. Its Jacobi non-convergence diagnostics report Gram residuals in `rwork`. Batched Cholesky solve handles one right-hand side per matrix. |
| cuSPARSE-compatible library (`libcusparse_nvk.dylib`) | Generic FP32 and FP64 CSR and CSC SpMV and SpMM. Each index array can use signed 32- or 64-bit storage. Supports zero- and one-based indices, host and device scalars, transpose (including real conjugate-transpose), and zero external workspace. SpMM accepts dense row- and column-major operands with optional padding, strided CSR and dense batches, and singleton input broadcast. Staged SpGEMM multiplies real FP32/FP64 CSR inputs into CSR output with caller-provided workspaces. | Native macOS clients built against NVIDIA cuSPARSE 12.5.10.65 and CUDA 12.9 headers. RTX 3080 tests cover numeric results, output guards, rejected short or overlapping outputs, and event-ordered device scalars. Scatter uses atomics and permits floating-point order variation. |

### CUDA application paths exercised on GA102

| Application use | Hardware evidence and limits |
| --- | --- |
| Pitched images and host transfers | `cudaMallocPitch`, `cuMemAllocPitch_v2`, and byte-oriented 2D copies passed guards for row padding and interior pointers. Registered pageable memory is page-locked and transferred through staging. Host allocations backed by mapped Vulkan buffers expose a GPU address and passed a 257-element kernel with guards. |
| Stream and device selection | The legacy and per-thread default stream handles work alongside explicit streams and events within the supported context owner thread. PCI device lookup roundtripped to the RTX 3080 and the Vulkan shader-SM query reported 68 SMs. The single-device Runtime reports its peer, managed-memory and cooperative-launch capability limits. |
| cuBLAS handles and batched routines | Handle math mode and aligned user workspace passed public API tests. `cublasGemmBatchedEx` takes GPU-resident pointer arrays. Three noncontiguous matrices per call passed FP32, FP16 and BF16 checks with output padding and a cross-stream event. `cublasSgemmBatched` passed the typed FP32 path. `cublasStrsmBatched` passed all left/right × upper/lower × N/T/C × unit/non-unit combinations over three batches, with leading-dimension and batch-gap guards intact. |
| Kernel resources and occupancy | On the RTX 3080, a loaded ggml convolution kernel using 164 registers per thread reported a 384-thread CTA limit. Occupancy tests compared 93 combinations against the CUDA 12.9 header calculator with the queried function resources. This verifies calculated residency limits. |
| CUDA C++ compilation | The SDK compiler wrapper uses the Darwin front end for host and device declarations, LLVM's NVPTX backend for PTX, and NVIDIA nvJitLink and nvFatbin for the sm_86 image. Every registered host kernel name is checked against the PTX entries and linked cubin before the Mach-O object is written. Tests distinguish `long` and `long long` overloads. Separate device linking across translation units remains unsupported by this wrapper. |

### cuFFT Xt and caller-allocated work areas

Single-device `cufftXtMakePlanMany` and `cufftXtExec` use the existing
FP32/FP64 complex and real FFT kernels. `cufftSetAutoAllocation(plan, 0)`
before planning lets the caller allocate the required work area reported
by planning or `cufftGetSize`. `cufftSetWorkArea` validates alignment and
the available device range and binds the buffer without synchronizing the
stream. Keep the plan and every buffer used by captured transforms alive
through graph execution. When replacing SDK-owned scratch, the plan retains
the old allocation until destruction so already captured kernels keep their
addresses. FP16/BF16 Xt execution and multiple GPUs remain open.

RTX 3080 checks compiled with CUDA 12.9 headers cover caller allocation,
FP32 complex and real transforms, FP64 complex transforms, rebinding during
graph capture, and invalid work areas. A packed 3×5 rank-2 Xt case verifies
both batches against a CPU DFT. [Work-area regression](../tests/fft_xt_workarea.c) · [PlanMany regression](../tests/fft_plan_many.c)

Two host threads on the same primary context ran independent FP32 complex
transforms and matched 48 RTX results against a CPU DFT. The host regression
exercises concurrent plan creation and disposal across six logical contexts.

`cufftMakePlanMany64`, `cufftGetSizeMany64` and `cufftGetSizeMany` use the
rank-1 strided and rank-2 and rank-3 packed or embedded complex planning paths. The workspace
queries leave the caller's plan unchanged. Geometry beyond the
implementation's signed 32-bit range is rejected before narrowing.
RTX 3080 tests compare both workspace queries, set a caller-owned work
area with a guard, and verify batched FP32 C2C transforms in both layouts
against a CPU DFT. [Planning and query test](../tests/cufft_plan_many64_gpu.c)

Rank-2 and rank-3 complex plans gather pitched or interleaved input into
dense device workspace and scatter results while preserving output holes.
Output batches with the same offset modulo the element stride require
disjoint address spans. The RTX 3080 regression checks FP32 and FP64,
in-place and out-of-place execution, and replay with changed inputs.
[Embedded layout regression](../tests/cufft_embedded_complex_gpu.c)

Packed rank-3 C2C, R2C, C2R, Z2Z, D2Z and Z2D support `cufftPlan3d`,
`cufftMakePlan3d`, the size queries, and `cufftXtMakePlanMany`. They use
three one-dimensional passes and device-side axis permutations. In-place
real transforms use `2 * (nz / 2 + 1)` real scalars per row with the same
buffer holding `nz / 2 + 1` complex bins per row. Use the default layout
or matching explicit padded embeddings with unit strides. The explicit
padded layout also works with separate input and output buffers. C2R and
Z2D reconstruct the negative-frequency half using Hermitian symmetry
across all three axes.
`cufftEstimate1d`, `cufftEstimate2d`, `cufftEstimate3d`, and `cufftEstimateMany`
report workspace for the SDK's supported geometry without initializing the
GPU. The CPU fixture covers packed layouts, rank-1 strides, default embeddings,
and overflow. [Estimator regression](../tests/cufft_estimate_cpu.c)
The RTX 3080 regressions compare packed transforms to CPU DFT references,
check caller workspace guards, and replay plans created by the dedicated and
Xt APIs through CUDA Graph. Real transforms cover 2×3×4 and 2×3×5 geometry.
[FP32 rank-3 regression](../tests/cufft_plan3d_c2c_gpu.c) ·
[FP64 rank-3 regression](../tests/cufft_plan3d_z2z_gpu.c) ·
[FP32 rank-3 real regression](../tests/cufft_plan3d_real_gpu.c) ·
[FP64 rank-3 real regression](../tests/cufft_plan3d_real64_gpu.c) ·
[Padded rank-3 real regression](../tests/cufft_plan3d_padded_gpu.c) ·
[cuFFT 12.9 API](https://docs.nvidia.com/cuda/archive/12.9.2/cufft/index.html#cufftplan3d)

### cuBLASLt exported calls and GEMM limits

The 16 exported functions are `cublasLtCreate`, `cublasLtDestroy`, `cublasLtMatrixLayoutCreate`, `cublasLtMatrixLayoutDestroy`, `cublasLtMatrixLayoutSetAttribute`, `cublasLtMatrixLayoutGetAttribute`, `cublasLtMatmulDescCreate`, `cublasLtMatmulDescDestroy`, `cublasLtMatmulDescSetAttribute`, `cublasLtMatmulDescGetAttribute`, `cublasLtMatmulPreferenceCreate`, `cublasLtMatmulPreferenceDestroy`, `cublasLtMatmulPreferenceSetAttribute`, `cublasLtMatmulPreferenceGetAttribute`, `cublasLtMatmulAlgoGetHeuristic`, and `cublasLtMatmul`. They cover object lifecycle and metadata, one heuristic result, and one GEMM implementation; they do not imply the rest of the cuBLASLt API is present.

The GEMM path accepts 2D row-major or column-major layouts with leading dimensions and strided batches. A and B must have the same FP32, FP16, or BF16 type. C and D must share an output type that is either the input type or FP32. Compute and scale are FP32; alpha and beta are host scalars. N/T/C transpose operations are supported for real data, with all four layouts required to use the same order when C (conjugate transpose) is requested. A or B can broadcast from a single batch or zero batch stride, and C may use zero batch stride. C and D dimensions, order, and batch count must match; an omitted C descriptor uses D's descriptor. Out-of-place C and D may have different leading dimensions; in-place C/D requires the same descriptor handle. Output batches must not overlap. The default, bias, ReLU, GELU and their bias epilogues use host alpha and beta and a heuristic-selected zero-workspace algorithm. Bias epilogues accept a vector of D rows, optional batch stride, and FP32, FP16 or BF16 bias storage. RTX 3080 tests cover FP32 GELU and mixed-storage GELU_BIAS, row- and column-major layouts, batch broadcasting, scaling and padding. [Hardware test](../tests/cublaslt_matmul.c) Complex arithmetic, mixed A/B input types, pointer-array/planar batches, other epilogues, device scalar pointers, unsupported preference modes, and other algorithms are rejected or unavailable.

The headers in `include/` declare the implemented source-compatible subsets; they do not represent full NVIDIA SDK headers. The cuDNN legacy and Backend C declarations use ABI values from official cuDNN 9.28.1 headers. The tested operation graph is a cuDNN descriptor DAG compiled into a cuDNN execution plan. CUDA Graph capture and replay can record library calls that use supported asynchronous operations. NVIDIA cuDNN Frontend v1.33.0 C++ clients exercised FP32 convolution+bias+ReLU and batched matmul+bias+ReLU through heuristic plans. The matmul client matched all 18 outputs (9 nonzero) with max absolute error 0 and used 512 bytes of workspace. Other Frontend graphs require separate validation.

### CUDA C++ runtime compilation

The SDK exports all 26 NVRTC C symbols audited against NVIDIA NVRTC 12.9.86. They cover program lifecycle, version/error text, supported-architecture queries, compilation, PTX, CUBIN, LTO IR, logs, C++ name expressions, OptiX IR, PCH and compilation callbacks. A native C client built with the NVIDIA headers compiled independent programs in parallel with an in-memory template header and a compile-time definition. The generated PTX, direct CUBIN and recompiled PTX each produced all 259 expected integers on the RTX 3080. Both guard words survived each non-default-stream launch. Invalid CUDA C++ and an unknown option returned the NVIDIA error codes (6 and 5) and diagnostics. Unmodified Numba 0.59.1 also compiled CUDA C++ with its usual include paths and relocatable-device-code option. Execution on an explicit stream matched all 257 FP32 values and both guard words.

NVIDIA emits some instantiated kernel entries with weak ELF binding. After device linking, the SDK exposes a defined, default-visible weak CUDA entry to the NVK importer on its private copy of the final sm_86 image. Input images, device code and device linker resolution retain their original contents or behavior.

### Linux ELF compiler workers

The loader resolves a general-dynamic TLS import against the defining ELF
image. The CPU checks verify independent storage across two threads, then
reject an unresolved TLS import before publishing a module ID. Linux
pthread attribute checks verify memory guards and thread-exit destructors.

The isolated NVIDIA NVRTC, nvJitLink and libNVVM workers passed compile,
link and GPU execution checks on RTX 3080. Unmodified Numba 0.59.1 also
passed CUDA C++ compilation through NVRTC and mixed-type and libdevice
kernels through NVIDIA libNVVM. The original cuDNN 9.28.1 ELF passed its
LRN descriptor lifecycle on the CPU. Original CUDA Runtime device enumeration
and original cuDNN GPU execution have no passing result.

### Stream host functions

Driver and Runtime host functions wait for prior GPU work and run on a host
worker. Later work on the current Vulkan queue waits for callback completion.
The RTX 3080 fixture checked a pinned GPU readback before the callback, an
uncompleted event while the callback was blocked, and another GPU result after
it returned. It also covered versioned per-thread lookup and stream destruction.
IPC event capability is reported as unavailable and event handle import and
export return `NOT_SUPPORTED`.
Kernels enqueued on the legacy default stream return after submission. On the
RTX 3080, launches using both the null stream and `CU_STREAM_LEGACY` returned
while an earlier host function was pending. The completion event remained
pending until the callback released the stream. Each run matched 17 vector
results and preserved its output guard.

[Hardware test](../tests/cuda_host_function.c) · [CUDA synchronization behavior](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/api-sync-behavior.html)

### CUDA Graph host nodes

Driver and Runtime graphs support explicit host nodes and capture of
`cudaLaunchHostFunc`. Replay enqueues the callback on the context's
host-function queue after its graph dependencies and associates completion
with the launch stream. Source edits, clones and
executable parameter updates keep their own callback and data. Queued work
uses the parameters captured at submission.

The RTX 3080 fixture checks that capture defers execution. At replay the
callback sees an earlier GPU readback into pinned memory, and a later GPU
transfer reads the bytes written by the callback. Each launch calls it once.
The fixture also checks node parameters and graph snapshots through the
Driver and Runtime entry points.
[GPU regression](../tests/cuda_graph_host_nodes_gpu.c) ·
[CUDA 12.9 graph API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__GRAPH.html)

### Host-thread device discovery

A process can initialize CUDA from any host thread. The Driver publishes
physical device metadata independently of the lifetime of its logical
Vulkan context. Driver and Runtime device enumeration, architecture,
UUID, PCI identity and allocation limits do not bind a context to the
calling thread. An unbound thread receives a null handle from
`cuCtxGetCurrent`.

On the RTX 3080, a worker initialized CUDA and exited. The main thread
then allocated device memory and verified a GPU write. Four other
threads continued reading the same device properties while the main
thread reset and recreated the primary context three times and verified
GPU readback after each reset.
[Hardware test](../tests/cuda_device_discovery_threads.c) ·
[NVIDIA context API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__CTX.html)

### Shared primary context and per-thread capture

Host threads can bind the device primary context, exchange CUDA streams and
events within it, and issue GPU operations against their shared allocations.
Explicit context, stream and event synchronization snapshots submitted work
and releases the Driver mutex during the fence wait. Existing synchronous
copies and resource reclamation use the ordered Vulkan queue.

The RTX 3080 verified a cross-thread event wait while another thread created
and destroyed an event. Two concurrent per-thread default stream captures
produced distinct graphs and replayed 128 expected bytes. A thread-local
capture could only be ended by its initiating thread, while a relaxed capture
on an explicit stream was handed to another thread.

[Hardware tests](../tests/cuda_host_function.c) · [Capture test](../tests/cuda_multihost_graph.c) · [NVIDIA stream API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__STREAM.html)

### Companion libraries on multiple host threads

cuDNN, cuFFT, cuSOLVER, cuSPARSE, cuBLAS and cuBLASLt support separate handles
or plans on threads sharing the primary context. A cuDNN-populated CUDA Graph keeps
its retained execution plan through a Driver graph clone on another host
thread, including after release of the plan's client handle. Two cuSPARSE
host threads ran 14 CSR and CSC SpMV cases with CPU reference checks.
Two cuBLASLt workers completed the CUDA GEMM and descriptor regression.
Classic cuBLAS also accepts a shared handle when the handle's CUDA context
is current on each thread. The RTX 3080 test used a common explicit stream
and matched eight guarded SGEMM values across two host threads. Applications
that share a handle coordinate changes to its stream, workspace and math mode.

[cuDNN graph regression](../tests/cudnn_graph_cuda.c) · [cuSPARSE SpMV regression](../tests/cusparse_spmv.c) · [Shared cuBLAS regression](../tests/library_streams.c) · [NVIDIA cuBLAS thread safety](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#thread-safety)

### Runtime primary context selection

`cudaInitDevice` initializes the device primary context and preserves the calling
thread's current context. It applies device flags when `cudaInitDeviceFlagsAreValid`
is set. `cudaSetDevice` binds the primary context with `cuCtxSetCurrent`, including
when an explicit Driver context was current. Other Runtime operations continue
to use a current explicit context under the same interop rules.

[Runtime flags and GPU readback test](../tests/device_flags.c) · [NVIDIA Driver and Runtime interop](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__DRIVER.html)

### Device reset and context lifetimes

The Driver exports both `cuDevicePrimaryCtxReset` and
`cuDevicePrimaryCtxReset_v2`, including versioned entry-point lookup. A
primary reset waits for queued device work and retires the old primary
context ID and its resources. Retain references remain releasable, and
explicit Driver contexts keep their resources.

Destroying an explicit context pops the caller's current entry when it
matches and preserves the opaque context handle on other threads. Operations
that use that destroyed current context report Driver or Runtime error 709.
A peer can pop the handle and resume GPU work through the previous context.
The hardware test checks both public error paths and memory readback before
and after recovery using NVIDIA's CUDA 12.9 headers.
[Context lifetime test](../tests/cuda_device_discovery_threads.c) · [NVIDIA context API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__CTX.html)

`cudaDeviceReset` and its deprecated alias `cudaThreadExit` reinitialize
the Runtime on the next operation that needs a device context. The primary context's regular
allocations, pinned host resources, streams, events, graphs and loaded
modules are reclaimed. Live stream-ordered allocations from default or
explicit memory pools survive Runtime reset and require an explicit free.
When an explicit Driver context is current, Runtime reset unloads its
Runtime-loaded kernel modules and clears Runtime launch state. The
context and its Driver objects stay live. Registered fatbin metadata
survives and supplies kernel images after reinitialization.

On the RTX 3080, clients built against the NVIDIA CUDA 12.9 headers verified
both Driver reset ABIs, deferred primary retain release, ordinary allocation
cleanup, and survival of default and custom pool allocations through Runtime
reset. The registered-kernel test reloaded the same fatbin entry after reset
and checked 259 GPU results and output guards. The original NVIDIA typed and
X LU samples completed their Runtime reset calls.

[Reset test](../tests/device_reset.c) · [NVIDIA Runtime reset](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__DEVICE.html#cudaDeviceReset) · [NVIDIA primary context reset](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__PRIMARY__CTX.html#cuDevicePrimaryCtxReset)

### Context Local Storage and profiler control

The Driver exposes the CUDART Context Local Storage v0301 table through
`cuGetExportTable`. Storage is scoped to a context. The RTX 3080 test
verified lookup during callback reentry and destruction during primary
context reset. Other private export tables require individual support.
[Host test](../tests/context_local_storage_cpu.c)

`cuProfilerStart`, `cuProfilerStop`, `cudaProfilerStart` and
`cudaProfilerStop` expose the profiler control ABI. On RTX 3080 the test
verified Driver context validation, versioned lookup and repeated calls
through both interfaces with no attached profiler.
[Profiler test](../tests/cuda_profiler_control.c)

### CUPTI launch activities

`libcupti_nvk.dylib` exposes a CUPTI 12.9 Activity subset with caller-owned
buffers, record iteration, flushing, and process-wide dropped-record counts.
Driver and Runtime kernel launch records carry a correlation ID. Context-scoped
concurrent kernel tracing emits Kernel9 records with the same ID and Vulkan
device timestamps mapped onto the host monotonic clock. Queue, submission and
completion times are reported as unknown.

Register callbacks, enable the Driver and Runtime activity kinds, and enable
concurrent kernels for a live CUDA context through `cuptiActivityEnableContext`.
Synchronize the launched work and flush before disabling activities. Global
concurrent-kernel activation and additional activity kinds require further support.
The RTX 3080 fixture checks ordinary Runtime launches, per-thread default-stream
Runtime launches, and direct Driver launches through the PTDS entry point.
It verifies correlation, matching CUDA results and guards, zero dropped records,
and cessation of collection after disable. Callback subscriptions, metrics and
profiler integrations outside this launch subset require separate qualification.
[RTX regression](../tests/cupti_runtime_driver_join_gpu.c) ·
[CUPTI 12.9 Activity API](https://docs.nvidia.com/cupti/12.9/api/group__CUPTI__ACTIVITY__API.html)

### CUDA stream identity

`cuStreamGetId`, `cudaStreamGetId`, `cuStreamGetDevice` and
`cudaStreamGetDevice` identify the stream and its device. Driver and Runtime
share IDs. Explicit streams keep their ID for their lifetime. The legacy
stream has an ID per context, and per-thread default streams have an ID per
host-thread/context pair. The RTX 3080 test covers both default-stream
compilation modes, context push/pop, stream recreation, device zero, and
the CUDA 12.0 and 12.8 resolver boundaries.
[Stream test](../tests/stream_metadata_identity_gpu.c)

### CUDA Graph capture and replay

The Driver and Runtime stream capture APIs can add or replace the pending
dependencies of a capturing stream. A replacement can clear the frontier.
A branch explicitly removed from the origin stream's dependency set can
remain detached at end of capture. Work queued later on that branch still
needs to join the capture.
The versioned APIs carry supported edge annotations through capture and query,
including captured event dependencies. Executable graphs require ordinary
full-serialization edges. Programmatic dependencies do not count as a
branch join. The RTX 3080 fixture replays the resulting DAG and
checks rejection of an unjoined branch with newer work.
[Stream capture regression](../tests/cuda_graph.c) ·
[CUDA 12.9 Driver streams](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__STREAM.html)

The Driver and Runtime share graph handles. An explicit or per-thread stream
can capture cubin kernels, typed device fills, device copies and asynchronous copies
to or from SDK-allocated pinned host buffers. Captured standard events carry
dependencies for forks and joins. Graph inspection reports node types,
dependencies, edge annotations, and nodes with no incoming edges. The Driver
and Runtime root queries reflect dependency removal and restoration, and
support count-only and bounded array queries.
[Root and fill regression](../tests/cuda_graph_memset_nodes.c)

Capture can append kernels and fills to an existing graph using Driver or
Runtime `StreamBeginCaptureToGraph`. The supplied dependencies are used as
the initial capture frontier. The RTX 3080 regression checks repeated capture,
the returned graph handle, and execution after destroying the source graph.
[Capture-to-graph regression](../tests/stream_capture_to_graph_rtx.c)

Driver `cuGraphAddKernelNode` and `_v2` and Runtime `cudaGraphAddKernelNode`
accept `kernelParams` arrays or packed `extra` buffers. The Driver and Runtime
executable setters also accept both formats. Node creation and updates copy
the argument bytes using the cubin parameter metadata. Direct `cuLaunchKernel`
can launch or capture from a packed buffer. The RTX 3080 test checks the
buffer extent, chains Driver and Runtime library kernels, and verifies guarded
results after changing the caller's argument storage.
[Kernel-node regression](../tests/cuda_graph_exec_kernel_params.c)

Driver `cuGraphKernelNodeGetParams` and `cuGraphKernelNodeSetParams` support
the original and v2 ABIs. The getter returns node-owned arguments in the
most recently supplied form. The setter copies the arguments and updates
the source graph. Instantiated executables retain their snapshots. Updates
during active stream capture remain open.
[Driver source-node regression](../tests/cuda_graph_kernel_node_params_gpu.c)

Runtime `cudaGraphKernelNodeGetParams` and `cudaGraphKernelNodeSetParams`
preserve registered host function and `cudaKernel_t` tokens, along with
pointer-array and packed arguments. Runtime-created or captured nodes
retain their function tokens through cloning and source edits. The RTX
3080 test uses a registered host stub and a library kernel, then checks
CPU-expected values after cloning, modifying, capturing and replaying.
Keep the originating Runtime registration or library alive while using
the node.
[Runtime source-node regression](../tests/cuda_graph_kernel_node_params_runtime_gpu.cpp)

Kernel node queries report
the supported cluster, cooperative launch and priority attributes. The Driver
and Runtime clone the supported graph topologies and resolve nodes by
their immediate source graph. The RTX 3080 checks cover distinct handles,
copied dependencies and kernel arguments, multi-generation mappings, and
replay after destroying the source. Graphs with allocation or free nodes
are rejected by clone.
[Graph clone regression](../tests/cuda_graph_clone.c)

Driver and Runtime child nodes embed a deep copy of their input graph.
Instantiation snapshots nested nodes and dependencies, and an executable
retains the work needed to replay after the source graphs are destroyed.
The RTX 3080 regression runs two dependent vector additions across child
boundaries and checks nested clone mapping and ownership. Embedded graphs
exclude allocation and free nodes.
[Child graph regression](../tests/cuda_graph_child.c)

Graph node deletion removes the incident edges and preserves executions
instantiated before the edit. Node deletion is available on graphs without
allocation or free nodes. Executable child parameter replacement accepts the
same node order, types and edges. It keeps previous snapshots until the
executable is destroyed. The RTX 3080 regression verifies that two launches
queued around a replacement write different expected bytes, even when the
source graph is edited and destroyed. Whole-executable update with child
nodes remains open.
[Graph mutation regression](../tests/cuda_graph_mutation.c) · [CUDA 12.9 Runtime Graph APIs](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html)

The generic Driver and Runtime node setters can replace a source child
graph under clone ownership. Previously instantiated executables retain
their snapshots. The RTX 3080 test checks nested launch output before and
after re-instantiation and the handling of reserved parameter bytes.
[Source child node update test](../tests/cuda_graph_node_set_params.c)

The versioned Driver kernel parameter setters and the Runtime setter update
future launches of an executable graph. They accept a different kernel in
the same CUDA context and copy parameters according to its cubin signature.
RTX 3080 tests built with official headers cover replacing a function with
a different parameter count and sizes, cross-context rejection, already
queued launches, caller-side parameter changes and source-graph independence.
Parameter arrays use `kernelParams`. Dynamic parallelism remains open.
[Executable kernel parameter test](../tests/cuda_graph_exec_kernel_params.c)

Driver and Runtime graph APIs create and query 8-bit, 16-bit, and 32-bit
memset nodes and update their source or executable parameters. Edits apply
to subsequent launches and preserve snapshots already queued for execution.
An executable can switch destinations within the same allocation kind.
One-dimensional nodes can change width and element size. Two-dimensional
updates preserve width, height, pitch, and element size. The RTX 3080 fixture
checks typed fills, row padding, destination changes, and argument rejection.
[Graph memset regression](../tests/cuda_graph_memset_nodes.c)

The Driver and Runtime also expose explicit record and wait nodes and capture them
through the external event flags on a capturing stream. A record node
refreshes the event's timestamp on each replay. A wait node uses the latest
record submission on the shared device queue, including events from the other
CUDA context on that device. Graph-node and executable-node event setters
update their own snapshots for future launches. Keep events referenced by
nodes alive for launches that use them.
The RTX 3080 regression removes an earlier source node, then updates the
remaining record or wait node in the executable. It verifies that the source
node retains its event and the queued cross-stream dependency survives removal
of the original event.
[Executable event setter regression](../tests/cuda_graph_exec_event_setters.c)

Driver and Runtime graph executables support enabling or disabling kernel,
memset and memcpy nodes. Disabled nodes are skipped while their dependencies
remain in the execution order; each executable keeps independent flags,
instantiation starts enabled, and a compatible whole-graph update preserves
the current flags. This subset accepts node handles from the graph used for
instantiation and rejects removed nodes and unsupported node types. The
focused fixture also checks that clones start enabled and the Driver and
Runtime declarations match their public ABI.
[Executable node enable regression](../tests/cuda_graph_node_enabled.c) ·
[CUDA 12.9 Runtime Graph APIs](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-runtime-api/group__CUDART__GRAPH.html)
The focused fixture passed on RTX 3080.

The CUDA 11.3 Driver and Runtime user-object APIs support shared references,
ownership transfer to graphs and asynchronous destruction. Graph clones,
executable snapshots and queued launches retain the references they use.
The RTX 3080 test replayed a captured fill after destroying its source and
clone, verified the output and observed exactly one destructor call after
destroying the executable.
[Graph user-object host test](../tests/cuda_graph_user_object_host.c) ·
[CUDA 11.3 ABI test](../tests/cuda_user_object_abi.c)

Instantiation with flags zero
retains captured kernel arguments independently of the graph handle. Replay
validates copy and fill ranges and kernel handles before submitting the graph
in topological order to the shared GPU queue. Compatible updates replace the
snapshots used for future launches. A failed update preserves the executable.
Keep device buffers used by kernels and their modules alive through execution.

On the RTX 3080, a client built against the official CUDA 12.9 headers
captured a seven-node DAG with seven edges across two streams. Capture left
the destination untouched. Two replays tested 258 integer results and guard
words, including changed pinned input data and captured by-value arguments.
Additional checks covered invalidation, an unjoined stream, a freed copy
destination, executable update and the per-thread Driver lookup ABI. Graph
event tests timed two replays, verified results and guards across a producer
stream and a consumer graph, and checked independent graph and executable
event updates. Destroyed events were rejected before any node was submitted.
Replacing the event recovered the executable. A Driver test waited in the
explicit context on a pending event from the primary context.
Another client captured cuBLAS FP32 GEMM followed by cuDNN ReLU across two
streams. Replay produced all four expected results and preserved both guards.
[Graph test](../tests/cuda_graph.c) · [Cross-library test](../tests/library_streams.c) · [NVIDIA graph APIs](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html)

The Driver and Runtime DOT exporters write node IDs, dependencies, kernel
names and transfer directions for captured graphs. Verbose output includes
launch dimensions, memory operation sizes, stream event and node handles,
and edge annotations. An RTX 3080 regression built with the official CUDA
12.9 headers verifies both exports on a captured copy, fill and kernel graph,
including validation and OS errors, then replays the same graph successfully.
[DOT regression](../tests/graph_dot.c)

The capture path covers one host thread and one context per graph. Captured
host buffers must be SDK-allocated and pinned. Pageable transfers, device-side
graph launch, cross-device event waits, external semaphores and setters for
other node types remain open.
[Graph memory nodes](#cuda-graph-memory-nodes) have separate coverage.

### cuDNN Backend reduction storage

ADD, MUL, MIN, and MAX reductions accept independent input strides for FP16,
BF16, and FP32 tensors. They accumulate and store in FP32. FP32 results can
be bound directly or stored in workspace for a downstream operation. The
RTX 3080 Frontend v1.33.0 fixture checks direct ADD results, virtual MAX
results, and both output forms for MIN and MUL. It verifies padding and
CUDA Graph replay with changed inputs for both 16-bit formats. The Backend
descriptor rejects unsupported operators at finalization and can be corrected
and finalized after a rejected operator.
[Frontend reduction regression](../tests/cudnn_frontend.cpp) ·
[cuDNN graph support surfaces](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html)

### cuDNN convolution captured into CUDA Graph

Packed FP32 NCHW/OIHW launches use the 104-byte v2 parameter block. FP16, BF16
and strided FP32 launches use a 152-byte v3 block with independent source,
filter and destination strides. Each captured node retains its parameters by
value. Keep the cuDNN handle and device allocations alive through replay.

On the RTX 3080, a graph spanning two streams fitted a 1×1 convolution to
y = 3x. Each replay ran the error calculation, input-gradient convolution
and weight update on the GPU. The host checked the pre-update error and
input gradient and the new weight against FP32 references. It observed
exact zero loss after 25 updates, on the 26th replay, with weight exactly 3.
Capture recorded one device copy and three kernel nodes and left the
destination untouched until replay. This result covers that four-sample
training case. [Legacy training test](../tests/cudnn_backward.c)

The cuDNN Backend test also captured and replayed convolution+bias+ReLU
through heuristic A and an explicit engine, with 90 reference outputs per
plan. Backward-data and backward-filter plans produced 32 and 54 reference
outputs. Each replay matched the CPU reference and the test checked output
guards. [Backend capture test](../tests/cudnn_graph.c) · [CUDA stream capture](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#creating-a-graph-using-stream-capture)

Rank-4 and rank-5 convolution support matching FP32, FP16 or BF16 storage on all
tensors with FP32 computation and host FP32 alpha and beta. Forward uses
IMPLICIT_GEMM. Backward-data and backward-filter use ALGO_1. Filters are
packed OIHW/OHWI or OIDHW/ODHWI. Positive nonoverlapping element strides are
supported for data tensors. Both ranks support groups, stride, dilation,
cross-correlation and convolution. Legacy calls require matching storage.
Backend plans also allow a pair of FP16 or BF16 sources with an FP32
destination for forward, input-gradient and filter-gradient operations.

Six RTX 3080 cases covered all three storage types and pitched channel-first
and channel-last data, one legacy forward and gradient pass, and two Backend
plan replays per case. They checked 5,688 values against a double-precision
CPU scatter reference. FP16 and BF16 matched the reference storage bits. Tests
also checked zero beta with NaN destinations, nonzero beta, guards and rejection
of misaligned or undersized bindings before writing. NVIDIA cuDNN Frontend
v1.33.0 built and executed FP16 and BF16 NHWC convolution forward, input
gradient and filter gradient in one plan, verifying 72 further values.
[Backend and legacy test](../tests/cudnn_graph.c) · [Frontend test](../tests/cudnn_frontend.cpp) · [NVIDIA convolution configurations](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html#cudnnconvolutionforward)

The convolution and filter Nd setters and getters support two or three
spatial axes. The legacy Nd query computes the corresponding rank-4 or rank-5
output shape, and the filter size query uses the actual storage width.
Three-dimensional kernels use a 200-byte by-value parameter block with
separate strides for the input, filter and output.

Six 3D RTX 3080 cases verified 17,136 forward and gradient values and checked
padding guards. They covered FP32, FP16 and BF16, pitched NCDHW and NDHWC data,
packed OIDHW and ODHWI filters, grouped and dilated convolution, zero and
nonzero beta, and two CUDA Graph replays using changed inputs. An application
built with NVIDIA's cuDNN 9.28.1 headers ran the same suite. Two NVIDIA cuDNN
Frontend v1.33.0 graphs verified 144 more FP16 and BF16 outputs and gradients
using an inferred forward shape, asymmetric depth padding, and NDHWC data.
[Legacy and Backend tests](../tests/cudnn_graph.c) · [Frontend test](../tests/cudnn_frontend.cpp) · [NVIDIA Nd convolution API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html#cudnnsetconvolutionnddescriptor)

### Folded convolution and 2D FFT backward data

\`cudnnGetFoldedConvBackwardDataDescriptors\` builds folding and unfolding
transforms for FP32, rank-four, two-dimensional cross-correlation with unit
dilation. The RTX 3080 regression follows the returned descriptors through
filter folding, dY padding, backward convolution, and gradient unfolding.

The legacy FP32 \`FFT_TILING\` path uses cuFFT R2C and C2R transforms to
accumulate 2D tiles in the supplied workspace on the handle stream. RTX 3080
checks compare 17,226 gradients against direct convolution for NCHW and
NHWC, including grouped convolution, stride, dilation, filter reversal,
alpha/beta, and padding guards. Maximum absolute error is 1.79e-7. This
path returns \`CUDNN_STATUS_NOT_SUPPORTED\` during CUDA Graph capture.
[FFT hardware test](../tests/cudnn_conv2d_backward_fft_gpu.c) · [Folding hardware test](../tests/probes/cudnn_folded_conv_backward_data_probe.c)

### Legacy convolution algorithm queries, timed search and bias gradient

The legacy algorithm max-count and v7 queries expose one runnable algorithm per
direction. Forward selects IMPLICIT_GEMM. Both gradients select ALGO_1. They use
zero workspace, deterministic output and FMA math. The records leave timing
at zero because the query does not benchmark. The descriptor stores all four
public math preferences, and the result reports the FMA mode the implementation
uses. The v7 query writes one record even when the caller supplies a larger
array.

The three Find and three FindEx calls benchmark the available candidate on the
handle's CUDA stream. Find allocates temporary tensors on the device. FindEx
uses the caller's buffers and overwrites the destination. Both run one warm-up
and report the mean milliseconds of three executions measured by GPU events.
They wait for the stop event before returning and reject an active capture of
the handle's stream. A null workspace is treated as zero capacity. Each
direction currently has one deterministic, zero-workspace FMA candidate.
[NVIDIA cuDNN convolution search API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.21.1/api/cudnn-cnn-library.html#cudnnfindconvolutionforwardalgorithmex)

A client compiled against official cuDNN 9.28.1 headers checked the 48-byte
algorithm result ABI, queried all three directions for 12 combinations of
rank, storage type and layout, and executed the returned algorithms on the
RTX 3080. It checked invalid query capacity and shape, preference round trips,
the unwritten second records and numerical results. The same client timed all
six Find and FindEx entry points for those 12 configurations. It compared
7,608 FindEx outputs with an independent CPU reference and checked guards,
result capacity, stream completion, invalid spans, overlap and capture
rejection. The default stream and an explicit nonblocking stream were tested.
[Convolution regression](../tests/cudnn_graph.c)

`cudnnConvolutionBackwardBias` reduces each channel over batches and spatial
positions with FP32 accumulation and host FP32 scaling. The input gradient and
bias gradient use matching FP32, FP16 or BF16 storage. Rank-4 and rank-5 data
may use nonoverlapping positive strides. The output shape has singleton batch
and spatial dimensions. Six RTX 3080 tests checked 54 bias gradient values,
pitches and guards, with 195 or 525 inputs per channel. The tests covered zero
beta with an existing NaN, nonzero beta, event ordering, CUDA Graph replay
with changed input, and rejection before writes on bad shape, undersized
storage and overlap.
[Legacy ABI and hardware tests](../tests/cudnn_graph.c) · [NVIDIA legacy convolution](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html)

### cuDNN fused convolution and bias

The explicit `IMPLICIT_PRECOMP_GEMM` selection uses the existing GPU
convolution kernel and reports zero caller workspace. FP32
`cudnnConvolutionBiasActivationForward` accepts ReLU with either implicit
algorithm, and IDENTITY with `IMPLICIT_PRECOMP_GEMM`. The latter writes
the convolution, residual and bias sum with its negative values preserved.

The RTX 3080 fixture compares ordinary PRECOMP forward and each supported
fused combination with CPU reference values. It exercises separate and
in-place residual buffers and checks that an invalid IDENTITY algorithm
selection leaves the destination untouched. Standalone
`cudnnActivationForward` and `cudnnActivationBackward` follow the upstream
mode restrictions.
[GPU regression](../tests/cudnn_convolution_bias_activation.c) ·
[NVIDIA fused convolution API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-cnn-library.html#cudnnconvolutionbiasactivationforward)

### cuDNN typed legacy activations

Sigmoid, tanh, ReLU, clipped ReLU, ELU and Swish forward and backward now
accept FP32, FP16 or BF16 with FP32 arithmetic. FP16 and BF16 each passed
eight mode/parameter cases on the RTX 3080 with independently strided
rank-4 tensors, storage guards, NaN behavior and alpha/beta accumulation.
The rank-5 NCDHW regression passed forward and backward for sigmoid, tanh, ReLU, clipped ReLU, ELU and Swish in FP32, FP16 and BF16, with guarded buffers and positive strides. The rank-4 ABI and
entry remain unchanged, while rank-5 calls use the new `v4` entry.
[Activation test](../tests/cudnn_activation.c) ·
[Rank-5 activation test](../tests/cudnn_activation_rank5_gpu.c)

### Mixed precision convolution graphs

Backend pointwise ADD, SUB, MUL, DIV, EXP, LOG, ABS, NEG, IDENTITY, SQRT, RSQRT, RECIPROCAL, MIN, MAX and ReLU use FP32 math with independent FP32,
FP16 and BF16 tensor storage. The kernels read each binding using its declared
width and strides and round only when writing a low-precision tensor.
Broadcast uses zero strides on the expanded axes. A virtual FP32 convolution
result stays FP32 through the following operations until the graph specifies a
narrow destination. The graph uses separate kernel launches and workspace for
virtual tensors. NVIDIA cuDNN Frontend also verified SUB, DIV, EXP, LOG,
ABS, NEG, IDENTITY, SQRT, RSQRT, RECIPROCAL, MIN and MAX with FP16 inputs,
BF16 binary broadcast storage and FP32 output. MIN/MAX ignore one NaN in
the default NaN mode and order negative and positive zero as specified by PTX.
GEN_INDEX writes INT32 coordinates along the chosen axis. Integer comparisons
accept broadcast INT32 inputs and write a row-major BOOL tensor packed eight
elements per byte, least-significant bit first. BINARY_SELECT supports
broadcast packed predicates, matching FP32, FP16 or BF16 device tensor
storage, and FP32 host scalar operands.
[NVIDIA cuDNN Backend graph documentation](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.6.0/developer/graph-api.html)

The Backend RNG operation generates Bernoulli masks in strided rank-1 through
rank-5 FP32 tensors. It accepts an INT64 descriptor seed value or an INT32/INT64
device seed and reads the INT32/INT64 device offset on each launch. The RTX 3080
fixture verifies a CPU Philox reference, pitched output guards and CUDA Graph
replay after updating the device offset.
[Backend RNG test](../tests/cudnn_graph.c) · [NVIDIA RNG descriptor contract](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-rng-descriptor)

On the RTX 3080, NVIDIA cuDNN Frontend v1.33.0 validated 216 FP32 forward and
gradient results from FP16 or BF16 convolution inputs in 2D and 3D. Four more
Frontend graphs captured convolution, FP32 bias ADD, broadcast MUL and ReLU
as four CUDA Graph nodes. Two replays per graph used changed inputs and bias.
All 216 FP16/BF16 output values and the destination pitch guards matched the
CPU reference. In 37 comparisons, premature rounding of the convolution
intermediate would have changed the final value. The 3D graphs also supplied
a narrow multiplication result to ReLU.
[Frontend tests](../tests/cudnn_frontend.cpp) · [NVIDIA graph data types](https://docs.nvidia.com/deeplearning/cudnn/v1.12.0/developer/graph-api.html)

### Device linking on the RTX 3080

The macOS nvJitLink library exports all 14 call targets used by NVIDIA's CUDA 12.9 header, including the version query. The other 13 unversioned spellings are also available for dynamic lookup. This audit covers the 12.9 header ABI. Older minor-version symbol names and additional input formats require separate tests.

NVIDIA's unmodified `jitLto.cpp` from CUDA Samples v12.9 compiles a SAXPY kernel and its device function in separate NVRTC programs. The library links both LTO IR modules into a cubin and the Driver executes it on the RTX 3080. Both the SDK headers and the original NVIDIA headers built this example. All 4,096 printed FP32 results matched an independent reference at the sample's six-digit output precision. Four simultaneous linker handles also produced distinct named PTX kernels without crossing their outputs. [NVIDIA CUDA Samples v12.9 source](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

A second client checked 257 integer results and input/output guards on an explicit stream for each of three paths. It linked two PTX modules from memory and a file, linked two NVRTC LTO IR modules to cubin, and requested linked PTX from those IR modules before passing it to another nvJitLink handle to produce cubin. The linked PTX size included its terminating NUL. Invalid options and a missing architecture returned the vendor errors with handles that allowed log retrieval and destruction. Empty logs reported zero bytes and their getters wrote one NUL. [Public linker test](../tests/nvjitlink_public.c)

### cuBLAS vector routines

FP32 SAXPY, SSCAL and SGEMV and FP64 DAXPY, DSCAL and DGEMV run on the
handle stream with host or device scalars. The RTX 3080 tests compare vector values, transpose modes and
positive and negative increments against CPU expectations.
FP32 Sdot/Snrm2/Sasum and FP64 Ddot/Dnrm2/Dasum support host and device
result bindings. RTX 3080 tests cover vector strides, multi-block reductions,
and stable norms for large and small magnitudes.
`cublasDgemm_v2` and `cublasDgemmStridedBatched` support real FP64 matrices
with host or device scalars, transpose, and explicit streams. The RTX 3080
regression checks the CPU reference, leading-dimension padding, batches
and buffer guards using the official cuBLAS headers. The kernel uses
one thread per output with serial accumulation across K.
[FP64 GEMM test](../tests/cublas_dgemm_double_gpu.c)

`cublasCgemm_v2` and `cublasZgemm_v2` and their strided-batched variants use
interleaved C32/C64 matrices. The RTX 3080 test covers transpose and conjugate
transpose, host and device complex scalars, negative batch strides, `beta=0`
with poisoned output data, and buffer guards.
[Complex GEMM test](../tests/cublas_complex_gemm_gpu.c)

`cublasDotEx` uses the FP32 and FP64 dot reductions when both operands, the
result, and the computation use the same supported type. Official-header
tests use a host FP32 result and a device FP64 result, with unsupported-type
checks. `cublasSgemmEx` uses FP32 computation and the default GEMM algorithm
with host scalars. The 20 RTX 3080 cases cover four transpose pairs, FP32
input/output, FP16 input with FP32 or FP16 output, and BF16 input with FP32
or BF16 output. [GEMM test](../tests/gemm_ex.c)
[FP32 vector test](../tests/cublas_vectors.c) · [FP64 vector test](../tests/cublas_vectors_double.c) · [FP32 reduction test](../tests/cublas_reductions.c) · [FP64 reduction test](../tests/cublas_reductions_double.c)

Complex C/Z `dotu` and `dotc` use an sm_86 parallel reduction. The test
covers conjugation of the first vector in `dotc`, positive and negative
increments, host and device result modes, empty vectors and guard values.
[Complex dot test](../tests/cublas_complex_dot_gpu.c)

Complex C/Z GEMV supports N, T, and conjugate-transpose operations with
host or device scalars and signed vector increments. RTX 3080 tests check
both precisions against a CPU reference and include zero-scalar cases.
[Complex GEMV test](../tests/cublas_complex_gemv_gpu.c)

Strided batched GEMV supports FP32, FP64, C32 and C64. RTX 3080 tests cover
column-major `N`, `T` and `C` operations, signed batch and vector strides,
host and device scalars, and ordering on a nonblocking stream. Each batch
queues its GEMV on the handle's stream. Output vectors must be independent.
[Strided batched GEMV test](../tests/cublas_gemv_strided_batched_gpu.c)

### cuSPARSE COO

COO descriptors carry zero- or one-based row and column indices with 32- or
64-bit storage. SpMV and SpMM use FP32 or FP64 values with transpose support
and accumulate duplicate coordinates on the GPU. SpMM accepts row- or
column-major dense data and strided batches. The six RTX 3080 checks cover
both precisions, transpose modes, duplicate and unsorted coordinates, and
empty SpMV. [Hardware test](../tests/cusparse_coo.c)

### cuSPARSE sparse triangular solve

The generic SpSV path solves square FP32 and FP64 CSR systems with upper or
lower fill, unit or stored diagonal, and transpose support. It validates
the analysis descriptors and accepts host or device alpha on the handle
stream. RTX 3080 checks cover four cases, mixed index widths and bases,
matrix value updates and output guards. The current kernel handles the
solve serially and reports zero external workspace.
[Hardware test](../tests/cusparse_spsv.c)

Real FP32/FP64 SpSM solves square CSR systems with multiple right-hand
sides and row- or column-major dense descriptors. Strided columns use
GPU copies and caller-provided workspace on the handle stream.
RTX 3080 tests cover transposition, both index bases, host and device
scalars, and in-place operation when B and C share the same layout.
[SpSM regression](../tests/cusparse_spsm_gpu.c) · [NVIDIA cuSPARSE SpSM](https://docs.nvidia.com/cuda/archive/12.9.0/cusparse/index.html#cusparsespsm)

### cuSPARSE SDDMM and legacy conversion

SDDMM supports real FP32/FP64 CSR or COO, 32- or 64-bit indices, both index
bases, row- and column-major dense inputs, transpose, and host or device
scalars. Its buffer-size query returns zero external workspace. RTX 3080
tests built with the official cuSPARSE 12.5.10.65 headers compare three
CSR/COO cases with a CPU reference and exercise buffer guards.
[SDDMM test](../tests/cusparse_sddmm_gpu.c)

The legacy matrix descriptor exposes its type, fill, diagonal and index
base attributes. `cusparseXcoo2csr` computes CSR row offsets from sorted
32-bit COO row indices, and `cusparseCreateIdentityPermutation` writes
zero-based identity indices. Tests use an explicit stream and cover zero
and one bases, empty rows, duplicates, short buffers, and a partially
overlapping allocation. [Legacy cuSPARSE test](../tests/cusparse_legacy_gpu.c)

COO sort orders signed 32-bit coordinates by row then column, or column
then row. It preserves the ordering of equal coordinates and optionally
reorders the caller's permutation alongside the keys. The RTX 3080 test
uses the official cuSPARSE headers and checks both orders, duplicate keys,
signed coordinates, and rejected misaligned and short buffers. The caller
provides the workspace returned by the buffer-size query.
[COO sort regression](../tests/cusparse_legacy_sort_gpu.c)

CSR sort reorders column indices within each row, preserving duplicate
order and optionally updating the permutation. It shares the COO sort
device module. Tests on the RTX 3080 cover zero- and one-based indices,
empty rows, and misaligned workspace rejection.
[CSR sort regression](../tests/cusparse_legacy_csr_sort_gpu.c)

CSRGEAM2 adds general CSR matrices using sorted 32-bit indices, independent
index bases and FP32, FP64, C32 or C64 values. The workspace query sizes
the count buffer. The structural stage constructs CSR row offsets and an
optional nonzero count. The numeric stage merges columns and evaluates
`alpha * A + beta * B`. Requesting the count in host memory completes the
structural stage on the handle stream before returning it.
[CSRGEAM2 regression](../tests/cusparse_csrgeam2_gpu.c)

Legacy S/D/C/Z BSRMM and BSRMV accept general blocks of width greater
than one, with row-major or column-major blocks and zero- or one-based
indices. BSRMM uses column-major dense operands. The S/D matrix path
expands BSR to temporary CSR and runs SpMM on the handle stream. C/Z
matrix multiplication accepts a non-transposed sparse operand and a
non-transposed or transposed dense operand. BSRMV accepts a non-transposed
sparse operand for all four types. These direct paths use no temporary
device storage. RTX 3080 tests built with the official headers cover
host and device scalars, output padding, zero beta with NaN destinations,
and graph replay.
[BSR regression](../tests/cusparse_bsrmm_gpu.c)

### cuSPARSE BSR triangular solve

The legacy S/D/C/Z BSRsv2 path factors full diagonal blocks with
partial pivoting. It uses a caller-supplied device workspace for analysis
and solve. The RTX 3080 tests cover the non-transposed solve on an explicit
stream, zero- and one-based indexes, host and device pointer modes, dense
diagonal blocks that require row swaps, unit diagonal, and structural and
numerical zero pivots. The complex fixture also checks conjugate transpose
against reference solutions and verifies a complex numerical zero pivot.

[Real hardware test](../tests/cusparse_bsrsv2_gpu.c) · [Complex hardware test](../tests/cusparse_bsrsv2_complex_gpu.c) · [CPU reference](../tests/cusparse_bsrsv2_oracle_test.c)

### cuSPARSE BSR solve with multiple right-hand sides

The legacy S/D/C/Z BSRSM2 exports query workspace, analyze a BSR triangular
matrix, solve for multiple dense right-hand sides, and report zero pivots.
The sparse operand is non-transposed. The dense right-hand sides and
solution accept both layouts selected by `transX`. Analysis and solve
use the handle's stream and a caller-provided 128-byte-aligned workspace.

The RTX 3080 fixture covers four precisions, lower and upper triangles,
zero- and one-based indices, host and device alpha, and full diagonal
blocks with a row interchange. It verifies padding in both dense layouts,
separate leading dimensions, element-aligned input and output addresses,
and one-based structural and numerical zero pivot reporting.

[RTX 3080 fixture](../tests/cusparse_bsrsm2_gpu.c) · [Official-header ABI check](../tests/cusparse_bsrsm2_official_abi.c) · [CPU reference](../tests/cusparse_bsrsm2_oracle.py)

### cuSPARSE CSR SpGEMM

The staged descriptor, work-estimation, compute and copy APIs support
non-transposed, unbatched FP32 or FP64 CSR, with independent 32-/64-bit index
arrays and zero-/one-based indexing. Pass a null workspace to query its
size and a device buffer to execute each phase. The RTX 3080 test compiled
with the NVIDIA 12.5.10.65 header and checked FP32 host scalars with empty
initial C, FP64 device scalars with existing C of the same sparsity pattern,
sorted output, product counts, and short output rejection on an explicit
stream. The current default/deterministic kernel serializes the sparse
work. It limits output axes to 4,096 and intermediate products to
16,777,216. Memory-estimation and reuse algorithms are open.
[Hardware test](../tests/cusparse_spgemm.c) · [NVIDIA SpGEMM API](https://docs.nvidia.com/cuda/archive/12.9.2/cusparse/index.html#cusparsespgemm)

### cuSOLVER dense Cholesky hardware validation

The typed `cusolverDn{S,D}potrf_bufferSize`, `potrf`, and `potrs` calls
and their `cusolverDnX` and deprecated generic equivalents use the same
four CUDA kernels compiled for `sm_86`. Factorization overwrites the
selected triangle of A, and solve overwrites B for each right-hand side.
The workspace queries return zero. The implementation launches on the
handle stream, writes `devInfo` on the device, and leaves the other
triangle and the stride padding intact. A positive `devInfo` gives the
first non-positive pivot, using one-based indexing. Malformed dimensions
return `CUSOLVER_STATUS_INVALID_VALUE` and report the negative argument
index when a separate, valid device info buffer is supplied.

Native clients built against the NVIDIA cuSOLVER 11.7.5.82 headers and
linked to the macOS SDK verified FP64 upper factorization and two
right-hand sides through the deprecated generic calls, CUDA Graph replay
and a rejected dimension. The X API also passed an FP32 137×137 matrix
with 131 right-hand sides on the RTX 3080, with zero error against the
known factor and solutions for that input. The 64-bit API arguments are
checked before narrowing to the kernel dimensions. The factor kernel
uses one thread block. Performance for large matrices is uncharacterized.
The solver handle and its loaded module must stay live through graph
replay.
[Hardware test](../tests/cusolver_cholesky.c) · [NVIDIA cuSOLVER 12.9.2](https://docs.nvidia.com/cuda/archive/12.9.2/cusolver/index.html)

The real S/D `potrfBatched` and `potrsBatched` entry points read device
pointer arrays. Factorization reports a separate pivot status per matrix.
Solve accepts one right-hand side and reports a single device status.
The RTX 3080 fixture covers upper and lower factors in both precisions,
singular input, padded strides, and the one-right-hand-side limit.
[Batched Cholesky test](../tests/cusolver_cholesky_batched_gpu.c)

Complex C/Z Cholesky uses the same typed and generic X interfaces and adds
complex batched factorization and solve. The RTX 3080 regression checks
Hermitian conjugation in both triangular orientations and both precisions.
Typed and X solve cover multiple right-hand sides. Batched solve accepts
one right-hand side. Workspace queries return zero.
[Complex Cholesky test](../tests/cusolver_complex_cholesky_gpu.c)

### cuSOLVER dense LU

The typed `cusolverDn{S,D,C,Z}getrf_bufferSize`, `getrf`, and `getrs` calls
launch native `sm_86` kernels. The X and deprecated generic interfaces
support S/D. GETRF overwrites an M×N column-major array with L and U.
It stores `min(M,N)` one-based row pivots in device memory, using 32-bit
indices for the typed API and 64-bit indices for the generic APIs. Passing
a null pivot array selects unpivoted factorization. A singular matrix
reports the first zero pivot in `devInfo`.

GETRS overwrites multiple right-hand sides using the supplied square LU
factor. It supports N, T, and C operations. The pivot input may be
null for a factorization without row swaps. The GPU checks pivot ranges
before any writes to B. Both operations preserve leading-dimension padding
and route work to the handle stream. The workspace queries report zero.
`cusolverDnSetAdvOptions` accepts `CUSOLVER_ALG_0`.

Clients compiled with the NVIDIA cuSOLVER 11.7.5.82 headers verified the
typed, X, and deprecated APIs on the RTX 3080 against CPU references for
P·A = L·U and known X. The tests used 5×7 and 7×5 factorization, and square
solves with 131 right-hand sides, including an FP64 137×137 system and two
CUDA Graph replays. They checked event-ordered transfers, pivot indexing,
padding, the singular pivot, and malformed device pivot arrays with all
right-hand sides preserved.
Official-header C/Z tests passed pivoted N/T/C and unpivoted N solves on
RTX 3080.
[Complex LU regression](../tests/cusolver_complex_lu_gpu.c)
[Hardware test](../tests/cusolver_lu.c) · [NVIDIA XGETRF](https://docs.nvidia.com/cuda/archive/12.9.2/cusolver/index.html#cusolverdnxgetrf)

The unmodified NVIDIA typed and X examples also ran with the expected
solution, including their final `cudaDeviceReset()` calls.
The typed example used no pivots. The X example used partial pivoting
and returned `info = 0` and pivots `[3, 3, 3]`.
[Typed example](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSOLVER/getrf/cusolver_getrf_example.cu) · [X example](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSOLVER/Xgetrf/cusolver_Xgetrf_example.cu)

### cuSPARSE SpMV hardware validation

The test exercises seven CSR and CSC configurations with 1,543 outputs in
total. FP32 maximum absolute error was below 1.53e−7 and FP64 below 5.56e−15
against double-precision CPU accumulation. The test covers 32/64-bit arrays
with independent widths, zero and one-based indices, long and empty compressed
segments, transposed multiplication and nonzero beta. Device scalars were
uploaded on one nonblocking stream, consumed on another, and followed by
event-ordered readback. An undersized destination, overlapping input and
output, and an unreadable scalar were rejected before enqueue. The pinned
NVIDIA CSR sample also built and ran without source changes. It allocates the
reported workspace unconditionally, so the Runtime returns success and a
null pointer for zero-byte `cudaMalloc`.
[SpMV test](../tests/cusparse_spmv.c) · [NVIDIA CSR sample](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSPARSE/spmv_csr/spmv_csr_example.c)

### cuSPARSE SpMM hardware validation

The macOS library exports 53 of the 448 public C functions declared in the
official cuSPARSE 12.5.10.65 header. A client compiled with that header
checked 5,967 results across seven configurations on the RTX 3080.
The maximum absolute differences from double-precision CPU references were
1.50e−7 for FP32 and 4.45e−16 for FP64, rounded up. The cases covered
strided batches with A broadcast, B broadcast, and paired inputs. They also
checked independent transposes, row and column layouts, padding, empty CSR,
zero beta with a NaN destination, and device scalars transferred before a
cross-stream event. Overlapping output batches and a short destination
were rejected. The unbatched CSR ALG3 case returned the same bytes on repeat.
The NVIDIA CSR SpMM sample compiled and passed without source changes.
[SpMM test](../tests/cusparse_spmm.c) · [NVIDIA CSR sample](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSPARSE/spmm_csr/spmm_csr_example.c)

### cuSOLVER inversion from a Cholesky factor

`cusolverDnSpotri` and `cusolverDnDpotri` invert a previously factored
symmetric positive-definite matrix in column-major storage. The workspace
queries return `n*n` scalar elements. The RTX 3080 tests cover both triangles
and precisions, a nonblocking stream, workspace bounds, zero diagonal status,
and preservation of the unused triangle and leading-dimension padding.
[Hardware test](../tests/cusolver_potri.c)

### cuSOLVER dense QR

The typed `cusolverDnSgeqrf` and `cusolverDnDgeqrf` paths factor padded
column-major matrices on the handle stream. They write R and the Householder
reflectors to A and write the coefficients and status to device storage.
The workspace queries return zero. RTX 3080 tests verified tall, wide and
empty FP32 and FP64 matrices against CPU reconstruction and orthogonality.
Typed C/Z QR supports complex FP32 and FP64. The generic `cusolverDnXgeqrf`
interfaces dispatch to the real and complex kernels when A, tau and compute
types match, with zero host and device workspace. The 64-bit interface
validates dimensions against the device kernel's 32-bit indexing limit.
The complex RTX 3080 tests check reconstruction, unitarity, diagonal phase,
and the padding of A.
S/D ORGQR and C/Z UNGQR form Q from the stored reflectors. The RTX 3080 tests factor
tall and wide inputs, reconstruct the source from the GPU-produced Q and R,
and verify Q orthogonality, leading dimension padding and workspace guards.
The C/Z tests check complex reconstruction, partial reflector counts, zero
reflectors, padding and rejection of short workspace.
S/D ORMQR applies the stored reflectors to a padded C with left/right and
N/T/C choices. All 12 RTX 3080 combinations passed against explicit CPU Q.
The largest errors were 3.90e-7 (FP32) and 8.89e-16 (FP64).
C/Z UNMQR covers both sides and all three operations. A fixture built with
the official headers passed 12 RTX 3080 cases against explicit complex Q.
Maximum absolute errors were 3.63e-7 (C32) and 4.97e-16 (C64).
[GEQRF test](../tests/cusolver_qr.c) · [Xgeqrf test](../tests/cusolver_xgeqrf_generic_gpu.c) · [Complex QR test](../tests/cusolver_complex_geqrf_gpu.c) · [ORGQR test](../tests/cusolver_orgqr.c) · [UNGQR test](../tests/cusolver_complex_ungqr_gpu.c) · [ORMQR test](../tests/cusolver_ormqr.c) · [UNMQR test](../tests/cusolver_complex_unmqr_gpu.c)

### cuSOLVER symmetric and Hermitian eigenpairs

The typed `Ssyevd`, `Dsyevd`, `Cheevd` and `Zheevd` calls and the generic
`Xsyevd` run cyclic Jacobi rotations in native `sm_86` kernels on the cuSOLVER
handle stream. The kernels read the selected triangle and return ordered real
eigenvalues with optional eigenvectors in the columns of A. RTX 3080 tests
passed 108 cases for both triangles, vector and eigenvalue-only modes,
extreme scales, matrix padding and insufficient workspace. The CUDA 12.9
headers verified the ten typed and generic function signatures. Numerical
fixtures cover matrices through order 64. The four order-64 runs had a
maximum normalized residual of 4.65e-7. Larger matrices and performance
still need hardware validation.

[GPU fixture](../tests/cusolver_eigen_gpu.c) · [Workspace and kernel details](CUSOLVER.md)

The typed Jacobi interfaces `syevj` and `heevj` ran all four scalar types on
the RTX 3080. The FP32 fixtures also exercised the typed and generic batched
interfaces, two independent matrices per call, sorted and unsorted output,
and insufficient workspace. Residual and sweep getters are available for
the typed single-matrix operations. Cross-context reuse of a Jacobi info
object currently returns an error. Larger batches still need hardware
coverage.

[Jacobi hardware fixture](../tests/cusolver_syevj_gpu.c)

### cuSOLVER symmetric indefinite factorization and solve

The S/D/C/Z typed SYTRF entry points factor upper and lower triangles
on the device. Xsytrs solves in place from the factor and signed
64-bit pivots. Matrix dimensions and leading dimensions must fit the
device kernel's 32-bit indices. Complex matrices use symmetric transpose.
The RTX 3080 fixture validates all four precisions for both triangles.
It compares typed factors and signed 2×2 pivots with Accelerate, widens
typed 32-bit pivots to 64 bits for Xsytrs, and checks the residual and
padding. The CPU kernel oracle also covers 1×1 pivots and unpivoted
factorization. The generic Xsytrf pipeline and unpivoted device solve
still need hardware coverage.

[GPU factor and solve fixture](../tests/cusolver_sytrs_gpu.c) · [CPU factor oracle](../tests/cusolver_sytrf_kernel_oracle.cpp) · [CUDA 12.9 cuSOLVER](https://docs.nvidia.com/cuda/archive/12.9.0/cusolver/index.html)

### cuSOLVER legacy SVD

The four typed `gesvd` routines and workspace queries support real and
complex column-major matrices within `m <= 32`, `n <= 16` and `m >= n`.
RTX 3080 tests checked full- and low-rank inputs, `A/S/O/N` vector modes,
singular values and reconstruction, `V^H` layout, and output padding.
After non-convergence, the Jacobi kernels store Gram residuals in `rwork`.
NVIDIA specifies the remaining bidiagonal superdiagonals for that output.

[Real fixture](../tests/cusolver_gesvd_gpu.c) · [Complex fixture](../tests/cusolver_complex_gesvd_gpu.c)

### cuSOLVER Jacobi SVD

The S/D/C/Z Jacobi SVD routines and their batched variants run the
one-sided iteration on sm_86. The batched entry points accept matrices
up to 32 by 32 and support unsorted singular triplets. The RTX 3080
fixture exercises all four types with full, economy and value-only
single-matrix outputs, unsorted batches, reconstruction, padded leading
dimensions, and the residual and sweep diagnostics. The CPU oracle
covers wide and rank-deficient matrices as well.

[GPU fixture](../tests/cusolver_gesvdj_gpu.c) · [CPU oracle](../tests/cusolver_gesvdj_oracle_test.py) · [CUDA 12.9.2 header ABI fixture](../tests/cusolver_gesvdj_official_abi.c)

### cuSOLVER approximate tall-skinny SVD

Typed `S/D/C/ZgesvdaStridedBatched` and their workspace queries are implemented
for column-major batches with `m >= n`, rank selection, optional vectors,
device `info`, and host `h_R_nrmF`. The implementation follows CUDA 12.9's
`n <= 32768` and batch-stride limits. The one-sided Jacobi kernel preserves A
and returns V as column vectors. Truncated-rank `h_R_nrmF` uses the signed
`||U*S*V^H||F - ||S||F` formula. Official cuSOLVER 12.9.2 ABI compilation, all
eight host exports, the CPU oracle, and sm_86 cubin/launch-ABI checks passed.
Twelve RTX 3080 cases validated all four scalar types, full and truncated
rank, values-only modes, residuals, and strided batches. Performance and
larger batched matrices remain to be measured.

[GPU fixture](../tests/cusolver_gesvda_gpu.c) · [Workspace and kernel details](CUSOLVER.md)

### cuBLAS triangular solves

Direct TRSM covers S/D/C/Z. The batched variants take device-resident arrays
of device matrix pointers. RTX 3080 tests for the added entries cover
left/right, lower/upper, N/T/C, unit/non-unit and host/device alpha.
Solutions are written to B. Guard checks cover leading-dimension padding
and batch gaps.
[Typed TRSM tests](../tests/cublas_trsm_typed_gpu.c)

S/D/C/Z batched LU factorization and solve use device arrays of device
matrix pointers. The RTX 3080 fixture checks pivoted and unpivoted
factorization, per-batch singularity, in-place solves, and complex
conjugate-transpose solves using the official header declarations. The
complex regressions include pivoting and division at large and small scales.
[Batched LU regression](../tests/cublas_lu_batched_gpu.c)

### cuBLAS batched QR

S/D/C/Z `geqrfBatched` factors column-major matrices in place and stores
the Householder scalars in the device vectors supplied through
`TauArray`. The RTX 3080 test checks QR reconstruction against CPU
references for full-rank, rank-deficient, and zero matrices, along with
leading-dimension padding, zero batches, and argument diagnostics.
[cuBLAS reference](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#cublas-t-geqrfbatched) · [Batched QR regression](../tests/cublas_geqrf_batched_gpu.c)

### cuBLAS batched least squares

S/D/C/Z `gelsBatched` solves non-transposed systems with `m >= n` using
Householder QR on the handle stream. It writes the factorization to A and
the solution to the leading rows of C. The RTX 3080 fixture checks a
full-rank least-squares solution, the residual norm, a rank-deficient
matrix in the same batch, padding, empty batches and status outputs.

[Hardware test](../tests/cublas_gels_batched_gpu.c) · [cuBLAS ABI](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#cublas-t-gelsbatched)

### cuDNN LayerNorm and RMSNorm forward

The cuDNN Backend normalization descriptor accepts LayerNorm and RMSNorm
with rank-2 through rank-5 activations, positive nonoverlapping strides,
FP32 arithmetic, and FP32, FP16, or BF16 storage for the input, output and
affine terms. A scale tensor identifies the normalized axes. In training,
statistic shapes can identify those axes when the scale is absent. Inference
without affine terms requires an unambiguous feature axis. The epsilon
descriptor is a by-value FP32 scalar.

Training can write the saved mean and inverse standard deviation for
LayerNorm or the inverse RMS denominator for RMSNorm. Both modes support
optional affine terms, padded layouts and virtual intermediates. The choice
of axes follows the tensor shapes in the operation graph. CUDA Graph capture
records the execution with the bound epsilon value.

The RTX 3080 Backend test compared 2,100 output elements with a
double-precision CPU reference across four configurations. This included
257-element non-final normalization axes, padded inputs and outputs,
negative epsilon with untouched destinations, a shuffled RMSNorm → ReLU
graph using a virtual intermediate, and LayerNorm CUDA Graph replay.
NVIDIA cuDNN Frontend v1.33.0 produced 552 verified outputs across
26 configurations with cuDNN 9.28.1 headers. The tests covered FP32,
FP16 and BF16 activations, training statistics, inference, single and
multiple axes, independent affine buffers, and padding guards.
[Backend test](../tests/cudnn_norm.c) · [Frontend test](../tests/cudnn_norm_frontend.cpp)
[NVIDIA normalization graph API](https://docs.nvidia.com/cudnn/operations/Normalizations/)

### cuDNN LayerNorm and RMSNorm backward

Backend graphs use the forward pass's saved FP32 mean and inverse standard
deviation for LayerNorm, and the saved inverse RMS denominator for RMSNorm.
The norm backward descriptor takes X and dY and writes dX. It can also write
dScale and dBias when scale is supplied. One GPU kernel reduces each row
for dX and a second reduces across rows for affine gradients.

The kernels use FP32 arithmetic with FP32, FP16 and BF16 storage. They
accept rank-2 through rank-5 activations with positive nonoverlapping
strides and single or multiple normalization axes. The plan can consume
saved statistics passed in the variant pack or produced by the forward
node as virtual tensors within the same operation graph. This path
requires saved statistics for the backward computation.

On the RTX 3080, the Backend C test compared 5,831 input gradients and
545 affine gradients against CPU references. It covered a 257-feature
LayerNorm with CUDA Graph replay, compact RMSNorm statistics, and a
137-row RMSNorm affine reduction. A rejected alias preserved the entire
input and output buffers. The NVIDIA cuDNN Frontend v1.33.0 test ran 26
forward-to-backward graphs with cuDNN 9.28.1 headers, including FP32,
FP16 and BF16, virtual saved statistics, multiple feature axes, and
unscaled input gradients.
[Backend test](../tests/cudnn_norm_backward.c) · [Frontend test](../tests/cudnn_norm_backward_frontend.cpp)
[NVIDIA normalization graph API](https://docs.nvidia.com/cudnn/operations/Normalizations/)

### cuDNN scaled dot-product attention forward

The unified Backend SDPA descriptor takes rank-4 Q, K, V and O in
`[batch, heads, sequence, depth]` order. It supports positive nonoverlapping
strides, distinct query and key-value sequence lengths and different Q/K
and V depths. Query heads must be divisible by both K and V head counts.
Tensor storage can be FP32, FP16 or BF16 and the dot products and softmax
use FP32 arithmetic. The scale is optional (default 1.0) and can be passed
by value or bound to a device scalar. Paired INT32/INT64 query and key-value
length tensors apply per-batch padding. Embedded diagonal band masks support
top-left and bottom-right alignment with optional left and right bounds.
Bottom-right alignment can use either fixed sequence lengths or per-batch
device lengths. With the sink absent or disabled, fully masked rows yield
zero output and negative infinity for log-sum-exp.

The embedded score graph can add a rank-4 bias after the QK scale
and before optional diagonal band masks. Each bias axis may match the
score tensor or broadcast a singleton. The bias may use FP32 or the
same FP16 or BF16 storage as Q. The fused kernel adds the bias to
each key tile and retains fixed shared storage. Fully masked tiles
contribute zero weight even when they occur before visible keys.

The operation can return FP32 natural-log LSE directly or via the embedded
softmax descriptor. The embedded descriptor also exposes base-2 LSE, row
maxima and sums of exponentials. The kernel uses online softmax with
128-key tiles and constant shared memory. The handle stream and input
bindings are preserved during CUDA Graph capture and replay. This surface
covers dense, padding-masked, causal, and sliding-window forward attention.
Embedded diagonal band masks use by-value bounds and a by-value negative
infinity fill. Seeded Bernoulli dropout accepts device INT64 seed and offset and an optional
FP32 RNG dump. Arbitrary score modifiers, paged or block-sparse attention,
and FP8 remain outside the unified forward surface.

The RTX 3080 tests compare FP32 Backend and NVIDIA Frontend v1.33.0
FP16/BF16 results with a double-precision CPU reference built from the
stored inputs. Tests use 257 key positions, grouped heads with different
K and V head counts, padded tensor strides, statistics, and CUDA Graph
replay after resetting outputs. The Backend tests also exercise a
144-wide value tensor, omitted scale, device scale, and an incomplete
operation descriptor. The mask tests include fixed and variable sequence
lengths, a shorter KV sequence with a fully masked query row, a reversed
two-operation subgraph, and rejection of finite fills before any output
write. The official Frontend Unified tests also cover FP16 attention with
FP32 broadcast bias and a fully masked head, and BF16 attention with BF16
bias followed by a causal band. They check the forward output and
log-sum-exp during direct execution and CUDA Graph replay. The FP16 case
also verifies row maxima and sums of exponentials.
[Test source](../tests/cudnn_sdpa.cpp) · [NVIDIA Backend graph API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-sdpa-fwd-descriptor)

### cuDNN Backend Softmax and composite attention forward

The standalone Backend Softmax descriptor normalizes along the last axis
of strided rank-4 tensors. It accepts independent FP32, FP16 or BF16 input
and output storage and uses FP32 arithmetic. Optional FP32 row outputs
include natural or base-2 log-sum-exp, the maximum, and the sum of shifted
exponentials. A row of negative infinities produces zero probabilities
and exponential sum, with negative infinity for the maximum and
log-sum-exp.

Standalone and embedded Softmax accept an optional FP32 sink tensor with
shape `[1,Hq,1,1]`. Each sink adds a logit to the normalization of its head.
It contributes to LSE, the row maximum, and the shifted exponential sum,
with zero value contribution to the attention output. If a finite sink is
the only visible logit in a row, its value becomes the maximum and LSE, and
the shifted exponential sum is one. A sink of negative infinity contributes
zero weight. [NVIDIA attention statistics](https://docs.nvidia.com/cudnn/operations/Attention#score-side-outputs-score-max-score-sum-exp)

The Backend C test covers pitched I/O and statistic bindings. Graph replay
also reads changed sink values from the same device buffer. The RTX 3080
tests cover Unified FP16 and Composite FP16/BF16 attention through NVIDIA
Frontend v1.33.0. They compare output, LSE, row maxima and exponential sums
against CPU references. The Composite cases combine broadcast FP32 bias
with rows where the sink is the sole visible logit.
[Backend test](../tests/cudnn_graph.c) · [Frontend test](../tests/cudnn_sdpa.cpp) · [NVIDIA Softmax descriptor](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-softmax-descriptor)

### cuDNN scaled dot-product attention backward

The Backend SDPA backward descriptor consumes Q, K, V, the saved forward
O and FP32 natural-log LSE, and the incoming dO. It produces dQ, dK and dV
with FP32 accumulation and FP32, FP16 or BF16 tensor storage. The saved
tensors can be external or virtual outputs of a forward node within the
same training graph. A backward node that directly consumes a forward
node's base-2 statistics is rejected. Grouped heads, paired sequence
lengths and embedded causal or sliding-window masks use the forward
geometry. For dropout, the backward kernels regenerate the forward Philox
mask from the same seed and offset. Three GPU kernels gather each gradient using a tiled probability recomputation and use no additional
execution workspace beyond the graph's own virtual tensors.

The RTX 3080 Backend test checks the three gradients against a
double-precision reference. The FP32 training graph uses 137 query and
257 KV positions, separate K/V head counts, and virtual O and LSE. FP16
uses external saved tensors with a causal sliding window. BF16 combines
forward and backward in one graph with variable lengths, a bottom-right
window and a 144-wide value tensor. All three check padding canaries and
CUDA Graph replay with the expected number of kernels.

NVIDIA Frontend v1.33.0 applications can call `Graph::sdpa_backward` with
the cuDNN 9.28.1 headers. The planner checks the expanded graph's operations,
tensor types, shapes, edges and per-batch matmul limits before lowering the
supported composition to the three backward kernels. FP32 intermediate
outputs bound by Frontend are populated, including the row derivative and
the optional dQ accumulator. The supported training graphs cover FP16 and
BF16 MHA and GQA, dense and causal attention, bottom-right sliding windows
and paired device sequence lengths. The four Frontend regressions reuse
GPU-produced O and natural-log LSE from the official forward entry point.
They compare dQ/dK/dV against the double-precision CPU reference, then check
CUDA Graph replay. The BF16 deterministic case also compares the complete
gradient buffers bit for bit between immediate and captured execution.
The seeded dropout regressions validate the mask, forward result, gradients
and CUDA Graph replay on the RTX 3080. The Backend tests exercise a device
offset change and compare the mask with an independent Philox reference.
Exact seed-to-mask correspondence with NVIDIA cuDNN is unverified.
The composite backward path accepts broadcastable additive bias and can
reduce the unscaled score gradient into an optional dBias output. The
Frontend FP16 test passes the O and LSE from the composite forward GPU
execution to backward. It checks Q/K/V gradients, dBias, output guards and
four-node CUDA Graph replay. A separate Frontend case supplies the saved
O and LSE from the Unified forward GPU kernel.

The direct Backend SDPA backward descriptor also accepts the embedded bias
ADD and `CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC`. The native dBias output
is packed row-major with the dQ storage type. It keeps both sequence axes
and reduces the batch and head axes broadcast by the bias. The FP16 test
uses a single forward-to-backward plan with virtual O and LSE, checks
dQ/dK/dV and batch-reduced dBias against the CPU reference, and verifies
five captured GPU kernels and replay.

The direct backward descriptor accepts per-head FP32 sink and dSink tensors.
Both backward paths use the saved sink-inclusive O and LSE to compute
dQ, dK and dV. The direct descriptor returns the softmax derivative
`-sum(exp(sink - LSE) * dot(dO, O))`. The pinned Frontend v1.33.0 Composite
graph explicitly reduces the positive product, and the planner preserves
that graph's arithmetic. [NVIDIA native dSink reduction](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/attention/sdpa_bwd_sm120.html) · [Frontend v1.33.0 source](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/scaled_dot_product_flash_attention.h)

The RTX 3080 tests compare dSink and dQ/dK/dV against CPU references for
both paths and replay the captured kernels. The Composite test also
checks dBias and uses the O and LSE produced by the GPU forward graph.

Ragged offsets and arbitrary score modifiers remain outside this coverage.
[SDPA test](../tests/cudnn_sdpa.cpp) · [NVIDIA Backend graph API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-sdpa-bwd-descriptor)

### cuDNN legacy OpTensor

The FP32 legacy OpTensor path runs ADD, MUL, MIN, MAX, SQRT and NOT on the
handle stream, with strided rank-4 and rank-5 tensors and broadcast
dimensions. RTX 3080 checks cover all six operations and alpha/beta scaling.
The legacy AddTensor, ScaleTensor and SetTensor paths run strided FP32
updates on the handle stream. AddTensor accepts matching FP16 or BF16 inputs
with FP32 arithmetic. ScaleTensor performs in-place FP16 or BF16 scaling through
the same low-precision path, and SetTensor fills FP16 or BF16 output with an
FP32 host scalar through the pointwise host-value path. Rank-4 RTX 3080 tests cover
strided broadcast, bit-exact output rounding against a CPU reference, guard
values, and zero beta with a non-finite old C. FP32 tests also cover pitched
output and in-place scaling. The version query
`cudnnGetCudartVersion` returns the linked Runtime version.
[OpTensor test](../tests/cudnn_op_tensor.c) · [Tensor utilities](../tests/cudnn_tensor_utilities.c)

### cuDNN API coverage

The x86_64 library exports all 239 public C functions declared in the six audited cuDNN 9.28.1 component headers. Supported operations, data types and layouts are described below. [Export audit](../tests/audit-cudnn-exports.py)

### cuDNN Frontend execute-time shape overrides

The NVIDIA cuDNN Frontend v1.33.0 fixture builds one FP32 operation graph at
base dimensions M/K/N = 9/5/7, with A/B/Y row pitches 8/9/10. It reuses that
plan at M/K/N = 3/4/5 with pitches 6/7/6 and M/K/N = 18/6/8 with pitches 9/11/12.
The graph is matmul → bias add → ReLU. The override set supplies dimensions
and strides for the graph inputs, virtual intermediates, bias, and output.
All three shapes matched an independent CPU reference on the RTX 3080.

This path enables `CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED`
(attribute 805) on the graph, then passes the selected tensor UIDs, dimensions,
and strides at execution time. NVIDIA describes this contract separately from
build-time dynamic shapes in its [Dynamic Shapes and Kernel Cache documentation](https://docs.nvidia.com/cudnn/latest/utilities/dynamic-kernel-cache/).

Workspace is specialization-specific. The plan's static
`CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE` reports 1024 bytes for the declared
base shape, while the Frontend runtime workspace query for the smaller override
returns 512 bytes. The larger override needs 2048 bytes. The no-override
base-shape query and replay return 1024 bytes again. Query and allocate workspace
for the shape used in each invocation.

The smaller shape was captured into a three-node CUDA Graph and replayed twice.
For the second replay, another stream updated the input matrix and the graph
stream waited on its CUDA event. Both replays matched independent CPU results
and preserved output guards and row padding. The captured graph keeps its
geometry across replays.

Unknown and duplicate override UIDs, mismatched shape and stride ranks, and a
workspace one byte too small were rejected before the output changed. These
results cover this FP32 graph and the tested RTX 3080 (`sm_86`).
Run `make -C cuda test-cudnn-dynamic-shape` with `CUDNN_FRONTEND_CPPFLAGS` set
for the official cuDNN Frontend, cuDNN, and CUDA headers.
[Fixture](../tests/cudnn_dynamic_shape.cpp)

### cuDNN Frontend dynamic kernel cache

Graphs built with `CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED` can
share an explicit Frontend `KernelCache` in the same CUDA context. Plan
finalization resolves the required pointwise and Bernoulli kernel handles
from the shipped cubin. The cache retains those handles by kernel ABI.
Each plan still has its own tensor dimensions and workspace.

On RTX 3080, five independently built FP32 NEG → ReLU graphs matched
CPU references and preserved the output guards and row padding. Two
contiguous shapes shared the first entry. The first pitched layout
inserted a second entry and the next pitched layout reused it. The public
engine-config query reported a miss before each insertion and a hit for
both layout variants after insertion. Two host threads with independent
cuDNN handles and streams also reused the finalized cache without
changing its revision.

The full-engine hit query covers plans whose kernels all use this cache.
Mixed graphs can use the cached pointwise or Bernoulli kernels alongside
the other operators' execution paths.

The official Frontend `KernelCache::to_json()` and `from_json()` use a
versioned NVK cache record. The record stores kernel ABI identifiers and
the SHA-256 of the module image actually passed to the CUDA loader. A new
process can finalize the restored descriptor before creating a CUDA handle,
then bind the saved entries to the current context when building a plan.
The Backend reports the required buffer size on a short read and rejects
malformed JSON, an unknown format version and an image digest mismatch.

The RTX 3080 round-trip test saved a dense entry, restored it in a new
process, and matched CPU output on a cache hit for a different shape.
The restored cache started at revision 0. Inserting a pitched entry
advanced it to 1, and a second round trip retained both entries. The NVK
format covers the shipped kernels described here. NVIDIA-specific cache
files and runtime compilation are outside this implementation.
[Fixture](../tests/cudnn_dynamic_shape.cpp)

### cuDNN legacy divisive normalization

`cudnnDivisiveNormalizationForward` and
`cudnnDivisiveNormalizationBackward` support FP32 tensors in the
`CUDNN_DIVNORM_PRECOMPUTED_MEANS` mode. Each spatial window is centered
using the output site's supplied mean. Boundary windows are clipped to the
valid input while normalization uses the full window volume. Forward
uses the uncentered input as its numerator. Backward computes the input
and mean gradients independently.

The RTX 3080 fixture verified 288 values across two noncontiguous rank-4
layouts with maximum absolute error below 2e-7. It compared output with
an independent CPU formula and both gradients with central differences.
It also checked output padding, in-place forward, optional mean gradients
and independence from scratch initialization. The CPU oracle additionally
covers rank 5, odd and even windows and omitted means. Reference inputs
reflect the equation observed in NVIDIA's embedded PTX. Execution of the
original NVIDIA library has no passing GPU comparison.
[Hardware fixture](../tests/cudnn_divnorm_gpu.c) ·
[Numerical comparison](../tests/check-cudnn-divnorm-gpu.py) ·
[CPU oracle](../tests/cudnn_divnorm_cpu_oracle.c)

### cuDNN legacy FusedOps

The 12 legacy FusedOps entry points support the plan and parameter-pack
lifecycle for `CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE`. The RTX 3080
fixture compiled with the official headers covers spatial and
spatial-persistent FP32 per-channel tensors, rank-4 and rank-5 strided
layouts, independently optional scale and bias outputs, and error paths.
The operation runs on the handle's stream and requires zero caller
workspace. Other FusedOps operations remain open.
[FusedOps GPU regression](../tests/cudnn_legacy_fusedops_bn_finalize_gpu.c)

`cudnnBackendPopulateCudaGraph` records a finalized plan into an empty CUDA
graph. `cudnnBackendUpdateCudaGraph` replaces captured pointers for the same
plan and topology while preserving graph node handles. Pointwise engines
advertise native CUDA Graph support. The RTX 3080 test built with the official
headers replays FP32 add/ReLU, validates a rejected update, and replays with
changed buffers after destroying the original graph and plan. Keep the
cuDNN handle and the buffers alive through replay. The test also updates a
clone and replays a second-generation clone after the source graph and its
plan reference have been released. [Native graph regression](../tests/cudnn_graph_cuda.c)

Legacy Spatial Transformer supports FP32, FP16 and BF16 2D affine-grid and
bilinear-sampler forward and backward. Theta and grid use FP32, while tensor
storage follows the spatial-transformer descriptor. Low-precision paths use
FP32 arithmetic and round at storage boundaries. The RTX 3080 regression built
with the official headers checks rectangular input and output, NCHW-to-NHWC
sampling, explicit streams, alpha/beta scaling, pre-write rejection, exact
corners, partially padded samples, low-precision gradients and both storage
formats. The CPU oracle defines the normalized-coordinate and zero-padding
checks. NVIDIA library boundary and low-precision bit-for-bit parity remain
unverified. [Spatial Transformer regression](../tests/cudnn_spatial_transformer_gpu.c)

`cudnnQueryRuntimeError` supports null-tag RAWCODE, NONBLOCKING and BLOCKING
queries. It reports completed FP32 legacy Spatial Persistent BatchNorm
forward-training overflow through the handle's diagnostic state. The RTX 3080
regression covers asynchronous polling, stream switching, read-and-clear,
and BatchNorm capture and replay. During capture the batch-normalization
kernel omits overflow telemetry. [Runtime error regression](../tests/cudnn_runtime_error.c)

CTC supports FP32 loss and gradients for packed time-major tensors of shape
`[T,N,A]` or the equivalent trailing-singleton `[T,N,A,1]`. The legacy
interface stages host labels. The v8 interface reads labels and lengths
from device memory on the selected stream. Official-header RTX 3080 tests
match a CPU oracle that enumerates valid CTC paths, cover repeated labels
and varying input lengths, and verify v8 CUDA Graph replay and output
guards. [CTC regression](../tests/cudnn_ctc_gpu_regression.c) · [NVIDIA CTC API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-adv-library.html#cudnnctcloss-v8)

GNN AggSimple supports FP32 SUM, MEAN, MAX and MIN forward and backward
with CSC graphs and 32- or 64-bit indices. The MAX/MIN path saves winning
positions for the backward pass and handles node, edge and concatenated
features. This SDK chooses the first CSC position for ties, propagates
the first NaN and uses position −1 for empty neighborhoods. These position
and edge-case policies have no vendor-library comparison.
[SUM/MEAN regression](../tests/cudnn_gnn_agg_simple_cuda.c) · [MAX/MIN regression](../tests/cudnn_gnn_agg_maxmin_cuda.c)

`cudnnGnnMhaGatForward` runs FP32 multi-head graph attention on CSC inputs
with 32-bit or 64-bit indices, optional edge features and masks, and
concatenated or averaged heads. The RTX 3080 fixture compares output and
scores to a CPU implementation for both index widths and seven activations.
[GAT forward test](../tests/cudnn_gnn_mha_gat_cuda.c)

`cudnnGnnMhaGatBackward` computes FP32 node, edge and attention-weight
gradients. The RTX 3080 test covers mapped edges, dropout, the upstream
attention gradient, concatenated and averaged heads, and both atomic and
deterministic workspace paths. The SDK stores logit and probability
gradients in the two halves of `gradSmScores`. Those scratch values have
yet to be compared with NVIDIA's implementation.
[GAT backward test](../tests/cudnn_gnn_mha_gat_backward_cuda.c)

`cudnnGnnMhaGatV2Forward` supports FP32 with the same index widths, optional
edge features and dropout, and concatenated or averaged heads. The RTX 3080
test checks output, saved activation vectors, logits and softmax against a CPU
oracle, including mapped edge order and individual destinations with zero
degree. A nonempty destination set requires at least one edge.
FP32 backward uses the saved activations and scores. RTX 3080 tests compare
node, edge and attention-weight gradients with the CPU reference, covering
atomic and deterministic reductions and CUDA Graph replay. Initialize the
kernel outside capture before capturing a call. The SDK uses the two halves
of `gradSmScores` for the logit and pre-dropout probability gradients.
NVIDIA-level comparison of these scratch values and of non-finite inputs
remains pending.
[GATv2 forward test](../tests/cudnn_gnn_mha_gat_v2_cuda.c) · [GATv2 backward test](../tests/cudnn_gnn_mha_gat_v2_backward_cuda.c) · [NVIDIA GAT and GATv2](https://docs.nvidia.com/cudnn/latest/operations/gnn/mha_gat/)

Legacy `cudnnMultiHeadAttnForward` runs FP32 inference without dropout.
It includes attention descriptor creation, configuration, queries and
destruction, along with inference buffer and weight queries. The RTX 3080
test covers projections and biases, a no-projection configuration, residuals,
non-default sequence axes, variable lengths, clipped attention windows and
single-query execution. Inference buffer queries omit the training reserve
size output. Weight queries cover projections and biases, with a null
address and zero tensor metadata for disabled weights.
FP32 training supports packed time/batch/beam/vector sequences with one beam
and dropout disabled. Training accepts identity or enabled Q/K/V projections,
matching projected query and key widths, an output projection and optional
projection biases. Forward saves intermediates in caller-allocated reserve.
`cudnnMultiHeadAttnBackwardData` computes dQ, dK and dV.
`cudnnMultiHeadAttnBackwardWeights` computes enabled matrix and bias
gradients with ADD or SET, after backward data on the forward stream.
RTX 3080 tests built with the official headers compare identity and projected
configurations with a CPU reference, including two independent streams,
reserve reuse and inference.
[Legacy MHA test](../tests/cudnn_attn_f32_gpu_regression.c) · [NVIDIA cuDNN Advanced API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-adv-library.html)
[Legacy MHA training regression](../tests/cudnn_mha_training_f32_gpu_regression.c)

The subquadratic library supports contiguous FP32 depthwise causal Conv1d
forward and backward in NHW and NWH order, with bias and identity or SiLU activation.
Supported kernel sizes are 2–8, 16, 32, 64, 128 and 256. Backward accumulates
weight and bias gradients. The NVIDIA-header RTX 3080 regression compares
forward results and input, weight and bias gradients to a CPU reference.
It uses two explicit streams and checks guard values and rejected calls.
[NHW regression](../tests/cudnn_causal_conv1d_gpu_regression.c) · [NWH regression](../tests/cudnn_causal_conv1d_nwh_gpu_regression.c)

B2B causal convolution supports FP32, FP64, FP16 and BF16, with projection
widths 2–32 and mixer widths 2–256. Forward writes the mixer-plus-skip
intermediate and the gated output. Backward writes the input gradient and
accumulates both weight gradients and the skip-bias gradient. Parameter
gradients use FP64 for FP64 inputs and FP32 for the other input types.
The RTX 3080 fixture checks both outputs and all four gradient buffers against
a CPU reference, including a two-stream event dependency and two CUDA Graph
replays.
[B2B forward and backward regression](../tests/cudnn_b2b_causal_conv1d_gpu.c) · [NVIDIA causal Conv1d](https://docs.nvidia.com/cudnn/operations/CausalConv1d/)

The medium FFT causal Conv1d forward uses cuFFT overlap-add with FP64
arithmetic for FP64, and FP32 arithmetic for FP32, FP16 and BF16.
It accepts contiguous batch-channel-time inputs. Filter widths are powers
of two starting at 128, with limits of 4,096 for FP64, 8,192 for FP16/BF16
and 16,384 for the SDK's FP32 path on sm_86. Sequence lengths must be
divisible by the filter width.
Filters use the FFT convention with tap zero at the current sample.
The RTX 3080 tests cover all eight FP32 widths, maximum sizes for the
other inputs, rejection above those limits, multichannel inputs and CUDA
Graph replay. Initialize the module and required plan outside capture.
Scratch is allocated and released in stream order.

The medium FP32 backward overwrites both the input and filter gradients.
The RTX 3080 fixture built with the official headers checks a multichannel
case against a CPU oracle, all seven filter widths from 128 through 8,192,
and both cold-capture rejection and warm-plan replay.
[Forward regression](../tests/cudnn_fft_causal_conv1d_gpu.c) · [Backward regression](../tests/cudnn_fft_causal_conv1d_backward_gpu.c) · [NVIDIA FFT causal Conv1d](https://docs.nvidia.com/cudnn/operations/FFTCausalConv1d/)

FP32 LongFFT causal Conv1d supports the size query, forward and backward
for contiguous tensors with equal sequence and filter lengths. Lengths
are powers of two from 4,096 through 8,388,608 on sm_86. Forward saves the
signal and filter spectra in caller-allocated reserve. Backward reads that
reserve and writes both gradients. The RTX 3080 fixture compares outputs
and gradients to a CPU reference at length 4,096, tests an event dependency
between two streams, and replays a warmed CUDA Graph.
Separate impulse tests passed at lengths 65,536, 1,048,576 and 8,388,608.
[LongFFT GPU regression](../tests/cudnn_longfft_causal_conv1d_gpu.c)

Legacy RNN descriptor creation, configuration, clip settings and queries
support host-side metadata for FP16, FP32 and FP64 data descriptors.
Rank-three tensor descriptors round-trip dimensions and strides, including
the time-major shape used by ATen CTC.
[RNN descriptor regression](../tests/cudnn_rnn_descriptor.c) · [Tensor metadata regression](../tests/cudnn_metadata.c)

FP32 vanilla TANH RNN inference and training support the standard algorithm,
one layer, one direction, double bias and sequence-major unpacked data.
The official-header training fixture checks sequence outputs, hidden states,
input and hidden-state gradients, and weight gradients in ADD and SET modes.
It exercises explicit device lengths, lengths from the descriptor, and full
lengths supplied by default. The reference tests include zero-length and
padded sequences.
[TANH inference](../tests/cudnn_rnn_tanh_f32_cuda.c) · [TANH training](../tests/cudnn_rnn_tanh_training_f32_cuda.c)

`cudnnBuildRNNDynamic` supports FP32 `PERSIST_DYNAMIC` TANH inference
for a single unidirectional layer with fixed sequence lengths. NVRTC
compiles a CUBIN specialized for the current GPU and minibatch.
`cudnnRNNForward` uses the compiled kernel for that minibatch. The official
header fixture tests repeated builds, minibatch matching, full-length sequence
outputs and final states on RTX 3080. The dynamic path uses the SDK's NVRTC
compiler cache. Standard TANH training continues to use its prebuilt kernels.
[Dynamic RNN GPU regression](../tests/cudnn_rnn_dynamic_f32_cuda.c)

LSTM inference and training support FP32, one layer, one direction, double
bias, no projection, and sequence-major unpacked data. For variable lengths,
pass the device sequence-length array. The SDK stores activations in its
training reserve and computes gradients via `cudnnRNNBackwardData_v8` followed
by `cudnnRNNBackwardWeights_v8`. The RTX 3080 tests built with the official
headers check sequence outputs, final states, input and state gradients,
and weight gradients. Gradients are checked for ADD and for the SDK's
SET mode.
[Inference test](../tests/cudnn_rnn_lstm_f32_cuda.c) · [Training test](../tests/cudnn_rnn_lstm_training_f32_cuda.c)

`cudnnReorderFilterAndBias` supports the `CUDNN_NO_REORDER` filter-only
case for rank-4 INT8x32 NCHW_VECT_C descriptors. The RTX 3080 test checks
the byte count, explicit-stream copy, output guards, and invalid buffer
ranges. The default permutation and bias reordering remain open.
[Filter reorder regression](../tests/cudnn_reorder_filter_gpu.c)

`cudnnDeriveNormTensorDescriptor` derives one-group parameter shapes for
rank-4/5 tensors and promotes FP16 parameters to FP32. `cudnnTransformFilter`
reuses the strided tensor transform for rank-4 FP32 KCRS and KRSC filters
with zero padding and no folding. The RTX 3080 regression checks layout,
alpha/beta scaling and rejection of overlapping filter buffers.
[Descriptor and filter regression](../tests/cudnn_derive_filter_regression.c)

The legacy tensor transform supports rank-4 and rank-5 FP32, FP16 and BF16 with independent strides and alpha/beta scaling. The rank-5 path uses a separate 96-byte kernel ABI and preserves the original rank-4 80-byte entry. RTX 3080 regressions cover padded NCDHW strides, source preservation, destination gaps and guards for all three storage types. Cross-channel LRN runs FP32 rank-4 forward and backward with independently padded layouts and odd or even windows. FP32 rank-4 fused convolution uses `IMPLICIT_GEMM` and ReLU with either a separate residual or a residual that aliases the output. NVIDIA cuDNN Frontend tests also exercise Backend TANH, SIGMOID, ELU and SWISH with mixed storage. [Rank-4 tensor transform](../tests/cudnn_transform_tensor.c) · [Rank-5 tensor transform](../tests/cudnn_transform_tensor_rank5_gpu.c) · [LRN](../tests/cudnn_lrn_reference.c) · [Fused convolution](../tests/cudnn_convolution_bias_activation.c) · [Frontend](../tests/cudnn_frontend.cpp)

`cudnnIm2Col` accepts ungrouped rank-4 NCHW tensors with matching FP32, FP16 or BF16 input and filter storage, positive independent input strides and FP32 convolution math. It writes a packed matrix with one row per batch/output position and one column per input channel/filter position, using the source storage type for the output. The RTX 3080 regression covers rectangular filters, padding, stride, dilation, both convolution modes and CUDA Graph replay for all three storage types. It compares the matrix to a CPU implementation and its product with packed OIHW filters to an independent direct convolution. Vendor-library byte parity remains unverified. [Im2col test](../tests/cudnn_im2col.c) · [NVIDIA cuDNN im2col API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-cnn-library.html#cudnnim2col)

Legacy ReduceTensor supports rank-4/5 ADD, MUL, MIN, MAX, AMAX, AVG, NORM1
and NORM2 with zero workspace, FP32 computation and FP32 or FP16 input and
output storage. Scaling multiplies the reduction result by alpha before
adding beta times the previous output. MIN/MAX select the index from the
unscaled input. RTX 3080 tests cover FP16-to-FP32 and FP32-to-FP16
conversions, FP16-to-FP16 output, negative alpha and guarded strides.
Backend reductions continue to use FP32 storage.
[Mixed reduction test](../tests/cudnn_reduce_half_float.c)

For MIN/MAX the SDK can return one unsigned 32-bit index per logical output, flattened over the reduced axes. RTX 3080 checks cover padded strides, multi-axis indices, ties, and both NaN modes. The SDK picks the lowest flattened index for ties and the first NaN in propagation mode. All-NaN slices in ignore mode return the operation identity with index `UINT32_MAX`. The index-buffer layout and edge policies still need a vendor-library comparison. [NVIDIA cuDNN ReduceTensor API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnreducetensor) · [Reduction test](../tests/cudnn_reduce.c)

Legacy Dropout supports FP32 rank-4/5 tensors with independent strides, forward mask generation, backward mask reuse and restoring the SDK's RNG state. Saved state and reserve-space buffers use an SDK-specific format. The RTX 3080 regression verifies 756 elements with padded strides, stream switching, state restoration, zero probability and buffer guards. The legacy path rejects CUDA Graph capture before submitting work. [Dropout test](../tests/cudnn_dropout.c)

BatchNorm Ex training and backward support `CUDNN_BATCHNORM_OPS_BN` for matching rank-4 and rank-5 FP32, FP16 or BF16 data tensors. Affine parameters, running statistics, and parameter gradients use FP32 storage. This implementation uses the existing training kernels with zero workspace and zero reserve space. RTX 3080 checks include the three size queries, forward output, running statistics, and input, scale and bias gradients for both ranks. Fused activation and residual modes remain outside this implementation. [BatchNorm Ex test](../tests/cudnn_batchnorm_ex.c) · [rank-5 regression](../tests/cudnn_batchnorm_rank5_gpu.c)

The six Legacy Normalization functions support rank-4 and rank-5 FP32 data with the standard normalization-only algorithm and one group. Scale/bias and mean/variance descriptors must have matching shapes and strides. The three size queries report zero workspace and reserve space. Tests compiled against the official 9.28.1 headers cover per-channel and per-activation inference and per-channel training and backward against a CPU reference on the RTX 3080, including NCDHW rank-5 descriptors. [Normalization test](../tests/cudnn_normalization.c) · [NVIDIA cuDNN Normalization API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnnormalizationforwardtraining)

The tensor transform descriptor stores layouts and transform parameters for ranks 3–8. `cudnnInitTransformDest` builds a packed rank-4 or rank-5 output descriptor when the source rank matches. `cudnnTransformTensorEx` supports FP32 rank-4 and rank-5 zero padding and cropping with alpha=1 and beta=0, plus rank-5 no-padding calls with the existing tensor transform's alpha/beta scaling. Rank-5 FP32, FP16 and BF16 D/H/W folding and unfolding are supported with independent positive strides. RTX 3080 tests cover mixed rank-4 and rank-5 padding and cropping, independent strides, scaling, rank-5 D/H/W folding and unfolding in all three storage formats, and rejection of invalid calls before writes. Negative padding implements SDK cropping and still needs a vendor-library comparison. [Tensor transform Ex test](../tests/cudnn_transform_tensor_ex.c)

The four sequence descriptor functions run on the host and round-trip the four-axis layout and batch-major lengths. The regression runs with an invalid renderer path and checks that invalid lengths and duplicate axes leave the descriptor intact. [Sequence descriptor test](../tests/cudnn_seq_data.c)

`cudnnSetCallback` and `cudnnGetCallback` configure a process-wide handler for
SDK error diagnostics. Handlers run synchronously outside the configuration
lock and can reenter the SDK without recursively invoking the callback.
Passing a null handler restores the SDK's default behavior while preserving
the thread-local error report. The public-API test checks error delivery,
severity masking and reentry without a renderer. [Callback test](../tests/cudnn_error_callback.c)

`cudnnGetTensorSizeInBytes` returns the address span of a configured FP32 tensor, including gaps between rows or channels. `cudnnSetTensor4dDescriptorEx` checks the dimensions and strides before changing the descriptor. Softmax forward and backward passed with tight and padded NHWC layouts.

The legacy 2D pooling descriptors support max, deterministic max, average including padding and average excluding padding. Forward and backward ran on rank-4 FP32 tensors with NCHW and padded NHWC strides. Eight numerical cases on the RTX 3080 included overlapping windows, stride two, a rectangular window and cropping with negative padding. The maximum absolute difference from the CPU reference was 4.77e−7 (rounded up). Additional cases checked the two max NaN policies and event ordering. Windows must intersect the input. The input and output buffers must have disjoint address ranges. Both invalid-shape calls left their output intact.

Legacy batch normalization inference uses supplied estimates of the mean and variance for rank-4 and rank-5 FP32 tensors. The RTX 3080 test covers spatial, spatial-persistent and per-activation modes, padded NCHW/NHWC data, derived and explicit parameter strides, alpha/beta accumulation, zero epsilon with positive variance, zero variance with positive epsilon and in-place execution. Six rank-4 cases with 210 outputs each matched a double-precision CPU formula with maximum absolute error below 4.77e−7. The new rank-5 regression covers NCDHW data and derived 1xCx1x1x1 parameters for FP32, FP16 and BF16, with guard regions and storage-aware comparisons. Invalid parameters, undersized buffers and unsafe overlaps are rejected before writing. These results cover inference using the legacy C API. [FP32 hardware test](../tests/cudnn_batchnorm.c) · [Rank-5 hardware test](../tests/cudnn_batchnorm_inference_rank5_gpu.c)

Rank-4 and rank-5 BatchNorm inference supports FP16 data with FP32 parameters
and BF16 data with BF16 parameters. The computation and host scaling use FP32,
and output is rounded to the data type. The RTX 3080 regression checks rank-4
spatial and per-activation modes plus rank-5 spatial mode, distinct padded
strides, in-place and out-of-place buffers, and rejection of a mismatched output
descriptor. [Mixed inference regression](../tests/cudnn_batchnorm_inference_mixed_gpu.c)

Backend Resample forward and backward support FP32, FP16, and BF16 rank-4 tensors with positive nonoverlapping strides, integer window and stride, and separate pre- and post-padding. The three modes are max pooling and average pooling with either divisor convention. For training, max pooling writes signed 8-, 32- or 64-bit window-relative indices and uses them in backward, or recomputes the winner from the forward input. Equal maxima select the first input in row-major scan order. The index tensor follows the output shape with its own strides. Fraction-valued descriptor attributes are supported when they represent integers.

The RTX 3080 Backend C test compared 364 forward and gradient values with a CPU scatter reference across six configurations, including one CUDA Graph replay. The maximum absolute error was 2.98e−8. The test verified index values and holes and confirmed that an undersized index binding left both output buffers intact. NVIDIA cuDNN Frontend v1.33.0 executed the three Resample modes followed by ReLU, checking 24 results and eight max indices. Fractional resampling and interpolation remain open. Average excluding padding requires each window to intersect the input.
[NVIDIA Resampling](https://docs.nvidia.com/cudnn/latest/operations/Resampling/) · [Backend validation](../tests/cudnn_graph.c) · [Frontend validation](../tests/cudnn_frontend.cpp)

The FP16 and BF16 paths use FP32 arithmetic and round destinations to the declared storage type. Tensor size queries and span validation use the two-byte element width. The RTX 3080 checks covered two-byte-aligned pitched buffers and full guard regions. Backend C matched all 520 stored forward and gradient values bit for bit, including indexed max pooling and CUDA Graph replay in both formats. NVIDIA cuDNN Frontend v1.33.0 matched 48 additional low-precision forward values and 16 max indices. The legacy API matched all 480 tested output and gradient values, including FP32 alpha/beta scaling, event-ordered cross-stream execution, and averaging with absent X/Y in backward. The legacy tests checked a mixed-type rejection with intact output, ties rounding in both directions to even and preservation of the smallest positive subnormal in each format. Other graph operators retain their individual data type limits.
[Legacy pooling contract](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-ops-library.html#cudnnpoolingforward) · [Pooling test](../tests/cudnn_pooling.c)

The legacy tensor Nd setters and getter accept rank-4 and rank-5 FP32, FP16 and BF16 descriptors. The packed setter computes NCHW/NCDHW or NHWC/NDHWC strides. The explicit setter retains caller strides. The pooling Nd calls configure and query 2D and 3D windows and derive the matching output dimensions. Volumetric pooling uses independent depth, height, and width windows, strides, and padding. Backend Resample supports distinct pre- and post-padding, and its max index is a row-major offset in the full 3D window. `cudnnDeriveBNTensorDescriptor` now derives rank-4 and rank-5 parameter descriptors, using FP32 parameters for FP16 input and the input type for FP32 or BF16 input while preserving detected channel-last packing.

On the RTX 3080, 18 legacy and Backend volume configurations verified 3,384 output and gradient values against a CPU scatter reference, with 216 window-relative max indices and CUDA Graph replay in all three storage formats. FP32 errors stayed within 1e−6, and the FP16 and BF16 values matched storage bits. The tests covered packed and padded rank-5 layouts, descriptor round trips, and rejection of a 2D output-dimension request on a 3D descriptor. NVIDIA cuDNN Frontend v1.33.0 inferred rank-5 output shapes and ran nine forward configurations with 216 verified output values and 72 max indices. Other legacy operators remain subject to their individual rank limits.
[NVIDIA pooling descriptors](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-ops-library.html#cudnnsetpoolingnddescriptor) · [Backend and legacy validation](../tests/cudnn_graph.c) · [Frontend validation](../tests/cudnn_frontend.cpp)



FP32 rank-4 and rank-5 batch normalization training computes population variance for normalization and sample variance for the running average. Backward computes input, scale and bias gradients and can reuse saved statistics or recompute them. Spatial-persistent mode uses the same reduction as spatial mode. The RTX 3080 test used 255 samples per channel in the rank-4 spatial case, and also covered per-activation statistics, distinct alpha/beta blends, exact in-place output or input gradients, and a CUDA event connecting separate streams. Four cases checked 3,060 forward values and 3,588 gradient values, plus saved and updated statistics. The largest absolute error against a double-precision CPU reference and finite differences was below 5.22e−7. Non-overlapping positive-stride outputs and statistic tensors are required. The saved statistics use FP32 storage, so large offsets with small variation can affect cached gradients. Legacy FP16 and BF16 data support rank-4 and rank-5 training and backward APIs with FP32 affine parameters and statistics. RTX tests cover the Ex API, two-byte data buffers, rank-5 NCDHW layouts, output and gradient values, and untouched padding. [FP32 test](../tests/cudnn_batchnorm.c) · [Mixed-precision test](../tests/cudnn_batchnorm_training_mixed_gpu.c) · [Rank-5 test](../tests/cudnn_batchnorm_rank5_gpu.c)

Backend batch normalization inference follows the descriptor contract used by NVIDIA cuDNN Frontend v1.33.0. It reads the supplied channelwise mean, inverse standard deviation (the `INV_VARIANCE_DESC` input), scale and bias. It accepts rank-4 and rank-5 FP32 input and output tensors with nonoverlapping strides. Each parameter tensor has the same rank as the data, with channel extent C and singleton dimensions on all other axes. A C client submitted the ReLU, normalization and scale-producing ADD descriptors in reverse dependency order. The execution plan resolved both virtual tensors and matched all eight CPU results on a nonblocking stream. The Frontend C++ client also matched 90 outputs for rank-4 normalization plus ReLU and 180 outputs for standalone rank-5 normalization, including pitched strides and independently strided parameters. The rank-5 node required zero workspace. The client verified that an undersized statistics binding left the destination intact. [NVIDIA Frontend operation](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/batchnorm_inference.h) · [Frontend validation](../tests/cudnn_frontend.cpp)

The Backend batch normalization training-forward descriptor supports rank-4 and rank-5 FP32 tensors with per-channel statistics. It takes epsilon and optional momentum as FP32 host scalars through the variant pack. It can produce the normalized output, saved mean and inverse standard deviation, and separately strided running mean and sample variance. Frontend v1.33.0 executed the rank-4 plan three times with momentum 0, 0.25 and 1. An inference node in that plan consumed the saved training statistics. The rank-5 case used an embedded epsilon and passed virtual statistics to backward. The tests compared 3,600 data outputs and 36 statistic values against independent double-precision CPU calculations, with a maximum absolute error below 2.39e−7. Unreadable host scalar addresses, negative epsilon and out-of-range momentum left output intact. Multi-GPU peer statistics remain open. [NVIDIA Frontend operation](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/batchnorm.h) · [Frontend validation](../tests/cudnn_frontend.cpp)

Backend batch normalization backward produces input, scale and bias gradients for rank-4 and rank-5 FP32 tensors. The Frontend client sends saved mean and inverse standard deviation from the training forward node to backward in the same plan. It checks 2,094 gradient values against CPU central differences of a double-precision forward loss, including independent gradient strides and padding. The combined forward, statistic and gradient checks had a maximum absolute error below 2.39e−7. The C client exercises the optional recomputation path on a nonblocking stream, supplying a host epsilon and verifying 12 gradients. The test rejects missing saved statistics and epsilon at descriptor finalization and negative epsilon before any write. [NVIDIA Normalizations](https://docs.nvidia.com/cudnn/latest/operations/Normalizations/) · [Frontend validation](../tests/cudnn_frontend.cpp) · [Backend validation](../tests/cudnn_graph.c)

The standalone legacy activation calls support FP32 sigmoid, ReLU, tanh, clipped ReLU, ELU and Swish for positive-stride rank-4 and rank-5 tensors. The RTX 3080 ReLU tests covered NaN policy, signed zeros, zero-beta NaN targets and in-place aliases. For the five additional modes, an official-header C client queued forward then backward on one nonblocking stream with NCHW input and NHWC output. Eight configurations (including four Swish beta values) each checked 12 forward values and 12 gradients against double-precision CPU functions and central differences. The rank-5 NCDHW regression covered all six modes in FP32, FP16 and BF16 for forward and backward calls with guard regions. The largest absolute error was below 2.39e−7 for each direction in the rank-4 finite-difference suite. The finite-difference samples avoid the piecewise boundaries. The tests do not establish bitwise parity with NVIDIA's cuDNN implementation.

### Versioned Driver lookup

The two Driver entry-point ABIs and the Runtime query share 137 versioned entries for 124 base names. The version thresholds match the published CUDA 12.9 function-pointer typedefs. For every entry, the resolved legacy and per-thread function pointers matched the exported symbols. The tested CUDA 12.9 client resolves the correct regular context and stream query signatures across version boundaries, launches a kernel using the per-thread default stream and checks 65 values and two guard words. The same client passed with the bundled and NVIDIA headers, each compiled for legacy and per-thread default streams. Queries for unavailable features and newer API versions return a null function pointer. From API version 12.4, `cuFuncGetParamInfo` reports parameter offsets and sizes from the loaded cubin. The Driver supports offset-only queries. The matching Runtime call resolves registered host functions. RTX 3080 checks read the vector kernel’s four parameters, the 1-, 2-, 3-, 4-, 5- and 8-byte arguments of the legacy launch fixture, and the pooling kernel’s 168-byte argument.

### Per-thread default-stream memory and launches

The CUDA 12.9 Runtime PTDS entries for linear and pitched copies and byte
fills select the per-thread default stream. Runtime kernel and extended
kernel launch and stream query entries select that stream for a null handle.
The SDK still uses one CUDA owner host thread and one shared GPU queue.

Pageable host-to-device copies retire the selected stream's prior work
before staging the source. Pinned host-to-device operations wait for
completion. Device-to-host operations complete before returning, using GPU
staging for a pageable destination. Device-to-device copies and device fills
can be recorded in a PTDS capture. Calls that require host access or stream
completion reject capture of the selected stream. Mapped pinned-host fills
complete before the CPU can read the result. Legacy entry points retain
their existing behavior. [NVIDIA synchronization rules](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/api-sync-behavior.html) · [NVIDIA default streams](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/stream-sync-behavior.html)

RTX 3080 checks cover staging, guarded linear and pitched transfers, recorded
copy and fill nodes, capture isolation and a dependent ordinary and extended
kernel launch. The complete graph regression runs with official CUDA 12.9
headers in both default-stream modes. All 27 PTDS/PTSZ variants declared by
those headers for already-exported Runtime entry points are present in the
library's symbol table. [Driver test](../tests/driver_proc_address.c) · [Runtime launch test](../tests/runtime_launch_config.c) · [Pitched-copy test](../tests/pitched_copy.c)

### CUDA virtual memory

The Driver reserves GPU virtual addresses, allocates 64 KiB-granular
device-local physical storage separately, and binds it through Vulkan
sparse buffers on a compatible NVK renderer. Mapped ranges start with no
access. Read/write access binds the physical pages and revocation unbinds
them. The RTX 3080 test covers copying across two mappings, running a
cubin with those device pointers, rejecting gaps before submission,
out-of-order unmapping, remapping and handle lifetimes. This renderer
limits one reservation to 4 GiB. Read-only access, shareable handles,
and partial mapping permissions remain open. An additional GPU test
verifies simultaneous aliases where the renderer exposes sparse aliasing.
[Hardware test](../tests/driver_vmm.c)

### Driver graph dependencies

The Driver supports querying incoming and outgoing dependencies, adding and
removing edges, and inspecting CUDA 12.3 edge metadata through the v2
entry points. The matching Runtime APIs expose the same operations and edge
metadata. Graph executables keep their own dependency snapshot. RTX 3080
regressions cover graph replay after source edits, cycle and duplicate
rejection, and exact removal of annotated edges. Edges that require early
programmatic launch can be inspected and edited. Graph instantiation and
executable updates reject those scheduling modes.
[Driver test](../tests/cuda_graph.c) · [Runtime test](../tests/runtime_graph_dependencies.c)

### Driver and Runtime fatbin loading

The loader prefers an sm_86 cubin and can compile compatible PTX using the
configured nvJitLink worker. Runtime registration keeps the selected bytes
and loads them lazily in the current context. The reader checks the complete
declared range, including fatbins spanning multiple readable mappings.

The RTX 3080 tests use NVIDIA nvFatbin 12.9.82 to generate PTX-only, cubin-only
and mixed images in Zstandard and raw-LZ4 modes. Vector-add results and output
guards are checked through Driver file and memory loading and Runtime
registration. The CPU tests exercise malformed frames and inaccessible memory
at a mapping boundary.
[CPU fixtures](../tests/test_module_fatbin.py) · [GPU fixture](../tests/module_fatbin_gpu.c)

PTX JIT tests cover Driver module loads, Driver linking and Runtime library
loads from memory and files. All 257 outputs and both guards match on the
RTX 3080. Module and library loads return verbose nvJitLink information
through the caller's bounded log buffer, including the written length. The
regression tests full and truncated logs and checks quiet file loading. The
Driver linker test also checks that importing the returned
image leaves its bytes unchanged. The register-limit regression links a
PTX kernel through nvJitLink 12.9.86. It uses 38 registers without a cap and
29 with `CU_JIT_MAX_REGISTERS=32`. A request of zero produces 22 registers
after nvJitLink applies the minimum for sm_86. All three linked images
produce the same exact integer result on the RTX 3080. Module loading and
Driver/Runtime library loading from memory or a file also produce 29
registers under the 32-register cap and the same integer result.
[JIT options test](../tests/cuda_jit_flags_gpu.c) · [Register-limit test](../tests/driver_link_max_registers_gpu.c)

### CUDA Driver module function queries

`cuModuleGetFunctionCount` and `cuModuleEnumerateFunctions` enumerate a
loaded module's executable entry points. `cuFuncGetName` and
`cuFuncGetModule` query each function's name and owner. The RTX 3080 test
checks consistency with named lookup, invalid and stale handles, and the
CUDA 12.9 resolver version gates.
[Module function test](../tests/driver_module_introspection.c)

### CUDA Driver libraries and kernel handles

`cuLibraryLoadData` and `cuLibraryLoadFromFile` retain cubin, fatbin or
JIT-compiled PTX for use across contexts. With `CUDA_MODULE_LOADING=LAZY`,
the Driver imports a module on first use in a context. With `EAGER`, it also
imports into live contexts at library load and prepares later contexts at
creation. Native kernel enumeration and parameter metadata are available
before a context becomes current.

`cuKernelGetFunction` returns a context-owned function. A `CUkernel` cast to
`CUfunction` also works with `cuLaunchKernel`, which selects the context
owning an explicit stream. A library's kernel handles survive context reset.
`cuLibraryUnload` releases its borrowed modules, functions and device-global
addresses. `cuKernelSetAttribute` can set the dynamic shared-memory limit for
a device. Managed symbols and host universal tables remain unsupported.
[Library test](../tests/driver_library.c) · [Resolver test](../tests/driver_proc_address.c)

### CUDA Runtime libraries

`cudaLibraryLoadData` and `cudaLibraryLoadFromFile` accept cubin, fatbin and
PTX and return a library handle shared with the Driver API. Applications can
enumerate kernels and query context-local globals through the Runtime.
A `cudaKernel_t` can be passed to Runtime launch and function-query APIs.
An explicit stream selects the context for the kernel launch.

`cudaGetKernel` exposes the existing module behind a compiler-registered
host stub. Both launch forms retain the same device and constant globals.
The kernel handle survives Runtime context reset and can resolve a fresh
context module. The per-device dynamic shared memory setting survives reset
within the library's lifetime, and a function-level setting takes precedence.
[Runtime test](../tests/runtime_library.c) · [Registered globals test](../tests/device_globals/runtime_device_globals.cu)

When stream capture prevents unloading a compiler registration, the Runtime
reports the capture error and retains the remaining modules so the caller can
retry with the same registration after capture ends. The registered host stub
is unavailable while cleanup is pending. [Registration test](../tests/module_fatbin_gpu.c)

### CMake client using the CUDA SDK compiler

CMake 4.5.1 built a native x86-64 Mach-O client with the SDK compiler and
strict undefined-symbol checks. The native CUDA-language path also
configured with genuine Clang 21.1.8 compiler identification and the
patched PyTorch v2.8.0 CUDA discovery module. It loaded cuDNN 9.28.1 and
matched all 513 CUDA vector-add results on the RTX 3080. A recursive
PyTorch v2.8.0 checkout generated build targets with CUDA, cuDNN, NVRTC and
Python enabled. The upstream `torch_cuda` targets compiled the Hardshrink
and Softshrink translation units and embedded 28 and 56 sm_86 kernels.
Those exact Mach-O objects passed the ATen Hardshrink forward and backward
tests on the RTX 3080 after linking into the existing C10/ATen host harness.
[CMake toolchain probe](PYTORCH-TOOLCHAIN.md)

### CUDA device globals inside cubins

An sm_86 module with initialized writable and constant data returned
`{7, 5, 8}` on its first RTX 3080 launch and `{8, 5, 9}` on the second.
The test exercises relocation, initialized loads and persistent device writes.
With the NVK module-global bridge, the Driver also resolves writable and
constant symbols by name before loading a kernel function. The address
remains valid until the module unloads. The RTX 3080 probe checks address and
size queries, partial writes, device copies from constant memory, and rejection
after unloading.

The Runtime resolves writable and constant symbols registered by the CUDA
compiler. The probe validates size and address queries, synchronous and
asynchronous copies with offsets, stream ordering, and kernel access in both
default-stream modes. These paths cover symbols stored in supported cubin
sections. [Device global probes](../tests/device_globals/README.md)

### CUDA Driver 2D memory

`cuMemcpy2D_v2`, `cuMemcpy2DAsync_v2` and `cuMemcpy2DUnaligned_v2` share the
linear row-copy implementation and have separate default-stream ABI symbols.
RTX 3080 tests built with official CUDA 12.9 headers exercise byte and row
offsets, padded host/device copies, the 3020 lookup boundary, PTDS/PTSZ
resolution and rejection guards. CUDA array and unified-memory endpoints
remain open. [ABI and hardware test](../tests/driver_copy2d.c)

### CUDA Driver 16-bit and 32-bit fills

`cuMemsetD16`, `cuMemsetD32`, `cuMemsetD2D16`, `cuMemsetD2D32` and
their asynchronous forms write linear device memory. Counts and widths
are in elements, and row pitches are in bytes. The RTX 3080 tests cover
unaligned-to-four-byte 16-bit destinations, guarded row padding, graph
capture and replay, and legacy, PTDS and PTSZ resolver entries. The graph
getters return the original element size and width in elements.
[Fill test](../tests/driver_memset_16_32.c) · [CUDA synchronization behavior](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/api-sync-behavior.html#memset)

### CUDA Driver 3D memory

`cuMemcpy3D_v2` and `cuMemcpy3DAsync_v2`, including their PTDS/PTSZ symbols,
support pitched linear host/device storage and byte/row/slice offsets. RTX 3080
tests built with the NVIDIA 12.9 Driver header exercise the canonical and
per-thread default streams, pinned asynchronous transfers, all four direction
pairs, padding guards and rejection before writes when a virtual-memory row is
unmapped. CUDA array, unified-memory and nonzero LOD copies remain outside
this slice. [ABI and hardware test](../tests/driver_copy3d.c)

### CUDA Runtime 3D memory

`cudaMalloc3D`, `cudaMemcpy3D`, and `cudaMemcpy3DAsync` accept pitched
linear memory, including inferred copy directions, 3D offsets, and the
per-thread default-stream entry points. RTX 3080 regressions verify
synchronous and asynchronous copies, bounds, and CUDA array rejection in
both default-stream modes. [Hardware test](../tests/pitched_copy3d.c)

`cudaMemset2D`, `cudaMemset3D`, their asynchronous and per-thread variants,
and the Driver `cuMemsetD2D8` family fill pitched, linear storage without
overwriting row or slice padding. The backing range is validated before
submission, and a captured fill becomes one CUDA Graph memset node.
`cuGraphMemsetNodeGetParams` and `cudaGraphMemsetNodeGetParams` query a
captured fill that fits the two-dimensional parameter layout. Volumetric
fills can replay, and their full slice geometry has no representation in
these getters. Tests query the same node through both public ABIs.
[Pitched fill test](../tests/pitched_memset.c)

### cuRAND Philox

The host generator `CURAND_RNG_PSEUDO_PHILOX4_32_10` supports seed, offset,
stream, unsigned 32-bit data, FP32/FP64 uniform `(0, 1]`, and FP32/FP64
normal and log-normal. RTX 3080 results
match an independent Philox known-answer reference and are reproducible
across a reset seed and offset. The tests check sample means and variances, and preserve the
FP64 mean when the standard deviation is zero. Exact NVIDIA cuRAND stream ordering is
unverified. [Hardware test](../tests/curand_philox.c)

### NVRTC OptiX IR and PCH queries

The vendor compiler worker forwards `--optix-ir` and returns OptiX IR
through `nvrtcGetOptiXIRSize` and `nvrtcGetOptiXIR`. It also transports
per-program PCH creation status and the required heap size. The CUDA
12.9.86 compiler test retrieves OptiX IR without a GPU launch. PCH-enabled requests share a private compiler worker and its vendor heap.
The vendor compiler explicitly reported creating and then using a 6,930,432
byte PCH with unchanged contents. The CPU test also covers concurrent
requests and session isolation across fork. PCH-using binaries can require
a compatible heap address, so this result covers reuse within one retained
compiler instance.
[OptiX test](../tests/nvrtc_extended_abi.c) · [PCH test](../tests/nvrtc_pch_artifact.c)

`nvrtcSetFlowCallback` receives the NVIDIA compiler's progress callbacks
during `nvrtcCompileProgram`. Returning `1` cancels the active compile with
`NVRTC_ERROR_CANCELLED`. Callback payloads stay in the client process and
the reserved argument is null. The callback must follow NVIDIA's restrictions
on reentering compiler APIs. Clients can also enable the optional C++
`nvrtcGetTypeName` helper with `NVRTC_GET_TYPE_NAME` on Clang and GCC.
The CPU test checks continue and cancellation. The RTX 3080 test runs a
cubin compiled with a callback installed and verifies all 259 output values.
[Callback test](../tests/nvrtc_flow_callback.c) · [RTX test](../tests/nvrtc_compile_run.c)

### CUDA event timing

`cuEventElapsedTime`, `cudaEventElapsedTime` and their `_v2` forms measure GPU
timestamps in milliseconds. The versioned Driver resolver selects
`cuEventElapsedTime_v2` from CUDA 12.8. Each timed record submits a query on the
shared NVK queue. Elapsed-time calls return the CUDA not-ready status while
either record is pending and the invalid-handle status for unrecorded or
timing-disabled events. Blocking event synchronization uses the device fence.
Cross-stream measurements can include any intervening work on the shared
queue.

On the RTX 3080, a client compiled against the NVIDIA CUDA 12.9 headers
measured signed forward and reverse intervals, obtained zero for identical
events and observed `CUDA_ERROR_NOT_READY` during queued memory fills.
Re-record and destruction tests covered pending queries. The Runtime tests
timed a kernel and a two-stream producer and consumer sequence, then compared
the output values and guard words. A queue needs Vulkan timestamp support.
Interprocess events remain open. [CUDA Driver Event API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__EVENT.html) · [Vulkan timestamp queries](https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-timestamps) · [Driver regression](../tests/driver_proc_address.c)

### Stream-ordered memory pools

The Driver and Runtime support default and custom pools on device 0,
stream-ordered allocation and free, per-pool reuse controls, reserved and used
byte accounting and trimming. Cached blocks are Vulkan device allocations.
Submitted work and deferred retirement use the shared NVK queue's serials.
The underlying GPU memory stays allocated until the last possible use has completed.
Explicit trimming and stream/event synchronization reclaim already
completed frees. The Runtime and Driver expose 13 pool calls each, including
the CUDA 11.2 Driver lookup versions and per-thread default stream variants.

On the RTX 3080, a standalone client checked 16,384 GPU-filled bytes with
same-stream reuse, event-ordered cross-stream reuse and ordinary allocation
retirement. It also checked pool selection, reuse controls, reserved memory
after trimming, high-water marks, and cleanup after destroying a pool with
a live allocation. The bundled header build and the NVIDIA CUDA 12.9 header
builds for legacy and per-thread stream modes passed. Pool IPC and host NUMA
pools remain open.
[Memory pool API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) · [Hardware test](../tests/memory_pools.c)

### CUDA Graph memory nodes

Stream capture records allocations and frees from `cudaMallocAsync`,
`cudaMallocFromPoolAsync` and `cudaFreeAsync`. Applications can also
construct and inspect the allocation and free nodes through the CUDA
11.4 Driver and Runtime APIs. A graph allocation has a stable device
address. The SDK reserves its NVK backing when creating the node and
changes the address's CUDA liveness in graph execution order. Executables
keep the backing available after destruction of the source graph.
Allocations left live at the end of a launch can be read or freed outside
the graph. A second launch requires a completed logical free or the
`AutoFreeOnLaunch` flag. Graph trim polls the queue and reclaims inactive
unreferenced buffers after their last submission. Backing retained for a
graph's stable addresses stays reserved. Deferred physical mapping and
physical buffer aliasing across allocations remain open.

The RTX 3080 test verified 16,384 GPU bytes with a cross-stream captured
graph and an explicit graph that frees another graph's allocation. It
checked node parameter ownership, validity after dropping the source
graph, replay with and without automatic free, validation of a missing
host binding, abort cleanup, and zero reserved bytes after the last free.
[CUDA Graph API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__GRAPH.html) · [Hardware test](../tests/graph_memory.c)

### PyTorch C10 on Intel macOS

PyTorch 2.8.0's CMake CUDA discovery expects nvcc and a CUDA Toolkit layout.
The C10 validation project imports the SDK's Runtime library and uses
PyTorch's C10 targets to build Mach-O libc10 and libc10_cuda. Its Darwin
patch accepts the single-priority device range and excludes Linux driver/NVML
integration and CUDA IPC. Both upstream C10 allocation backends build with
the official CUDA headers.

On the RTX 3080, the native caching allocator used a graph private pool
and replayed a vector kernel twice. The `cudaMallocAsync` backend used
C10's cross-stream event dependencies, released allocations before the
final readback synchronization, and trimmed reserved memory to zero. Each
mode verified 258 GPU results with guard words. A separate asynchronous
graph test captured two C10 allocations and one free, used the surviving
output in two replays with automatic free and verified 258 guarded GPU
results. Graph reserved bytes returned to zero after C10 released the
output. With `expandable_segments:True`, the Darwin build exercises its
normal C10 expandable allocator with device-local VMM and checks two grown
physical mappings, ordered GPU work, and cache reclamation.
[PyTorch C10 validation](PYTORCH-C10.md) · [NVIDIA stream priorities](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html)

### PyTorch CUDA toolchain on Intel macOS

The native Darwin CUDA rules use Clang's host ABI compatibility mode for
PyTorch CUDA objects and the Darwin linker for executables, dylibs and
bundles. The ABI probe matches five `TensorBase::const_data_ptr` references
against an Apple Clang C++ object. The patched PyTorch discovery probe loads
the CUDA Runtime and cuDNN and verifies a 513-element GPU vector result.

PyTorch 2.8's `BatchNorm2d` training selects cuDNN for contiguous and
channels-last FP32 and FP16 tensors with FP32 parameters and statistics. The
optional PyTorch patch adds the same cuDNN route for rank-4 BF16 training
with FP32 affine tensors. The fixture checks dispatch for neighboring ranks,
inference, and omitted affine parameters.
Each RTX 3080 test compares 420 outputs, 420 input gradients, the scale and
bias gradients, and updated running statistics with an FP64 CPU reference.
Forward and backward retain the tested layout and data type. Without the
optional patch, PyTorch retains its native CUDA route for BF16 BatchNorm2d.
[Framework test](../tests/pytorch-toolchain/pytorch_batchnorm_training.py) ·
[Patch instructions](PYTORCH-TOOLCHAIN.md#bf16-batchnorm-training-through-cudnn)
The PyTorch 2.8 CUDA objects link into an x86-64 Mach-O `libtorch_cuda`
dylib with Xcode's classic linker (`-Wl,-ld_classic`) and classic Mach-O
rebases (`-Wl,-no_fixup_chains`). A native Python 3.12 extension
initialized the RTX 3080 and matched 513 vector results. It verified
cross-stream events and CUDA Graph replay, including changed inputs,
and all four scalar types with `gesvd`, `gesvdj` and `gesvda`.
PyTorch's FP32 cuDNN Backend convolution matched 504 forward results
against a CPU reference. Engine extraction retains an operation graph
already owned by its engine config after the original graph handle is
released. Native PyTorch elementwise autograd matched 17 CUDA gradients
from its device worker. FP32 cuDNN convolution training matched 504
outputs, 378 input gradients and 108 weight gradients. Two Python
cuDNN workers matched 1,008 convolution results and two cuSOLVER
workers matched six real and complex-case singular values. Two PyTorch host
threads ran FP32 matrix products and both gradients through classic cuBLAS.
The LU solve test compares the solution, status and both gradients against
CPU for single matrices and batches in FP32, FP64, complex64 and complex128.
The pinned PyTorch cuDNN Frontend builds dense attention with batched matmul,
pass-by-value scaling, FP32 reductions and pointwise operations. Causal attention
uses row and column coordinates, a packed integer comparison predicate and
binary selection to apply the mask. FP16 and BF16 inference and training match
a CPU FP32 reference for causal and noncausal attention, including dQ/dK/dV.
Dropout training also matches FP32 forward and gradient references in eager
execution and CUDA Graph replay. The reference infers each keep mask from
attention over an identity value matrix, then checks the gradients for that
mask. Reseeding reproduces masks and outputs, while advancing the CUDA generator
offset changes both.
The noncausal cuDNN tests also cover additive masks broadcast over batch and
heads, distinct biases per batch and head, and boolean masks. FP16 and BF16
forward, dQ, dK and dV match the CPU reference. The decomposed cuDNN
attention graph returns zero output and dQ for fully masked query rows.
A batch with all queries masked also returns zero dK and dV. The tests cover
FP16 and BF16 and combine a fully masked row with eager dropout and
CUDA Graph replay. Standalone pointwise subtraction and division retain
their IEEE behavior.
PyTorch's math backend also matches both CPU references in the same two formats.
[Build and test](PYTORCH-TOOLCHAIN.md)

### PyTorch ATen Hardshrink

PyTorch 2.8.0's public C++ `at::hardshrink_out` ran on the RTX 3080 through
the generated CUDA dispatcher, the upstream ATen implementation and its
TensorIterator CUDA kernel. The test used preallocated CUDA tensors and
verified 1,025 contiguous and 129 strided FP32 outputs, plus guards. The
public `at::hardshrink_backward_out` dispatcher passed the same shapes,
including threshold and non-finite cases. The harness exercises the
preallocated output variants directly.
[Build and GPU test](PYTORCH-ATEN.md)

### PyTorch ATen Jiterator

The Darwin LazyNVRTC patch loads the SDK's Driver and NVRTC dylibs. A
PyTorch 2.8 C++ harness calls upstream `CompileAndLaunchKernel` using
TensorIterator and C10 allocation. RTX 3080 output matches independent
CPU values for contiguous, pitched broadcast and two-output FP32 cases.
A separate process reuses three cached `sm_86` cubins without rewriting
them. This validates the ATen client path and its cache. The full PyTorch
CUDA build and Python bindings remain open.
[Build and GPU test](PYTORCH-ATEN.md)

### Runtime launch and function-attribute boundary

`cudaLaunchKernelExC` accepts a registered kernel and the standard stream configuration with no attributes or `cudaLaunchAttributeIgnore`. Known non-ignored CUDA launch attributes are not supported; unknown IDs and invalid configurations are rejected. `cuFuncGetAttribute` only reports values established by cubin metadata and device limits. `cudaFuncGetAttributes` combines those queries and may fail if a required field cannot be established. For cache mode, the Driver checks the recorded ptxas command line. Without that record the Driver query returns `CUDA_ERROR_NOT_SUPPORTED` and preserves its output. The Runtime reports the SDK default of 0 for `cacheModeCA` in that case. On the tested GA102, the default per-function dynamic shared-memory allowance is 49,152 bytes minus the static shared-memory requirement.

## Features outside this scope

Open compatibility areas include native macOS `nvcc`, the rest of NVRTC, additional CUDA Graph node types and graph management APIs, additional CUDA Driver and Runtime APIs, and broader cuBLAS and cuDNN coverage. Further cuSPARSE SpMM formats and algorithms, SpGEMM memory estimation and reuse, wider triangular solver coverage, and additional cuSOLVER and PyTorch CUDA operations also remain open. Framework evidence below identifies the tested backend, operations and model configuration.

`VK_NVX_binary_import` is registered by Vulkan but marked **not ratified** by Khronos. NVIDIA's cubin compatibility guarantees are tied to NVIDIA-produced binaries. Treat results as specific to the tested NVK library, cubin, architecture, and workload. [Vulkan extension reference](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html) · [CUDA binary compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)

## Evidence and how to verify

The Python-source JIT regression checks 259 mixed-type results, two guard values, and explicit-stream completion on the RTX 3080. The mixed kernel matched the host reference exactly with either compiler. Both also matched all 26 double-precision nextafter results bit for bit. Both LLVM and NVIDIA libNVVM 12.9.86 with the pinned libdevice passed 259 double-precision sine values through ±DBL_MAX with maximum absolute error 1.11e−16 and intact guards. The original NVIDIA compiler used an out-of-line large-angle reduction with the optional 3.1 renderer and the renderer built from this fork. The SDK reads the linked function’s register count from its symbol-specific resource record and verifies the stack footprint for directly called leaf functions. The original NVIDIA compiler also passed a C client that verified and compiled IR for `compute_86`, checked the PTX target and executed vector addition on all 259 values. With the fork-built NVK renderer, the same C client also passed all 259 values and both guards using the original NVIDIA compiler with no architecture option. Its PTX identified virtual `sm_52` and the linked cubin contained physical `sm_86` instructions. The unchanged archived cubin passed at lengths 1, 64, 65 and 4,099. The 3.0.5 and 3.1 NVK binaries tested here rejected that physical/virtual combination. The Driver linker ran two independently compiled entry points from a single linked image and reported a diagnostic for malformed PTX. On both the 3.1 renderer and the fork-built renderer, a third kernel called a device function from a separate PTX module through an ELF type-58 relocation, with all 67 outputs and both guard values verified. The system 3.0.5 renderer rejected that same relocation at module load.

The separate Numba 0.59.1 prebuilt-module test uses real device arrays, a precompiled module, an explicit stream and a completion event on the RTX 3080. All 257 additions matched the host reference and all four guard words remained intact. The Driver reads function attributes from loaded cubins. On the shipped vector kernel it reports 12 registers per thread, 380 constant bytes, zero static shared and local bytes, and a maximum block size of 1,024 threads. For the NVIDIA-compiled sine entry the SDK reported 44 registers per thread, 500 constant bytes, zero static shared bytes, a 40-byte per-thread stack footprint and a maximum block size of 1,024. NVIDIA nvJitLink independently reported the 44 registers, 40-byte cumulative stack and 468+32 constant bytes. Upstream Numba’s 1,000-element local-array test returned 4,000 and 8,000 local bytes for int32 and float64. Exact attribute parity with NVIDIA’s native driver has not been measured on this cubin. Resource queries that cannot be established from supported metadata return an error.

The original llama.cpp b12921 CUDA backend initializer and public `ggml_backend_graph_compute` ran three two-node graphs on the RTX 3080. SCALE → SCALE and SCALE → SOFT_MAX each produced 51 FP32 results with maximum absolute errors of 0 and 2.98e−8. Fused RMS_NORM → MUL produced 16,384 FP32 results across four rows of 4096 with per-column weights and epsilon 1e−6. Its maximum absolute error was 1.19e−7. All 152 source units in the selected upstream CUDA configuration compiled and linked into a native x86_64 plugin. The three graphs passed with eager symbol resolution, and the original `llama-bench --list-devices` listed the RTX 3080 as `CUDA0`.

The original Q8_1 activation kernels from `quantize.cu`, linked into a separate sm_86 image, enabled a Q4_K single-token matvec with the upstream backend. The 256 × 384 and 512 × 384 cases matched CPU dequantization and a double-precision reference dot product within 3.73e−9 and 8.85e−9 on balanced Q8_1 activations with `GGML_CUDA_PDL=0`. On the same shapes, varying the Q8_1 scale and testing nonzero group sums gave maximum absolute errors of 2.52e−8 and 3.31e−8. Both tests also passed using the actual 9,437,184 packed bytes from the Qwen3-8B Q4_K_M GGUF tensor `blk.0.attn_q.weight` (4096 × 4096). The maximum absolute errors on its 4096 outputs were 1.27e−7 with zero-sum groups and 1.55e−7 with all 128 group sums nonzero.

The b12921 CUDA plugin and stock `llama-completion` ran Qwen3-8B Q4_K_M with the private renderer, `NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000`, and `GGML_CUDA_PDL=0`. The address reservation prevents a readable GGUF host mapping from being mistaken for an overlapping Vulkan buffer device address. With `-ngl 12`, llama.cpp assigned the output layer and 11 of 36 transformer blocks to CUDA0, allocated 1719.57 MiB of GPU model weights, and reproduced the CPU control's six greedy tokens (` Paris. The capital of Germany`). These checks used the prompt `The capital of France is`, context 256, batch and microbatch 1, and four CPU threads.

With all 36 transformer blocks and the output layer assigned to CUDA0 (`-ngl 37`), the same prompt produced the same six greedy tokens as the CPU control. The GPU held 4455.34 MiB of model weights and 36.00 MiB of KV cache. The CPU retained 333.84 MiB of mapped model weights, including the input embedding. Flash Attention was disabled. The ggml host buffer type obtains its per-allocation limit from the selected physical device. On this RTX 3080 the limit was 2 GiB, allowing the upstream planner to divide a 4,671,766,528-byte weight buffer at tensor boundaries. The adapted translation unit produced byte-identical PTX and sm_86 cubin compared with its upstream source. On a separate 12-token greedy run, both the CPU and CUDA backends answered “问：中国的首都是哪里？” with “中国的首都是北京。” and continued with the same follow-up question.

A teacher-forced comparison used the same prefix at every position and compared all 151,936 logits against the CPU backend. With only the output layer on CUDA0 (`-ngl 1`) or with one additional transformer block (`-ngl 2`), the first five top tokens matched. At position six, the CPU selected ` Germany` (21.3372) ahead of ` France` (21.3164). The one-layer run selected ` France` and the two-layer run selected ` Italy`. The mean absolute differences across the vocabulary at that position were 0.1604 and 0.1599; all logits were finite. The output weight is Q6_K with shape 4096 × 151936. At full offload, all six top tokens matched and every logit was finite. Across all 911,616 score pairs, the mean absolute difference was 0.1473 and the maximum absolute difference was 1.1162. On the sixth token the GPU ranked Germany (21.5137) just above Italy (21.5068). Broad model accuracy and throughput require separate evaluation. [Graph and strict-link build instructions](../tests/ggml-graph/README.md)

A separate b12921 backend build with CUDA Graph enabled ran the same
Qwen3-8B Q4_K_M model with 37/37 layers offloaded. The English and Chinese
20-token greedy runs matched their CUDA Graph disabled controls byte for
byte. Runtime API tracing measured three successful captures, three
instantiations and 69 graph launches for English, and three captures, three
instantiations and 81 launches for Chinese. The controls made zero calls
to the traced capture and replay APIs. The Chinese test also matched with
the upstream graph optimization switch enabled. These runs used context
256, batch and microbatch 1, four CPU threads, the same private renderer,
PDL disabled and Flash Attention disabled. They cover stable-shape decode.
[Reproduction and trace source](../tests/ggml-graph/README.md#verifying-cuda-graph-replay)

The recorded RTX 3080 runs passed Driver API vector-add for lengths 1, 64, 65, and 4099 with intact guards. Those lengths also passed with an ELF cubin loaded from memory, an uncompressed NVIDIA cubin fatbin loaded from memory, and Clang-generated PTX loaded from memory. The imported GEMM fixture passed all four transpose combinations; all 399 elements matched the CPU reference exactly, including the initial-output contribution. Runtime vector-add passed the same four lengths. Runtime plus cuBLAS SGEMM passed nine N/T/C transpose pairs and its offset-pointer, padding, zero-K/zero-beta, bounds, and last-error checks. `cublasGemmEx` passed FP32, FP16, and BF16 input/output combinations across the supported transpose cases, with rounded outputs and guards. The new strided-batched entry points passed official CUDA-header tests; address overflow/final-range checks and colliding output batches were rejected before writes. The cuDNN 9 forward subset passed three numerical reference cases and negative/error checks. Backward-data and backward-filter using `ALGO_1` each passed two CPU-reference shapes with max absolute error 0, also with official cuDNN 9.28.1 headers; cases include batch/grouping, filter flip, beta-zero with NaN initial output, stride, padding, and dilation. The direct-launch FP32 1x1 training check fits y = 3x from an initial weight of zero with a learning rate of 0.05. The GPU performs convolution and weight updates. The host computes the loss and output gradients. Across three runs the loss fell from 45 to 0.0439453125 at step 5, then to 2.84217e-13 at step 24. At step 25 the weight was exactly 3 and each of the four predictions matched its target exactly. The Clang host launch stub passed its 65-element check.

The public `cudnnSoftmaxForward` and `cudnnSoftmaxBackward` calls ran on the RTX 3080 for FAST, ACCURATE, and LOG with both INSTANCE and CHANNEL reductions. The CPU reference uses double precision and rounds the final result to FP32. The largest absolute difference across the numerical cases was 1.20e−7 (rounded up). The 273-element INSTANCE reduction differed by at most 7.46e−9 in either direction. Tests cover NCHW, canonical and padded NHWC layouts, forward and gradient in-place aliases, alpha/beta accumulation, a NaN-filled destination with zero beta, event-ordered streams, and handle reuse after replacing a destroyed stream. FP16 and BF16 rank-4 checks also passed all three algorithms and both grouping modes with independently strided tensors, exact aliases, NaN beta-zero handling, and ties-to-even storage conversion.

The Backend C operation-graph test was compiled against official cuDNN 9.28.1.4 headers and run on the RTX 3080. It supplied convolution, bias ADD, and ReLU descriptors out of dependency order and verified 90 output values against a CPU reference through heuristic A and explicit engine index 0. Standalone backward-data (32 outputs) and backward-filter (54 outputs) graphs also matched CPU references. Matmul checks covered rank 2 standalone (4 outputs); rank 3 batch broadcast, transposed/pitched inputs, and pitched output (8); rank 3 interleaved output batches (12); and rank 4 two-axis broadcast with bias and ReLU (24 outputs, 11 zero). Negative tests rejected shape and compute-type mismatches, nonzero padding, undersized spans, A/C aliasing, overflow, out-of-range pointers, and colliding output batches before writes. The tests also covered virtual intermediates, workspace, shuffled external UIDs, guards, invalid UIDs, and no partial writes on validation failure. NVIDIA cuDNN Frontend v1.33.0 clients ran convolution+bias+ReLU (24 outputs) and batched matmul+bias+ReLU (18 outputs, 9 nonzero); the matmul output matched its independent CPU reference with max absolute error 0 and used 512 bytes of workspace. Both cuBLAS `GemmEx` mixed-storage and cuDNN matmul FP32 compute use the shared macuda GEMM cubin; their CPU-reference checks were independent, not a direct cross-API comparison.

Pinned asynchronous Driver API tests passed HtoD, DtoD, DtoH, byte memset, event ordering, 4,194,304 values, and byte guards using the RTX 3080. A test compiled against official NVIDIA CUDA 12.9 headers also passed Runtime pinned transfers and memset over 65,539 bytes. The Runtime regression suite passed pinned and pageable transfers, stream ordering, range and overlap errors, and freeing pinned memory with queued work. Context push/pop, GetDevice, device UUID, duplicate/destroy handling, and context ID checks passed. `cudaMemGetInfo` returned live free/total memory from the RTX 3080 Vulkan heap budget. Pageable DtoH completes before return. The cuFFT hardware suite passed FP32 C2C, R2C, and C2R for odd and even lengths, batches, in-place and out-of-place layouts, and guards against CPU references. The 511-point direct DFT passed the same tolerance as the short transforms. For a 65,536-point shifted impulse, the maximum absolute component error of the unnormalized inverse was 0.001185 (expected peak 65,536). Recreating the CUDA context produced a new context ID and invalidated old FFT plans. The suite also built and passed against official CUDA 12.9 Runtime and cuFFT 11.4.1.4 headers.

On the same GPU, two explicit streams passed a guarded vector dependency and a cuBLAS-to-cuDNN dependency. A stress run queued 48 dependent kernels over 1,048,576 elements and returned `CUDA_ERROR_NOT_READY` in all 48 immediate completion queries. After synchronization, every output equalled the CPU reference. The Runtime and Driver stream/event probe also passed when compiled against NVIDIA CUDA 12.9 headers. These checks measure asynchronous submission and ordering on one queue. [Stream API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [Event API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

```sh
make -C cuda
make -C cuda probe
make -C cuda test
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

The test target requires the installed NVK ICD, a supported NVIDIA GPU, and the checked-in `sm_86` images. Optional kernel rebuild paths and their provenance are documented under [`kernels/`](../kernels/README.md). Broader support claims should name the API/toolkit target and include hardware tests for each claimed API, data type, launch form, and library routine. Claim PyTorch CUDA only after a CUDA-enabled build reports `torch.cuda.is_available()` and passes GPU operator checks without fallback. [CUDA component matrix](https://docs.nvidia.com/cuda/archive/13.1.2/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) · [PyTorch installation matrix](https://pytorch.org/get-started/locally/)
