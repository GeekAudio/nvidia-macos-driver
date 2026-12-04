#include "cuda_runtime.h"
#include "cuda_subset.h"
#include "driver_state_lock.h"
#include "kernel_trace_record.h"
#include "runtime_internal.h"
#include "trace_correlation.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static atomic_uint next_backend_correlation = ATOMIC_VAR_INIT(7000);
static uint32_t next_api_correlation = 4100;
static bool kernel_trace_enabled;
static unsigned int ensure_context_calls;
static unsigned int driver_launch_calls;
static unsigned int api_callback_calls;
static int callback_under_driver_lock;
static struct CudaVkKernelTraceInfo pending_info;
static bool pending_info_valid;
static struct CudaVkKernelTraceRecord completed_record;
static NvkCudaGraphRuntimeFunctionToken current_runtime_function_token;

static int
check(bool condition, const char *message)
{
    if (condition)
        return 1;
    fprintf(stderr, "FAIL %s\n", message);
    return 0;
}

void nvkCudaGraphRuntimeFunctionScopeEnter(
    const void *token, NvkCudaGraphRuntimeFunctionKind kind,
    NvkCudaGraphRuntimeFunctionToken *previous)
{
    if (previous)
        *previous = current_runtime_function_token;
    current_runtime_function_token =
        (NvkCudaGraphRuntimeFunctionToken){token, kind};
}

void nvkCudaGraphRuntimeFunctionScopeLeave(
    const NvkCudaGraphRuntimeFunctionToken *previous)
{
    current_runtime_function_token = previous ? *previous
        : (NvkCudaGraphRuntimeFunctionToken){0};
}

/* CPU dispatch seam: runtime_launch.c is production source. This Driver entry
 * mock takes the real Driver guard and uses the same correlation resolver,
 * info-copy helper and record identity helper as the production driver/backend. */
CUresult
cuKernelGetLibrary(CUlibrary *library, CUkernel kernel)
{
    (void)kernel;
    if (!library)
        return CUDA_ERROR_INVALID_VALUE;
    *library = (CUlibrary)(uintptr_t)1;
    return CUDA_SUCCESS;
}

/* These registration-resolution APIs are not reached by this fixture's
 * cuKernelGetLibrary fast path; stubs satisfy retained Runtime launch code. */
CUresult cuCtxGetCurrent(CUcontext *context)
{
    if (context)
        *context = NULL;
    return context ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuCtxGetId(CUcontext context, unsigned long long *id)
{
    (void)context;
    if (id)
        *id = 0;
    return id ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuLibraryGetModule(CUmodule *module, CUlibrary library)
{
    (void)library;
    if (module)
        *module = (CUmodule)(uintptr_t)1;
    return module ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuModuleGetFunction(CUfunction *function, CUmodule module,
                             const char *name)
{
    (void)module;
    (void)name;
    if (function)
        *function = (CUfunction)(uintptr_t)1;
    return function ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult nvkCuModuleLoadFatbinImage(
    CUmodule *module, const struct nvk_fatbin_module_image *image)
{
    (void)image;
    if (module)
        *module = (CUmodule)(uintptr_t)1;
    return module ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult
cuLaunchKernel(CUfunction function,
               unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
               unsigned int block_x, unsigned int block_y, unsigned int block_z,
               unsigned int shared_memory_bytes, CUstream stream,
               void **kernel_parameters, void **extra)
{
    NVK_CUDA_DRIVER_GUARD();
    (void)function;
    (void)grid_x;
    (void)grid_y;
    (void)grid_z;
    (void)block_x;
    (void)block_y;
    (void)block_z;
    (void)shared_memory_bytes;
    (void)stream;
    (void)kernel_parameters;
    (void)extra;
    driver_launch_calls++;
    pending_info_valid = false;

    if (kernel_trace_enabled) {
        uint32_t correlation_id = nvk_cuda_trace_correlation_for_launch(
            true, &next_backend_correlation);
        struct CudaVkKernelTraceInfo launch_info = {
            .context_id = UINT64_C(0xabc),
            .stream_id = UINT64_C(0xdef),
            .correlation_id = correlation_id,
            .api_start_ns = UINT64_C(900000),
        };
        nvk_cuda_kernel_trace_info_copy(&pending_info, &launch_info);
        pending_info_valid = true;
        nvk_cuda_kernel_trace_record_set_identity(&completed_record,
                                                  &pending_info);
    }
    return CUDA_SUCCESS;
}

cudaError_t
cuda_runtime_ensure_context(void)
{
    ensure_context_calls++;
    return cudaSuccess;
}

cudaError_t
nvkCudaRuntimeSetLastError(cudaError_t error)
{
    return error;
}

cudaError_t
nvkCudaRuntimeFromDriver(CUresult result)
{
    (void)result;
    return cudaErrorUnknown;
}

static uint64_t
public_api_begin(bool enabled)
{
    if (!enabled)
        return 0;
    uint32_t parent = nvkCudaTraceCorrelationCurrent();
    uint32_t id = parent ? parent : next_api_correlation++;
    return nvkCudaTraceCorrelationPush(id);
}

/* The public shim calls this only after cudaLaunchKernel/cuLaunchKernel has
 * returned. A nonzero suspend depth would mean the callback ran under Driver. */
static void
public_api_end(uint64_t token)
{
    if (!token)
        return;
    unsigned int depth = nvk_cuda_driver_state_suspend();
    if (depth != 0) {
        callback_under_driver_lock = 1;
        nvk_cuda_driver_state_resume(depth);
    }
    api_callback_calls++;
    nvkCudaTraceCorrelationPop(token);
}

static int
test_runtime_public_launch(void)
{
    const uint64_t token = public_api_begin(true);
    if (!check(token != 0 &&
                   nvkCudaTraceCorrelationCurrent() == 4100,
               "Runtime API begin installs one correlation scope"))
        return 0;

    kernel_trace_enabled = true;
    const dim3 grid = {2, 1, 1};
    const dim3 block = {64, 1, 1};
    cudaStream_t stream = (cudaStream_t)(uintptr_t)0x1234;
    cudaError_t result = cudaLaunchKernel((const void *)(uintptr_t)0x5678,
                                          grid, block, NULL, 0, stream);
    if (!check(result == cudaSuccess && driver_launch_calls == 1 &&
                   ensure_context_calls == 0,
               "production cudaLaunchKernel reaches Driver dispatch directly"))
        return 0;
    if (!check(pending_info_valid && pending_info.correlation_id == 4100,
               "runtime correlation reaches the pending kernel dispatch"))
        return 0;

    /* The pending backend-owned info and completion record outlive the public
     * API scope; completion copies the same identity into the staged record. */
    public_api_end(token);
    if (!check(nvkCudaTraceCorrelationCurrent() == 0 &&
                   pending_info.correlation_id == 4100 &&
                   completed_record.correlation_id == 4100,
               "pending and completed records keep the API correlation"))
        return 0;
    return check(api_callback_calls == 1 && !callback_under_driver_lock,
                 "public API completion callback runs after Driver unlock");
}

static int
test_nested_driver_scope_inherits_runtime_id(void)
{
    const uint64_t runtime_token = public_api_begin(true);
    const uint64_t driver_token = public_api_begin(true);
    if (!check(runtime_token != 0 && driver_token != 0 &&
                   nvkCudaTraceCorrelationCurrent() == 4101,
               "nested Driver scope inherits the outer Runtime correlation"))
        return 0;
    nvkCudaTraceCorrelationPop(driver_token);
    if (!check(nvkCudaTraceCorrelationCurrent() == 4101,
               "popping nested Driver scope restores Runtime correlation"))
        return 0;
    public_api_end(runtime_token);
    return check(nvkCudaTraceCorrelationCurrent() == 0,
                 "ending Runtime scope clears thread-local correlation");
}

static int
test_no_profiling_fast_path(void)
{
    atomic_uint next_id = ATOMIC_VAR_INIT(9);
    uint64_t token = public_api_begin(false);
    if (!check(token == 0 && nvkCudaTraceCorrelationCurrent() == 0,
               "disabled API activity creates no correlation scope"))
        return 0;
    if (!check(nvk_cuda_trace_correlation_for_launch(false, &next_id) == 0 &&
                   atomic_load_explicit(&next_id, memory_order_relaxed) == 9,
               "disabled kernel tracing skips TLS lookup and ID allocation"))
        return 0;

    kernel_trace_enabled = false;
    const dim3 grid = {1, 1, 1};
    const dim3 block = {32, 1, 1};
    cudaStream_t stream = (cudaStream_t)(uintptr_t)0x2345;
    cudaError_t result = cudaLaunchKernel((const void *)(uintptr_t)0x6789,
                                          grid, block, NULL, 0, stream);
    if (!check(result == cudaSuccess && driver_launch_calls == 2 &&
                   !pending_info_valid,
               "unprofiled Runtime launch creates no pending trace"))
        return 0;
    return check(atomic_load_explicit(&next_backend_correlation,
                                      memory_order_relaxed) == 7000,
                 "unprofiled launch leaves correlation generator untouched");
}

int
main(void)
{
    if (!test_runtime_public_launch() ||
        !test_nested_driver_scope_inherits_runtime_id() ||
        !test_no_profiling_fast_path())
        return EXIT_FAILURE;
    puts("PASS public Runtime->Driver correlation scope, pending dispatch identity, post-unlock API completion, and disabled fast path");
    return EXIT_SUCCESS;
}
