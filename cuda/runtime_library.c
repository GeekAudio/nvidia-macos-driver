#include "runtime_internal.h"

#include <stdint.h>

typedef enum RuntimeLibraryErrorContext {
    RUNTIME_LIBRARY_ERROR_GENERAL,
    RUNTIME_LIBRARY_ERROR_SYMBOL_LOOKUP,
    RUNTIME_LIBRARY_ERROR_KERNEL_ATTRIBUTE
} RuntimeLibraryErrorContext;

/* CUDA Runtime 12.9 exposes 17 distinct cudaJitOption values. */
#define RUNTIME_LIBRARY_MAX_JIT_OPTIONS 17U

static cudaError_t runtime_library_map_driver_error(
    CUresult result, RuntimeLibraryErrorContext context)
{
    switch (result) {
    case CUDA_ERROR_NOT_FOUND:
        if (context == RUNTIME_LIBRARY_ERROR_SYMBOL_LOOKUP)
            return cudaErrorSymbolNotFound;
        break;
    case CUDA_ERROR_INVALID_HANDLE:
        if (context == RUNTIME_LIBRARY_ERROR_KERNEL_ATTRIBUTE)
            return cudaErrorInvalidDeviceFunction;
        break;
    case CUDA_ERROR_NOT_SUPPORTED:
        if (context == RUNTIME_LIBRARY_ERROR_KERNEL_ATTRIBUTE)
            return cudaErrorInvalidValue;
        break;
    default:
        break;
    }
    return nvkCudaRuntimeFromDriver(result);
}

static cudaError_t runtime_library_finish(cudaError_t error)
{
    return nvkCudaRuntimeSetLastError(error);
}

static cudaError_t runtime_library_finish_driver(
    CUresult result, RuntimeLibraryErrorContext context)
{
    return runtime_library_finish(runtime_library_map_driver_error(result, context));
}

static bool runtime_library_jit_option_is_valid(enum cudaJitOption option)
{
    switch (option) {
    case cudaJitMaxRegisters:
    case cudaJitThreadsPerBlock:
    case cudaJitWallTime:
    case cudaJitInfoLogBuffer:
    case cudaJitInfoLogBufferSizeBytes:
    case cudaJitErrorLogBuffer:
    case cudaJitErrorLogBufferSizeBytes:
    case cudaJitOptimizationLevel:
    case cudaJitFallbackStrategy:
    case cudaJitGenerateDebugInfo:
    case cudaJitLogVerbose:
    case cudaJitGenerateLineInfo:
    case cudaJitCacheMode:
    case cudaJitPositionIndependentCode:
    case cudaJitMinCtaPerSm:
    case cudaJitMaxThreadsPerBlock:
    case cudaJitOverrideDirectiveValues:
        return true;
    default:
        return false;
    }
}

static cudaError_t runtime_library_load(
    cudaLibrary_t *library, const void *input, bool from_file,
    enum cudaJitOption *jit_options, void **jit_values,
    unsigned int jit_count, enum cudaLibraryOption *library_options,
    void **library_values, unsigned int library_count)
{
    if (!library)
        return runtime_library_finish(cudaErrorInvalidValue);
    *library = NULL;
    if (!input || (jit_count && (!jit_options || !jit_values)) ||
        (library_count && !library_options) ||
        library_count > CU_LIBRARY_NUM_OPTIONS ||
        jit_count > RUNTIME_LIBRARY_MAX_JIT_OPTIONS)
        return runtime_library_finish(cudaErrorInvalidValue);

    CUjit_option driver_jit_options[RUNTIME_LIBRARY_MAX_JIT_OPTIONS];
    CUlibraryOption driver_library_options[CU_LIBRARY_NUM_OPTIONS];
    uint64_t seen_jit_options = 0;
    for (unsigned int index = 0; index < jit_count; ++index) {
        enum cudaJitOption option = jit_options[index];
        if (!runtime_library_jit_option_is_valid(option))
            return runtime_library_finish(cudaErrorInvalidValue);
        uint64_t bit = UINT64_C(1) << (unsigned int)option;
        if (seen_jit_options & bit)
            return runtime_library_finish(cudaErrorInvalidValue);
        seen_jit_options |= bit;
        driver_jit_options[index] = (CUjit_option)(int)jit_options[index];
    }

    unsigned int seen_library_options = 0;
    for (unsigned int index = 0; index < library_count; ++index) {
        int option = (int)library_options[index];
        if (option < 0 || option >= CU_LIBRARY_NUM_OPTIONS)
            return runtime_library_finish(cudaErrorInvalidValue);
        unsigned int bit = 1u << (unsigned int)option;
        if (seen_library_options & bit)
            return runtime_library_finish(cudaErrorInvalidValue);
        seen_library_options |= bit;
        driver_library_options[index] = (CUlibraryOption)option;
    }

    CUresult result = cuInit(0);
    CUlibrary driver_library = NULL;
    if (result == CUDA_SUCCESS) {
        if (from_file) {
            result = cuLibraryLoadFromFile(
                &driver_library, (const char *)input, driver_jit_options,
                jit_values, jit_count, driver_library_options, library_values,
                library_count);
        } else {
            result = cuLibraryLoadData(
                &driver_library, input, driver_jit_options, jit_values,
                jit_count, driver_library_options, library_values,
                library_count);
        }
    }
    if (result == CUDA_SUCCESS)
        *library = (cudaLibrary_t)driver_library;
    return runtime_library_finish_driver(result, RUNTIME_LIBRARY_ERROR_GENERAL);
}

cudaError_t CUDARTAPI cudaLibraryLoadData(
    cudaLibrary_t *library, const void *code,
    enum cudaJitOption *jit_options, void **jit_values,
    unsigned int jit_count, enum cudaLibraryOption *library_options,
    void **library_values, unsigned int library_count)
{
    return runtime_library_load(library, code, false, jit_options, jit_values,
                                jit_count, library_options, library_values,
                                library_count);
}

cudaError_t CUDARTAPI cudaLibraryLoadFromFile(
    cudaLibrary_t *library, const char *file_name,
    enum cudaJitOption *jit_options, void **jit_values,
    unsigned int jit_count, enum cudaLibraryOption *library_options,
    void **library_values, unsigned int library_count)
{
    return runtime_library_load(library, file_name, true, jit_options, jit_values,
                                jit_count, library_options, library_values,
                                library_count);
}

cudaError_t CUDARTAPI cudaLibraryUnload(cudaLibrary_t library)
{
    CUresult result = cuInit(0);
    if (result == CUDA_SUCCESS)
        result = cuLibraryUnload((CUlibrary)library);
    return runtime_library_finish_driver(result, RUNTIME_LIBRARY_ERROR_GENERAL);
}

cudaError_t CUDARTAPI cudaLibraryGetKernel(cudaKernel_t *kernel,
                                           cudaLibrary_t library,
                                           const char *name)
{
    if (!kernel || !name || !*name)
        return runtime_library_finish(cudaErrorInvalidValue);
    *kernel = NULL;

    CUresult result = cuInit(0);
    CUkernel driver_kernel = NULL;
    if (result == CUDA_SUCCESS)
        result = cuLibraryGetKernel(&driver_kernel, (CUlibrary)library, name);
    if (result == CUDA_SUCCESS)
        *kernel = (cudaKernel_t)driver_kernel;
    return runtime_library_finish_driver(result,
                                         RUNTIME_LIBRARY_ERROR_SYMBOL_LOOKUP);
}

cudaError_t CUDARTAPI cudaLibraryGetGlobal(void **device_pointer,
                                           size_t *bytes,
                                           cudaLibrary_t library,
                                           const char *name)
{
    if ((!device_pointer && !bytes) || !name || !*name)
        return runtime_library_finish(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return runtime_library_finish(error);

    CUdeviceptr address = 0;
    size_t size = 0;
    CUresult result = cuLibraryGetGlobal(device_pointer ? &address : NULL,
                                         bytes ? &size : NULL,
                                         (CUlibrary)library, name);
    if (result == CUDA_SUCCESS) {
        if (device_pointer)
            *device_pointer = (void *)(uintptr_t)address;
        if (bytes)
            *bytes = size;
    }
    return runtime_library_finish_driver(result,
                                         RUNTIME_LIBRARY_ERROR_SYMBOL_LOOKUP);
}

cudaError_t CUDARTAPI cudaLibraryGetKernelCount(unsigned int *count,
                                                cudaLibrary_t library)
{
    if (!count)
        return runtime_library_finish(cudaErrorInvalidValue);

    CUresult result = cuInit(0);
    if (result == CUDA_SUCCESS)
        result = cuLibraryGetKernelCount(count, (CUlibrary)library);
    return runtime_library_finish_driver(result, RUNTIME_LIBRARY_ERROR_GENERAL);
}

cudaError_t CUDARTAPI cudaLibraryEnumerateKernels(cudaKernel_t *kernels,
                                                  unsigned int num_kernels,
                                                  cudaLibrary_t library)
{
    if (num_kernels && !kernels)
        return runtime_library_finish(cudaErrorInvalidValue);

    CUresult result = cuInit(0);
    if (result == CUDA_SUCCESS)
        result = cuLibraryEnumerateKernels(kernels, num_kernels,
                                           (CUlibrary)library);
    return runtime_library_finish_driver(result, RUNTIME_LIBRARY_ERROR_GENERAL);
}

cudaError_t CUDARTAPI cudaKernelSetAttributeForDevice(
    cudaKernel_t kernel, enum cudaFuncAttribute attribute, int value,
    int device)
{
    CUresult result = cuInit(0);
    if (result == CUDA_SUCCESS) {
        result = cuKernelSetAttribute((CUfunction_attribute)(int)attribute,
                                      value, (CUkernel)kernel, device);
    }
    return runtime_library_finish_driver(
        result, RUNTIME_LIBRARY_ERROR_KERNEL_ATTRIBUTE);
}
