#include "runtime_internal.h"

#include <stdint.h>

static cudaError_t pitched_alloc_from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorInitializationError;
    case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_IMAGE:
        return cudaErrorInvalidKernelImage;
    case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
    case CUDA_ERROR_NOT_READY:
        return cudaErrorNotReady;
    case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
    default:
        return cudaErrorUnknown;
    }
}

cudaError_t CUDARTAPI cudaMallocPitch(void **device_pointer,
                                      size_t *pitch,
                                      size_t width,
                                      size_t height)
{
    if (!device_pointer || !pitch || width == 0 || height == 0)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUdeviceptr allocated_pointer = 0;
    size_t allocated_pitch = 0;
    /* Runtime has no ElementSizeBytes argument. Use the driver's minimum
     * accepted size; CUDA documents this hint as affecting alignment and
     * performance, not the allocation's usable byte range. */
    CUresult result = cuMemAllocPitch_v2(&allocated_pointer,
                                         &allocated_pitch,
                                         width,
                                         height,
                                         4);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeSetLastError(pitched_alloc_from_driver(result));

    *device_pointer = (void *)(uintptr_t)allocated_pointer;
    *pitch = allocated_pitch;
    return cudaSuccess;
}
