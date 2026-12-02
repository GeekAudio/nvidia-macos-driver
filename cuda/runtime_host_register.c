#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#include "runtime_internal.h"

cudaError_t CUDARTAPI cudaHostRegister(void *pointer,
                                      size_t bytes,
                                      unsigned int flags)
{
    if (!pointer || !bytes)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return nvkCudaRuntimeSetLastError(
        nvkCudaRuntimeFromDriver(cuMemHostRegister_v2(pointer, bytes, flags)));
}

cudaError_t CUDARTAPI cudaHostUnregister(void *pointer)
{
    if (!pointer)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return nvkCudaRuntimeSetLastError(
        nvkCudaRuntimeFromDriver(cuMemHostUnregister(pointer)));
}

cudaError_t CUDARTAPI cudaHostGetDevicePointer(void **device_pointer,
                                               void *host_pointer,
                                               unsigned int flags)
{
    if (!device_pointer)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    *device_pointer = NULL;
    if (!host_pointer)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUdeviceptr device_address = 0;
    CUresult result = cuMemHostGetDevicePointer_v2(
        &device_address, host_pointer, flags);
    if (result == CUDA_SUCCESS)
        *device_pointer = (void *)(uintptr_t)device_address;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}
