#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#include "runtime_internal.h"

static cudaError_t
runtime_error_from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
    case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorInitializationError;
    case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
        return cudaErrorContextIsDestroyed;
    default:
        return cudaErrorUnknown;
    }
}

static cudaError_t
initialize_pci_query(void)
{
    return runtime_error_from_driver(cuInit(0));
}

cudaError_t CUDARTAPI
cudaDeviceGetPCIBusId(char *pci_bus_id, int length, int device)
{
    if (!pci_bus_id || length < 13)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t error = initialize_pci_query();
    if (error != cudaSuccess)
        return nvkCudaRuntimeSetLastError(error);

    CUresult result = cuDeviceGetPCIBusId(pci_bus_id, length, (CUdevice)device);
    return nvkCudaRuntimeSetLastError(runtime_error_from_driver(result));
}

cudaError_t CUDARTAPI
cudaDeviceGetByPCIBusId(int *device, const char *pci_bus_id)
{
    if (!device || !pci_bus_id)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    cudaError_t error = initialize_pci_query();
    if (error != cudaSuccess)
        return nvkCudaRuntimeSetLastError(error);

    CUdevice queried_device = -1;
    CUresult result = cuDeviceGetByPCIBusId(&queried_device, pci_bus_id);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeSetLastError(runtime_error_from_driver(result));

    *device = queried_device;
    return nvkCudaRuntimeSetLastError(cudaSuccess);
}
