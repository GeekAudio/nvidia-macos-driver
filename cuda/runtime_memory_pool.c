#include "runtime_internal.h"

#include <string.h>

_Static_assert(sizeof(CUmemPoolProps) == sizeof(struct cudaMemPoolProps),
               "CUDA Driver and Runtime pool properties share an ABI");
_Static_assert(sizeof(CUmemLocation) == sizeof(struct cudaMemLocation),
               "CUDA Driver and Runtime memory locations share an ABI");

#define POOL_CALL(call) do { \
    cudaError_t error = cuda_runtime_ensure_context(); \
    if (error != cudaSuccess) \
        return error; \
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(call)); \
} while (0)

cudaError_t CUDARTAPI cudaDeviceGetDefaultMemPool(cudaMemPool_t *out, int device)
{
    POOL_CALL(cuDeviceGetDefaultMemPool(out, device));
}

cudaError_t CUDARTAPI cudaDeviceGetMemPool(cudaMemPool_t *out, int device)
{
    POOL_CALL(cuDeviceGetMemPool(out, device));
}

cudaError_t CUDARTAPI cudaDeviceSetMemPool(int device, cudaMemPool_t pool)
{
    POOL_CALL(cuDeviceSetMemPool(device, pool));
}

cudaError_t CUDARTAPI cudaMemPoolCreate(cudaMemPool_t *out, const struct cudaMemPoolProps *props)
{
    if (!props)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    CUmemPoolProps driver_props;
    memcpy(&driver_props, props, sizeof(driver_props));
    POOL_CALL(cuMemPoolCreate(out, &driver_props));
}

cudaError_t CUDARTAPI cudaMemPoolDestroy(cudaMemPool_t pool)
{
    POOL_CALL(cuMemPoolDestroy(pool));
}

cudaError_t CUDARTAPI cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep)
{
    POOL_CALL(cuMemPoolTrimTo(pool, keep));
}

cudaError_t CUDARTAPI cudaMemPoolGetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr attr, void *value)
{
    POOL_CALL(cuMemPoolGetAttribute(pool, (CUmemPool_attribute)attr, value));
}

cudaError_t CUDARTAPI cudaMemPoolSetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr attr, void *value)
{
    POOL_CALL(cuMemPoolSetAttribute(pool, (CUmemPool_attribute)attr, value));
}

cudaError_t CUDARTAPI cudaMemPoolSetAccess(cudaMemPool_t pool, const struct cudaMemAccessDesc *descs,
                                         size_t count)
{
    if (count && !descs)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUresult result = cuMemPoolSetAccess(pool, NULL, 0);
    for (size_t i = 0; result == CUDA_SUCCESS && i < count; ++i) {
        CUmemAccessDesc desc = {
            .location = { (CUmemLocationType)descs[i].location.type, descs[i].location.id },
            .flags = (CUmemAccess_flags)descs[i].flags
        };
        result = cuMemPoolSetAccess(pool, &desc, 1);
    }
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaMemPoolGetAccess(enum cudaMemAccessFlags *flags, cudaMemPool_t pool,
                                         struct cudaMemLocation *location)
{
    if (!flags || !location)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUmemLocation driver_location = { (CUmemLocationType)location->type, location->id };
    CUmemAccess_flags driver_flags;
    CUresult result = cuMemPoolGetAccess(&driver_flags, pool, &driver_location);
    if (result == CUDA_SUCCESS)
        *flags = (enum cudaMemAccessFlags)driver_flags;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

static cudaError_t runtime_malloc_async(void **out, size_t bytes, cudaMemPool_t pool,
                                        bool use_current, cudaStream_t stream)
{
    if (!out)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUdeviceptr pointer = 0;
    CUresult result = use_current ? cuMemAllocAsync(&pointer, bytes, stream)
                                  : cuMemAllocFromPoolAsync(&pointer, bytes, pool, stream);
    if (result == CUDA_SUCCESS)
        *out = (void *)(uintptr_t)pointer;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaMallocAsync(void **out, size_t bytes, cudaStream_t stream)
{
    return runtime_malloc_async(out, bytes, NULL, true, stream);
}

cudaError_t CUDARTAPI cudaMallocFromPoolAsync(void **out, size_t bytes, cudaMemPool_t pool,
                                             cudaStream_t stream)
{
    return runtime_malloc_async(out, bytes, pool, false, stream);
}

cudaError_t CUDARTAPI cudaFreeAsync(void *pointer, cudaStream_t stream)
{
    POOL_CALL(cuMemFreeAsync((CUdeviceptr)(uintptr_t)pointer, stream));
}

cudaError_t CUDARTAPI cudaMallocAsync_ptsz(void **out, size_t bytes, cudaStream_t stream)
{
    return cudaMallocAsync(out, bytes, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMallocFromPoolAsync_ptsz(void **out, size_t bytes, cudaMemPool_t pool,
                                                  cudaStream_t stream)
{
    return cudaMallocFromPoolAsync(out, bytes, pool, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaFreeAsync_ptsz(void *pointer, cudaStream_t stream)
{
    return cudaFreeAsync(pointer, stream ? stream : cudaStreamPerThread);
}
