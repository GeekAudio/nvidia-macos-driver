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


_Static_assert(sizeof(CUDA_MEM_ALLOC_NODE_PARAMS) == sizeof(struct cudaMemAllocNodeParams),
               "CUDA Driver and Runtime graph allocation parameters share an ABI");
_Static_assert(sizeof(CUmemAccessDesc) == sizeof(struct cudaMemAccessDesc),
               "CUDA Driver and Runtime graph access descriptors share an ABI");

cudaError_t CUDARTAPI cudaGraphAddMemAllocNode(cudaGraphNode_t *out, cudaGraph_t graph,
                                              const cudaGraphNode_t *depends, size_t count,
                                              struct cudaMemAllocNodeParams *params)
{
    if (!params || params->accessDescCount > 1 ||
        (params->accessDescCount && !params->accessDescs))
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUDA_MEM_ALLOC_NODE_PARAMS driver_params = { .bytesize = params->bytesize };
    memcpy(&driver_params.poolProps, &params->poolProps, sizeof(driver_params.poolProps));
    CUmemAccessDesc desc;
    if (params->accessDescCount) {
        memcpy(&desc, params->accessDescs, sizeof(desc));
        driver_params.accessDescs = &desc;
        driver_params.accessDescCount = 1;
    }
    CUresult result = cuGraphAddMemAllocNode(out, graph, depends, count, &driver_params);
    if (result == CUDA_SUCCESS)
        params->dptr = (void *)(uintptr_t)driver_params.dptr;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaGraphAddMemFreeNode(cudaGraphNode_t *out, cudaGraph_t graph,
                                             const cudaGraphNode_t *depends, size_t count,
                                             void *pointer)
{
    POOL_CALL(cuGraphAddMemFreeNode(out, graph, depends, count, (CUdeviceptr)(uintptr_t)pointer));
}

cudaError_t CUDARTAPI cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node,
                                                    struct cudaMemAllocNodeParams *out)
{
    if (!out)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUDA_MEM_ALLOC_NODE_PARAMS params;
    CUresult result = cuGraphMemAllocNodeGetParams(node, &params);
    if (result == CUDA_SUCCESS) {
        memcpy(&out->poolProps, &params.poolProps, sizeof(params.poolProps));
        out->accessDescs = (const struct cudaMemAccessDesc *)(const void *)params.accessDescs;
        out->accessDescCount = params.accessDescCount;
        out->bytesize = params.bytesize;
        out->dptr = (void *)(uintptr_t)params.dptr;
    }
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void **out)
{
    if (!out)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUdeviceptr address;
    CUresult result = cuGraphMemFreeNodeGetParams(node, &address);
    if (result == CUDA_SUCCESS)
        *out = (void *)(uintptr_t)address;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaGraphMemsetNodeGetParams(cudaGraphNode_t node,
                                                    cudaMemsetParams *out)
{
    if (!out)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUDA_MEMSET_NODE_PARAMS params;
    CUresult result = cuGraphMemsetNodeGetParams(node, &params);
    if (result == CUDA_SUCCESS) {
        *out = (cudaMemsetParams){
            .dst = (void *)(uintptr_t)params.dst,
            .pitch = params.pitch,
            .value = params.value,
            .elementSize = params.elementSize,
            .width = params.width,
            .height = params.height
        };
    }
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaDeviceGraphMemTrim(int device)
{
    POOL_CALL(cuDeviceGraphMemTrim(device));
}

cudaError_t CUDARTAPI cudaDeviceGetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr,
                                                     void *value)
{
    POOL_CALL(cuDeviceGetGraphMemAttribute(device, (CUgraphMem_attribute)attr, value));
}

cudaError_t CUDARTAPI cudaDeviceSetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr,
                                                     void *value)
{
    POOL_CALL(cuDeviceSetGraphMemAttribute(device, (CUgraphMem_attribute)attr, value));
}
