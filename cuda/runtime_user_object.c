#include "runtime_internal.h"

static cudaError_t remember_user_object_result(CUresult result)
{
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaUserObjectCreate(cudaUserObject_t *object_out,
                                            void *ptr,
                                            cudaHostFn_t destroy,
                                            unsigned int initial_refcount,
                                            unsigned int flags)
{
    return remember_user_object_result(cuUserObjectCreate(
        (CUuserObject *)object_out, ptr, (CUhostFn)destroy, initial_refcount,
        flags));
}

cudaError_t CUDARTAPI cudaUserObjectRetain(cudaUserObject_t object,
                                            unsigned int count)
{
    return remember_user_object_result(cuUserObjectRetain(
        (CUuserObject)object, count));
}

cudaError_t CUDARTAPI cudaUserObjectRelease(cudaUserObject_t object,
                                             unsigned int count)
{
    return remember_user_object_result(cuUserObjectRelease(
        (CUuserObject)object, count));
}

cudaError_t CUDARTAPI cudaGraphRetainUserObject(cudaGraph_t graph,
                                                 cudaUserObject_t object,
                                                 unsigned int count,
                                                 unsigned int flags)
{
    cudaError_t initialized = cuda_runtime_ensure_context();
    if (initialized != cudaSuccess)
        return initialized;
    return remember_user_object_result(cuGraphRetainUserObject(
        (CUgraph)graph, (CUuserObject)object, count, flags));
}

cudaError_t CUDARTAPI cudaGraphReleaseUserObject(cudaGraph_t graph,
                                                  cudaUserObject_t object,
                                                  unsigned int count)
{
    cudaError_t initialized = cuda_runtime_ensure_context();
    if (initialized != cudaSuccess)
        return initialized;
    return remember_user_object_result(cuGraphReleaseUserObject(
        (CUgraph)graph, (CUuserObject)object, count));
}
