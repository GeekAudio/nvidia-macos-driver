#ifndef NVK_CUDA_RUNTIME_INTERNAL_H
#define NVK_CUDA_RUNTIME_INTERNAL_H

#include "include/cuda_runtime_api.h"
#include "cuda_subset.h"

#include <stdbool.h>
#include <stdint.h>

typedef enum RuntimeCopyPointerType {
    RUNTIME_COPY_HOST_PAGEABLE,
    RUNTIME_COPY_HOST_PINNED,
    RUNTIME_COPY_DEVICE
} RuntimeCopyPointerType;

typedef struct RuntimeCopyPointerInfo {
    RuntimeCopyPointerType type;
    uintptr_t range_start;
    size_t range_size;
} RuntimeCopyPointerInfo;

cudaError_t nvkRuntimeClassifyCopyPointer(const void *pointer,
                                          RuntimeCopyPointerInfo *info);
bool nvkRuntimeCopyPointerIsDevice(const RuntimeCopyPointerInfo *info);
cudaError_t nvkRuntimeResolveCopyKind(const RuntimeCopyPointerInfo *destination,
                                      const RuntimeCopyPointerInfo *source,
                                      cudaMemcpyKind *kind);
cudaError_t nvkRuntimeValidateHostVMRange(const void *pointer, size_t bytes,
                                         bool destination,
                                         bool require_pageable);
cudaError_t nvkRuntimeValidateHostCopyEndpoint(
    const void *pointer, size_t bytes, bool destination,
    const RuntimeCopyPointerInfo *info, bool require_pageable);

/* Internal bridge for the CUDA launch-registration layer. These are not part
 * of the public Runtime API header. */
cudaError_t nvkCudaRuntimeSetLastError(cudaError_t error);
cudaError_t nvkCudaRuntimeFromDriver(CUresult result);
cudaError_t cuda_runtime_ensure_context(void);
CUresult nvkCuRuntimeSetDeviceFlags(unsigned int flags);
CUresult nvkCuRuntimeEnsureMapHost(void);
cudaError_t nvkCudaRuntimeWithFunction(const void *host_function,
                                       cudaError_t (*operation)(CUfunction, void *),
                                       void *data);
cudaError_t nvkCudaRuntimeWithFunctionEx(
    const void *host_function,
    cudaError_t (*operation)(CUfunction,
                             NvkCudaGraphRuntimeFunctionKind, void *),
    void *data);
cudaError_t nvkCudaRuntimeWithGlobal(
    const void *host_variable,
    cudaError_t (*operation)(CUdeviceptr address, size_t size, void *data),
    void *data);
cudaError_t nvkCudaRuntimeResetLaunchState(CUcontext context, bool unload_modules);
/* Internal bridge exported by libcuda_nvk for its Runtime companion. */
cudaError_t nvkCuDeviceGetRuntimeProperties(struct cudaDeviceProp *properties,
                                            int device);

#endif
