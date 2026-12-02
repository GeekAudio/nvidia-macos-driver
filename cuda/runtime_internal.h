#ifndef NVK_CUDA_RUNTIME_INTERNAL_H
#define NVK_CUDA_RUNTIME_INTERNAL_H

#include "include/cuda_runtime_api.h"
#include "cuda_subset.h"

/* Internal bridge for the CUDA launch-registration layer. These are not part
 * of the public Runtime API header. */
cudaError_t nvkCudaRuntimeSetLastError(cudaError_t error);
cudaError_t cuda_runtime_ensure_context(void);
cudaError_t nvkCudaRuntimeWithFunction(const void *host_function,
                                       cudaError_t (*operation)(CUfunction, void *),
                                       void *data);
/* Internal bridge exported by libcuda_nvk for its Runtime companion. */
cudaError_t nvkCuDeviceGetRuntimeProperties(struct cudaDeviceProp *properties,
                                            int device);

#endif
