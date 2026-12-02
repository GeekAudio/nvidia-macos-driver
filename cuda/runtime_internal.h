#ifndef NVK_CUDA_RUNTIME_INTERNAL_H
#define NVK_CUDA_RUNTIME_INTERNAL_H

#include "include/cuda_runtime_api.h"

/* Internal bridge for the CUDA launch-registration layer. These are not part
 * of the public Runtime API header. */
cudaError_t nvkCudaRuntimeSetLastError(cudaError_t error);
cudaError_t cuda_runtime_ensure_context(void);

#endif
