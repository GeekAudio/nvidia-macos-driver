#ifndef NVK_CUDA_CONTEXT_LOCAL_STORAGE_H
#define NVK_CUDA_CONTEXT_LOCAL_STORAGE_H

#include "cuda_subset.h"

/* Driver lifecycle hook. Called once after successful context synchronization and
 * before context-owned resources are released. */
void nvkCudaContextLocalStorageDestroyContext(CUcontext context);

#endif
