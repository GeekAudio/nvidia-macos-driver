#ifndef NVK_CUDA_DRIVER_LINK_INTERNAL_H
#define NVK_CUDA_DRIVER_LINK_INTERNAL_H

#include "cuda_subset.h"

/* Release CUlinkState objects owned by a context that is being destroyed.
 * This is an internal cross-file hook, not a CUDA Driver API entry point. */
void nvk_driver_link_context_destroy(CUcontext context);

#endif
