#ifndef NVK_CUDA_USER_OBJECT_H
#define NVK_CUDA_USER_OBJECT_H

#include "cuda_subset.h"

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    CUuserObject object;
    uint64_t count;
} CudaGraphUserObjectRef;

/* The graph layer owns these entries. Each entry accounts for its exact
 * multiplicity in the object's graph reference count. */
CUresult nvk_user_object_graph_retain(CUuserObject object, uint64_t count,
                                      bool move_from_caller);
CUresult nvk_user_object_graph_release(CUuserObject object, uint64_t count);

CUresult nvk_user_object_set_add(CudaGraphUserObjectRef **refs,
                                 size_t *count, size_t *capacity,
                                 CUuserObject object, uint64_t references,
                                 bool move_from_caller);
CUresult nvk_user_object_set_clone(CudaGraphUserObjectRef **out,
                                   size_t *out_count,
                                   size_t *out_capacity,
                                   const CudaGraphUserObjectRef *source,
                                   size_t source_count);
void nvk_user_object_set_destroy(CudaGraphUserObjectRef *refs, size_t count);

#endif
