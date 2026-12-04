#ifndef NVK_CUDA_CUPTI_ACTIVITY_BRIDGE_H
#define NVK_CUDA_CUPTI_ACTIVITY_BRIDGE_H

#include "cupti_activity_scope_abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NVK_CUPTI_ACTIVITY_KIND_DRIVER = 4,
    NVK_CUPTI_ACTIVITY_KIND_RUNTIME = 5,
    NVK_CUPTI_DRIVER_CID_CU_LAUNCH_KERNEL = 307,
    NVK_CUPTI_DRIVER_CID_CU_LAUNCH_KERNEL_PTSZ = 442,
    NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL = 211,
    NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_PTSZ = 214,
    NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_EX_C = 430,
    NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_EX_C_PTSZ = 431,
};

struct nvk_cuda_activity_scope {
    struct nvk_cupti_activity_api_scope api_scope;
    nvk_cupti_activity_api_begin_fn begin;
    nvk_cupti_activity_api_end_fn end;
    uint8_t retained;
};

/* Installed by the optional CUPTI DSO. A NULL pair clears the hooks and waits
 * for all calls that retained the previous pair to leave their scopes. */
int32_t nvkCudaRegisterActivityScopeHooks(
    nvk_cupti_activity_api_begin_fn begin,
    nvk_cupti_activity_api_end_fn end);

/* These begin/end helpers are safe to call when CUPTI is absent. The fast
 * path checks one atomic hook pointer and returns without locking. */
void nvkCudaActivityScopeBegin(struct nvk_cuda_activity_scope *scope,
                               uint32_t kind, uint32_t cbid);
void nvkCudaActivityScopeEnd(struct nvk_cuda_activity_scope *scope,
                             uint32_t return_value);

/* Internal shared implementation used to preserve base/PTDS callback IDs. */
struct CUfunc_st;
struct CUstream_st;
typedef struct CUfunc_st *nvk_cuda_CUfunction;
typedef struct CUstream_st *nvk_cuda_CUstream;
typedef int nvk_cuda_CUresult;
nvk_cuda_CUresult nvk_cuda_launch_kernel_with_cbid(
    uint32_t cbid, nvk_cuda_CUfunction function,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int block_y, unsigned int block_z,
    unsigned int shared_memory_bytes, nvk_cuda_CUstream stream,
    void **kernel_parameters, void **extra);

#ifdef __cplusplus
}
#endif

#endif
