#ifndef NVK_CUPTI_ACTIVITY_CUDA_BRIDGE_H
#define NVK_CUPTI_ACTIVITY_CUDA_BRIDGE_H

#include <cupti_activity.h>
#include "cupti_activity_scope_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

CUptiResult nvk_cupti_cuda_trace_enable_context(CUcontext context);
CUptiResult nvk_cupti_cuda_trace_disable_context(CUcontext context);
CUptiResult nvk_cupti_cuda_register_activity_scope_hooks(int enable);
CUptiResult nvk_cupti_transport_drain_backend(void);
uint64_t nvk_cupti_cuda_trace_dropped(void);

#ifdef __cplusplus
}
#endif

#endif
