#ifndef NVK_CUPTI_ACTIVITY_API_SCOPE_H
#define NVK_CUPTI_ACTIVITY_API_SCOPE_H

#include <stdint.h>

#include <cupti_activity.h>
#include "cupti_activity_scope_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Internal bridge called by the CUDA Driver/Runtime wrappers. The wrapper
 * initializes this object with begin(), calls the public CUDA API, then calls
 * end() with its actual return value. */
_Static_assert(sizeof(CUpti_ActivityKind) == sizeof(uint32_t),
               "CUPTI Activity kind fits shared scope ABI");
_Static_assert(sizeof(CUpti_CallbackId) == sizeof(uint32_t),
               "CUPTI callback ID fits shared scope ABI");
_Static_assert(sizeof(CUptiResult) == sizeof(int32_t),
               "CUPTI result fits shared scope ABI");

int32_t nvk_cupti_activity_api_begin(
    uint32_t kind, uint32_t cbid,
    uint32_t process_id, uint32_t thread_id,
    struct nvk_cupti_activity_api_scope *scope);
int32_t nvk_cupti_activity_api_end(
    struct nvk_cupti_activity_api_scope *scope, uint32_t return_value);

#ifdef __cplusplus
}
#endif

#endif
