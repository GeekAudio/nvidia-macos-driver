#ifndef NVK_CUPTI_ACTIVITY_SCOPE_ABI_H
#define NVK_CUPTI_ACTIVITY_SCOPE_ABI_H

#include <stdint.h>

/* Shared CUDA-driver/CUPTI hook ABI. Keep this header independent of CUPTI so
 * libcuda_nvk does not acquire a build or link dependency on the CUPTI SDK. */
struct nvk_cupti_activity_api_scope {
    uint32_t magic;
    uint32_t correlation_id;
    uint32_t process_id;
    uint32_t thread_id;
    uint32_t kind;
    uint32_t cbid;
    uint64_t start_ns;
    uint64_t trace_token;
    uint64_t owner_thread_cookie;
    uint8_t active;
    uint8_t trace_token_valid;
    uint8_t reserved[6];
};

typedef int32_t (*nvk_cupti_activity_api_begin_fn)(
    uint32_t kind, uint32_t cbid, uint32_t process_id, uint32_t thread_id,
    struct nvk_cupti_activity_api_scope *scope);
typedef int32_t (*nvk_cupti_activity_api_end_fn)(
    struct nvk_cupti_activity_api_scope *scope, uint32_t return_value);

_Static_assert(sizeof(struct nvk_cupti_activity_api_scope) == 56,
               "CUPTI Activity scope ABI size");
_Static_assert(_Alignof(struct nvk_cupti_activity_api_scope) == 8,
               "CUPTI Activity scope ABI alignment");

#endif
