#ifndef NVK_CUPTI_ACTIVITY_TRANSPORT_H
#define NVK_CUPTI_ACTIVITY_TRANSPORT_H

#include <cupti_activity.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CPU-side producer hooks. All timestamps are caller-supplied uint64 ns in a
 * single host clock domain. The integrated backend supplies calibrated
 * CLOCK_MONOTONIC values; use (0, 0) when a timestamp pair is unavailable. */
CUptiResult nvk_cupti_transport_record_api(
    CUpti_ActivityKind kind, CUpti_CallbackId cbid, uint64_t start_ns,
    uint64_t end_ns, uint32_t process_id, uint32_t thread_id,
    uint32_t correlation_id, uint32_t return_value);
/* The API-scope bridge holds this lease across the wrapped CUDA call so
 * ActivityDisable/Flush cannot overtake an in-flight API record. A scope
 * acquired as active must be completed or cancelled on its owning thread. */
int nvk_cupti_transport_api_scope_acquire(CUpti_ActivityKind kind);
CUptiResult nvk_cupti_transport_record_api_scoped(
    CUpti_ActivityKind kind, CUpti_CallbackId cbid, uint64_t start_ns,
    uint64_t end_ns, uint32_t process_id, uint32_t thread_id,
    uint32_t correlation_id, uint32_t return_value);
void nvk_cupti_transport_api_scope_cancel(CUpti_ActivityKind kind);
void nvk_cupti_transport_api_scope_drop(CUpti_ActivityKind kind);
CUptiResult nvk_cupti_transport_record_kernel(
    const CUpti_ActivityKernel9 *activity);
/* Internal producer gate. Returns nonzero only when the requested supported
 * kind is currently enabled; callers use this to avoid trace work while
 * profiling is disabled. */
int nvk_cupti_transport_is_enabled(CUpti_ActivityKind kind);

/* The transport serializes caller callbacks and waits for outstanding
 * producer leases and completions during flush. In a request/completion
 * callback, flush, disable, and producer hooks return
 * CUPTI_ERROR_INVALID_OPERATION instead of re-entering or deadlocking.
 * Buffer and copied kernel-name storage are valid only until the completion
 * callback returns. */

#ifdef __cplusplus
}
#endif

#endif
