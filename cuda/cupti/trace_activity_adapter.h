#ifndef NVK_CUPTI_TRACE_ACTIVITY_ADAPTER_H
#define NVK_CUPTI_TRACE_ACTIVITY_ADAPTER_H

#include "activity_transport.h"
#include "kernel_trace_record.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Convert one calibrated backend record into the pinned public CUPTI 12.9
 * Kernel9 layout and submit it to the CPU transport. The context and stream
 * fields in Kernel9 are 32-bit CUPTI IDs; this scratch adapter assigns stable
 * process-local IDs instead of truncating the backend's 64-bit handles. */
CUptiResult nvk_cupti_transport_record_backend_kernel(
    const struct CudaVkKernelTraceRecord *trace);

#ifdef __cplusplus
}
#endif

#endif
