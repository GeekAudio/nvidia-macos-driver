#ifndef NVK_TRACE_CORRELATION_H
#define NVK_TRACE_CORRELATION_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include "kernel_trace_record.h"

/* Called by the optional CUPTI shim around a public Driver/Runtime API. These
 * functions are TLS-only: they do not acquire the Driver lock or invoke user
 * callbacks. Push returns an opaque same-thread token, or 0 on failure. */
uint64_t nvkCudaTraceCorrelationPush(uint32_t correlation_id);
void nvkCudaTraceCorrelationPop(uint64_t token);
uint32_t nvkCudaTraceCorrelationCurrent(void);

/* Driver launch path helper. The no-profiling case returns before reading TLS
 * or advancing the fallback generator. */
uint32_t nvk_cuda_trace_correlation_for_launch(
    bool profiling_enabled, atomic_uint *next_correlation_id);
void nvk_cuda_kernel_trace_info_copy(
    struct CudaVkKernelTraceInfo *destination,
    const struct CudaVkKernelTraceInfo *source);
void nvk_cuda_kernel_trace_record_set_identity(
    struct CudaVkKernelTraceRecord *record,
    const struct CudaVkKernelTraceInfo *info);

#endif
