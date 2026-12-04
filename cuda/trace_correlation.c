#include "trace_correlation.h"

enum { NVK_TRACE_CORRELATION_MAX_DEPTH = 64 };

struct correlation_frame {
    uint64_t token;
    uint32_t correlation_id;
};

static _Thread_local struct correlation_frame frames[
    NVK_TRACE_CORRELATION_MAX_DEPTH];
static _Thread_local unsigned int frame_count;
static _Thread_local uint64_t next_token = 1;

uint64_t
nvkCudaTraceCorrelationPush(uint32_t correlation_id)
{
    if (correlation_id == 0 ||
        frame_count == NVK_TRACE_CORRELATION_MAX_DEPTH)
        return 0;

    uint64_t token = next_token++;
    if (token == 0) {
        token = next_token++;
        if (token == 0)
            return 0;
    }
    frames[frame_count++] = (struct correlation_frame) {
        .token = token,
        .correlation_id = correlation_id,
    };
    return token;
}

void
nvkCudaTraceCorrelationPop(uint64_t token)
{
    if (token != 0 && frame_count != 0 &&
        frames[frame_count - 1].token == token) {
        frames[--frame_count] = (struct correlation_frame) {0};
    }
}

uint32_t
nvkCudaTraceCorrelationCurrent(void)
{
    return frame_count ? frames[frame_count - 1].correlation_id : 0;
}

uint32_t
nvk_cuda_trace_correlation_for_launch(bool profiling_enabled,
                                      atomic_uint *next_correlation_id)
{
    if (!profiling_enabled || !next_correlation_id)
        return 0;

    uint32_t current = nvkCudaTraceCorrelationCurrent();
    if (current != 0)
        return current;

    uint32_t fallback = atomic_fetch_add_explicit(
        next_correlation_id, 1, memory_order_relaxed);
    if (fallback == 0)
        fallback = atomic_fetch_add_explicit(
            next_correlation_id, 1, memory_order_relaxed);
    return fallback;
}

void
nvk_cuda_kernel_trace_info_copy(
    struct CudaVkKernelTraceInfo *destination,
    const struct CudaVkKernelTraceInfo *source)
{
    if (destination && source)
        *destination = *source;
}

void
nvk_cuda_kernel_trace_record_set_identity(
    struct CudaVkKernelTraceRecord *record,
    const struct CudaVkKernelTraceInfo *info)
{
    if (!record || !info)
        return;
    record->context_id = info->context_id;
    record->stream_id = info->stream_id;
    record->correlation_id = info->correlation_id;
}
