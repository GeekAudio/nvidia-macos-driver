#include "trace_activity_adapter.h"

#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

enum {
    MAX_CONTEXT_IDS = 64,
    MAX_STREAM_IDS = 1024,
};

struct context_id_entry {
    uint64_t backend_id;
    uint32_t cupti_id;
};

struct stream_id_entry {
    uint64_t backend_context_id;
    uint64_t backend_stream_id;
    uint32_t cupti_id;
};

static pthread_mutex_t g_id_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct context_id_entry g_context_ids[MAX_CONTEXT_IDS];
static struct stream_id_entry g_stream_ids[MAX_STREAM_IDS];
static size_t g_context_count;
static size_t g_stream_count;

static CUptiResult map_context_id(uint64_t backend_id, uint32_t *cupti_id)
{
    for (size_t index = 0; index < g_context_count; ++index) {
        if (g_context_ids[index].backend_id == backend_id) {
            *cupti_id = g_context_ids[index].cupti_id;
            return CUPTI_SUCCESS;
        }
    }
    if (g_context_count == MAX_CONTEXT_IDS ||
        g_context_count >= (size_t)UINT32_MAX - 1)
        return CUPTI_ERROR_MAX_LIMIT_REACHED;
    uint32_t next = (uint32_t)g_context_count + 1;
    g_context_ids[g_context_count++] = (struct context_id_entry) {
        .backend_id = backend_id,
        .cupti_id = next,
    };
    *cupti_id = next;
    return CUPTI_SUCCESS;
}

static CUptiResult map_stream_id(uint64_t backend_context_id,
                                 uint64_t backend_stream_id,
                                 uint32_t *cupti_id)
{
    for (size_t index = 0; index < g_stream_count; ++index) {
        if (g_stream_ids[index].backend_context_id == backend_context_id &&
            g_stream_ids[index].backend_stream_id == backend_stream_id) {
            *cupti_id = g_stream_ids[index].cupti_id;
            return CUPTI_SUCCESS;
        }
    }
    if (g_stream_count == MAX_STREAM_IDS ||
        g_stream_count >= (size_t)UINT32_MAX - 1)
        return CUPTI_ERROR_MAX_LIMIT_REACHED;
    uint32_t next = (uint32_t)g_stream_count + 1;
    g_stream_ids[g_stream_count++] = (struct stream_id_entry) {
        .backend_context_id = backend_context_id,
        .backend_stream_id = backend_stream_id,
        .cupti_id = next,
    };
    *cupti_id = next;
    return CUPTI_SUCCESS;
}

static int launch_dimensions_valid(const struct CudaVkKernelTraceRecord *trace)
{
    for (size_t axis = 0; axis < 3; ++axis) {
        if (!trace->grid[axis] || trace->grid[axis] > INT32_MAX ||
            !trace->block[axis] || trace->block[axis] > INT32_MAX)
            return 0;
    }
    return trace->shared_memory_bytes <= INT32_MAX;
}

CUptiResult nvk_cupti_transport_record_backend_kernel(
    const struct CudaVkKernelTraceRecord *trace)
{
    if (!nvk_cupti_transport_is_enabled(
            CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL))
        return CUPTI_SUCCESS;
    if (!trace || !trace->name || !trace->context_id || !trace->correlation_id ||
        ((trace->start_ns == 0) != (trace->end_ns == 0)) ||
        (trace->start_ns && trace->end_ns < trace->start_ns) ||
        !launch_dimensions_valid(trace))
        return CUPTI_ERROR_INVALID_PARAMETER;

    uint32_t context_id = 0;
    uint32_t stream_id = 0;
    pthread_mutex_lock(&g_id_mutex);
    CUptiResult result = map_context_id(trace->context_id, &context_id);
    if (result == CUPTI_SUCCESS)
        result = map_stream_id(trace->context_id, trace->stream_id, &stream_id);
    pthread_mutex_unlock(&g_id_mutex);
    if (result != CUPTI_SUCCESS)
        return result;

    CUpti_ActivityKernel9 activity = {0};
    activity.kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
    activity.start = trace->start_ns;
    activity.end = trace->end_ns;
    activity.completed = CUPTI_TIMESTAMP_UNKNOWN;
    activity.deviceId = trace->device_id;
    activity.contextId = context_id;
    activity.streamId = stream_id;
    activity.gridX = (int32_t)trace->grid[0];
    activity.gridY = (int32_t)trace->grid[1];
    activity.gridZ = (int32_t)trace->grid[2];
    activity.blockX = (int32_t)trace->block[0];
    activity.blockY = (int32_t)trace->block[1];
    activity.blockZ = (int32_t)trace->block[2];
    activity.dynamicSharedMemory = (int32_t)trace->shared_memory_bytes;
    activity.correlationId = trace->correlation_id;
    activity.name = trace->name;
    activity.queued = CUPTI_TIMESTAMP_UNKNOWN;
    activity.submitted = CUPTI_TIMESTAMP_UNKNOWN;
    return nvk_cupti_transport_record_kernel(&activity);
}
