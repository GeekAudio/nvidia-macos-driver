#include "activity_transport.h"
#include "activity_api_scope.h"
#include "activity_cuda_bridge.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <cupti_version.h>

struct owned_name {
    struct owned_name *next;
    char value[];
};

struct activity_buffer {
    uint8_t *bytes;
    size_t capacity;
    size_t valid_size;
    size_t record_count;
    size_t max_records;
    struct owned_name *names;
    bool delivery_pending;
};

struct transport_state {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    pthread_mutex_t callback_mutex;
    CUpti_BuffersCallbackRequestFunc request_callback;
    CUpti_BuffersCallbackCompleteFunc complete_callback;
    struct activity_buffer current;
    size_t dropped_records;
    uint64_t reported_backend_drops;
    size_t deliveries_in_flight;
    size_t active_producers[3];
    size_t active_producers_total;
    unsigned int enabled_mask;
    unsigned int disabling_mask;
    bool activity_initialized;
    bool request_in_flight;
    bool flush_draining;
    bool flush_pending;
};

static struct transport_state g_transport = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
    .condition = PTHREAD_COND_INITIALIZER,
    .callback_mutex = PTHREAD_MUTEX_INITIALIZER,
};

static _Thread_local bool g_inside_buffer_callback;
static pthread_mutex_t g_scope_registration_mutex = PTHREAD_MUTEX_INITIALIZER;

enum {
    ACTIVITY_DRIVER_BIT = 1u << 0,
    ACTIVITY_RUNTIME_BIT = 1u << 1,
    ACTIVITY_KERNEL_BIT = 1u << 2,
    ACTIVITY_ALIGNMENT = 8,
    KERNEL_NAME_LIMIT = 4096,
    MAX_ACTIVITY_BUFFER_SIZE = 64 * 1024 * 1024,
};

static CUptiResult sync_scope_hooks(void)
{
    pthread_mutex_lock(&g_scope_registration_mutex);
    pthread_mutex_lock(&g_transport.mutex);
    bool should_register =
        (g_transport.enabled_mask &
         (ACTIVITY_DRIVER_BIT | ACTIVITY_RUNTIME_BIT)) != 0;
    pthread_mutex_unlock(&g_transport.mutex);

    CUptiResult result =
        nvk_cupti_cuda_register_activity_scope_hooks(should_register);
    pthread_mutex_unlock(&g_scope_registration_mutex);
    return result;
}

__attribute__((destructor)) static void unregister_scope_hooks_at_unload(void)
{
    pthread_mutex_lock(&g_scope_registration_mutex);
    (void)nvk_cupti_cuda_register_activity_scope_hooks(0);
    pthread_mutex_unlock(&g_scope_registration_mutex);
}

static void increment_dropped_locked(void)
{
    if (g_transport.dropped_records != SIZE_MAX)
        ++g_transport.dropped_records;
}

static void free_names(struct owned_name *name)
{
    while (name) {
        struct owned_name *next = name->next;
        free(name);
        name = next;
    }
}

static struct activity_buffer detach_current_locked(void)
{
    struct activity_buffer detached = g_transport.current;
    memset(&g_transport.current, 0, sizeof(g_transport.current));
    if (detached.bytes && g_transport.complete_callback) {
        detached.delivery_pending = true;
        ++g_transport.deliveries_in_flight;
    }
    return detached;
}

static void complete_buffer(struct activity_buffer *buffer)
{
    if (!buffer->bytes)
        return;

    CUpti_BuffersCallbackCompleteFunc callback;
    pthread_mutex_lock(&g_transport.mutex);
    callback = g_transport.complete_callback;
    pthread_mutex_unlock(&g_transport.mutex);

    if (callback) {
        pthread_mutex_lock(&g_transport.callback_mutex);
        g_inside_buffer_callback = true;
        callback(NULL, 0, buffer->bytes, buffer->capacity, buffer->valid_size);
        g_inside_buffer_callback = false;
        pthread_mutex_unlock(&g_transport.callback_mutex);
    }
    free_names(buffer->names);
    if (buffer->delivery_pending) {
        pthread_mutex_lock(&g_transport.mutex);
        if (g_transport.deliveries_in_flight)
            --g_transport.deliveries_in_flight;
        pthread_cond_broadcast(&g_transport.condition);
        pthread_mutex_unlock(&g_transport.mutex);
    }
}

static unsigned int enabled_bit(CUpti_ActivityKind kind)
{
    switch (kind) {
    case CUPTI_ACTIVITY_KIND_DRIVER:
        return ACTIVITY_DRIVER_BIT;
    case CUPTI_ACTIVITY_KIND_RUNTIME:
        return ACTIVITY_RUNTIME_BIT;
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
        return ACTIVITY_KERNEL_BIT;
    default:
        return 0;
    }
}

static bool valid_activity_kind(CUpti_ActivityKind kind)
{
    return kind >= CUPTI_ACTIVITY_KIND_MEMCPY &&
           kind <= CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS;
}

static size_t producer_slot(unsigned int bit)
{
    switch (bit) {
    case ACTIVITY_DRIVER_BIT:
        return 0;
    case ACTIVITY_RUNTIME_BIT:
        return 1;
    case ACTIVITY_KERNEL_BIT:
        return 2;
    default:
        return 3;
    }
}

static void release_producer_locked(unsigned int bit)
{
    size_t slot = producer_slot(bit);
    if (slot < 3 && g_transport.active_producers[slot]) {
        --g_transport.active_producers[slot];
        --g_transport.active_producers_total;
        pthread_cond_broadcast(&g_transport.condition);
    }
}

static CUptiResult finish_producer(unsigned int bit, CUptiResult result,
                                   struct owned_name *name)
{
    pthread_mutex_lock(&g_transport.mutex);
    release_producer_locked(bit);
    pthread_mutex_unlock(&g_transport.mutex);
    free(name);
    return result;
}

CUptiResult CUPTIAPI cuptiGetVersion(uint32_t *version)
{
    if (!version)
        return CUPTI_ERROR_INVALID_PARAMETER;
    *version = CUPTI_API_VERSION;
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiGetResultString(CUptiResult result, const char **str)
{
    static const char *const names[] = {
        [CUPTI_SUCCESS] = "CUPTI_SUCCESS",
        [CUPTI_ERROR_INVALID_PARAMETER] = "CUPTI_ERROR_INVALID_PARAMETER",
        [CUPTI_ERROR_INVALID_OPERATION] = "CUPTI_ERROR_INVALID_OPERATION",
        [CUPTI_ERROR_OUT_OF_MEMORY] = "CUPTI_ERROR_OUT_OF_MEMORY",
        [CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT] = "CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT",
        [CUPTI_ERROR_MAX_LIMIT_REACHED] = "CUPTI_ERROR_MAX_LIMIT_REACHED",
        [CUPTI_ERROR_NOT_COMPATIBLE] = "CUPTI_ERROR_NOT_COMPATIBLE",
        [CUPTI_ERROR_NOT_INITIALIZED] = "CUPTI_ERROR_NOT_INITIALIZED",
        [CUPTI_ERROR_INVALID_KIND] = "CUPTI_ERROR_INVALID_KIND",
    };
    if (!str)
        return CUPTI_ERROR_INVALID_PARAMETER;
    if (result == CUPTI_ERROR_UNKNOWN) {
        *str = "CUPTI_ERROR_UNKNOWN";
        return CUPTI_SUCCESS;
    }
    const unsigned int index = (unsigned int)result;
    if (index >= sizeof(names) / sizeof(names[0]) || !names[index])
        return CUPTI_ERROR_INVALID_PARAMETER;
    *str = names[index];
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityRegisterCallbacks(
    CUpti_BuffersCallbackRequestFunc request_callback,
    CUpti_BuffersCallbackCompleteFunc complete_callback)
{
    if (!request_callback || !complete_callback)
        return CUPTI_ERROR_INVALID_PARAMETER;

    pthread_mutex_lock(&g_transport.mutex);
    if (g_transport.request_callback || g_transport.complete_callback) {
        bool identical = g_transport.request_callback == request_callback &&
                         g_transport.complete_callback == complete_callback;
        pthread_mutex_unlock(&g_transport.mutex);
        return identical ? CUPTI_SUCCESS : CUPTI_ERROR_INVALID_OPERATION;
    }
    g_transport.request_callback = request_callback;
    g_transport.complete_callback = complete_callback;
    pthread_mutex_unlock(&g_transport.mutex);
    return CUPTI_SUCCESS;
}

static CUptiResult enable_activity(CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    if (!valid_activity_kind(kind))
        return CUPTI_ERROR_INVALID_KIND;
    if (!bit)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    if (g_inside_buffer_callback)
        return CUPTI_ERROR_INVALID_OPERATION;
    pthread_mutex_lock(&g_transport.mutex);
    while (g_transport.disabling_mask & bit)
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
    g_transport.activity_initialized = true;
    bool was_enabled = (g_transport.enabled_mask & bit) != 0;
    g_transport.enabled_mask |= bit;
    pthread_mutex_unlock(&g_transport.mutex);
    if (kind == CUPTI_ACTIVITY_KIND_DRIVER ||
        kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
        CUptiResult result = sync_scope_hooks();
        if (result != CUPTI_SUCCESS && !was_enabled) {
            pthread_mutex_lock(&g_transport.mutex);
            g_transport.enabled_mask &= ~bit;
            pthread_mutex_unlock(&g_transport.mutex);
            (void)sync_scope_hooks();
            return result;
        }
        if (result != CUPTI_SUCCESS)
            return result;
    }
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityEnable(CUpti_ActivityKind kind)
{
    if (kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    return enable_activity(kind);
}

CUptiResult CUPTIAPI cuptiActivityEnableContext(CUcontext context,
                                                CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    if (!valid_activity_kind(kind))
        return CUPTI_ERROR_INVALID_KIND;
    if (!bit)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    if (!context)
        return CUPTI_ERROR_INVALID_PARAMETER;
    if (kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    if (g_inside_buffer_callback)
        return CUPTI_ERROR_INVALID_OPERATION;
    CUptiResult result = nvk_cupti_cuda_trace_enable_context(context);
    if (result != CUPTI_SUCCESS)
        return result;
    return enable_activity(kind);
}

CUptiResult CUPTIAPI cuptiActivityDisable(CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    if (!valid_activity_kind(kind) || !bit)
        return CUPTI_ERROR_INVALID_KIND;
    if (g_inside_buffer_callback)
        return CUPTI_ERROR_INVALID_OPERATION;
    pthread_mutex_lock(&g_transport.mutex);
    if (!g_transport.activity_initialized) {
        pthread_mutex_unlock(&g_transport.mutex);
        return CUPTI_ERROR_NOT_INITIALIZED;
    }
    while (g_transport.disabling_mask & bit)
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
    g_transport.disabling_mask |= bit;
    g_transport.enabled_mask &= ~bit;
    size_t slot = producer_slot(bit);
    while (g_transport.active_producers[slot])
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
    g_transport.disabling_mask &= ~bit;
    pthread_cond_broadcast(&g_transport.condition);
    pthread_mutex_unlock(&g_transport.mutex);
    if (kind == CUPTI_ACTIVITY_KIND_DRIVER ||
        kind == CUPTI_ACTIVITY_KIND_RUNTIME)
        return sync_scope_hooks();
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityDisableContext(CUcontext context,
                                                 CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    if (!valid_activity_kind(kind))
        return CUPTI_ERROR_INVALID_KIND;
    if (!bit)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    if (!context)
        return CUPTI_ERROR_INVALID_PARAMETER;
    if (kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    if (g_inside_buffer_callback)
        return CUPTI_ERROR_INVALID_OPERATION;
    return nvk_cupti_cuda_trace_disable_context(context);
}

static CUptiResult request_empty_buffer(void)
{
    for (;;) {
        pthread_mutex_lock(&g_transport.mutex);
        if (g_transport.current.bytes) {
            pthread_mutex_unlock(&g_transport.mutex);
            return CUPTI_SUCCESS;
        }
        if (g_transport.request_in_flight) {
            pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
            pthread_mutex_unlock(&g_transport.mutex);
            continue;
        }
        CUpti_BuffersCallbackRequestFunc callback =
            g_transport.request_callback;
        if (!callback) {
            increment_dropped_locked();
            pthread_mutex_unlock(&g_transport.mutex);
            return CUPTI_ERROR_NOT_INITIALIZED;
        }
        g_transport.request_in_flight = true;
        pthread_mutex_unlock(&g_transport.mutex);

        uint8_t *bytes = NULL;
        size_t capacity = 0;
        size_t max_records = 0;
        pthread_mutex_lock(&g_transport.callback_mutex);
        g_inside_buffer_callback = true;
        callback(&bytes, &capacity, &max_records);
        g_inside_buffer_callback = false;
        pthread_mutex_unlock(&g_transport.callback_mutex);

        bool valid = bytes && capacity &&
                     capacity <= MAX_ACTIVITY_BUFFER_SIZE &&
                     ((uintptr_t)bytes % ACTIVITY_ALIGNMENT) == 0;
        if (valid)
            memset(bytes, 0, capacity);

        pthread_mutex_lock(&g_transport.mutex);
        g_transport.request_in_flight = false;
        if (!valid) {
            increment_dropped_locked();
            struct activity_buffer rejected = {
                .bytes = bytes,
                .capacity = capacity,
            };
            if (bytes && capacity && g_transport.complete_callback) {
                rejected.delivery_pending = true;
                ++g_transport.deliveries_in_flight;
            }
            pthread_cond_broadcast(&g_transport.condition);
            pthread_mutex_unlock(&g_transport.mutex);
            if (rejected.bytes && rejected.capacity)
                complete_buffer(&rejected);
            return CUPTI_ERROR_OUT_OF_MEMORY;
        }
        if (!g_transport.current.bytes) {
            g_transport.current.bytes = bytes;
            g_transport.current.capacity = capacity;
            g_transport.current.max_records = max_records;
        } else {
            /* Only one request callback may be in flight at a time. */
            increment_dropped_locked();
            struct activity_buffer rejected = {
                .bytes = bytes,
                .capacity = capacity,
            };
            if (g_transport.complete_callback) {
                rejected.delivery_pending = true;
                ++g_transport.deliveries_in_flight;
            }
            pthread_cond_broadcast(&g_transport.condition);
            pthread_mutex_unlock(&g_transport.mutex);
            complete_buffer(&rejected);
            return CUPTI_ERROR_INVALID_OPERATION;
        }
        pthread_cond_broadcast(&g_transport.condition);
        pthread_mutex_unlock(&g_transport.mutex);
        return CUPTI_SUCCESS;
    }
}

static CUptiResult append_record(unsigned int bit, const void *record,
                                 size_t record_size, struct owned_name *name,
                                 bool producer_lease_held)
{
    if (g_inside_buffer_callback) {
        if (producer_lease_held)
            return finish_producer(bit, CUPTI_ERROR_INVALID_OPERATION, name);
        free(name);
        return CUPTI_ERROR_INVALID_OPERATION;
    }
    if (record_size > SIZE_MAX - (ACTIVITY_ALIGNMENT - 1)) {
        if (producer_lease_held)
            return finish_producer(
                bit, CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT, name);
        free(name);
        return CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT;
    }
    const size_t aligned_size =
        (record_size + ACTIVITY_ALIGNMENT - 1) & ~(size_t)(ACTIVITY_ALIGNMENT - 1);

    size_t slot = producer_slot(bit);
    if (slot >= 3) {
        if (producer_lease_held)
            return finish_producer(bit, CUPTI_ERROR_INVALID_PARAMETER, name);
        free(name);
        return CUPTI_ERROR_INVALID_PARAMETER;
    }
    if (!producer_lease_held) {
        pthread_mutex_lock(&g_transport.mutex);
        while (g_transport.flush_pending || (g_transport.disabling_mask & bit))
            pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
        if (!(g_transport.enabled_mask & bit)) {
            pthread_mutex_unlock(&g_transport.mutex);
            free(name);
            return CUPTI_SUCCESS;
        }
        ++g_transport.active_producers[slot];
        ++g_transport.active_producers_total;
        pthread_mutex_unlock(&g_transport.mutex);
    }

    for (;;) {
        pthread_mutex_lock(&g_transport.mutex);
        if (!g_transport.current.bytes) {
            pthread_mutex_unlock(&g_transport.mutex);
            CUptiResult result = request_empty_buffer();
            if (result != CUPTI_SUCCESS) {
                return finish_producer(bit, result, name);
            }
            continue;
        }

        struct activity_buffer *current = &g_transport.current;
        bool count_limit = current->max_records &&
                           current->record_count >= current->max_records;
        bool impossible_size = aligned_size > current->capacity;
        bool size_limit = current->valid_size > current->capacity ||
                          aligned_size > current->capacity - current->valid_size;
        if (count_limit || size_limit) {
            struct activity_buffer detached = detach_current_locked();
            if (impossible_size)
                increment_dropped_locked();
            pthread_mutex_unlock(&g_transport.mutex);
            complete_buffer(&detached);
            if (impossible_size) {
                return finish_producer(
                    bit, CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT, name);
            }
            continue;
        }

        memcpy(current->bytes + current->valid_size, record, record_size);
        if (aligned_size > record_size)
            memset(current->bytes + current->valid_size + record_size, 0,
                   aligned_size - record_size);
        current->valid_size += aligned_size;
        ++current->record_count;
        if (name) {
            name->next = current->names;
            current->names = name;
        }
        release_producer_locked(bit);
        pthread_mutex_unlock(&g_transport.mutex);
        return CUPTI_SUCCESS;
    }
}

CUptiResult nvk_cupti_transport_record_api(
    CUpti_ActivityKind kind, CUpti_CallbackId cbid, uint64_t start_ns,
    uint64_t end_ns, uint32_t process_id, uint32_t thread_id,
    uint32_t correlation_id, uint32_t return_value)
{
    if ((kind != CUPTI_ACTIVITY_KIND_DRIVER &&
         kind != CUPTI_ACTIVITY_KIND_RUNTIME) ||
        ((start_ns == 0) != (end_ns == 0)) ||
        (start_ns && end_ns < start_ns))
        return CUPTI_ERROR_INVALID_PARAMETER;

    CUpti_ActivityAPI record = {0};
    record.kind = kind;
    record.cbid = cbid;
    record.start = start_ns;
    record.end = end_ns;
    record.processId = process_id;
    record.threadId = thread_id;
    record.correlationId = correlation_id;
    record.returnValue = return_value;
    return append_record(kind == CUPTI_ACTIVITY_KIND_DRIVER
                             ? ACTIVITY_DRIVER_BIT
                             : ACTIVITY_RUNTIME_BIT,
                         &record, sizeof(record), NULL, false);
}

int nvk_cupti_transport_api_scope_acquire(CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    size_t slot = producer_slot(bit);
    if (slot >= 3)
        return 0;
    if (g_inside_buffer_callback)
        return -1;
    pthread_mutex_lock(&g_transport.mutex);
    while (g_transport.flush_pending || (g_transport.disabling_mask & bit))
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
    if (!g_transport.activity_initialized || !(g_transport.enabled_mask & bit)) {
        pthread_mutex_unlock(&g_transport.mutex);
        return 0;
    }
    ++g_transport.active_producers[slot];
    ++g_transport.active_producers_total;
    pthread_mutex_unlock(&g_transport.mutex);
    return 1;
}

void nvk_cupti_transport_api_scope_cancel(CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    pthread_mutex_lock(&g_transport.mutex);
    release_producer_locked(bit);
    pthread_mutex_unlock(&g_transport.mutex);
}

void nvk_cupti_transport_api_scope_drop(CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    pthread_mutex_lock(&g_transport.mutex);
    increment_dropped_locked();
    release_producer_locked(bit);
    pthread_mutex_unlock(&g_transport.mutex);
}

CUptiResult nvk_cupti_transport_record_api_scoped(
    CUpti_ActivityKind kind, CUpti_CallbackId cbid, uint64_t start_ns,
    uint64_t end_ns, uint32_t process_id, uint32_t thread_id,
    uint32_t correlation_id, uint32_t return_value)
{
    unsigned int bit = enabled_bit(kind);
    if ((kind != CUPTI_ACTIVITY_KIND_DRIVER &&
         kind != CUPTI_ACTIVITY_KIND_RUNTIME) ||
        ((start_ns == 0) != (end_ns == 0)) ||
        (start_ns && end_ns < start_ns)) {
        nvk_cupti_transport_api_scope_cancel(kind);
        return CUPTI_ERROR_INVALID_PARAMETER;
    }

    CUpti_ActivityAPI record = {0};
    record.kind = kind;
    record.cbid = cbid;
    record.start = start_ns;
    record.end = end_ns;
    record.processId = process_id;
    record.threadId = thread_id;
    record.correlationId = correlation_id;
    record.returnValue = return_value;
    return append_record(bit, &record, sizeof(record), NULL, true);
}

static struct owned_name *copy_kernel_name(const char *name)
{
    if (!name)
        return NULL;
    size_t length = strnlen(name, KERNEL_NAME_LIMIT);
    if (length == KERNEL_NAME_LIMIT || length > SIZE_MAX - sizeof(struct owned_name) - 1)
        return NULL;
    struct owned_name *copy = malloc(sizeof(*copy) + length + 1);
    if (!copy)
        return NULL;
    copy->next = NULL;
    memcpy(copy->value, name, length + 1);
    return copy;
}

CUptiResult nvk_cupti_transport_record_kernel(
    const CUpti_ActivityKernel9 *activity)
{
    if (!activity || activity->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
        ((activity->start == 0) != (activity->end == 0)) ||
        (activity->start && activity->end < activity->start))
        return CUPTI_ERROR_INVALID_PARAMETER;

    struct owned_name *name = copy_kernel_name(activity->name);
    if (activity->name && !name)
        return CUPTI_ERROR_OUT_OF_MEMORY;
    CUpti_ActivityKernel9 record = *activity;
    record.name = name ? name->value : NULL;
    record.queued = CUPTI_TIMESTAMP_UNKNOWN;
    record.submitted = CUPTI_TIMESTAMP_UNKNOWN;
    record.completed = CUPTI_TIMESTAMP_UNKNOWN;
    return append_record(ACTIVITY_KERNEL_BIT, &record, sizeof(record), name,
                         false);
}

int nvk_cupti_transport_is_enabled(CUpti_ActivityKind kind)
{
    unsigned int bit = enabled_bit(kind);
    if (!bit)
        return 0;
    pthread_mutex_lock(&g_transport.mutex);
    int enabled = g_transport.activity_initialized &&
                  (g_transport.enabled_mask & bit) != 0;
    pthread_mutex_unlock(&g_transport.mutex);
    return enabled;
}

CUptiResult CUPTIAPI cuptiActivityFlushAll(uint32_t flag)
{
    if (flag != 0 && flag != CUPTI_ACTIVITY_FLAG_FLUSH_FORCED)
        return CUPTI_ERROR_INVALID_PARAMETER;
    if (g_inside_buffer_callback)
        return CUPTI_ERROR_INVALID_OPERATION;

    pthread_mutex_lock(&g_transport.mutex);
    while (g_transport.flush_pending || g_transport.flush_draining)
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
    if (!g_transport.activity_initialized) {
        pthread_mutex_unlock(&g_transport.mutex);
        return CUPTI_ERROR_NOT_INITIALIZED;
    }
    if (!g_transport.request_callback || !g_transport.complete_callback) {
        pthread_mutex_unlock(&g_transport.mutex);
        return CUPTI_ERROR_INVALID_OPERATION;
    }
    g_transport.flush_draining = true;
    pthread_mutex_unlock(&g_transport.mutex);

    CUptiResult drain_result = nvk_cupti_transport_drain_backend();

    pthread_mutex_lock(&g_transport.mutex);
    g_transport.flush_draining = false;
    pthread_cond_broadcast(&g_transport.condition);
    if (drain_result != CUPTI_SUCCESS) {
        pthread_mutex_unlock(&g_transport.mutex);
        return drain_result;
    }
    g_transport.flush_pending = true;
    while (g_transport.request_in_flight || g_transport.active_producers_total)
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);

    struct activity_buffer detached = {0};
    if (g_transport.current.bytes && g_transport.current.valid_size)
        detached = detach_current_locked();
    pthread_mutex_unlock(&g_transport.mutex);

    complete_buffer(&detached);
    pthread_mutex_lock(&g_transport.mutex);
    while (g_transport.deliveries_in_flight)
        pthread_cond_wait(&g_transport.condition, &g_transport.mutex);
    g_transport.flush_pending = false;
    pthread_cond_broadcast(&g_transport.condition);
    pthread_mutex_unlock(&g_transport.mutex);
    return CUPTI_SUCCESS;
}

CUptiResult CUPTIAPI cuptiActivityGetNumDroppedRecords(
    CUcontext context, uint32_t stream_id, size_t *dropped)
{
    (void)stream_id;
    if (!dropped || context)
        return CUPTI_ERROR_INVALID_PARAMETER;
    const uint64_t backend_drops = nvk_cupti_cuda_trace_dropped();
    pthread_mutex_lock(&g_transport.mutex);
    if (!g_transport.activity_initialized) {
        pthread_mutex_unlock(&g_transport.mutex);
        return CUPTI_ERROR_NOT_INITIALIZED;
    }
    *dropped = g_transport.dropped_records;
    g_transport.dropped_records = 0;
    if (backend_drops > g_transport.reported_backend_drops) {
        const uint64_t delta = backend_drops - g_transport.reported_backend_drops;
        *dropped = delta > SIZE_MAX - *dropped ? SIZE_MAX : *dropped + (size_t)delta;
        g_transport.reported_backend_drops = backend_drops;
    }
    pthread_mutex_unlock(&g_transport.mutex);
    return CUPTI_SUCCESS;
}

static size_t activity_record_size(CUpti_ActivityKind kind)
{
    switch (kind) {
    case CUPTI_ACTIVITY_KIND_DRIVER:
    case CUPTI_ACTIVITY_KIND_RUNTIME:
        return sizeof(CUpti_ActivityAPI);
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
        return sizeof(CUpti_ActivityKernel9);
    default:
        return 0;
    }
}

CUptiResult CUPTIAPI cuptiActivityGetNextRecord(
    uint8_t *buffer, size_t valid_size, CUpti_Activity **record)
{
    if (!buffer || !record ||
        ((uintptr_t)buffer % ACTIVITY_ALIGNMENT) != 0)
        return CUPTI_ERROR_INVALID_PARAMETER;

    pthread_mutex_lock(&g_transport.mutex);
    bool initialized = g_transport.activity_initialized;
    pthread_mutex_unlock(&g_transport.mutex);
    if (!initialized)
        return CUPTI_ERROR_NOT_INITIALIZED;

    uintptr_t begin = (uintptr_t)buffer;
    if (valid_size > UINTPTR_MAX - begin)
        return CUPTI_ERROR_INVALID_PARAMETER;
    uintptr_t end = begin + valid_size;
    uintptr_t current = begin;
    if (*record) {
        current = (uintptr_t)*record;
        if (current < begin || current >= end ||
            ((current - begin) % ACTIVITY_ALIGNMENT) != 0)
            return CUPTI_ERROR_INVALID_PARAMETER;
        if (end - current < sizeof(CUpti_Activity))
            return CUPTI_ERROR_INVALID_KIND;
        CUpti_Activity *previous = *record;
        size_t previous_size = activity_record_size(previous->kind);
        if (!previous_size || previous_size > end - current)
            return CUPTI_ERROR_INVALID_KIND;
        current += previous_size;
    }
    if (current == end)
        return CUPTI_ERROR_MAX_LIMIT_REACHED;
    if (current > end || end - current < sizeof(CUpti_Activity))
        return CUPTI_ERROR_INVALID_KIND;

    CUpti_Activity *next = (CUpti_Activity *)current;
    size_t next_size = activity_record_size(next->kind);
    if (!next_size || next_size > end - current)
        return CUPTI_ERROR_INVALID_KIND;
    *record = next;
    return CUPTI_SUCCESS;
}
