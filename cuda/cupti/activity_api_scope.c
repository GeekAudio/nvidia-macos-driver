#define _DARWIN_C_SOURCE 1
#include "activity_api_scope.h"

#include "activity_transport.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <time.h>

enum { SCOPE_MAGIC = 0x4e435041 };
enum { MAX_SCOPE_DEPTH = 64, MAX_PENDING_API_RECORDS = 64 };

typedef uint64_t (*trace_push_fn)(uint32_t correlation_id);
typedef void (*trace_pop_fn)(uint64_t token);
typedef uint32_t (*trace_current_fn)(void);

static atomic_uint g_next_correlation_id = ATOMIC_VAR_INIT(1);

struct pending_api_record {
    CUpti_ActivityKind kind;
    CUpti_CallbackId cbid;
    uint32_t process_id;
    uint32_t thread_id;
    uint32_t correlation_id;
    uint32_t return_value;
    uint64_t start_ns;
    uint64_t end_ns;
};

static _Thread_local struct nvk_cupti_activity_api_scope *g_scope_stack[
    MAX_SCOPE_DEPTH];
static _Thread_local size_t g_scope_depth;
static _Thread_local struct pending_api_record g_pending_api_records[
    MAX_PENDING_API_RECORDS];
static _Thread_local size_t g_pending_api_count;

static uint64_t current_thread_cookie(void)
{
    pthread_t thread = pthread_self();
    uint64_t cookie = 0;
    _Static_assert(sizeof(thread) <= sizeof(cookie),
                   "pthread_t must fit scope ABI owner cookie");
    memcpy(&cookie, &thread, sizeof(thread));
    return cookie;
}

static uint64_t monotonic_ns(void)
{
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0 || value.tv_sec < 0 ||
        value.tv_nsec < 0 || value.tv_nsec >= 1000000000L)
        return 0;
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) +
           (uint64_t)value.tv_nsec;
}

static void *lookup_symbol(const char *name)
{
    return dlsym(RTLD_DEFAULT, name);
}

static trace_push_fn lookup_trace_push(void)
{
    void *symbol = lookup_symbol("nvkCudaTraceCorrelationPush");
    trace_push_fn function = NULL;
    if (sizeof(function) == sizeof(symbol))
        memcpy(&function, &symbol, sizeof(function));
    return function;
}

static trace_pop_fn lookup_trace_pop(void)
{
    void *symbol = lookup_symbol("nvkCudaTraceCorrelationPop");
    trace_pop_fn function = NULL;
    if (sizeof(function) == sizeof(symbol))
        memcpy(&function, &symbol, sizeof(function));
    return function;
}

static trace_current_fn lookup_trace_current(void)
{
    void *symbol = lookup_symbol("nvkCudaTraceCorrelationCurrent");
    trace_current_fn function = NULL;
    if (sizeof(function) == sizeof(symbol))
        memcpy(&function, &symbol, sizeof(function));
    return function;
}

static uint32_t allocate_correlation_id(void)
{
    uint32_t id = atomic_fetch_add_explicit(&g_next_correlation_id, 1,
                                             memory_order_relaxed);
    if (id)
        return id;
    id = atomic_fetch_add_explicit(&g_next_correlation_id, 1,
                                   memory_order_relaxed);
    return id ? id : 1;
}

static void remove_top_scope(struct nvk_cupti_activity_api_scope *scope)
{
    if (g_scope_depth && g_scope_stack[g_scope_depth - 1] == scope) {
        g_scope_stack[--g_scope_depth] = NULL;
        scope->reserved[0] = 0;
    }
}

static CUptiResult flush_deferred_api_records(void)
{
    CUptiResult first_error = CUPTI_SUCCESS;
    for (size_t index = 0; index < g_pending_api_count; ++index) {
        const struct pending_api_record *record = &g_pending_api_records[index];
        CUptiResult result = nvk_cupti_transport_record_api_scoped(
            record->kind, record->cbid, record->start_ns, record->end_ns,
            record->process_id, record->thread_id, record->correlation_id,
            record->return_value);
        if (first_error == CUPTI_SUCCESS && result != CUPTI_SUCCESS)
            first_error = result;
        memset(&g_pending_api_records[index], 0,
               sizeof(g_pending_api_records[index]));
    }
    g_pending_api_count = 0;
    return first_error;
}

int32_t nvk_cupti_activity_api_begin(
    uint32_t kind_value, uint32_t cbid,
    uint32_t process_id, uint32_t thread_id,
    struct nvk_cupti_activity_api_scope *scope)
{
    if (!scope)
        return CUPTI_ERROR_INVALID_PARAMETER;
    memset(scope, 0, sizeof(*scope));
    scope->magic = SCOPE_MAGIC;
    CUpti_ActivityKind kind = (CUpti_ActivityKind)kind_value;
    if (kind != CUPTI_ACTIVITY_KIND_DRIVER &&
        kind != CUPTI_ACTIVITY_KIND_RUNTIME)
        return CUPTI_ERROR_INVALID_KIND;
    if (g_scope_depth == MAX_SCOPE_DEPTH)
        return CUPTI_ERROR_MAX_LIMIT_REACHED;

    scope->kind = kind_value;
    scope->cbid = cbid;
    scope->process_id = process_id;
    scope->thread_id = thread_id;
    scope->owner_thread_cookie = current_thread_cookie();
    scope->reserved[0] = 1;
    g_scope_stack[g_scope_depth++] = scope;

    int lease = nvk_cupti_transport_api_scope_acquire(kind);
    if (lease < 0) {
        remove_top_scope(scope);
        memset(scope, 0, sizeof(*scope));
        return CUPTI_ERROR_INVALID_OPERATION;
    }
    if (!lease)
        return CUPTI_SUCCESS;

    uint32_t correlation_id = 0;
    trace_current_fn current = lookup_trace_current();
    if (current)
        correlation_id = current();
    if (!correlation_id)
        correlation_id = allocate_correlation_id();

    trace_push_fn push = lookup_trace_push();
    uint64_t token = push ? push(correlation_id) : 0;
    if (push && !token) {
        nvk_cupti_transport_api_scope_cancel(kind);
        scope->kind = kind;
        scope->cbid = cbid;
        scope->process_id = process_id;
        scope->thread_id = thread_id;
        scope->owner_thread_cookie = current_thread_cookie();
        scope->reserved[0] = 1;
        return CUPTI_ERROR_MAX_LIMIT_REACHED;
    }
    scope->correlation_id = correlation_id;
    scope->process_id = process_id;
    scope->thread_id = thread_id;
    scope->start_ns = monotonic_ns();
    scope->trace_token = token;
    scope->trace_token_valid = token != 0;
    scope->active = 1;
    return CUPTI_SUCCESS;
}

int32_t nvk_cupti_activity_api_end(
    struct nvk_cupti_activity_api_scope *scope, uint32_t return_value)
{
    if (!scope || scope->magic != SCOPE_MAGIC)
        return CUPTI_ERROR_INVALID_PARAMETER;
    if (scope->owner_thread_cookie != current_thread_cookie()) {
        if (scope->active)
            nvk_cupti_transport_api_scope_cancel(
                (CUpti_ActivityKind)scope->kind);
        return CUPTI_ERROR_INVALID_OPERATION;
    }
    if (!scope->reserved[0] || !g_scope_depth ||
        g_scope_stack[g_scope_depth - 1] != scope) {
        if (scope->active)
            nvk_cupti_transport_api_scope_cancel(
                (CUpti_ActivityKind)scope->kind);
        return CUPTI_ERROR_INVALID_OPERATION;
    }

    if (scope->trace_token_valid) {
        trace_pop_fn pop = lookup_trace_pop();
        if (pop)
            pop(scope->trace_token);
    }
    uint64_t end_ns = monotonic_ns();
    if (!scope->start_ns || !end_ns || end_ns < scope->start_ns)
        scope->start_ns = end_ns = 0;

    CUptiResult result = CUPTI_SUCCESS;
    if (scope->active) {
        if (g_pending_api_count == MAX_PENDING_API_RECORDS) {
            nvk_cupti_transport_api_scope_drop(
                (CUpti_ActivityKind)scope->kind);
            result = CUPTI_ERROR_MAX_LIMIT_REACHED;
        } else {
            g_pending_api_records[g_pending_api_count++] =
                (struct pending_api_record) {
                    .kind = (CUpti_ActivityKind)scope->kind,
                    .cbid = (CUpti_CallbackId)scope->cbid,
                    .process_id = scope->process_id,
                    .thread_id = scope->thread_id,
                    .correlation_id = scope->correlation_id,
                    .return_value = return_value,
                    .start_ns = scope->start_ns,
                    .end_ns = end_ns,
                };
        }
    }
    remove_top_scope(scope);
    memset(scope, 0, sizeof(*scope));
    if (g_scope_depth)
        return result;

    CUptiResult flush_result = flush_deferred_api_records();
    return result != CUPTI_SUCCESS ? result : flush_result;
}
