#define _DARWIN_C_SOURCE 1
#include "cupti_activity_bridge.h"

#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

static pthread_mutex_t g_scope_hooks_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_scope_hooks_condition = PTHREAD_COND_INITIALIZER;
static _Atomic(nvk_cupti_activity_api_begin_fn) g_scope_begin = NULL;
static _Atomic(nvk_cupti_activity_api_end_fn) g_scope_end = NULL;
static size_t g_retained_scopes;

static uint32_t current_thread_id(void)
{
    uint64_t native_id = 0;
    if (pthread_threadid_np(NULL, &native_id) == 0) {
        uint32_t id = (uint32_t)native_id;
        if (id)
            return id;
    }
    uint32_t mach_id = (uint32_t)pthread_mach_thread_np(pthread_self());
    return mach_id;
}

int32_t
nvkCudaRegisterActivityScopeHooks(nvk_cupti_activity_api_begin_fn begin,
                                  nvk_cupti_activity_api_end_fn end)
{
    if ((begin == NULL) != (end == NULL))
        return -1;

    pthread_mutex_lock(&g_scope_hooks_mutex);
    nvk_cupti_activity_api_begin_fn old_begin =
        atomic_load_explicit(&g_scope_begin, memory_order_relaxed);
    nvk_cupti_activity_api_end_fn old_end =
        atomic_load_explicit(&g_scope_end, memory_order_relaxed);
    if (begin && begin == old_begin && end == old_end) {
        pthread_mutex_unlock(&g_scope_hooks_mutex);
        return 0;
    }

    if (!begin) {
        atomic_store_explicit(&g_scope_begin, NULL, memory_order_release);
        atomic_store_explicit(&g_scope_end, NULL, memory_order_release);
        while (g_retained_scopes)
            pthread_cond_wait(&g_scope_hooks_condition,
                              &g_scope_hooks_mutex);
    } else {
        while (g_retained_scopes)
            pthread_cond_wait(&g_scope_hooks_condition,
                              &g_scope_hooks_mutex);
        atomic_store_explicit(&g_scope_end, end, memory_order_release);
        atomic_store_explicit(&g_scope_begin, begin, memory_order_release);
    }
    pthread_mutex_unlock(&g_scope_hooks_mutex);
    return 0;
}

void
nvkCudaActivityScopeBegin(struct nvk_cuda_activity_scope *scope,
                          uint32_t kind, uint32_t cbid)
{
    if (!scope)
        return;
    memset(scope, 0, sizeof(*scope));

    /* Fast path when no CUPTI API activity kind is active. */
    if (!atomic_load_explicit(&g_scope_begin, memory_order_acquire))
        return;

    pthread_mutex_lock(&g_scope_hooks_mutex);
    scope->begin = atomic_load_explicit(&g_scope_begin, memory_order_relaxed);
    scope->end = atomic_load_explicit(&g_scope_end, memory_order_relaxed);
    if (scope->begin && scope->end) {
        ++g_retained_scopes;
        scope->retained = 1;
    } else {
        scope->begin = NULL;
        scope->end = NULL;
    }
    pthread_mutex_unlock(&g_scope_hooks_mutex);

    if (!scope->retained)
        return;
    const uint32_t process_id = (uint32_t)getpid();
    const uint32_t thread_id = current_thread_id();
    /* CUPTI instrumentation is optional and must never change the CUDA result.
     * End is paired even on hook failure so the shim can unwind its TLS marker. */
    (void)scope->begin(kind, cbid, process_id, thread_id,
                       &scope->api_scope);
}

void
nvkCudaActivityScopeEnd(struct nvk_cuda_activity_scope *scope,
                        uint32_t return_value)
{
    if (!scope || !scope->retained)
        return;
    (void)scope->end(&scope->api_scope, return_value);

    pthread_mutex_lock(&g_scope_hooks_mutex);
    if (g_retained_scopes)
        --g_retained_scopes;
    if (!g_retained_scopes)
        pthread_cond_broadcast(&g_scope_hooks_condition);
    pthread_mutex_unlock(&g_scope_hooks_mutex);
    memset(scope, 0, sizeof(*scope));
}
