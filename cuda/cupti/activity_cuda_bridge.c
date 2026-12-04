#include "activity_cuda_bridge.h"

#include "activity_transport.h"
#include "activity_api_scope.h"
#include "trace_activity_adapter.h"

#include <dlfcn.h>
#include <string.h>

#include "kernel_trace_record.h"

typedef int (*trace_context_fn)(void *context);
typedef int (*trace_pop_fn)(void *context,
                            struct CudaVkKernelTraceRecord *record,
                            int *available);
typedef void (*trace_release_fn)(struct CudaVkKernelTraceRecord *record);
typedef int (*trace_dropped_fn)(void *context, uint64_t *count);
typedef int32_t (*register_scope_hooks_fn)(
    nvk_cupti_activity_api_begin_fn begin,
    nvk_cupti_activity_api_end_fn end);

static void *lookup_symbol(const char *name)
{
    return dlsym(RTLD_DEFAULT, name);
}

static trace_context_fn lookup_trace_context(const char *name)
{
    void *symbol = lookup_symbol(name);
    trace_context_fn function = NULL;
    if (sizeof(function) == sizeof(symbol))
        memcpy(&function, &symbol, sizeof(function));
    return function;
}

static trace_pop_fn lookup_trace_pop(void)
{
    void *symbol = lookup_symbol("nvkCudaTracePop");
    trace_pop_fn function = NULL;
    if (sizeof(function) == sizeof(symbol))
        memcpy(&function, &symbol, sizeof(function));
    return function;
}

static trace_release_fn lookup_trace_release(void)
{
    void *symbol = lookup_symbol("nvkCudaTraceRecordRelease");
    trace_release_fn function = NULL;
    if (sizeof(function) == sizeof(symbol))
        memcpy(&function, &symbol, sizeof(function));
    return function;
}

CUptiResult nvk_cupti_cuda_register_activity_scope_hooks(int enable)
{
    void *symbol = lookup_symbol("nvkCudaRegisterActivityScopeHooks");
    register_scope_hooks_fn register_hooks = NULL;
    if (sizeof(register_hooks) == sizeof(symbol))
        memcpy(&register_hooks, &symbol, sizeof(register_hooks));
    if (!register_hooks)
        return enable ? CUPTI_ERROR_NOT_COMPATIBLE : CUPTI_SUCCESS;

    int32_t status = enable
        ? register_hooks(nvk_cupti_activity_api_begin,
                         nvk_cupti_activity_api_end)
        : register_hooks(NULL, NULL);
    return status == 0 ? CUPTI_SUCCESS : CUPTI_ERROR_NOT_COMPATIBLE;
}

CUptiResult nvk_cupti_cuda_trace_enable_context(CUcontext context)
{
    if (!context)
        return CUPTI_ERROR_INVALID_PARAMETER;
    trace_context_fn enable = lookup_trace_context("nvkCudaTraceEnable");
    if (!enable)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    return enable(context) == 0 ? CUPTI_SUCCESS : CUPTI_ERROR_NOT_COMPATIBLE;
}

CUptiResult nvk_cupti_cuda_trace_disable_context(CUcontext context)
{
    if (!context)
        return CUPTI_ERROR_INVALID_PARAMETER;
    trace_context_fn disable = lookup_trace_context("nvkCudaTraceDisable");
    if (!disable)
        return CUPTI_ERROR_NOT_COMPATIBLE;
    return disable(context) == 0 ? CUPTI_SUCCESS : CUPTI_ERROR_NOT_COMPATIBLE;
}

uint64_t nvk_cupti_cuda_trace_dropped(void)
{
    void *symbol = lookup_symbol("nvkCudaTraceDropped");
    trace_dropped_fn count = NULL;
    if (sizeof(count) == sizeof(symbol))
        memcpy(&count, &symbol, sizeof(count));
    uint64_t dropped = 0;
    return count && count(NULL, &dropped) == 0 ? dropped : 0;
}

CUptiResult nvk_cupti_transport_drain_backend(void)
{
    if (!nvk_cupti_transport_is_enabled(
            CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL))
        return CUPTI_SUCCESS;
    trace_pop_fn pop = lookup_trace_pop();
    trace_release_fn release = lookup_trace_release();
    if (!pop || !release)
        return CUPTI_ERROR_NOT_COMPATIBLE;

    /* The CUDA driver bounds its process-owned queue at 1,024 records. Keep
     * this loop bounded even if records arrive concurrently during the drain. */
    for (size_t index = 0; index < 1024; ++index) {
        struct CudaVkKernelTraceRecord record = {0};
        int available = 0;
        if (pop(NULL, &record, &available) != 0)
            return CUPTI_ERROR_INVALID_OPERATION;
        if (!available)
            return CUPTI_SUCCESS;
        CUptiResult result =
            nvk_cupti_transport_record_backend_kernel(&record);
        release(&record);
        if (result != CUPTI_SUCCESS)
            return result;
    }
    return CUPTI_SUCCESS;
}
