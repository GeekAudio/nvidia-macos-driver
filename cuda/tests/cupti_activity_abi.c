#include <cupti_activity.h>
#include <cupti_version.h>

#include <stddef.h>
#include <stdio.h>
#include <stdint.h>

typedef CUptiResult (CUPTIAPI *version_signature)(uint32_t *);
typedef CUptiResult (CUPTIAPI *result_string_signature)(CUptiResult, const char **);
typedef CUptiResult (CUPTIAPI *callbacks_signature)(
    CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
typedef CUptiResult (CUPTIAPI *activity_signature)(CUpti_ActivityKind);
typedef CUptiResult (CUPTIAPI *context_activity_signature)(
    CUcontext, CUpti_ActivityKind);
typedef CUptiResult (CUPTIAPI *flush_signature)(uint32_t);
typedef CUptiResult (CUPTIAPI *dropped_signature)(
    CUcontext, uint32_t, size_t *);
typedef CUptiResult (CUPTIAPI *next_record_signature)(
    uint8_t *, size_t, CUpti_Activity **);
typedef void (CUPTIAPI *request_signature)(
    uint8_t **, size_t *, size_t *);
typedef void (CUPTIAPI *complete_signature)(
    CUcontext, uint32_t, uint8_t *, size_t, size_t);

#define ASSERT_SIGNATURE(symbol, signature) \
    _Static_assert(__builtin_types_compatible_p(__typeof__(&(symbol)), \
                                                signature), \
                   "CUPTI function signature mismatch: " #symbol)

ASSERT_SIGNATURE(cuptiGetVersion, version_signature);
ASSERT_SIGNATURE(cuptiGetResultString, result_string_signature);
ASSERT_SIGNATURE(cuptiActivityRegisterCallbacks, callbacks_signature);
ASSERT_SIGNATURE(cuptiActivityEnable, activity_signature);
ASSERT_SIGNATURE(cuptiActivityEnableContext, context_activity_signature);
ASSERT_SIGNATURE(cuptiActivityDisable, activity_signature);
ASSERT_SIGNATURE(cuptiActivityDisableContext, context_activity_signature);
ASSERT_SIGNATURE(cuptiActivityFlushAll, flush_signature);
ASSERT_SIGNATURE(cuptiActivityGetNumDroppedRecords, dropped_signature);
ASSERT_SIGNATURE(cuptiActivityGetNextRecord, next_record_signature);
_Static_assert(__builtin_types_compatible_p(
                   CUpti_BuffersCallbackRequestFunc, request_signature),
               "CUPTI request callback signature mismatch");
_Static_assert(__builtin_types_compatible_p(
                   CUpti_BuffersCallbackCompleteFunc, complete_signature),
               "CUPTI completion callback signature mismatch");

#define VALUE(name) printf("value.%s=%lld\n", #name, (long long)(name))
#define TYPE(type) \
    do { \
        printf("type.%s.size=%zu\n", #type, sizeof(type)); \
        printf("type.%s.align=%zu\n", #type, _Alignof(type)); \
    } while (0)
#define OFFSET(type, member) \
    printf("offset.%s.%s=%zu\n", #type, #member, offsetof(type, member))

int main(void)
{
    VALUE(CUPTI_API_VERSION);
    VALUE(CUPTI_TIMESTAMP_UNKNOWN);
    VALUE(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    VALUE(CUPTI_ACTIVITY_KIND_INVALID);
    VALUE(CUPTI_ACTIVITY_KIND_MEMCPY);
    VALUE(CUPTI_ACTIVITY_KIND_DRIVER);
    VALUE(CUPTI_ACTIVITY_KIND_RUNTIME);
    VALUE(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    VALUE(CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS);
    VALUE(CUPTI_SUCCESS);
    VALUE(CUPTI_ERROR_INVALID_PARAMETER);
    VALUE(CUPTI_ERROR_INVALID_OPERATION);
    VALUE(CUPTI_ERROR_OUT_OF_MEMORY);
    VALUE(CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT);
    VALUE(CUPTI_ERROR_MAX_LIMIT_REACHED);
    VALUE(CUPTI_ERROR_NOT_COMPATIBLE);
    VALUE(CUPTI_ERROR_NOT_INITIALIZED);
    VALUE(CUPTI_ERROR_INVALID_KIND);
    VALUE(CUPTI_ERROR_UNKNOWN);

    TYPE(CUpti_ActivityKind);
    TYPE(CUpti_CallbackId);
    TYPE(CUptiResult);
    TYPE(CUpti_Activity);
    TYPE(CUpti_ActivityAPI);
    TYPE(CUpti_ActivityKernel9);
    TYPE(CUpti_BuffersCallbackRequestFunc);
    TYPE(CUpti_BuffersCallbackCompleteFunc);

    OFFSET(CUpti_Activity, kind);
    OFFSET(CUpti_ActivityAPI, kind);
    OFFSET(CUpti_ActivityAPI, cbid);
    OFFSET(CUpti_ActivityAPI, start);
    OFFSET(CUpti_ActivityAPI, end);
    OFFSET(CUpti_ActivityAPI, processId);
    OFFSET(CUpti_ActivityAPI, threadId);
    OFFSET(CUpti_ActivityAPI, correlationId);
    OFFSET(CUpti_ActivityAPI, returnValue);

    OFFSET(CUpti_ActivityKernel9, kind);
    OFFSET(CUpti_ActivityKernel9, cacheConfig);
    OFFSET(CUpti_ActivityKernel9, sharedMemoryConfig);
    OFFSET(CUpti_ActivityKernel9, registersPerThread);
    OFFSET(CUpti_ActivityKernel9, partitionedGlobalCacheRequested);
    OFFSET(CUpti_ActivityKernel9, partitionedGlobalCacheExecuted);
    OFFSET(CUpti_ActivityKernel9, start);
    OFFSET(CUpti_ActivityKernel9, end);
    OFFSET(CUpti_ActivityKernel9, completed);
    OFFSET(CUpti_ActivityKernel9, deviceId);
    OFFSET(CUpti_ActivityKernel9, contextId);
    OFFSET(CUpti_ActivityKernel9, streamId);
    OFFSET(CUpti_ActivityKernel9, gridX);
    OFFSET(CUpti_ActivityKernel9, gridY);
    OFFSET(CUpti_ActivityKernel9, gridZ);
    OFFSET(CUpti_ActivityKernel9, blockX);
    OFFSET(CUpti_ActivityKernel9, blockY);
    OFFSET(CUpti_ActivityKernel9, blockZ);
    OFFSET(CUpti_ActivityKernel9, staticSharedMemory);
    OFFSET(CUpti_ActivityKernel9, dynamicSharedMemory);
    OFFSET(CUpti_ActivityKernel9, localMemoryPerThread);
    OFFSET(CUpti_ActivityKernel9, localMemoryTotal);
    OFFSET(CUpti_ActivityKernel9, correlationId);
    OFFSET(CUpti_ActivityKernel9, gridId);
    OFFSET(CUpti_ActivityKernel9, name);
    OFFSET(CUpti_ActivityKernel9, reserved0);
    OFFSET(CUpti_ActivityKernel9, queued);
    OFFSET(CUpti_ActivityKernel9, submitted);
    OFFSET(CUpti_ActivityKernel9, launchType);
    OFFSET(CUpti_ActivityKernel9, isSharedMemoryCarveoutRequested);
    OFFSET(CUpti_ActivityKernel9, sharedMemoryCarveoutRequested);
    OFFSET(CUpti_ActivityKernel9, padding);
    OFFSET(CUpti_ActivityKernel9, sharedMemoryExecuted);
    OFFSET(CUpti_ActivityKernel9, graphNodeId);
    OFFSET(CUpti_ActivityKernel9, shmemLimitConfig);
    OFFSET(CUpti_ActivityKernel9, graphId);
    OFFSET(CUpti_ActivityKernel9, pAccessPolicyWindow);
    OFFSET(CUpti_ActivityKernel9, channelID);
    OFFSET(CUpti_ActivityKernel9, channelType);
    OFFSET(CUpti_ActivityKernel9, clusterX);
    OFFSET(CUpti_ActivityKernel9, clusterY);
    OFFSET(CUpti_ActivityKernel9, clusterZ);
    OFFSET(CUpti_ActivityKernel9, clusterSchedulingPolicy);
    OFFSET(CUpti_ActivityKernel9, localMemoryTotal_v2);
    OFFSET(CUpti_ActivityKernel9, maxPotentialClusterSize);
    OFFSET(CUpti_ActivityKernel9, maxActiveClusters);
    return 0;
}
