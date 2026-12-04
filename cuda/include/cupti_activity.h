#ifndef NVK_CUPTI_SUBSET_ACTIVITY_H
#define NVK_CUPTI_SUBSET_ACTIVITY_H

#include <cuda.h>
#include <stddef.h>
#include <stdint.h>

#include "cupti_result.h"
#include "cupti_version.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__clang__) || defined(__GNUC__)
#define NVK_CUPTI_ACTIVITY_RECORD \
    __attribute__((packed, aligned(8)))
#else
#error "The local CUPTI subset currently supports Clang/GCC record layout"
#endif

typedef uint32_t CUpti_CallbackId;
typedef struct CUaccessPolicyWindow_st CUaccessPolicyWindow;

/* Values retained here are the endpoint and record kinds used by this subset. */
typedef enum {
    CUPTI_ACTIVITY_KIND_INVALID = 0,
    CUPTI_ACTIVITY_KIND_MEMCPY = 1,
    CUPTI_ACTIVITY_KIND_DRIVER = 4,
    CUPTI_ACTIVITY_KIND_RUNTIME = 5,
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL = 10,
    CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS = 54
} CUpti_ActivityKind;

typedef enum {
    CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_UNKNOWN = 0,
    CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_NOT_SUPPORTED = 1,
    CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_OFF = 2,
    CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_ON = 3,
    CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_FORCE_INT = 0x7fffffff
} CUpti_ActivityPartitionedGlobalCacheConfig;

typedef enum {
    CUPTI_CHANNEL_TYPE_INVALID = 0,
    CUPTI_CHANNEL_TYPE_COMPUTE = 1,
    CUPTI_CHANNEL_TYPE_ASYNC_MEMCPY = 2,
    CUPTI_CHANNEL_TYPE_DECOMP = 3,
    CUPTI_CHANNEL_TYPE_FORCE_INT = 0x7fffffff
} CUpti_ChannelType;

typedef enum {
    CUPTI_FUNC_SHMEM_LIMIT_DEFAULT = 0,
    CUPTI_FUNC_SHMEM_LIMIT_OPTIN = 1,
    CUPTI_FUNC_SHMEM_LIMIT_FORCE_INT = 0x7fffffff
} CUpti_FuncShmemLimitConfig;

#define CUPTI_TIMESTAMP_UNKNOWN UINT64_C(0)
#define CUPTI_ACTIVITY_FLAG_FLUSH_FORCED UINT32_C(1)

typedef struct NVK_CUPTI_ACTIVITY_RECORD {
    CUpti_ActivityKind kind;
} CUpti_Activity;

typedef struct NVK_CUPTI_ACTIVITY_RECORD {
    CUpti_ActivityKind kind;
    CUpti_CallbackId cbid;
    uint64_t start;
    uint64_t end;
    uint32_t processId;
    uint32_t threadId;
    uint32_t correlationId;
    uint32_t returnValue;
} CUpti_ActivityAPI;

typedef struct NVK_CUPTI_ACTIVITY_RECORD {
    CUpti_ActivityKind kind;
    union {
        uint8_t both;
        struct {
            uint8_t requested : 4;
            uint8_t executed : 4;
        } config;
    } cacheConfig;
    uint8_t sharedMemoryConfig;
    uint16_t registersPerThread;
    CUpti_ActivityPartitionedGlobalCacheConfig partitionedGlobalCacheRequested;
    CUpti_ActivityPartitionedGlobalCacheConfig partitionedGlobalCacheExecuted;
    uint64_t start;
    uint64_t end;
    uint64_t completed;
    uint32_t deviceId;
    uint32_t contextId;
    uint32_t streamId;
    int32_t gridX;
    int32_t gridY;
    int32_t gridZ;
    int32_t blockX;
    int32_t blockY;
    int32_t blockZ;
    int32_t staticSharedMemory;
    int32_t dynamicSharedMemory;
    uint32_t localMemoryPerThread;
    uint32_t localMemoryTotal;
    uint32_t correlationId;
    int64_t gridId;
    const char *name;
    void *reserved0;
    uint64_t queued;
    uint64_t submitted;
    uint8_t launchType;
    uint8_t isSharedMemoryCarveoutRequested;
    uint8_t sharedMemoryCarveoutRequested;
    uint8_t padding;
    uint32_t sharedMemoryExecuted;
    uint64_t graphNodeId;
    CUpti_FuncShmemLimitConfig shmemLimitConfig;
    uint32_t graphId;
    CUaccessPolicyWindow *pAccessPolicyWindow;
    uint32_t channelID;
    CUpti_ChannelType channelType;
    uint32_t clusterX;
    uint32_t clusterY;
    uint32_t clusterZ;
    uint32_t clusterSchedulingPolicy;
    uint64_t localMemoryTotal_v2;
    uint32_t maxPotentialClusterSize;
    uint32_t maxActiveClusters;
} CUpti_ActivityKernel9;

typedef void (CUPTIAPI *CUpti_BuffersCallbackRequestFunc)(
    uint8_t **buffer, size_t *size, size_t *maxNumRecords);
typedef void (CUPTIAPI *CUpti_BuffersCallbackCompleteFunc)(
    CUcontext context, uint32_t streamId, uint8_t *buffer,
    size_t size, size_t validSize);

CUptiResult CUPTIAPI cuptiGetVersion(uint32_t *version);
CUptiResult CUPTIAPI cuptiActivityRegisterCallbacks(
    CUpti_BuffersCallbackRequestFunc requestCallback,
    CUpti_BuffersCallbackCompleteFunc completeCallback);
CUptiResult CUPTIAPI cuptiActivityEnable(CUpti_ActivityKind kind);
CUptiResult CUPTIAPI cuptiActivityEnableContext(
    CUcontext context, CUpti_ActivityKind kind);
CUptiResult CUPTIAPI cuptiActivityDisable(CUpti_ActivityKind kind);
CUptiResult CUPTIAPI cuptiActivityDisableContext(
    CUcontext context, CUpti_ActivityKind kind);
CUptiResult CUPTIAPI cuptiActivityFlushAll(uint32_t flag);
CUptiResult CUPTIAPI cuptiActivityGetNumDroppedRecords(
    CUcontext context, uint32_t streamId, size_t *droppedRecords);
CUptiResult CUPTIAPI cuptiActivityGetNextRecord(
    uint8_t *buffer, size_t validBufferSizeBytes, CUpti_Activity **record);

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(CUpti_ActivityKind) == 4, "Activity kind ABI width");
_Static_assert(sizeof(CUpti_CallbackId) == 4, "Callback ID ABI width");
_Static_assert(sizeof(CUptiResult) == 4, "CUPTI result ABI width");
_Static_assert(sizeof(CUpti_Activity) == 8 && _Alignof(CUpti_Activity) == 8,
               "Activity header record ABI");
_Static_assert(sizeof(CUpti_ActivityAPI) == 40 &&
                   _Alignof(CUpti_ActivityAPI) == 8,
               "Activity API record ABI");
_Static_assert(sizeof(CUpti_ActivityKernel9) == 208 &&
                   _Alignof(CUpti_ActivityKernel9) == 8,
               "Activity Kernel9 record ABI");
#endif

#undef NVK_CUPTI_ACTIVITY_RECORD

#ifdef __cplusplus
}
#endif

#endif
