#include "include/cuda_runtime_api.h"

#include "runtime_internal.h"

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    NVK_SM86_WARP_SIZE = 32,
    NVK_SM86_MAX_WARPS = 48,
    NVK_SM86_REGISTER_PARTITIONS = 4,
    NVK_SM86_REGISTER_GRANULARITY = 256,
    NVK_SM86_MAX_BLOCKS = 16,
    NVK_SM86_MAX_REGISTERS_PER_THREAD = 256,
    NVK_SM86_SHARED_GRANULARITY = 128
};

typedef struct OccupancyRequest {
    int block_size;
    size_t dynamic_shared_bytes;
    int active_blocks;
} OccupancyRequest;

static bool round_up_size(size_t value, size_t granularity, size_t *result)
{
    if (!result || granularity == 0 || value > SIZE_MAX - (granularity - 1))
        return false;
    *result = ((value + granularity - 1) / granularity) * granularity;
    return true;
}

static int limit_by_registers(const struct cudaDeviceProp *device,
                              const struct cudaFuncAttributes *function,
                              int block_size)
{
    const int warps_per_block = (block_size + NVK_SM86_WARP_SIZE - 1) /
                                NVK_SM86_WARP_SIZE;
    const int registers_per_warp = function->numRegs * NVK_SM86_WARP_SIZE;
    int allocated_registers_per_warp;
    int rounded_warps_per_block;
    int registers_assumed_per_block;
    int registers_allocated_per_block;
    int registers_per_partition;
    int resident_warps_per_partition;
    int resident_warps_per_sm;

    if (registers_per_warp == 0)
        return INT_MAX;
    if (registers_per_warp > INT_MAX - (NVK_SM86_REGISTER_GRANULARITY - 1))
        return 0;
    allocated_registers_per_warp =
        ((registers_per_warp + NVK_SM86_REGISTER_GRANULARITY - 1) /
         NVK_SM86_REGISTER_GRANULARITY) * NVK_SM86_REGISTER_GRANULARITY;
    rounded_warps_per_block =
        ((warps_per_block + NVK_SM86_REGISTER_PARTITIONS - 1) /
         NVK_SM86_REGISTER_PARTITIONS) * NVK_SM86_REGISTER_PARTITIONS;
    if (rounded_warps_per_block > INT_MAX / allocated_registers_per_warp ||
        warps_per_block > INT_MAX / allocated_registers_per_warp)
        return 0;
    registers_assumed_per_block = allocated_registers_per_warp * rounded_warps_per_block;
    registers_allocated_per_block = allocated_registers_per_warp * warps_per_block;

    if (device->regsPerBlock < registers_assumed_per_block ||
        device->regsPerBlock < registers_allocated_per_block ||
        function->numRegs > NVK_SM86_MAX_REGISTERS_PER_THREAD)
        return 0;

    registers_per_partition = device->regsPerMultiprocessor /
                              NVK_SM86_REGISTER_PARTITIONS;
    resident_warps_per_partition = registers_per_partition /
                                   allocated_registers_per_warp;
    if (resident_warps_per_partition > INT_MAX / NVK_SM86_REGISTER_PARTITIONS)
        return INT_MAX;
    resident_warps_per_sm = resident_warps_per_partition *
                            NVK_SM86_REGISTER_PARTITIONS;
    return resident_warps_per_sm / warps_per_block;
}

static bool sm86_shared_memory_bucket(size_t requested, size_t *capacity)
{
    static const size_t buckets[] = {
        0, 8u * 1024u, 16u * 1024u, 32u * 1024u,
        64u * 1024u, 100u * 1024u
    };

    if (!capacity)
        return false;
    for (size_t index = 0; index < sizeof(buckets) / sizeof(buckets[0]); ++index) {
        if (requested <= buckets[index]) {
            *capacity = buckets[index];
            return true;
        }
    }
    return false;
}

static int limit_by_shared_memory(const struct cudaDeviceProp *device,
                                 const struct cudaFuncAttributes *function,
                                 size_t dynamic_shared_bytes)
{
    size_t total_shared_per_block;
    size_t allocated_shared_per_block;
    size_t maximum_shared_for_function;
    size_t shared_limit_per_block;
    size_t shared_available_per_sm;

    if (function->sharedSizeBytes > SIZE_MAX - device->reservedSharedMemPerBlock ||
        function->sharedSizeBytes + device->reservedSharedMemPerBlock >
            SIZE_MAX - dynamic_shared_bytes)
        return 0;
    total_shared_per_block = function->sharedSizeBytes +
                             device->reservedSharedMemPerBlock +
                             dynamic_shared_bytes;
    if (!round_up_size(total_shared_per_block, NVK_SM86_SHARED_GRANULARITY,
                       &allocated_shared_per_block))
        return 0;

    if (function->sharedSizeBytes > SIZE_MAX - device->reservedSharedMemPerBlock ||
        function->sharedSizeBytes + device->reservedSharedMemPerBlock >
            SIZE_MAX - (size_t)function->maxDynamicSharedSizeBytes)
        return 0;
    maximum_shared_for_function = function->sharedSizeBytes +
                                  device->reservedSharedMemPerBlock +
                                  (size_t)function->maxDynamicSharedSizeBytes;
    shared_limit_per_block = device->sharedMemPerBlock;
    if (maximum_shared_for_function > device->sharedMemPerBlock)
        shared_limit_per_block = device->sharedMemPerBlockOptin;

    if (dynamic_shared_bytes > (size_t)function->maxDynamicSharedSizeBytes ||
        allocated_shared_per_block > shared_limit_per_block)
        return 0;

    if (allocated_shared_per_block == 0)
        return INT_MAX;

    shared_available_per_sm = device->sharedMemPerMultiprocessor;
    if (shared_available_per_sm < allocated_shared_per_block) {
        if (!sm86_shared_memory_bucket(allocated_shared_per_block,
                                      &shared_available_per_sm))
            return 0;
    }
    return (int)(shared_available_per_sm / allocated_shared_per_block);
}

static cudaError_t compute_occupancy(CUfunction function, void *opaque)
{
    OccupancyRequest *request = opaque;
    struct cudaDeviceProp device;
    struct cudaFuncAttributes function_attributes;
    int max_threads_per_block = 0;
    int static_shared_bytes = 0;
    int register_count = 0;
    int max_dynamic_shared_bytes = 0;
    CUresult result;

    if (!request)
        return cudaErrorInvalidValue;

    memset(&device, 0, sizeof(device));
    memset(&function_attributes, 0, sizeof(function_attributes));
    result = nvkCuDeviceGetRuntimeProperties(&device, 0);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeFromDriver(result);
    if (device.major != 8 || device.minor != 6 ||
        device.maxThreadsPerBlock <= 0 ||
        device.maxThreadsPerMultiProcessor != NVK_SM86_MAX_WARPS * NVK_SM86_WARP_SIZE ||
        device.regsPerBlock <= 0 || device.regsPerMultiprocessor != 65536 ||
        device.warpSize != NVK_SM86_WARP_SIZE ||
        device.multiProcessorCount <= 0 ||
        device.sharedMemPerBlock == 0 ||
        device.sharedMemPerMultiprocessor != 100u * 1024u ||
        device.sharedMemPerBlockOptin == 0)
        return cudaErrorNotSupported;

    result = cuFuncGetAttribute(&max_threads_per_block,
                                CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                function);
    if (result == CUDA_SUCCESS)
        result = cuFuncGetAttribute(&static_shared_bytes,
                                    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                    function);
    if (result == CUDA_SUCCESS)
        result = cuFuncGetAttribute(&register_count,
                                    CU_FUNC_ATTRIBUTE_NUM_REGS,
                                    function);
    if (result == CUDA_SUCCESS)
        result = cuFuncGetAttribute(&max_dynamic_shared_bytes,
                                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                    function);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeFromDriver(result);
    if (max_threads_per_block <= 0 || static_shared_bytes < 0 ||
        register_count < 0 || max_dynamic_shared_bytes < 0)
        return cudaErrorNotSupported;

    function_attributes.sharedSizeBytes = (size_t)static_shared_bytes;
    function_attributes.maxThreadsPerBlock = max_threads_per_block;
    function_attributes.numRegs = register_count;
    function_attributes.maxDynamicSharedSizeBytes = max_dynamic_shared_bytes;

    if (request->block_size > device.maxThreadsPerBlock ||
        request->block_size > max_threads_per_block ||
        request->dynamic_shared_bytes > (size_t)INT_MAX) {
        request->active_blocks = 0;
        return cudaSuccess;
    }

    int register_limit = limit_by_registers(&device, &function_attributes,
                                            request->block_size);
    int shared_limit = limit_by_shared_memory(&device, &function_attributes,
                                             request->dynamic_shared_bytes);
    int warp_limit = NVK_SM86_MAX_WARPS /
                     ((request->block_size + NVK_SM86_WARP_SIZE - 1) /
                      NVK_SM86_WARP_SIZE);
    int active_blocks = register_limit;
    if (shared_limit < active_blocks)
        active_blocks = shared_limit;
    if (warp_limit < active_blocks)
        active_blocks = warp_limit;
    if (NVK_SM86_MAX_BLOCKS < active_blocks)
        active_blocks = NVK_SM86_MAX_BLOCKS;
    request->active_blocks = active_blocks;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const void *function, int blockSize,
    size_t dynamicSharedMemoryBytes, unsigned int flags)
{
    if (!numBlocks || !function || blockSize <= 0 ||
        (flags & ~(unsigned int)cudaOccupancyDisableCachingOverride) != 0)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);

    OccupancyRequest request = {
        .block_size = blockSize,
        .dynamic_shared_bytes = dynamicSharedMemoryBytes,
        .active_blocks = 0
    };
    cudaError_t error = nvkCudaRuntimeWithFunction(function, compute_occupancy,
                                                   &request);
    if (error == cudaSuccess)
        *numBlocks = request.active_blocks;
    return error;
}

cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, const void *function, int blockSize,
    size_t dynamicSharedMemoryBytes)
{
    return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, function, blockSize, dynamicSharedMemoryBytes,
        cudaOccupancyDefault);
}
