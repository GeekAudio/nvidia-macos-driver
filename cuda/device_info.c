#include "cuda_subset.h"

#include "backend.h"

#include <limits.h>
#include <stdint.h>

static CUresult
query_vulkan_device(CUdevice device,
                    VkPhysicalDeviceProperties *properties,
                    VkPhysicalDeviceMemoryProperties *memory_properties)
{
    if (device != 0)
        return CUDA_ERROR_INVALID_DEVICE;

    return nvkCuDeviceGetVulkanInfo(properties, memory_properties);
}

static CUresult
compute_capability(const VkPhysicalDeviceProperties *properties,
                   int *major,
                   int *minor)
{
    /* NVIDIA lists the GeForce RTX 3080 at CC 8.6. PCI device 2206 is the
     * desktop RTX 3080 on this backend. Do not infer CC from driverVersion. */
    if (properties->vendorID != 0x10de || properties->deviceID != 0x2206)
        return CUDA_ERROR_NOT_SUPPORTED;

    *major = 8;
    *minor = 6;
    return CUDA_SUCCESS;
}

static int
minimum_u32(uint32_t value, uint32_t ceiling)
{
    uint32_t result = value < ceiling ? value : ceiling;
    return result > (uint32_t)INT_MAX ? INT_MAX : (int)result;
}

CUresult
cuDeviceGetAttribute(int *value, CUdevice_attribute attribute, CUdevice device)
{
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;

    VkPhysicalDeviceProperties properties;
    CUresult result = query_vulkan_device(device, &properties, NULL);
    if (result != CUDA_SUCCESS)
        return result;

    const VkPhysicalDeviceLimits *limits = &properties.limits;
    switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        *value = minimum_u32(limits->maxComputeWorkGroupInvocations, 1024);
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: {
        static const uint32_t cuda_limits[3] = { 1024, 1024, 64 };
        unsigned int axis = (unsigned int)attribute - CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X;
        *value = minimum_u32(limits->maxComputeWorkGroupSize[axis], cuda_limits[axis]);
        return CUDA_SUCCESS;
    }
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: {
        static const uint32_t cuda_limits[3] = { 2147483647u, 65535u, 65535u };
        unsigned int axis = (unsigned int)attribute - CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X;
        *value = minimum_u32(limits->maxComputeWorkGroupCount[axis], cuda_limits[axis]);
        return CUDA_SUCCESS;
    }
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
        /* The CUDA default limit for CC 8.6 is 48 KiB per block. Report the
         * smaller Vulkan workgroup limit when NVK exposes a stricter ceiling. */
        *value = minimum_u32(limits->maxComputeSharedMemorySize, 48u * 1024u);
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE:
        *value = 32;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: {
        int major;
        int minor;
        result = compute_capability(&properties, &major, &minor);
        if (result != CUDA_SUCCESS)
            return result;
        *value = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? major : minor;
        return CUDA_SUCCESS;
    }
    default:
        return CUDA_ERROR_NOT_SUPPORTED;
    }
}

CUresult
cuDeviceComputeCapability(int *major, int *minor, CUdevice device)
{
    if (!major || !minor)
        return CUDA_ERROR_INVALID_VALUE;

    VkPhysicalDeviceProperties properties;
    CUresult result = query_vulkan_device(device, &properties, NULL);
    if (result != CUDA_SUCCESS)
        return result;

    int queried_major;
    int queried_minor;
    result = compute_capability(&properties, &queried_major, &queried_minor);
    if (result != CUDA_SUCCESS)
        return result;

    *major = queried_major;
    *minor = queried_minor;
    return CUDA_SUCCESS;
}

CUresult
cuDeviceTotalMem_v2(size_t *bytes, CUdevice device)
{
    if (!bytes)
        return CUDA_ERROR_INVALID_VALUE;

    VkPhysicalDeviceMemoryProperties memory_properties;
    CUresult result = query_vulkan_device(device, NULL, &memory_properties);
    if (result != CUDA_SUCCESS)
        return result;

    uint64_t total = 0;
    for (uint32_t index = 0; index < memory_properties.memoryHeapCount; index++) {
        const VkMemoryHeap *heap = &memory_properties.memoryHeaps[index];
        if (heap->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (heap->size > SIZE_MAX - total)
                return CUDA_ERROR_UNKNOWN;
            total += heap->size;
        }
    }
    if (total == 0)
        return CUDA_ERROR_NOT_SUPPORTED;

    *bytes = (size_t)total;
    return CUDA_SUCCESS;
}
