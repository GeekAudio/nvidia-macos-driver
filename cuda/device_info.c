#include "cuda_subset.h"

#include "backend.h"
#include "device_target.h"
#include "include/cuda_runtime_api.h"
#include "runtime_internal.h"

#include <stdbool.h>
#include <limits.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static CUresult
query_vulkan_device(CUdevice device,
                    VkPhysicalDeviceProperties *properties,
                    VkPhysicalDeviceMemoryProperties *memory_properties)
{
    if (device != 0)
        return CUDA_ERROR_INVALID_DEVICE;

    return nvkCuDeviceGetVulkanInfo(properties, memory_properties);
}

CUresult cuDriverGetVersion(int *driver_version)
{
    if (!driver_version)
        return CUDA_ERROR_INVALID_VALUE;
    *driver_version = 12090; /* Highest CUDA Driver ABI supported by this build. */
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice device)
{
    if (!uuid)
        return CUDA_ERROR_INVALID_VALUE;

    int device_count = 0;
    CUresult result = cuDeviceGetCount(&device_count);
    if (result != CUDA_SUCCESS)
        return result;
    if (device < 0 || device >= device_count)
        return CUDA_ERROR_INVALID_DEVICE;

    VkPhysicalDeviceIDProperties id_properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    };
    int pci_bus_info_available = 0;
    if (nvkCuGetDeviceIdentity(&id_properties, NULL,
                               &pci_bus_info_available) != 0)
        return CUDA_ERROR_UNKNOWN;

    int uuid_available = 0;
    for (size_t index = 0; index < sizeof(id_properties.deviceUUID); ++index)
        uuid_available |= id_properties.deviceUUID[index] != 0;
    if (!uuid_available)
        return CUDA_ERROR_NOT_SUPPORTED;

    memcpy(uuid->bytes, id_properties.deviceUUID, sizeof(uuid->bytes));
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice device)
{
    return cuDeviceGetUuid(uuid, device);
}

static CUresult
compute_capability(const VkPhysicalDeviceProperties *properties,
                   int *major,
                   int *minor)
{
    const unsigned sm = nvk_cuda_device_sm(properties->vendorID, properties->deviceID);
    if (!sm)
        return CUDA_ERROR_NOT_SUPPORTED;

    *major = (int)(sm / 10);
    *minor = (int)(sm % 10);
    return CUDA_SUCCESS;
}

static CUresult
device_pci_attribute_value(CUdevice_attribute attribute, int *value)
{
    VkPhysicalDeviceIDProperties id_properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    };
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci_bus_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
    };
    int pci_bus_info_available = 0;
    if (nvkCuGetDeviceIdentity(&id_properties, &pci_bus_info,
                               &pci_bus_info_available) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (!pci_bus_info_available)
        return CUDA_ERROR_NOT_SUPPORTED;

    uint32_t component;
    switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:
        component = pci_bus_info.pciBus;
        break;
    case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:
        component = pci_bus_info.pciDevice;
        break;
    case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID:
        component = pci_bus_info.pciDomain;
        break;
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (component > (uint32_t)INT_MAX)
        return CUDA_ERROR_NOT_SUPPORTED;
    *value = (int)component;
    return CUDA_SUCCESS;
}

static int
minimum_u32(uint32_t value, uint32_t ceiling)
{
    uint32_t result = value < ceiling ? value : ceiling;
    return result > (uint32_t)INT_MAX ? INT_MAX : (int)result;
}

/* The 2D copy and allocation APIs share this SDK limit. The CUDA
 * attribute is a signed int and a row must fit in a single local heap. */
static int
supported_copy_pitch(const VkPhysicalDeviceMemoryProperties *memory)
{
    VkDeviceSize largest = 0;
    for (uint32_t index = 0; index < memory->memoryHeapCount; ++index) {
        const VkMemoryHeap *heap = &memory->memoryHeaps[index];
        if ((heap->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && heap->size > largest)
            largest = heap->size;
    }
    return largest > INT_MAX ? INT_MAX : (int)largest;
}

CUresult
cuDeviceGetAttribute(int *value, CUdevice_attribute attribute, CUdevice device)
{
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;

    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceMemoryProperties memory;
    CUresult result = query_vulkan_device(device, &properties,
        attribute == CU_DEVICE_ATTRIBUTE_MAX_PITCH ? &memory : NULL);
    if (result != CUDA_SUCCESS)
        return result;

    const VkPhysicalDeviceLimits *limits = &properties.limits;
    switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_MAX_PITCH:
        *value = supported_copy_pitch(&memory);
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: {
        uint32_t sm_count = 0;
        if (nvkCuDeviceGetShaderSMCount(&sm_count) != 0 || sm_count == 0 ||
            sm_count > (uint32_t)INT_MAX)
            return CUDA_ERROR_NOT_SUPPORTED;
        *value = (int)sm_count;
        return CUDA_SUCCESS;
    }
    case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT:
        /* macOS/NVK does not expose a verified kernel watchdog setting. */
        return CUDA_ERROR_NOT_SUPPORTED;
    case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:
    case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:
    case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID:
        return device_pci_attribute_value(attribute, value);
    case CU_DEVICE_ATTRIBUTE_TCC_DRIVER:
        /* TCC is a Windows-only driver model and is not used on macOS. */
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED:
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED:
        /* The single Vulkan submission queue has no priority levels. */
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:
        /* Device and host allocations do not share one GPU-addressable
         * pointer space in the NVK backend. */
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:
        /* Cooperative kernel launch is not implemented by this backend. */
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:
        /* This backend does not implement unified/managed allocation. */
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED:
        *value = 1;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES:
    case CU_DEVICE_ATTRIBUTE_HOST_NUMA_MEMORY_POOLS_SUPPORTED:
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:
        *value = nvkCuDeviceSupportsSparseVmm();
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED:
        *value = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO:
        if (properties.vendorID != 0x10de || properties.deviceID != 0x2206)
            return CUDA_ERROR_NOT_SUPPORTED;
        /* GA102's official whitepaper specifies FP64 at 1/64 of FP32. */
        *value = 64;
        return CUDA_SUCCESS;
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
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: {
        const unsigned sm = nvk_cuda_device_sm(properties.vendorID, properties.deviceID);
        const uint32_t optin_limit =
            nvk_cuda_device_optin_shared_limit(sm, limits->maxComputeSharedMemorySize);
        if (!optin_limit)
            return CUDA_ERROR_NOT_SUPPORTED;
        *value = (int)optin_limit;
        return CUDA_SUCCESS;
    }
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: {
        const unsigned sm = nvk_cuda_device_sm(properties.vendorID, properties.deviceID);
        const uint32_t shared_limit =
            nvk_cuda_device_shared_memory_per_sm(sm, limits->maxComputeSharedMemorySize);
        if (!shared_limit)
            return CUDA_ERROR_NOT_SUPPORTED;
        *value = (int)shared_limit;
        return CUDA_SUCCESS;
    }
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

CUresult
cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes)
{
    if (!free_bytes || !total_bytes)
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext current = NULL;
    CUresult result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS)
        return result;
    if (!current)
        return CUDA_ERROR_INVALID_CONTEXT;

    size_t queried_free = 0;
    size_t queried_total = 0;
    result = nvkCuDeviceGetMemoryInfo(&queried_free, &queried_total);
    if (result != CUDA_SUCCESS)
        return result;

    *free_bytes = queried_free;
    *total_bytes = queried_total;
    return CUDA_SUCCESS;
}

cudaError_t
nvkCuDeviceGetRuntimeProperties(struct cudaDeviceProp *output, int device)
{
    if (!output)
        return cudaErrorInvalidValue;
    if (device != 0)
        return cudaErrorInvalidDevice;

    VkPhysicalDeviceProperties vk_properties;
    VkPhysicalDeviceMemoryProperties memory_properties;
    CUresult result = query_vulkan_device((CUdevice)device, &vk_properties,
                                          &memory_properties);
    if (result != CUDA_SUCCESS)
        return result == CUDA_ERROR_INVALID_DEVICE ? cudaErrorInvalidDevice
                                                  : cudaErrorNotSupported;

    struct cudaDeviceProp properties;
    memset(&properties, 0, sizeof(properties));
    properties.memPitch = (size_t)supported_copy_pitch(&memory_properties);
    snprintf(properties.name, sizeof(properties.name), "%s",
             vk_properties.deviceName);

    uint64_t total_memory = 0;
    for (uint32_t index = 0; index < memory_properties.memoryHeapCount; ++index) {
        const VkMemoryHeap *heap = &memory_properties.memoryHeaps[index];
        if ((heap->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        if (heap->size > SIZE_MAX - total_memory)
            return cudaErrorUnknown;
        total_memory += heap->size;
    }
    if (total_memory == 0)
        return cudaErrorNotSupported;
    properties.totalGlobalMem = (size_t)total_memory;

    int major = 0;
    int minor = 0;
    result = compute_capability(&vk_properties, &major, &minor);
    if (result != CUDA_SUCCESS)
        return cudaErrorNotSupported;
    properties.major = major;
    properties.minor = minor;

    int attribute = 0;
    result = cuDeviceGetAttribute(&attribute,
                                 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 (CUdevice)device);
    if (result != CUDA_SUCCESS || attribute <= 0)
        return cudaErrorNotSupported;
    properties.maxThreadsPerBlock = attribute;
    for (int axis = 0; axis < 3; ++axis) {
        static const CUdevice_attribute block_attributes[3] = {
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z};
        static const CUdevice_attribute grid_attributes[3] = {
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z};
        int block_dimension = 0;
        int grid_dimension = 0;
        result = cuDeviceGetAttribute(&block_dimension, block_attributes[axis],
                                      (CUdevice)device);
        if (result != CUDA_SUCCESS || block_dimension <= 0)
            return cudaErrorNotSupported;
        result = cuDeviceGetAttribute(&grid_dimension, grid_attributes[axis],
                                      (CUdevice)device);
        if (result != CUDA_SUCCESS || grid_dimension <= 0)
            return cudaErrorNotSupported;
        properties.maxThreadsDim[axis] = block_dimension;
        properties.maxGridSize[axis] = grid_dimension;
    }

    result = cuDeviceGetAttribute(&attribute,
                                 CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                                 (CUdevice)device);
    if (result != CUDA_SUCCESS || attribute <= 0)
        return cudaErrorNotSupported;
    properties.sharedMemPerBlock = (size_t)attribute;
    result = cuDeviceGetAttribute(&attribute,
                                  CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                  (CUdevice)device);
    if (result == CUDA_SUCCESS)
        properties.sharedMemPerBlockOptin = (size_t)attribute;
    else if (result == CUDA_ERROR_NOT_SUPPORTED)
        properties.sharedMemPerBlockOptin = properties.sharedMemPerBlock;
    else
        return cudaErrorNotSupported;

    VkPhysicalDeviceIDProperties id_properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    };
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci_bus_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
    };
    int pci_bus_info_available = 0;
    if (nvkCuGetDeviceIdentity(&id_properties, &pci_bus_info,
                               &pci_bus_info_available) != 0)
        return cudaErrorNotSupported;
    int uuid_available = 0;
    for (size_t index = 0; index < sizeof(id_properties.deviceUUID); ++index)
        uuid_available |= id_properties.deviceUUID[index] != 0;
    if (uuid_available)
        memcpy(properties.uuid.bytes, id_properties.deviceUUID,
               sizeof(properties.uuid.bytes));
    if (pci_bus_info_available) {
        properties.pciDomainID = (int)pci_bus_info.pciDomain;
        properties.pciBusID = (int)pci_bus_info.pciBus;
        properties.pciDeviceID = (int)pci_bus_info.pciDevice;
    }

    /* The imported device image and all tested kernels target the desktop
     * RTX 3080. These values describe its CUDA architecture, not Vulkan queue
     * concurrency. Fields without an established value stay zero. */
    properties.warpSize = 32;
    properties.totalConstMem = 64u * 1024u;
    uint32_t shader_sm_count = 0;
    if (nvkCuDeviceGetShaderSMCount(&shader_sm_count) == 0 &&
        shader_sm_count != 0 && shader_sm_count <= (uint32_t)INT_MAX)
        properties.multiProcessorCount = (int)shader_sm_count;
    /* Cooperative launches are not implemented, so retain the zero default
     * shared with cudaDevAttrCooperativeLaunch. */
    properties.cooperativeLaunch = 0;
    properties.memoryPoolsSupported = 1;
    const unsigned sm = nvk_cuda_device_sm(vk_properties.vendorID,
                                           vk_properties.deviceID);
    if (sm != 0) {
        properties.sharedMemPerMultiprocessor =
            nvk_cuda_device_shared_memory_per_sm(
                sm, properties.sharedMemPerBlock);
    }
    if (sm == 86) {
        properties.regsPerBlock = 65536;
        properties.regsPerMultiprocessor = 65536;
        properties.maxThreadsPerMultiProcessor = 1536;
        properties.maxBlocksPerMultiProcessor = 16;
        /* NVK exposes no extra per-block shared-memory reservation to the
         * Runtime. Per-block opt-in remains capped by this backend's current
         * launch limit, reported in sharedMemPerBlock. */
        properties.reservedSharedMemPerBlock = 0;
        properties.singleToDoublePrecisionPerfRatio = 64;
    }

    *output = properties;
    return cudaSuccess;
}

enum { NVK_CUDA_PCI_BUS_ID_CAPACITY = 13 };

static CUresult
read_selected_pci_bus_info(VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info)
{
    VkPhysicalDeviceIDProperties id_properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    };
    VkPhysicalDevicePCIBusInfoPropertiesEXT queried = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
    };
    int pci_bus_info_available = 0;
    if (!pci_bus_info)
        return CUDA_ERROR_INVALID_VALUE;
    if (nvkCuGetDeviceIdentity(&id_properties, &queried,
                               &pci_bus_info_available) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (!pci_bus_info_available)
        return CUDA_ERROR_NOT_SUPPORTED;

    /* PCI domains are 16 bits; buses 8 bits; devices 5 bits; functions 3 bits. */
    if (queried.pciDomain > UINT16_MAX || queried.pciBus > UINT8_MAX ||
        queried.pciDevice > 31u || queried.pciFunction > 7u)
        return CUDA_ERROR_NOT_SUPPORTED;
    *pci_bus_info = queried;
    return CUDA_SUCCESS;
}

static bool
format_pci_bus_id(const VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info,
                  char output[NVK_CUDA_PCI_BUS_ID_CAPACITY])
{
    if (!pci_bus_info || !output)
        return false;
    int length = snprintf(output, NVK_CUDA_PCI_BUS_ID_CAPACITY,
                          "%04" PRIx32 ":%02" PRIx32 ":%02" PRIx32 ".%" PRIx32,
                          pci_bus_info->pciDomain, pci_bus_info->pciBus,
                          pci_bus_info->pciDevice, pci_bus_info->pciFunction);
    return length == NVK_CUDA_PCI_BUS_ID_CAPACITY - 1;
}

CUresult
cuDeviceGetPCIBusId(char *pci_bus_id, int length, CUdevice device)
{
    int device_count = 0;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci_bus_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
    };
    char formatted[NVK_CUDA_PCI_BUS_ID_CAPACITY];
    CUresult result;

    if (!pci_bus_id || length < NVK_CUDA_PCI_BUS_ID_CAPACITY)
        return CUDA_ERROR_INVALID_VALUE;
    result = cuDeviceGetCount(&device_count);
    if (result != CUDA_SUCCESS)
        return result;
    if (device < 0 || device >= device_count)
        return CUDA_ERROR_INVALID_DEVICE;
    result = read_selected_pci_bus_info(&pci_bus_info);
    if (result != CUDA_SUCCESS)
        return result;
    if (!format_pci_bus_id(&pci_bus_info, formatted))
        return CUDA_ERROR_NOT_SUPPORTED;

    memcpy(pci_bus_id, formatted, sizeof(formatted));
    return CUDA_SUCCESS;
}

static int
hex_digit_value(char character)
{
    if (character >= '0' && character <= '9')
        return character - '0';
    if (character >= 'a' && character <= 'f')
        return character - 'a' + 10;
    if (character >= 'A' && character <= 'F')
        return character - 'A' + 10;
    return -1;
}

static bool
parse_hex_component(const char **cursor, uint32_t *value, char *terminator)
{
    if (!cursor || !*cursor || !value || !terminator)
        return false;
    const char *position = *cursor;
    uint32_t parsed = 0;
    unsigned int digits = 0;
    int digit;
    while ((digit = hex_digit_value(*position)) >= 0) {
        if (parsed > (UINT32_MAX - (uint32_t)digit) / 16u)
            return false;
        parsed = parsed * 16u + (uint32_t)digit;
        ++position;
        ++digits;
    }
    if (digits == 0)
        return false;
    *cursor = position;
    *value = parsed;
    *terminator = *position;
    return true;
}

static bool
parse_pci_bus_id(const char *pci_bus_id,
                 VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info)
{
    uint32_t first = 0;
    uint32_t second = 0;
    uint32_t third = 0;
    uint32_t function = 0;
    uint32_t domain = 0;
    uint32_t bus = 0;
    uint32_t device = 0;
    const char *cursor = pci_bus_id;
    char terminator = '\0';

    if (!pci_bus_id || !pci_bus_info ||
        !parse_hex_component(&cursor, &first, &terminator) ||
        terminator != ':')
        return false;
    ++cursor;
    if (!parse_hex_component(&cursor, &second, &terminator))
        return false;
    if (terminator == ':') {
        domain = first;
        bus = second;
        ++cursor;
        if (!parse_hex_component(&cursor, &third, &terminator))
            return false;
        device = third;
    } else {
        bus = first;
        device = second;
    }

    if (terminator == '.') {
        ++cursor;
        if (!parse_hex_component(&cursor, &function, &terminator))
            return false;
    }
    if (terminator != '\0' || domain > UINT16_MAX || bus > UINT8_MAX ||
        device > 31u || function > 7u)
        return false;

    *pci_bus_info = (VkPhysicalDevicePCIBusInfoPropertiesEXT){
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
        .pciDomain = domain,
        .pciBus = bus,
        .pciDevice = device,
        .pciFunction = function,
    };
    return true;
}

CUresult
cuDeviceGetByPCIBusId(CUdevice *device, const char *pci_bus_id)
{
    int device_count = 0;
    VkPhysicalDevicePCIBusInfoPropertiesEXT requested = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
    };
    VkPhysicalDevicePCIBusInfoPropertiesEXT actual = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
    };
    CUresult result;

    if (!device || !pci_bus_id || !parse_pci_bus_id(pci_bus_id, &requested))
        return CUDA_ERROR_INVALID_VALUE;
    result = cuDeviceGetCount(&device_count);
    if (result != CUDA_SUCCESS)
        return result;
    if (device_count <= 0)
        return CUDA_ERROR_NO_DEVICE;
    result = read_selected_pci_bus_info(&actual);
    if (result != CUDA_SUCCESS)
        return result;
    if (actual.pciDomain != requested.pciDomain ||
        actual.pciBus != requested.pciBus ||
        actual.pciDevice != requested.pciDevice ||
        actual.pciFunction != requested.pciFunction)
        return CUDA_ERROR_INVALID_DEVICE;

    CUdevice selected_device = 0;
    result = cuDeviceGet(&selected_device, 0);
    if (result != CUDA_SUCCESS)
        return result;
    *device = selected_device;
    return CUDA_SUCCESS;
}
