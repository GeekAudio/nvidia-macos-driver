#define _DARWIN_C_SOURCE 1
#include "backend.h"
#include "calibrated_clock.h"
#include "kernel_trace_queue.h"
#include "trace_correlation.h"
#include "va_guard.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>

#define CUDA_VK_DEFAULT_ICD_LIBRARY "/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib"
#define CUDA_VK_WAIT_NS (30ull * 1000ull * 1000ull * 1000ull)
#define CUDA_VK_MAX_KERNEL_PARAMETERS 256u
#define CUDA_VK_MAX_PENDING_SUBMISSIONS 1024u
#define CUDA_VK_DEFAULT_LAUNCH_BATCH 0u
#define CUDA_VK_MAX_LAUNCH_BATCH 256u
#define CUDA_VK_UPLOAD_STAGING_BYTES (64u * 1024u * 1024u)

struct CudaVkFunctions {
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice CreateDevice;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr;

    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkGetDeviceQueue GetDeviceQueue;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers FreeCommandBuffers;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkCmdCopyBuffer CmdCopyBuffer;
    PFN_vkCmdFillBuffer CmdFillBuffer;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkGetFenceStatus GetFenceStatus;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkCreateSemaphore CreateSemaphore;
    PFN_vkDestroySemaphore DestroySemaphore;
    PFN_vkWaitSemaphores WaitSemaphores;
    PFN_vkSignalSemaphore SignalSemaphore;
    PFN_vkQueueBindSparse QueueBindSparse;
    PFN_vkCreateQueryPool CreateQueryPool;
    PFN_vkDestroyQueryPool DestroyQueryPool;
    PFN_vkCmdResetQueryPool CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp;
    PFN_vkGetQueryPoolResults GetQueryPoolResults;

    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress;

    PFN_vkCreateCuModuleNVX CreateCuModuleNVX;
    PFN_vkDestroyCuModuleNVX DestroyCuModuleNVX;
    PFN_vkCreateCuFunctionNVX CreateCuFunctionNVX;
    PFN_vkDestroyCuFunctionNVX DestroyCuFunctionNVX;
    PFN_vkCmdCuLaunchKernelNVX CmdCuLaunchKernelNVX;
};

struct CudaVkFunctionRef {
    struct CudaVkFunctionRef *next;
    CudaVkFunction *function;
};

struct CudaVkLaunchBatch {
    VkCommandBuffer command_buffer;
    struct CudaVkFunctionRef *function_head;
    struct CudaVkFunctionRef *function_tail;
    size_t launch_count;
};

struct CudaVkContext {
    void *icd_library;
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    uint32_t timestamp_valid_bits;
    enum nvk_calibrated_clock_extension calibrated_clock_extension;
    struct nvk_calibrated_clock calibrated_clock;
    bool kernel_trace_enabled;
    int sparse_vmm_supported;
    VkCommandPool command_pool;
    VkPhysicalDeviceMemoryProperties memory_properties;
    int memory_budget_available;
    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceDriverProperties driver_properties;
    VkPhysicalDeviceIDProperties id_properties;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci_bus_info;
    int pci_bus_info_available;
    uint32_t shader_sm_count;
    int shader_sm_count_available;
    VkPhysicalDeviceFeatures2 features;
    VkPhysicalDeviceBufferDeviceAddressFeatures address_features;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_features;
    struct CudaVkFunctions vk;
    struct CudaVkSubmission *submission_head;
    struct CudaVkSubmission *submission_tail;
    uint64_t submitted_serial;
    uint64_t completed_serial;
    size_t pending_submission_count;
    int retiring_submissions;
    int finalizing;
    int poisoned;
    int destroy_requested;
    int wait_mode;
    size_t launch_batch_limit;
    size_t graph_launch_batch_limit;
    struct CudaVkLaunchBatch launch_batch;
    size_t child_count;
    struct CudaVkHostQueue *host_queue;
    nvkCudaVaGuard va_guard;
};

struct CudaVkBuffer {
    CudaVkContext *context;
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize allocation_size;
    void *mapped;
    VkDeviceAddress address;
    VkMemoryPropertyFlags memory_flags;
    size_t size;
    int host_pinned;
    bool borrowed;
    uint32_t sparse_memory_types;
};

struct CudaVkSparseMemory {
    CudaVkContext *context;
    VkDeviceMemory memory;
    uint32_t memory_type;
    size_t size;
};

struct CudaVkModule {
    CudaVkContext *context;
    VkCuModuleNVX handle;
    size_t live_functions;
    int destroy_requested;
};

struct CudaVkFunction {
    CudaVkModule *module;
    VkCuFunctionNVX handle;
    char *name;
    size_t live_submissions;
    int destroy_requested;
};

struct CudaVkTimestamp {
    CudaVkContext *context;
    VkQueryPool pool;
    uint64_t serial;
    unsigned int references;
};

struct CudaVkSubmission {
    struct CudaVkSubmission *next;
    CudaVkFunction *function;
    struct CudaVkFunctionRef *function_refs;
    VkCommandBuffer command_buffer;
    VkFence fence;
    size_t wait_pins;
    int retired;
    uint64_t serial;
    CudaVkBuffer *retained_buffer;
    CudaVkTimestamp *retained_timestamp;
    struct CudaVkKernelTrace *kernel_trace;
    struct CudaVkHostTask *host_task;
};

struct CudaVkKernelTrace {
    VkQueryPool pool;
    bool queue_slot_reserved;
    bool before_submit_valid;
    struct nvk_calibrated_clock_sample before_submit;
    struct CudaVkKernelTraceInfo info;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t shared_memory_bytes;
    char *name;
    uint64_t api_end_ns;
    struct CudaVkKernelTraceRecord record;
};

struct CudaVkWaitTicket {
    CudaVkContext *context;
    struct CudaVkSubmission *submission;
    uint64_t serial;
    int wait_mode;
    VkResult wait_result;
    int wait_started;
};

struct CudaVkHostTask {
    struct CudaVkHostTask *next;
    VkSemaphore timeline;
    void (*function)(void *);
    void *data;
};

struct CudaVkHostQueue {
    pthread_mutex_t lock;
    pthread_cond_t ready;
    pthread_t worker;
    bool closing;
    struct CudaVkHostTask *head, *tail;
    VkDevice device;
    PFN_vkWaitSemaphores wait;
    PFN_vkSignalSemaphore signal;
};

static int
set_error(char *error, size_t capacity, const char *format, ...)
{
    if (error && capacity > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, capacity, format, args);
        va_end(args);
    }
    return -1;
}

static const char *
result_name(VkResult result)
{
    switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    default: return "Vulkan error";
    }
}

static int
vk_error(char *error, size_t capacity, const char *operation, VkResult result)
{
    return set_error(error, capacity, "%s failed: %s (%d)", operation,
                     result_name(result), (int)result);
}

static size_t
configured_launch_batch_limit(const char *name)
{
    const char *value = getenv(name);
    if (!value || !*value)
        return CUDA_VK_DEFAULT_LAUNCH_BATCH;
    char *end = NULL;
    errno = 0;
    unsigned long parsed = strtoul(value, &end, 10);
    if (errno != 0 || !end || *end != '\0' ||
        parsed > CUDA_VK_MAX_LAUNCH_BATCH)
        return CUDA_VK_DEFAULT_LAUNCH_BATCH;
    return (size_t)parsed;
}

static uint64_t
monotonic_time_ns(void)
{
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0 || value.tv_sec < 0)
        return 0;
    return (uint64_t)value.tv_sec * 1000000000ull +
           (uint64_t)value.tv_nsec;
}

uint64_t
cuda_vk_monotonic_time_ns(void)
{
    return monotonic_time_ns();
}

static void
spin_hint(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static int
context_unavailable_error(const CudaVkContext *context, char *error, size_t capacity)
{
    if (context->poisoned)
        return set_error(error, capacity, "Vulkan context is quarantined after a failed GPU wait");
    return set_error(error, capacity, "Vulkan context is closing");
}

static int
has_substring_case_insensitive(const char *text, const char *needle)
{
    size_t length = strlen(needle);
    if (length == 0)
        return 1;

    for (; *text != '\0'; text++) {
        if (strncasecmp(text, needle, length) == 0)
            return 1;
    }
    return 0;
}

static PFN_vkVoidFunction
load_instance_function(CudaVkContext *context, const char *name)
{
    return context->GetInstanceProcAddr(context->instance, name);
}

static PFN_vkVoidFunction
load_device_function(CudaVkContext *context, const char *name)
{
    return context->vk.GetDeviceProcAddr(context->device, name);
}

#define LOAD_INSTANCE(context, field, type, name, error, capacity) do {          \
    (context)->vk.field = (type)load_instance_function((context), name);          \
    if (!(context)->vk.field)                                                     \
        return set_error(error, capacity, "NVK ICD lacks %s", name);            \
} while (0)

#define LOAD_DEVICE(context, field, type, name, error, capacity) do {             \
    (context)->vk.field = (type)load_device_function((context), name);            \
    if (!(context)->vk.field)                                                     \
        return set_error(error, capacity, "NVK device lacks %s", name);          \
} while (0)

static int
load_instance_dispatch(CudaVkContext *context, char *error, size_t capacity)
{
    LOAD_INSTANCE(context, DestroyInstance, PFN_vkDestroyInstance, "vkDestroyInstance", error, capacity);
    LOAD_INSTANCE(context, EnumeratePhysicalDevices, PFN_vkEnumeratePhysicalDevices,
                  "vkEnumeratePhysicalDevices", error, capacity);
    LOAD_INSTANCE(context, GetPhysicalDeviceProperties2, PFN_vkGetPhysicalDeviceProperties2,
                  "vkGetPhysicalDeviceProperties2", error, capacity);
    LOAD_INSTANCE(context, GetPhysicalDeviceFeatures2, PFN_vkGetPhysicalDeviceFeatures2,
                  "vkGetPhysicalDeviceFeatures2", error, capacity);
    LOAD_INSTANCE(context, GetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceMemoryProperties,
                  "vkGetPhysicalDeviceMemoryProperties", error, capacity);
    context->vk.GetPhysicalDeviceMemoryProperties2 =
        (PFN_vkGetPhysicalDeviceMemoryProperties2)load_instance_function(
            context, "vkGetPhysicalDeviceMemoryProperties2");
    if (!context->vk.GetPhysicalDeviceMemoryProperties2)
        context->vk.GetPhysicalDeviceMemoryProperties2 =
            (PFN_vkGetPhysicalDeviceMemoryProperties2)load_instance_function(
                context, "vkGetPhysicalDeviceMemoryProperties2KHR");
    LOAD_INSTANCE(context, GetPhysicalDeviceQueueFamilyProperties, PFN_vkGetPhysicalDeviceQueueFamilyProperties,
                  "vkGetPhysicalDeviceQueueFamilyProperties", error, capacity);
    LOAD_INSTANCE(context, EnumerateDeviceExtensionProperties, PFN_vkEnumerateDeviceExtensionProperties,
                  "vkEnumerateDeviceExtensionProperties", error, capacity);
    LOAD_INSTANCE(context, CreateDevice, PFN_vkCreateDevice, "vkCreateDevice", error, capacity);

    context->vk.GetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)
        load_instance_function(context, "vkGetDeviceProcAddr");
    if (!context->vk.GetDeviceProcAddr)
        return set_error(error, capacity, "NVK ICD lacks vkGetDeviceProcAddr");
    return 0;
}

static int
load_device_dispatch(CudaVkContext *context, char *error, size_t capacity)
{
#define D(field, type, name) LOAD_DEVICE(context, field, type, name, error, capacity)
    D(DestroyDevice, PFN_vkDestroyDevice, "vkDestroyDevice");
    D(GetDeviceQueue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
    D(CreateCommandPool, PFN_vkCreateCommandPool, "vkCreateCommandPool");
    D(DestroyCommandPool, PFN_vkDestroyCommandPool, "vkDestroyCommandPool");
    D(AllocateCommandBuffers, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
    D(FreeCommandBuffers, PFN_vkFreeCommandBuffers, "vkFreeCommandBuffers");
    D(BeginCommandBuffer, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer");
    D(EndCommandBuffer, PFN_vkEndCommandBuffer, "vkEndCommandBuffer");
    D(CmdPipelineBarrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
    D(CmdCopyBuffer, PFN_vkCmdCopyBuffer, "vkCmdCopyBuffer");
    D(CmdFillBuffer, PFN_vkCmdFillBuffer, "vkCmdFillBuffer");
    D(CreateFence, PFN_vkCreateFence, "vkCreateFence");
    D(DestroyFence, PFN_vkDestroyFence, "vkDestroyFence");
    D(WaitForFences, PFN_vkWaitForFences, "vkWaitForFences");
    D(GetFenceStatus, PFN_vkGetFenceStatus, "vkGetFenceStatus");
    D(QueueSubmit, PFN_vkQueueSubmit, "vkQueueSubmit");
    if (context->timeline_features.timelineSemaphore) {
        D(CreateSemaphore, PFN_vkCreateSemaphore, "vkCreateSemaphore");
        D(DestroySemaphore, PFN_vkDestroySemaphore, "vkDestroySemaphore");
        D(WaitSemaphores, PFN_vkWaitSemaphores, "vkWaitSemaphores");
        D(SignalSemaphore, PFN_vkSignalSemaphore, "vkSignalSemaphore");
    }
    if (context->timestamp_valid_bits) {
        D(CreateQueryPool, PFN_vkCreateQueryPool, "vkCreateQueryPool");
        D(DestroyQueryPool, PFN_vkDestroyQueryPool, "vkDestroyQueryPool");
        D(CmdResetQueryPool, PFN_vkCmdResetQueryPool, "vkCmdResetQueryPool");
        D(CmdWriteTimestamp, PFN_vkCmdWriteTimestamp, "vkCmdWriteTimestamp");
        D(GetQueryPoolResults, PFN_vkGetQueryPoolResults, "vkGetQueryPoolResults");
    }
    D(CreateBuffer, PFN_vkCreateBuffer, "vkCreateBuffer");
    D(DestroyBuffer, PFN_vkDestroyBuffer, "vkDestroyBuffer");
    D(GetBufferMemoryRequirements, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    D(AllocateMemory, PFN_vkAllocateMemory, "vkAllocateMemory");
    D(FreeMemory, PFN_vkFreeMemory, "vkFreeMemory");
    D(BindBufferMemory, PFN_vkBindBufferMemory, "vkBindBufferMemory");
    D(MapMemory, PFN_vkMapMemory, "vkMapMemory");
    D(UnmapMemory, PFN_vkUnmapMemory, "vkUnmapMemory");
    D(FlushMappedMemoryRanges, PFN_vkFlushMappedMemoryRanges, "vkFlushMappedMemoryRanges");
    D(InvalidateMappedMemoryRanges, PFN_vkInvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges");
    D(GetBufferDeviceAddress, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddress");
    D(CreateCuModuleNVX, PFN_vkCreateCuModuleNVX, "vkCreateCuModuleNVX");
    D(DestroyCuModuleNVX, PFN_vkDestroyCuModuleNVX, "vkDestroyCuModuleNVX");
    D(CreateCuFunctionNVX, PFN_vkCreateCuFunctionNVX, "vkCreateCuFunctionNVX");
    D(DestroyCuFunctionNVX, PFN_vkDestroyCuFunctionNVX, "vkDestroyCuFunctionNVX");
    D(CmdCuLaunchKernelNVX, PFN_vkCmdCuLaunchKernelNVX, "vkCmdCuLaunchKernelNVX");
#undef D
    return 0;
}

static int
device_has_extension(const CudaVkContext *context,
                     VkPhysicalDevice physical_device,
                     const char *extension_name,
                     char *error,
                     size_t capacity)
{
    uint32_t count = 0;
    VkResult result = context->vk.EnumerateDeviceExtensionProperties(
        physical_device, NULL, &count, NULL);
    if (result != VK_SUCCESS)
        return vk_error(error, capacity, "vkEnumerateDeviceExtensionProperties", result);

    VkExtensionProperties *extensions = calloc(count ? count : 1, sizeof(*extensions));
    if (!extensions)
        return set_error(error, capacity, "out of memory listing Vulkan device extensions");

    result = context->vk.EnumerateDeviceExtensionProperties(
        physical_device, NULL, &count, extensions);
    if (result != VK_SUCCESS) {
        free(extensions);
        return vk_error(error, capacity, "vkEnumerateDeviceExtensionProperties", result);
    }

    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(extensions[i].extensionName, extension_name) == 0) {
            found = 1;
            break;
        }
    }
    free(extensions);
    return found;
}

static int
select_physical_device(CudaVkContext *context, char *error, size_t capacity)
{
    uint32_t count = 0;
    VkResult result = context->vk.EnumeratePhysicalDevices(context->instance, &count, NULL);
    if (result != VK_SUCCESS)
        return vk_error(error, capacity, "vkEnumeratePhysicalDevices", result);
    if (count == 0)
        return set_error(error, capacity, "NVK did not enumerate a physical GPU");

    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    if (!devices)
        return set_error(error, capacity, "out of memory listing physical GPUs");
    result = context->vk.EnumeratePhysicalDevices(context->instance, &count, devices);
    if (result != VK_SUCCESS) {
        free(devices);
        return vk_error(error, capacity, "vkEnumeratePhysicalDevices", result);
    }

    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceDriverProperties driver = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        };
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci_bus_info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
        };
        VkPhysicalDeviceIDProperties id_properties = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
            .pNext = &pci_bus_info,
        };
        VkPhysicalDeviceProperties2 properties = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &driver,
        };
        char pci_extension_error[256] = {0};
        int has_pci_bus_info = device_has_extension(
            context, devices[i], VK_EXT_PCI_BUS_INFO_EXTENSION_NAME,
            pci_extension_error, sizeof(pci_extension_error));
        if (has_pci_bus_info != 1)
            id_properties.pNext = NULL;
        driver.pNext = &id_properties;
        context->vk.GetPhysicalDeviceProperties2(devices[i], &properties);
        if (properties.properties.vendorID != 0x10de)
            continue;

        int is_nvk = driver.driverID == VK_DRIVER_ID_MESA_NVK ||
                     has_substring_case_insensitive(driver.driverName, "NVK");
        if (!is_nvk)
            continue;

        context->physical_device = devices[i];
        context->properties = properties.properties;
        context->driver_properties = driver;
        context->id_properties = id_properties;
        context->id_properties.pNext = NULL;
        context->pci_bus_info = pci_bus_info;
        context->pci_bus_info_available = has_pci_bus_info == 1;
        break;
    }
    free(devices);

    if (context->physical_device == VK_NULL_HANDLE)
        return set_error(error, capacity,
                         "the selected Vulkan ICD did not expose an NVIDIA device through Mesa NVK");

    char sm_extension_error[256] = {0};
    int has_sm_builtins = device_has_extension(
        context, context->physical_device,
        VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME, sm_extension_error,
        sizeof(sm_extension_error));
    if (has_sm_builtins == 1) {
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm_properties = {
            .sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV,
        };
        VkPhysicalDeviceProperties2 properties = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sm_properties,
        };
        context->vk.GetPhysicalDeviceProperties2(context->physical_device,
                                                  &properties);
        if (sm_properties.shaderSMCount != 0) {
            context->shader_sm_count = sm_properties.shaderSMCount;
            context->shader_sm_count_available = 1;
        }
    }

    context->features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    context->address_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    context->timeline_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    context->address_features.pNext = &context->timeline_features;
    context->features.pNext = &context->address_features;
    context->vk.GetPhysicalDeviceFeatures2(context->physical_device, &context->features);
    if (!context->address_features.bufferDeviceAddress)
        return set_error(error, capacity, "NVK device does not support buffer device addresses");

    int has_nvx = device_has_extension(context, context->physical_device,
                                       VK_NVX_BINARY_IMPORT_EXTENSION_NAME,
                                       error, capacity);
    if (has_nvx < 0)
        return -1;
    if (!has_nvx)
        return set_error(error, capacity, "NVK device lacks VK_NVX_binary_import");

    char memory_budget_error[256] = {0};
    int has_memory_budget = device_has_extension(
        context, context->physical_device, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,
        memory_budget_error, sizeof(memory_budget_error));
    context->memory_budget_available =
        has_memory_budget == 1 &&
        context->vk.GetPhysicalDeviceMemoryProperties2 != NULL;

    uint32_t family_count = 0;
    context->vk.GetPhysicalDeviceQueueFamilyProperties(context->physical_device,
                                                        &family_count, NULL);
    VkQueueFamilyProperties *families = calloc(family_count ? family_count : 1, sizeof(*families));
    if (!families)
        return set_error(error, capacity, "out of memory listing Vulkan queue families");
    context->vk.GetPhysicalDeviceQueueFamilyProperties(context->physical_device,
                                                        &family_count, families);

    uint32_t chosen = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; i++) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 || families[i].queueCount == 0)
            continue;
        chosen = i;
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0)
            break;
    }
    if (chosen == UINT32_MAX) {
        free(families);
        return set_error(error, capacity, "NVK device has no compute queue");
    }

    context->queue_family = chosen;
    context->timestamp_valid_bits = families[chosen].timestampValidBits;
    /* NVK's older macOS backend advertised sparse binding while ignoring binds.
     * This renderer marker identifies the implementation that binds RM pages. */
    context->sparse_vmm_supported =
        (families[chosen].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) &&
        context->features.features.sparseBinding &&
        context->features.features.sparseResidencyBuffer &&
        dlsym(context->icd_library, "nvmtl_nvk_sparse_bind_v1") != NULL;

    free(families);
    context->vk.GetPhysicalDeviceMemoryProperties(context->physical_device,
                                                   &context->memory_properties);
    return 0;
}

static int
choose_memory_type_with_flags(CudaVkContext *context, uint32_t type_bits,
                              VkMemoryPropertyFlags required,
                              VkMemoryPropertyFlags forbidden,
                              int prefer_device_local,
                              uint32_t *index,
                              VkMemoryPropertyFlags *flags)
{
    uint32_t chosen = UINT32_MAX;
    int best_score = -1;
    VkMemoryPropertyFlags chosen_flags = 0;

    for (uint32_t i = 0; i < context->memory_properties.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) == 0)
            continue;
        VkMemoryPropertyFlags properties = context->memory_properties.memoryTypes[i].propertyFlags;
        if ((properties & required) != required)
            continue;
        if ((properties & forbidden) != 0)
            continue;

        int score = 1;
        if ((properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)
            score += 4;
        if (prefer_device_local &&
            (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
            score += 2;
        if (!prefer_device_local &&
            (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)
            score += 2;
        if (score > best_score) {
            chosen = i;
            chosen_flags = properties;
            best_score = score;
        }
    }

    if (chosen == UINT32_MAX)
        return -1;
    *index = chosen;
    *flags = chosen_flags;
    return 0;
}

static void context_finalize(CudaVkContext *context);
static int wait_for_serial(CudaVkContext *context,
                           uint64_t serial,
                           int wait,
                           char *error,
                           size_t error_capacity);
static int flush_launch_batch(CudaVkContext *context,
                              char *error,
                              size_t error_capacity);
static void context_release_child(CudaVkContext *context);
static void function_finalize(CudaVkFunction *function);
static int buffer_range_valid(const CudaVkBuffer *buffer,
                              size_t offset,
                              size_t size);

static void
buffer_finalize(CudaVkBuffer *buffer)
{
    if (!buffer)
        return;
    CudaVkContext *context = buffer->context;
    if (!context->poisoned && !buffer->borrowed) {
        if (buffer->mapped)
            context->vk.UnmapMemory(context->device, buffer->memory);
        if (buffer->buffer != VK_NULL_HANDLE)
            context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        if (buffer->memory != VK_NULL_HANDLE)
            context->vk.FreeMemory(context->device, buffer->memory, NULL);
    }
    free(buffer);
    context_release_child(context);
}

static int
buffer_cache_operation(CudaVkBuffer *buffer, int flush,
                       size_t offset, size_t size,
                       char *error, size_t error_capacity)
{
    if (!buffer)
        return set_error(error, error_capacity, "mapped buffer is null");
    if (!buffer_range_valid(buffer, offset, size))
        return set_error(error, error_capacity,
                         "mapped buffer cache-operation range is invalid");
    if ((buffer->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)
        return 0;
    if (size == 0)
        return 0;

    VkDeviceSize atom_size = buffer->context->properties.limits.nonCoherentAtomSize;
    if (atom_size == 0)
        atom_size = 1;
    VkDeviceSize aligned_offset = (VkDeviceSize)offset -
                                  ((VkDeviceSize)offset % atom_size);
    VkDeviceSize end = (VkDeviceSize)offset + (VkDeviceSize)size;
    VkDeviceSize aligned_end = end;
    VkDeviceSize remainder = aligned_end % atom_size;
    if (remainder != 0) {
        VkDeviceSize increment = atom_size - remainder;
        if (aligned_end > UINT64_MAX - increment)
            aligned_end = buffer->allocation_size;
        else
            aligned_end += increment;
    }
    VkDeviceSize range_size = aligned_end >= buffer->allocation_size
        ? VK_WHOLE_SIZE : aligned_end - aligned_offset;
    VkMappedMemoryRange range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = buffer->memory,
        .offset = aligned_offset,
        .size = range_size,
    };
    VkResult result = flush
        ? buffer->context->vk.FlushMappedMemoryRanges(
              buffer->context->device, 1, &range)
        : buffer->context->vk.InvalidateMappedMemoryRanges(
              buffer->context->device, 1, &range);
    return result == VK_SUCCESS ? 0
        : vk_error(error, error_capacity,
                   flush ? "vkFlushMappedMemoryRanges"
                         : "vkInvalidateMappedMemoryRanges",
                   result);
}

static int
prepare_submission_slot(CudaVkContext *context,
                        char *error, size_t error_capacity)
{
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    if (context->launch_batch.command_buffer != VK_NULL_HANDLE &&
        flush_launch_batch(context, error, error_capacity) != 0)
        return -1;
    if (context->submitted_serial == UINT64_MAX)
        return set_error(error, error_capacity,
                         "CUDA submission serial space is exhausted");
    /* Poll completed work without stalling normal submissions, while keeping
     * command buffers, fences, and staging allocations bounded. */
    if (wait_for_serial(context, context->submitted_serial, 0,
                        error, error_capacity) != 0)
        return -1;
    if (context->pending_submission_count >= CUDA_VK_MAX_PENDING_SUBMISSIONS) {
        uint64_t oldest_serial = context->submission_head->serial;
        if (wait_for_serial(context, oldest_serial, 1,
                            error, error_capacity) != 0)
            return -1;
    }
    return 0;
}

static int
begin_command_buffer(CudaVkContext *context, VkCommandBuffer *command_buffer,
                     char *error, size_t error_capacity)
{
    *command_buffer = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = context->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkResult result = context->vk.AllocateCommandBuffers(
        context->device, &allocate_info, command_buffer);
    if (result != VK_SUCCESS)
        return vk_error(error, error_capacity,
                        "vkAllocateCommandBuffers", result);

    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    result = context->vk.BeginCommandBuffer(*command_buffer, &begin_info);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, command_buffer);
        *command_buffer = VK_NULL_HANDLE;
        return vk_error(error, error_capacity, "vkBeginCommandBuffer", result);
    }
    return 0;
}

static void
append_submission(CudaVkContext *context,
                  struct CudaVkSubmission *submission,
                  CudaVkFunction *function)
{
    submission->serial = ++context->submitted_serial;
    if (context->submission_tail)
        context->submission_tail->next = submission;
    else
        context->submission_head = submission;
    context->submission_tail = submission;
    context->pending_submission_count++;
    if (function)
        function->live_submissions++;
}

static void *
run_host_functions(void *data)
{
    struct CudaVkHostQueue *queue = data;
    pthread_mutex_lock(&queue->lock);
    while (!queue->closing) {
        if (!queue->head) {
            pthread_cond_wait(&queue->ready, &queue->lock);
            continue;
        }
        struct CudaVkHostTask *task = queue->head;
        queue->head = task->next;
        if (!queue->head)
            queue->tail = NULL;
        pthread_mutex_unlock(&queue->lock);

        const uint64_t ready_value = 1;
        VkSemaphoreWaitInfo wait = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &task->timeline,
            .pValues = &ready_value,
        };
        VkResult result;
        do {
            result = queue->wait(queue->device, &wait, 100000000);
            if (result == VK_TIMEOUT) {
                pthread_mutex_lock(&queue->lock);
                bool closing = queue->closing;
                pthread_mutex_unlock(&queue->lock);
                if (closing)
                    break;
            }
        } while (result == VK_TIMEOUT);
        if (result == VK_SUCCESS)
            task->function(task->data);

        pthread_mutex_lock(&queue->lock);
        if (result == VK_SUCCESS && !queue->closing) {
            VkSemaphoreSignalInfo signal = {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
                .semaphore = task->timeline,
                .value = 2,
            };
            result = queue->signal(queue->device, &signal);
        }
        if (result != VK_SUCCESS && !queue->closing)
            fprintf(stderr, "cuda_backend: host function semaphore failed (%d)\n",
                    (int)result);
        /* A completed fence allows the owner to retire this task. It takes
         * the same lock before destroying the semaphore to finish host use. */
    }
    pthread_mutex_unlock(&queue->lock);
    return NULL;
}

static struct CudaVkHostQueue *
create_host_queue(CudaVkContext *context)
{
    struct CudaVkHostQueue *queue = calloc(1, sizeof(*queue));
    if (!queue)
        return NULL;
    queue->device = context->device;
    queue->wait = context->vk.WaitSemaphores;
    queue->signal = context->vk.SignalSemaphore;
    if (pthread_mutex_init(&queue->lock, NULL) != 0)
        goto free_queue;
    if (pthread_cond_init(&queue->ready, NULL) != 0)
        goto destroy_lock;
    if (pthread_create(&queue->worker, NULL, run_host_functions, queue) == 0)
        return queue;
    pthread_cond_destroy(&queue->ready);
destroy_lock:
    pthread_mutex_destroy(&queue->lock);
free_queue:
    free(queue);
    return NULL;
}

static void
close_host_queue(CudaVkContext *context)
{
    struct CudaVkHostQueue *queue = context->host_queue;
    if (!queue)
        return;
    pthread_mutex_lock(&queue->lock);
    queue->closing = true;
    pthread_cond_signal(&queue->ready);
    pthread_mutex_unlock(&queue->lock);
    if (context->poisoned) {
        /* Quarantine the worker and its device objects along with the ICD.
         * A host function may still be running after a device failure. */
        pthread_detach(queue->worker);
        return;
    }
    pthread_join(queue->worker, NULL);
    pthread_cond_destroy(&queue->ready);
    pthread_mutex_destroy(&queue->lock);
    free(queue);
}

int
cuda_vk_supports_host_functions(const CudaVkContext *context)
{
    return context && context->timeline_features.timelineSemaphore;
}

int
cuda_vk_launch_host(CudaVkContext *context, void (*function)(void *), void *data,
                    uint64_t *serial, char *error, size_t error_capacity)
{
    if (!function || !serial || !cuda_vk_supports_host_functions(context))
        return set_error(error, error_capacity, "host functions require a timeline semaphore");
    if (prepare_submission_slot(context, error, error_capacity) != 0)
        return -1;
    if (!context->host_queue)
        context->host_queue = create_host_queue(context);
    if (!context->host_queue)
        return set_error(error, error_capacity, "could not start the CUDA host worker");

    struct CudaVkSubmission *submission = calloc(1, sizeof(*submission));
    struct CudaVkHostTask *task = calloc(1, sizeof(*task));
    if (!submission || !task) {
        free(submission);
        free(task);
        return set_error(error, error_capacity, "out of memory tracking host function");
    }
    task->function = function;
    task->data = data;
    VkSemaphoreTypeCreateInfo type_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    };
    VkSemaphoreCreateInfo semaphore_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &type_info,
    };
    VkResult result = context->vk.CreateSemaphore(context->device, &semaphore_info,
                                                   NULL, &task->timeline);
    if (result != VK_SUCCESS)
        goto cleanup;
    VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    result = context->vk.CreateFence(context->device, &fence_info, NULL,
                                     &submission->fence);
    if (result != VK_SUCCESS)
        goto cleanup;

    const uint64_t ready_value = 1, complete_value = 2;
    const VkPipelineStageFlags all_commands = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkTimelineSemaphoreSubmitInfo signal_info = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &ready_value,
    };
    const VkTimelineSemaphoreSubmitInfo wait_info = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &complete_value,
    };
    /* Vulkan queue order places the function after prior GPU work and
     * before later work. The post-function fence is a CUDA stream marker. */
    const VkSubmitInfo submits[] = {
        {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &signal_info,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &task->timeline,
        },
        {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &wait_info,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &task->timeline,
            .pWaitDstStageMask = &all_commands,
        },
    };
    result = context->vk.QueueSubmit(context->queue, 2, submits, submission->fence);
    if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST)
        goto cleanup;

    submission->host_task = task;
    append_submission(context, submission, NULL);
    if (result == VK_ERROR_DEVICE_LOST) {
        context->poisoned = 1;
        return vk_error(error, error_capacity, "host function queue submit", result);
    }
    *serial = submission->serial;
    struct CudaVkHostQueue *queue = context->host_queue;
    pthread_mutex_lock(&queue->lock);
    if (queue->tail)
        queue->tail->next = task;
    else
        queue->head = task;
    queue->tail = task;
    pthread_cond_signal(&queue->ready);
    pthread_mutex_unlock(&queue->lock);
    return 0;

cleanup:
    if (submission->fence)
        context->vk.DestroyFence(context->device, submission->fence, NULL);
    if (task->timeline)
        context->vk.DestroySemaphore(context->device, task->timeline, NULL);
    free(submission);
    free(task);
    return vk_error(error, error_capacity, "host function queue submit", result);
}

/* Takes ownership of the command buffer and retained resources on every path. A
 * device-lost submit is kept in the queue and quarantined with its resources. */
static int
kernel_trace_discard(CudaVkContext *context,
                     struct CudaVkKernelTrace *trace)
{
    if (!trace)
        return 0;
    if (trace->pool != VK_NULL_HANDLE && !context->poisoned &&
        context->vk.DestroyQueryPool)
        context->vk.DestroyQueryPool(context->device, trace->pool, NULL);
    if (trace->queue_slot_reserved)
        nvk_kernel_trace_queue_release_reservation();
    free(trace->name);
    free(trace->record.name);
    free(trace);
    return 0;
}

static int
kernel_trace_create(CudaVkContext *context, CudaVkFunction *function,
                    const struct CudaVkKernelTraceInfo *info,
                    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                    uint32_t block_x, uint32_t block_y, uint32_t block_z,
                    uint32_t shared_memory_bytes,
                    struct CudaVkKernelTrace **out)
{
    *out = NULL;
    if (!cuda_vk_kernel_trace_supported(context)) {
        nvk_kernel_trace_queue_note_drop();
        return 0;
    }

    size_t name_length = strnlen(function->name,
                                 NVK_KERNEL_TRACE_NAME_MAX_BYTES);
    if (name_length == NVK_KERNEL_TRACE_NAME_MAX_BYTES) {
        nvk_kernel_trace_queue_note_drop();
        return 0;
    }
    if (nvk_kernel_trace_queue_reserve() != 0)
        return 0;

    struct CudaVkKernelTrace *trace = calloc(1, sizeof(*trace));
    if (!trace) {
        nvk_kernel_trace_queue_release_reservation();
        nvk_kernel_trace_queue_note_drop();
        return 0;
    }
    trace->queue_slot_reserved = true;
    trace->name = malloc(name_length + 1);
    if (!trace->name) {
        (void)kernel_trace_discard(context, trace);
        nvk_kernel_trace_queue_note_drop();
        return 0;
    }
    memcpy(trace->name, function->name, name_length + 1);
    nvk_cuda_kernel_trace_info_copy(&trace->info, info);
    trace->grid[0] = grid_x;
    trace->grid[1] = grid_y;
    trace->grid[2] = grid_z;
    trace->block[0] = block_x;
    trace->block[1] = block_y;
    trace->block[2] = block_z;
    trace->shared_memory_bytes = shared_memory_bytes;

    VkQueryPoolCreateInfo query_info = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2,
    };
    VkResult result = context->vk.CreateQueryPool(
        context->device, &query_info, NULL, &trace->pool);
    if (result != VK_SUCCESS) {
        kernel_trace_discard(context, trace);
        nvk_kernel_trace_queue_note_drop();
        return 0;
    }
    *out = trace;
    return 0;
}

static int
kernel_trace_complete(CudaVkContext *context,
                      struct CudaVkKernelTrace *trace)
{
    struct nvk_calibrated_clock_sample after = {0};
    uint64_t raw[2] = {0, 0};
    struct nvk_calibrated_clock_map map = {0};
    uint64_t start_ns = 0, end_ns = 0;
    uint64_t start_error = 0, end_error = 0;
    bool valid = trace->before_submit_valid &&
                 nvk_calibrated_clock_take_sample(
                     &context->calibrated_clock, context->device, &after) ==
                     NVK_CALIBRATED_CLOCK_READY &&
                 context->vk.GetQueryPoolResults(
                     context->device, trace->pool, 0, 2, sizeof(raw), raw,
                     sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                 nvk_calibrated_clock_build_map(
                     &trace->before_submit, &after,
                     context->timestamp_valid_bits,
                     (long double)context->properties.limits.timestampPeriod,
                     &map) &&
                 nvk_calibrated_clock_to_host_ns(
                     &map, raw[0], &start_ns, &start_error) ==
                     NVK_CALIBRATED_CLOCK_READY &&
                 nvk_calibrated_clock_to_host_ns(
                     &map, raw[1], &end_ns, &end_error) ==
                     NVK_CALIBRATED_CLOCK_READY &&
                 end_ns >= start_ns;
    if (valid) {
        trace->record = (struct CudaVkKernelTraceRecord) {
            .name = trace->name,
            .api_start_ns = trace->info.api_start_ns,
            .api_end_ns = trace->api_end_ns,
            .start_ns = start_ns,
            .end_ns = end_ns,
            .completed_ns = end_ns,
            .timestamp_error_bound_ns =
                start_error > end_error ? start_error : end_error,
            .raw_start_ticks = raw[0],
            .raw_end_ticks = raw[1],
            .device_id = 0,
            .grid = {trace->grid[0], trace->grid[1], trace->grid[2]},
            .block = {trace->block[0], trace->block[1], trace->block[2]},
            .shared_memory_bytes = trace->shared_memory_bytes,
        };
        nvk_cuda_kernel_trace_record_set_identity(&trace->record,
                                                   &trace->info);
        trace->name = NULL;
    } else {
        nvk_kernel_trace_queue_note_drop();
    }
    if (trace->pool != VK_NULL_HANDLE)
        context->vk.DestroyQueryPool(context->device, trace->pool, NULL);
    trace->pool = VK_NULL_HANDLE;
    int published = valid &&
        nvk_kernel_trace_queue_push_reserved(&trace->record) == 0;
    if (published)
        trace->queue_slot_reserved = false;
    (void)kernel_trace_discard(context, trace);
    return published ? 1 : 0;
}

static void
release_function_refs(struct CudaVkFunctionRef *ref)
{
    while (ref) {
        struct CudaVkFunctionRef *next = ref->next;
        CudaVkFunction *function = ref->function;
        free(ref);
        if (function && function->live_submissions > 0)
            function->live_submissions--;
        if (function && function->destroy_requested &&
            function->live_submissions == 0)
            function_finalize(function);
        ref = next;
    }
}

static int
submit_recorded_command_internal(
    CudaVkContext *context,
    VkCommandBuffer command_buffer,
    CudaVkFunction *function,
    struct CudaVkFunctionRef *function_refs,
    CudaVkBuffer *retained_buffer,
    CudaVkTimestamp *retained_timestamp,
    struct CudaVkKernelTrace *kernel_trace,
    uint64_t *submission_serial,
    char *error,
    size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    struct CudaVkSubmission *submission = calloc(1, sizeof(*submission));
    if (!submission) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, &command_buffer);
        buffer_finalize(retained_buffer);
        cuda_vk_timestamp_release(retained_timestamp);
        kernel_trace_discard(context, kernel_trace);
        release_function_refs(function_refs);
        return set_error(error, error_capacity,
                         "out of memory tracking GPU submission");
    }

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    VkResult result = context->vk.CreateFence(context->device, &fence_info,
                                               NULL, &fence);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, &command_buffer);
        free(submission);
        buffer_finalize(retained_buffer);
        cuda_vk_timestamp_release(retained_timestamp);
        kernel_trace_discard(context, kernel_trace);
        release_function_refs(function_refs);
        return vk_error(error, error_capacity, "vkCreateFence", result);
    }

    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command_buffer,
    };
    result = context->vk.QueueSubmit(context->queue, 1, &submit, fence);
    if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST) {
        context->vk.DestroyFence(context->device, fence, NULL);
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, &command_buffer);
        free(submission);
        buffer_finalize(retained_buffer);
        cuda_vk_timestamp_release(retained_timestamp);
        kernel_trace_discard(context, kernel_trace);
        release_function_refs(function_refs);
        return vk_error(error, error_capacity, "vkQueueSubmit", result);
    }

    submission->function = function;
    submission->function_refs = function_refs;
    submission->command_buffer = command_buffer;
    submission->fence = fence;
    submission->retained_buffer = retained_buffer;
    submission->retained_timestamp = retained_timestamp;
    submission->kernel_trace = kernel_trace;
    append_submission(context, submission, function);
    if (result == VK_ERROR_DEVICE_LOST) {
        context->poisoned = 1;
        return vk_error(error, error_capacity, "vkQueueSubmit", result);
    }
    if (submission_serial)
        *submission_serial = submission->serial;
    return 0;
}

static int
submit_recorded_command(CudaVkContext *context,
                        VkCommandBuffer command_buffer,
                        CudaVkFunction *function,
                        CudaVkBuffer *retained_buffer,
                        CudaVkTimestamp *retained_timestamp,
                        struct CudaVkKernelTrace *kernel_trace,
                        uint64_t *submission_serial,
                        char *error,
                        size_t error_capacity)
{
    return submit_recorded_command_internal(
        context, command_buffer, function, NULL, retained_buffer,
        retained_timestamp, kernel_trace, submission_serial, error,
        error_capacity);
}

static int
append_launch_batch_function(CudaVkContext *context, CudaVkFunction *function)
{
    struct CudaVkFunctionRef *ref = calloc(1, sizeof(*ref));
    if (!ref)
        return -1;
    ref->function = function;
    if (context->launch_batch.function_tail)
        context->launch_batch.function_tail->next = ref;
    else
        context->launch_batch.function_head = ref;
    context->launch_batch.function_tail = ref;
    function->live_submissions++;
    return 0;
}

static int
flush_launch_batch(CudaVkContext *context,
                   char *error,
                   size_t error_capacity)
{
    VkCommandBuffer command_buffer = context->launch_batch.command_buffer;
    if (command_buffer == VK_NULL_HANDLE)
        return 0;

    VkMemoryBarrier device_to_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    context->vk.CmdPipelineBarrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &device_to_host, 0, NULL, 0, NULL);
    VkResult result = context->vk.EndCommandBuffer(command_buffer);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, &command_buffer);
        release_function_refs(context->launch_batch.function_head);
        memset(&context->launch_batch, 0, sizeof(context->launch_batch));
        /* Launches in this buffer have already published its upcoming serial. */
        context->poisoned = 1;
        return vk_error(error, error_capacity, "vkEndCommandBuffer", result);
    }

    struct CudaVkFunctionRef *function_refs =
        context->launch_batch.function_head;
    memset(&context->launch_batch, 0, sizeof(context->launch_batch));
    int submitted = submit_recorded_command_internal(
        context, command_buffer, NULL, function_refs, NULL, NULL, NULL, NULL,
        error, error_capacity);
    if (submitted != 0)
        context->poisoned = 1;
    return submitted;
}

int
cuda_vk_flush_kernel_batch(CudaVkContext *context, char *error,
                           size_t error_capacity)
{
    if (context->launch_batch.command_buffer == VK_NULL_HANDLE)
        return 0;
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    return flush_launch_batch(context, error, error_capacity);
}

static void
context_release_child(CudaVkContext *context)
{
    if (context->child_count > 0)
        context->child_count--;
    if (context->destroy_requested && context->child_count == 0 &&
        !context->retiring_submissions && !context->finalizing)
        context_finalize(context);
}

int
cuda_vk_supports_timestamps(const CudaVkContext *context)
{
    return context && context->timestamp_valid_bits > 0 &&
           context->timestamp_valid_bits <= 64 &&
           context->properties.limits.timestampPeriod > 0.0f &&
           context->vk.CreateQueryPool != NULL;
}

int
cuda_vk_kernel_trace_supported(const CudaVkContext *context)
{
    return cuda_vk_supports_timestamps(context) &&
           context->calibrated_clock.status == NVK_CALIBRATED_CLOCK_READY &&
           context->calibrated_clock.get_calibrated_timestamps != NULL &&
           context->vk.GetQueryPoolResults != NULL &&
           context->vk.CmdResetQueryPool != NULL &&
           context->vk.CmdWriteTimestamp != NULL &&
           context->vk.DestroyQueryPool != NULL;
}

int
cuda_vk_kernel_trace_enabled(const CudaVkContext *context)
{
    return context && context->kernel_trace_enabled;
}

int
cuda_vk_kernel_trace_enable(CudaVkContext *context, int enabled,
                            char *error, size_t error_capacity)
{
    if (!context || context->poisoned || context->destroy_requested)
        return set_error(error, error_capacity,
                         "kernel trace needs a live Vulkan context");
    if (flush_launch_batch(context, error, error_capacity) != 0)
        return -1;
    if (enabled && !cuda_vk_kernel_trace_supported(context))
        return set_error(error, error_capacity,
                         "calibrated CLOCK_MONOTONIC and DEVICE timestamps are unavailable (status %d)",
                         (int)context->calibrated_clock.status);
    context->kernel_trace_enabled = enabled != 0;
    return 0;
}

int
cuda_vk_kernel_trace_set_api_end(CudaVkContext *context,
                                 uint64_t submission_serial,
                                 uint64_t api_end_ns)
{
    if (!context || submission_serial == 0 || api_end_ns == 0)
        return -1;
    for (struct CudaVkSubmission *submission = context->submission_head;
         submission; submission = submission->next) {
        if (submission->serial != submission_serial ||
            !submission->kernel_trace)
            continue;
        submission->kernel_trace->api_end_ns = api_end_ns;
        return 0;
    }
    return -1;
}

int
cuda_vk_kernel_trace_pop(uint64_t context_id,
                         struct CudaVkKernelTraceRecord *record)
{
    return nvk_kernel_trace_queue_pop(context_id, record);
}

void
cuda_vk_kernel_trace_record_release(struct CudaVkKernelTraceRecord *record)
{
    if (!record)
        return;
    free(record->name);
    memset(record, 0, sizeof(*record));
}

uint64_t
cuda_vk_kernel_trace_dropped(void)
{
    return nvk_kernel_trace_queue_dropped();
}

void
cuda_vk_timestamp_release(CudaVkTimestamp *timestamp)
{
    if (!timestamp || --timestamp->references)
        return;
    CudaVkContext *context = timestamp->context;
    if (!context->poisoned)
        context->vk.DestroyQueryPool(context->device, timestamp->pool, NULL);
    free(timestamp);
    context_release_child(context);
}

int
cuda_vk_record_timestamp(CudaVkContext *context, CudaVkTimestamp **slot,
                         uint64_t *serial, char *error, size_t error_capacity)
{
    if (!slot || !serial || !cuda_vk_supports_timestamps(context))
        return set_error(error, error_capacity, "device timestamps are unavailable");
    if (prepare_submission_slot(context, error, error_capacity) != 0)
        return -1;

    CudaVkTimestamp *previous = *slot;
    CudaVkTimestamp *timestamp = previous;
    /* Re-use a pool only after its last command retired. An in-flight
     * re-record gets a successor so it cannot reset the earlier query. */
    if (!timestamp || timestamp->serial > context->completed_serial) {
        timestamp = calloc(1, sizeof(*timestamp));
        if (!timestamp)
            return set_error(error, error_capacity, "out of memory tracking CUDA event");
        VkQueryPoolCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 1,
        };
        VkResult result = context->vk.CreateQueryPool(
            context->device, &info, NULL, &timestamp->pool);
        if (result != VK_SUCCESS) {
            free(timestamp);
            return vk_error(error, error_capacity, "vkCreateQueryPool", result);
        }
        timestamp->context = context;
        timestamp->references = 1;
        context->child_count++;
    }

    VkCommandBuffer command = VK_NULL_HANDLE;
    if (begin_command_buffer(context, &command, error, error_capacity) != 0)
        goto failed;
    context->vk.CmdResetQueryPool(command, timestamp->pool, 0, 1);
    context->vk.CmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  timestamp->pool, 0);
    VkResult result = context->vk.EndCommandBuffer(command);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool, 1, &command);
        vk_error(error, error_capacity, "vkEndCommandBuffer", result);
        goto failed;
    }
    timestamp->references++;
    if (submit_recorded_command(context, command, NULL, NULL, timestamp, NULL,
                                serial, error, error_capacity) != 0)
        goto failed;
    timestamp->serial = *serial;
    if (timestamp != previous) {
        *slot = timestamp;
        cuda_vk_timestamp_release(previous);
    }
    return 0;

failed:
    if (timestamp != previous)
        cuda_vk_timestamp_release(timestamp);
    return -1;
}

VkResult
cuda_vk_elapsed_time(const CudaVkTimestamp *start, const CudaVkTimestamp *end,
                     float *milliseconds)
{
    CudaVkContext *context = start->context;
    if (context->poisoned)
        return VK_ERROR_DEVICE_LOST;
    if (start->serial > context->completed_serial ||
        end->serial > context->completed_serial)
        return VK_NOT_READY;
    if (start == end) {
        *milliseconds = 0.0f;
        return VK_SUCCESS;
    }

    uint64_t start_ticks, end_ticks;
    VkResult result = context->vk.GetQueryPoolResults(
        context->device, start->pool, 0, 1, sizeof(start_ticks), &start_ticks,
        sizeof(start_ticks), VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS)
        result = context->vk.GetQueryPoolResults(
            context->device, end->pool, 0, 1, sizeof(end_ticks), &end_ticks,
            sizeof(end_ticks), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS)
        return result;

    const bool reversed = end->serial < start->serial;
    uint64_t ticks = reversed ? start_ticks - end_ticks : end_ticks - start_ticks;
    const unsigned int bits = context->timestamp_valid_bits;
    if (bits < 64)
        ticks &= (UINT64_C(1) << bits) - 1;
    const double elapsed = (double)ticks * context->properties.limits.timestampPeriod / 1.0e6;
    *milliseconds = (float)(reversed ? -elapsed : elapsed);
    return VK_SUCCESS;
}

static void
context_finalize(CudaVkContext *context)
{
    if (context->finalizing)
        return;
    context->finalizing = 1;
    if (!context->poisoned) {
        if (context->pending_submission_count != 0 &&
            wait_for_serial(context, context->submitted_serial, 1,
                            NULL, 0) != 0)
            context->poisoned = 1;
    }
    close_host_queue(context);
    while (context->submission_head) {
        struct CudaVkSubmission *submission = context->submission_head;
        context->submission_head = submission->next;
        if (submission->kernel_trace) {
            nvk_kernel_trace_queue_note_drop();
            (void)kernel_trace_discard(context, submission->kernel_trace);
            submission->kernel_trace = NULL;
        }
    }
    if (!context->poisoned) {
        if (context->device != VK_NULL_HANDLE && context->command_pool != VK_NULL_HANDLE)
            context->vk.DestroyCommandPool(context->device, context->command_pool, NULL);
        if (context->device != VK_NULL_HANDLE && context->vk.DestroyDevice)
            context->vk.DestroyDevice(context->device, NULL);
        if (context->instance != VK_NULL_HANDLE && context->vk.DestroyInstance)
            context->vk.DestroyInstance(context->instance, NULL);
        if (context->icd_library)
            dlclose(context->icd_library);
        if (context->va_guard.active) {
            char error[256] = {0};
            if (nvkCudaVaGuardRelease(&context->va_guard,
                                     error, sizeof(error)) != 0)
                fprintf(stderr, "cuda_backend: %s\n",
                        error[0] ? error : "CUDA VA guard release failed");
        }
    }

    /* After a failed wait, keep the ICD loaded and its Vulkan handles intact.
     * The operating system releases those driver objects when the process exits. */
    free(context);
}

static void
module_finalize(CudaVkModule *module)
{
    CudaVkContext *context = module->context;
    if (!context->poisoned && module->handle != VK_NULL_HANDLE)
        context->vk.DestroyCuModuleNVX(context->device, module->handle, NULL);
    free(module);
    context_release_child(context);
}

static void
function_finalize(CudaVkFunction *function)
{
    CudaVkModule *module = function->module;
    CudaVkContext *context = module->context;
    if (!context->poisoned && function->handle != VK_NULL_HANDLE)
        context->vk.DestroyCuFunctionNVX(context->device, function->handle, NULL);
    free(function->name);
    free(function);
    if (module->live_functions > 0)
        module->live_functions--;
    if (module->destroy_requested && module->live_functions == 0)
        module_finalize(module);
}

static void
retire_submission(CudaVkContext *context)
{
    struct CudaVkSubmission *submission = context->submission_head;
    CudaVkFunction *function = submission->function;
    context->submission_head = submission->next;
    if (!context->submission_head)
        context->submission_tail = NULL;
    context->pending_submission_count--;
    context->completed_serial = submission->serial;
    if (submission->kernel_trace) {
        struct CudaVkKernelTrace *trace = submission->kernel_trace;
        submission->kernel_trace = NULL;
        (void)kernel_trace_complete(context, trace);
    }
    if (submission->wait_pins == 0)
        context->vk.DestroyFence(context->device, submission->fence, NULL);
    if (submission->command_buffer)
        context->vk.FreeCommandBuffers(context->device, context->command_pool, 1,
                                       &submission->command_buffer);
    if (submission->host_task) {
        pthread_mutex_lock(&context->host_queue->lock);
        context->vk.DestroySemaphore(context->device, submission->host_task->timeline, NULL);
        free(submission->host_task);
        pthread_mutex_unlock(&context->host_queue->lock);
    }
    CudaVkBuffer *retained_buffer = submission->retained_buffer;
    CudaVkTimestamp *retained_timestamp = submission->retained_timestamp;
    struct CudaVkFunctionRef *function_refs = submission->function_refs;
    submission->command_buffer = VK_NULL_HANDLE;
    submission->host_task = NULL;
    submission->retained_buffer = NULL;
    submission->retained_timestamp = NULL;
    submission->function = NULL;
    submission->function_refs = NULL;
    buffer_finalize(retained_buffer);
    cuda_vk_timestamp_release(retained_timestamp);
    if (function && function->live_submissions > 0)
        function->live_submissions--;
    if (function && function->destroy_requested && function->live_submissions == 0)
        function_finalize(function);
    release_function_refs(function_refs);
    if (submission->wait_pins == 0) {
        free(submission);
    } else {
        /* A wait ticket owns the fence handle and this tiny record until it
         * finishes. All other resources have been retired above. */
        submission->next = NULL;
        submission->retired = 1;
    }
}

static int
normalize_wait_mode(int wait_mode)
{
    return wait_mode == CUDA_VK_WAIT_SPIN ||
                   wait_mode == CUDA_VK_WAIT_YIELD ||
                   wait_mode == CUDA_VK_WAIT_BLOCKING
               ? wait_mode : CUDA_VK_WAIT_BLOCKING;
}

static VkResult
wait_for_fence(CudaVkContext *context, VkFence fence, int wait_mode)
{
    wait_mode = normalize_wait_mode(wait_mode);
    if (wait_mode == CUDA_VK_WAIT_SPIN || wait_mode == CUDA_VK_WAIT_YIELD) {
        uint64_t start_time = monotonic_time_ns();
        if (start_time == 0) {
            return context->vk.WaitForFences(
                context->device, 1, &fence, VK_TRUE, CUDA_VK_WAIT_NS);
        }
        VkResult result;
        do {
            result = context->vk.GetFenceStatus(context->device, fence);
            if (result != VK_NOT_READY)
                return result;
            uint64_t current_time = monotonic_time_ns();
            if (current_time == 0 ||
                current_time - start_time >= CUDA_VK_WAIT_NS)
                return VK_TIMEOUT;
            if (wait_mode == CUDA_VK_WAIT_YIELD)
                (void)sched_yield();
            else
                spin_hint();
        } while (true);
    }
    return context->vk.WaitForFences(
        context->device, 1, &fence, VK_TRUE, CUDA_VK_WAIT_NS);
}

static int
wait_for_serial(CudaVkContext *context,
                uint64_t serial,
                int wait,
                char *error,
                size_t error_capacity)
{
    if (context->launch_batch.command_buffer != VK_NULL_HANDLE &&
        flush_launch_batch(context, error, error_capacity) != 0)
        return -1;
    if (serial > context->submitted_serial)
        return set_error(error, error_capacity,
                         "submission serial %llu has not been submitted",
                         (unsigned long long)serial);
    if (serial <= context->completed_serial)
        return 0;

    context->retiring_submissions = 1;
    while (context->submission_head &&
           context->submission_head->serial <= serial) {
        struct CudaVkSubmission *submission = context->submission_head;
        VkResult result;
        if (wait) {
            result = wait_for_fence(context, submission->fence,
                                    context->wait_mode);
        } else {
            result = context->vk.GetFenceStatus(context->device,
                                                 submission->fence);
            if (result == VK_NOT_READY)
                break;
        }
        if (result != VK_SUCCESS) {
            context->poisoned = 1;
            context->retiring_submissions = 0;
            return vk_error(error, error_capacity,
                            wait ? "GPU submission completion wait"
                                 : "GPU submission completion query",
                            result);
        }
        retire_submission(context);
    }
    context->retiring_submissions = 0;

    if (context->destroy_requested && context->child_count == 0 &&
        !context->finalizing) {
        context_finalize(context);
        return 0;
    }
    if (wait && context->completed_serial < serial)
        return set_error(error, error_capacity,
                         "submission serial %llu has no completion fence",
                         (unsigned long long)serial);
    return 0;
}

/* An installed SDK keeps the optional renderer beside its bin directory. */
static const char *
default_icd_library(char path[PATH_MAX])
{
    Dl_info image;
    char binary[PATH_MAX];
    if (!dladdr((void *)&default_icd_library, &image) || !image.dli_fname ||
        !realpath(image.dli_fname, binary))
        return CUDA_VK_DEFAULT_ICD_LIBRARY;
    char *file = strrchr(binary, '/');
    if (!file)
        return CUDA_VK_DEFAULT_ICD_LIBRARY;
    *file = '\0';
    char *bin = strrchr(binary, '/');
    if (!bin || strcmp(bin, "/bin") != 0)
        return CUDA_VK_DEFAULT_ICD_LIBRARY;
    *bin = '\0';
    int n = snprintf(path, PATH_MAX, "%s/renderer/libvulkan_nouveau.dylib", binary);
    if (n < 0 || n >= PATH_MAX)
        return CUDA_VK_DEFAULT_ICD_LIBRARY;
    struct stat st;
    if (lstat(path, &st) == -1 && errno == ENOENT)
        return CUDA_VK_DEFAULT_ICD_LIBRARY;
    return path;
}

int
cuda_vk_context_create(CudaVkContext **out,
                       const char *icd_library_path,
                       char *error,
                       size_t error_capacity)
{
    if (out)
        *out = NULL;
    if (!out)
        return set_error(error, error_capacity, "context output pointer is null");

    const char *override_path = getenv("CUDA_VK_ICD_LIBRARY");
    char packaged_path[PATH_MAX];
    const char *library_path = icd_library_path;
    if (!library_path || !library_path[0])
        library_path = override_path;
    if (!library_path || !library_path[0])
        library_path = default_icd_library(packaged_path);

    CudaVkContext *context = calloc(1, sizeof(*context));
    if (!context)
        return set_error(error, error_capacity, "out of memory creating Vulkan context");
    context->wait_mode = CUDA_VK_WAIT_BLOCKING;
    context->launch_batch_limit =
        configured_launch_batch_limit("NVK_CUDA_LAUNCH_BATCH");
    context->graph_launch_batch_limit =
        configured_launch_batch_limit("NVK_CUDA_GRAPH_BATCH");

    const char *va_guard_spec = getenv("NVK_CUDA_VA_GUARD_RANGE");
    if (va_guard_spec) {
        uint64_t base = 0;
        uint64_t size = 0;
        if (nvkCudaVaGuardParseRange(va_guard_spec, &base, &size,
                                     error, error_capacity) != 0 ||
            nvkCudaVaGuardReserve(&context->va_guard, base, size,
                                  error, error_capacity) != 0) {
            cuda_vk_context_destroy(context);
            return -1;
        }
    }

    context->icd_library = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!context->icd_library) {
        set_error(error, error_capacity, "could not load NVK ICD %s: %s",
                  library_path, dlerror());
        cuda_vk_context_destroy(context);
        return -1;
    }

    context->GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)
        dlsym(context->icd_library, "vkGetInstanceProcAddr");
    if (!context->GetInstanceProcAddr) {
        context->GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)
            dlsym(context->icd_library, "vk_icdGetInstanceProcAddr");
    }
    if (!context->GetInstanceProcAddr) {
        set_error(error, error_capacity,
                  "NVK ICD %s lacks vkGetInstanceProcAddr and vk_icdGetInstanceProcAddr",
                  library_path);
        cuda_vk_context_destroy(context);
        return -1;
    }

    PFN_vkCreateInstance create_instance = (PFN_vkCreateInstance)
        context->GetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create_instance) {
        set_error(error, error_capacity,
                  "NVK ICD does not expose vkCreateInstance");
        cuda_vk_context_destroy(context);
        return -1;
    }

    VkApplicationInfo application = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "HighDelay CUDA compatibility prototype",
        .applicationVersion = 1,
        .pEngineName = "NVK CUDA subset",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &application,
    };
    VkResult result = create_instance(&instance_info, NULL, &context->instance);
    if (result != VK_SUCCESS) {
        vk_error(error, error_capacity, "vkCreateInstance", result);
        cuda_vk_context_destroy(context);
        return -1;
    }

    if (load_instance_dispatch(context, error, error_capacity) != 0)
        goto fail;
    if (select_physical_device(context, error, error_capacity) != 0)
        goto fail;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = context->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    const char *extensions[3] = {VK_NVX_BINARY_IMPORT_EXTENSION_NAME};
    uint32_t extension_count = 1;
    if (context->memory_budget_available)
        extensions[extension_count++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    if (context->timestamp_valid_bits) {
        /* The optional host-calibrated trace is enabled only when the
         * CLOCK_MONOTONIC domain is advertised and queryable. */
        if (device_has_extension(context, context->physical_device,
                                 VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, NULL, 0) == 1) {
            extensions[extension_count++] = VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
            context->calibrated_clock_extension =
                NVK_CALIBRATED_CLOCK_EXTENSION_KHR;
        } else if (device_has_extension(context, context->physical_device,
                                      VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, NULL, 0) == 1) {
            extensions[extension_count++] = VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
            context->calibrated_clock_extension =
                NVK_CALIBRATED_CLOCK_EXTENSION_EXT;
        }
    }
    context->address_features = (VkPhysicalDeviceBufferDeviceAddressFeatures) {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .pNext = context->timeline_features.timelineSemaphore
                     ? &context->timeline_features : NULL,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceFeatures enabled = {
        .sparseBinding = context->sparse_vmm_supported,
        .sparseResidencyBuffer = context->sparse_vmm_supported,
        .sparseResidencyAliased = context->sparse_vmm_supported &&
                                  context->features.features.sparseResidencyAliased,
    };
    VkDeviceCreateInfo device_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &context->address_features,
        .pEnabledFeatures = &enabled,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .enabledExtensionCount = extension_count,
        .ppEnabledExtensionNames = extensions,
    };
    result = context->vk.CreateDevice(context->physical_device, &device_info, NULL, &context->device);
    if (result != VK_SUCCESS) {
        vk_error(error, error_capacity, "vkCreateDevice", result);
        goto fail;
    }

    if (load_device_dispatch(context, error, error_capacity) != 0)
        goto fail;
    if (context->calibrated_clock_extension !=
        NVK_CALIBRATED_CLOCK_EXTENSION_NONE) {
        (void)nvk_calibrated_clock_probe_host_domain(
            &context->calibrated_clock,
            context->calibrated_clock_extension,
            context->instance, context->physical_device,
            context->GetInstanceProcAddr);
        if (context->calibrated_clock.status == NVK_CALIBRATED_CLOCK_READY)
            (void)nvk_calibrated_clock_load_device_function(
                &context->calibrated_clock, context->device,
                context->vk.GetDeviceProcAddr);
    }
    if (context->sparse_vmm_supported) {
        context->vk.QueueBindSparse = (PFN_vkQueueBindSparse)
            context->vk.GetDeviceProcAddr(context->device, "vkQueueBindSparse");
        context->sparse_vmm_supported = context->vk.QueueBindSparse != NULL;
    }
    context->vk.GetDeviceQueue(context->device, context->queue_family, 0, &context->queue);
    if (context->queue == VK_NULL_HANDLE) {
        set_error(error, error_capacity, "NVK returned a null compute queue");
        goto fail;
    }

    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = context->queue_family,
    };
    result = context->vk.CreateCommandPool(context->device, &pool_info, NULL, &context->command_pool);
    if (result != VK_SUCCESS) {
        vk_error(error, error_capacity, "vkCreateCommandPool", result);
        goto fail;
    }

    *out = context;
    return 0;

fail:
    cuda_vk_context_destroy(context);
    return -1;
}

const char *
cuda_vk_context_device_name(const CudaVkContext *context)
{
    return context ? context->properties.deviceName : "";
}

uint32_t
cuda_vk_context_vendor_id(const CudaVkContext *context)
{
    return context ? context->properties.vendorID : 0;
}

uint32_t
cuda_vk_context_device_id(const CudaVkContext *context)
{
    return context ? context->properties.deviceID : 0;
}

int
cuda_vk_device_info(const CudaVkContext *context,
                    VkPhysicalDeviceProperties *properties,
                    VkPhysicalDeviceMemoryProperties *memory_properties)
{
    if (!context)
        return -1;
    if (properties)
        *properties = context->properties;
    if (memory_properties)
        *memory_properties = context->memory_properties;
    return 0;
}

static int
vulkan_api_version_at_least(uint32_t version, uint32_t major, uint32_t minor)
{
    uint32_t current_major = VK_API_VERSION_MAJOR(version);
    uint32_t current_minor = VK_API_VERSION_MINOR(version);
    return current_major > major ||
           (current_major == major && current_minor >= minor);
}

int
cuda_vk_device_allocation_limits(const CudaVkContext *context,
                                 VkDeviceSize *max_buffer_size,
                                 VkDeviceSize *max_memory_allocation_size)
{
    if (!context || !max_buffer_size || !max_memory_allocation_size ||
        !context->vk.GetPhysicalDeviceProperties2 ||
        !context->vk.EnumerateDeviceExtensionProperties)
        return -1;

    char extension_error[256] = {0};
    if (!vulkan_api_version_at_least(context->properties.apiVersion, 1, 1)) {
        int supported = device_has_extension(context, context->physical_device,
                                             VK_KHR_MAINTENANCE_3_EXTENSION_NAME,
                                             extension_error,
                                             sizeof(extension_error));
        if (supported != 1)
            return -1;
    }
    if (!vulkan_api_version_at_least(context->properties.apiVersion, 1, 3)) {
        int supported = device_has_extension(context, context->physical_device,
                                             VK_KHR_MAINTENANCE_4_EXTENSION_NAME,
                                             extension_error,
                                             sizeof(extension_error));
        if (supported != 1)
            return -1;
    }

    VkPhysicalDeviceMaintenance4Properties maintenance4 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
    };
    VkPhysicalDeviceMaintenance3Properties maintenance3 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
        .pNext = &maintenance4,
    };
    VkPhysicalDeviceProperties2 properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &maintenance3,
    };
    context->vk.GetPhysicalDeviceProperties2(context->physical_device,
                                              &properties);

    if (maintenance3.maxMemoryAllocationSize == 0 ||
        maintenance4.maxBufferSize == 0)
        return -1;

    *max_buffer_size = maintenance4.maxBufferSize;
    *max_memory_allocation_size = maintenance3.maxMemoryAllocationSize;
    return 0;
}

int
cuda_vk_context_device_address_is_guarded(const CudaVkContext *context,
                                         uint64_t address,
                                         size_t size)
{
    if (!context || size == 0)
        return 0;
    return !context->va_guard.active ||
           nvkCudaVaGuardContains(&context->va_guard, address, size);
}

int
cuda_vk_context_sm_count(const CudaVkContext *context, uint32_t *sm_count)
{
    if (!context || !sm_count || !context->shader_sm_count_available ||
        context->shader_sm_count == 0)
        return -1;
    *sm_count = context->shader_sm_count;
    return 0;
}

int
cuda_vk_context_memory_info(const CudaVkContext *context,
                            size_t *free_bytes,
                            size_t *total_bytes)
{
    if (!context || !free_bytes || !total_bytes ||
        !context->memory_budget_available ||
        !context->vk.GetPhysicalDeviceMemoryProperties2)
        return -1;

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
    };
    VkPhysicalDeviceMemoryProperties2 properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        .pNext = &budget,
    };
    context->vk.GetPhysicalDeviceMemoryProperties2(context->physical_device,
                                                    &properties);
    if (properties.memoryProperties.memoryHeapCount == 0 ||
        properties.memoryProperties.memoryHeapCount > VK_MAX_MEMORY_HEAPS)
        return -1;

    const char *override_text = getenv("NVK_CUDA_FREE_MEMORY_MIB");
    if (override_text && *override_text) {
        char *end = NULL;
        errno = 0;
        unsigned long long override_mib = strtoull(override_text, &end, 10);
        if (errno != 0 || !end || *end != '\0' ||
            override_mib > SIZE_MAX / (1024ull * 1024ull))
            return -1;
        const size_t override_bytes = (size_t)override_mib << 20;
        uint64_t heap_total = 0;
        for (uint32_t index = 0;
             index < properties.memoryProperties.memoryHeapCount; ++index) {
            const VkMemoryHeap *heap =
                &properties.memoryProperties.memoryHeaps[index];
            if ((heap->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 ||
                heap->size > SIZE_MAX - heap_total)
                continue;
            heap_total += heap->size;
        }
        if (heap_total == 0)
            return -1;
        *total_bytes = (size_t)heap_total;
        *free_bytes = override_bytes < heap_total
                          ? override_bytes : (size_t)heap_total;
        return 0;
    }

    uint64_t total = 0;
    uint64_t available = 0;
    for (uint32_t index = 0;
         index < properties.memoryProperties.memoryHeapCount; ++index) {
        const VkMemoryHeap *heap = &properties.memoryProperties.memoryHeaps[index];
        if ((heap->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        if (heap->size == 0 || budget.heapBudget[index] == 0 ||
            heap->size > SIZE_MAX - total)
            return -1;

        uint64_t heap_budget = budget.heapBudget[index];
        if (heap_budget > heap->size)
            heap_budget = heap->size;
        const uint64_t heap_usage = budget.heapUsage[index];
        uint64_t heap_available = heap_budget > heap_usage
                                      ? heap_budget - heap_usage : 0;
        if (getenv("NVK_CUDA_MEMORY_DEBUG"))
            fprintf(stderr,
                    "cuda_subset memory diagnostic: heap=%u size=%llu budget=%llu usage=%llu available=%llu\n",
                    index, (unsigned long long)heap->size,
                    (unsigned long long)heap_budget,
                    (unsigned long long)heap_usage,
                    (unsigned long long)heap_available);
        if (heap_available > heap->size)
            heap_available = heap->size;
        if (heap_available > SIZE_MAX - available)
            return -1;
        total += heap->size;
        available += heap_available;
    }
    if (total == 0)
        return -1;
    if (available > total)
        available = total;

    *free_bytes = (size_t)available;
    *total_bytes = (size_t)total;
    return 0;
}

int
cuda_vk_device_identity(
    const CudaVkContext *context,
    VkPhysicalDeviceIDProperties *id_properties,
    VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info,
    int *pci_bus_info_available)
{
    if (!context || !id_properties || !pci_bus_info_available)
        return -1;
    *id_properties = context->id_properties;
    id_properties->pNext = NULL;
    *pci_bus_info_available = context->pci_bus_info_available;
    if (pci_bus_info && context->pci_bus_info_available)
        *pci_bus_info = context->pci_bus_info;
    else if (pci_bus_info)
        memset(pci_bus_info, 0, sizeof(*pci_bus_info));
    return 0;
}

void
cuda_vk_context_destroy(CudaVkContext *context)
{
    if (!context)
        return;
    context->destroy_requested = 1;
    if (context->child_count == 0)
        context_finalize(context);
}

int
cuda_vk_synchronize(CudaVkContext *context, char *error, size_t error_capacity)
{
    if (!context)
        return set_error(error, error_capacity, "Vulkan context is null");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    return wait_for_serial(context, context->submitted_serial, 1,
                           error, error_capacity);
}

void
cuda_vk_context_set_wait_mode(CudaVkContext *context, int wait_mode)
{
    if (!context)
        return;
    context->wait_mode = normalize_wait_mode(wait_mode);
}

int
cuda_vk_synchronize_with_mode(CudaVkContext *context,
                              int wait_mode,
                              char *error,
                              size_t error_capacity)
{
    if (!context)
        return set_error(error, error_capacity, "Vulkan context is null");
    int previous_mode = context->wait_mode;
    cuda_vk_context_set_wait_mode(context, wait_mode);
    int result = cuda_vk_synchronize(context, error, error_capacity);
    context->wait_mode = previous_mode;
    return result;
}

int
cuda_vk_completed_serial(CudaVkContext *context,
                         uint64_t *completed_serial,
                         char *error,
                         size_t error_capacity)
{
    if (!context || !completed_serial)
        return set_error(error, error_capacity,
                         "completion query needs a context and output serial");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    if (wait_for_serial(context, context->submitted_serial, 0,
                        error, error_capacity) != 0)
        return -1;
    *completed_serial = context->completed_serial;
    return 0;
}

int
cuda_vk_wait_serial(CudaVkContext *context,
                    uint64_t submission_serial,
                    char *error,
                    size_t error_capacity)
{
    if (!context)
        return set_error(error, error_capacity, "Vulkan context is null");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    return wait_for_serial(context, submission_serial, 1,
                           error, error_capacity);
}

int
cuda_vk_wait_serial_with_mode(CudaVkContext *context,
                              uint64_t submission_serial,
                              int wait_mode,
                              char *error,
                              size_t error_capacity)
{
    if (!context)
        return set_error(error, error_capacity, "Vulkan context is null");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    int previous_mode = context->wait_mode;
    cuda_vk_context_set_wait_mode(context, wait_mode);
    int result = wait_for_serial(context, submission_serial, 1,
                                 error, error_capacity);
    context->wait_mode = previous_mode;
    return result;
}

int
cuda_vk_wait_ticket_prepare(CudaVkContext *context,
                            uint64_t submission_serial,
                            int wait_mode,
                            CudaVkWaitTicket **ticket,
                            char *error,
                            size_t error_capacity)
{
    if (!ticket)
        return set_error(error, error_capacity,
                         "wait ticket output is null");
    *ticket = NULL;
    if (!context)
        return set_error(error, error_capacity, "Vulkan context is null");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    if (flush_launch_batch(context, error, error_capacity) != 0)
        return -1;
    if (submission_serial > context->submitted_serial)
        return set_error(error, error_capacity,
                         "submission serial %llu has not been submitted",
                         (unsigned long long)submission_serial);
    if (submission_serial <= context->completed_serial)
        return 0;
    if (context->child_count == SIZE_MAX)
        return set_error(error, error_capacity,
                         "Vulkan context wait-pin count is exhausted");

    struct CudaVkSubmission *submission = NULL;
    for (struct CudaVkSubmission *candidate = context->submission_head;
         candidate; candidate = candidate->next) {
        if (candidate->serial == submission_serial) {
            submission = candidate;
            break;
        }
    }
    if (!submission)
        return set_error(error, error_capacity,
                         "submission serial %llu has no completion fence",
                         (unsigned long long)submission_serial);
    if (submission->wait_pins == SIZE_MAX)
        return set_error(error, error_capacity,
                         "submission fence wait-pin count is exhausted");

    CudaVkWaitTicket *prepared = calloc(1, sizeof(*prepared));
    if (!prepared)
        return set_error(error, error_capacity,
                         "out of memory creating GPU wait ticket");
    prepared->context = context;
    prepared->submission = submission;
    prepared->serial = submission_serial;
    prepared->wait_mode = normalize_wait_mode(wait_mode);
    prepared->wait_result = VK_NOT_READY;
    submission->wait_pins++;
    context->child_count++;
    *ticket = prepared;
    return 0;
}

int
cuda_vk_wait_ticket_wait(CudaVkWaitTicket *ticket,
                         char *error,
                         size_t error_capacity)
{
    if (!ticket || ticket->wait_started)
        return set_error(error, error_capacity,
                         "GPU wait ticket is null or already consumed");
    ticket->wait_started = 1;
    ticket->wait_result = wait_for_fence(ticket->context,
                                        ticket->submission->fence,
                                        ticket->wait_mode);
    if (ticket->wait_result != VK_SUCCESS)
        return vk_error(error, error_capacity,
                        "GPU submission completion wait",
                        ticket->wait_result);
    return 0;
}

int
cuda_vk_wait_ticket_finish(CudaVkWaitTicket **ticket,
                           char *error,
                           size_t error_capacity)
{
    if (!ticket || !*ticket)
        return set_error(error, error_capacity,
                         "GPU wait ticket is null or already released");
    CudaVkWaitTicket *finished = *ticket;
    *ticket = NULL;
    CudaVkContext *context = finished->context;
    int result;

    if (!finished->wait_started) {
        result = set_error(error, error_capacity,
                           "GPU wait ticket was released before waiting");
    } else if (finished->wait_result != VK_SUCCESS) {
        context->poisoned = 1;
        result = vk_error(error, error_capacity,
                          "GPU submission completion wait",
                          finished->wait_result);
    } else if (context->poisoned) {
        result = context_unavailable_error(context, error, error_capacity);
    } else {
        /* Queue fence signal operations are ordered. A successful wait
         * covers every earlier submission on this queue as well. */
        context->retiring_submissions = 1;
        while (context->submission_head &&
               context->submission_head->serial <= finished->serial)
            retire_submission(context);
        context->retiring_submissions = 0;
        result = context->completed_serial >= finished->serial ? 0
            : set_error(error, error_capacity, "GPU wait did not reach its submission");
    }

    struct CudaVkSubmission *submission = finished->submission;
    if (submission->wait_pins == 0) {
        if (result == 0)
            result = set_error(error, error_capacity,
                               "GPU wait ticket lost its fence pin");
    } else {
        submission->wait_pins--;
        if (submission->retired && submission->wait_pins == 0) {
            if (!context->poisoned)
                context->vk.DestroyFence(context->device,
                                         submission->fence, NULL);
            free(submission);
        }
    }
    free(finished);
    context_release_child(context);
    return result;
}

int
cuda_vk_sparse_vmm_supported(const CudaVkContext *context)
{
    return context && context->sparse_vmm_supported &&
           !context->poisoned && !context->destroy_requested;
}

int
cuda_vk_sparse_alias_supported(const CudaVkContext *context)
{
    return cuda_vk_sparse_vmm_supported(context) && context->features.features.sparseResidencyAliased;
}

VkResult
cuda_vk_sparse_buffer_create(CudaVkContext *context, size_t size, CudaVkBuffer **out)
{
    *out = NULL;
    if (!cuda_vk_sparse_vmm_supported(context))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    CudaVkBuffer *buffer = calloc(1, sizeof(*buffer));
    if (!buffer)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    buffer->context = context;
    buffer->size = size;
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    if (cuda_vk_sparse_alias_supported(context))
        info.flags |= VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
    VkResult result = context->vk.CreateBuffer(context->device, &info, NULL, &buffer->buffer);
    if (result != VK_SUCCESS) {
        free(buffer);
        return result;
    }
    VkMemoryRequirements requirements;
    context->vk.GetBufferMemoryRequirements(context->device, buffer->buffer, &requirements);
    VkBufferDeviceAddressInfo address_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer->buffer,
    };
    buffer->address = context->vk.GetBufferDeviceAddress(context->device, &address_info);
    buffer->sparse_memory_types = requirements.memoryTypeBits;
    if (!buffer->address || requirements.alignment != CUDA_VK_SPARSE_PAGE_SIZE ||
        !cuda_vk_context_device_address_is_guarded(context, buffer->address, size)) {
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        free(buffer);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    context->child_count++;
    *out = buffer;
    return VK_SUCCESS;
}

VkResult
cuda_vk_sparse_memory_create(CudaVkContext *context, size_t size, CudaVkSparseMemory **out)
{
    *out = NULL;
    if (!cuda_vk_sparse_vmm_supported(context))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    CudaVkSparseMemory *memory = calloc(1, sizeof(*memory));
    if (!memory)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkMemoryPropertyFlags flags;
    if (choose_memory_type_with_flags(
            context, UINT32_MAX, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 1,
            &memory->memory_type, &flags) != 0) {
        free(memory);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkMemoryAllocateFlagsInfo address_flags = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &address_flags,
        .allocationSize = size,
        .memoryTypeIndex = memory->memory_type,
    };
    VkResult result = context->vk.AllocateMemory(context->device, &info, NULL, &memory->memory);
    if (result != VK_SUCCESS) {
        free(memory);
        return result;
    }
    memory->context = context;
    memory->size = size;
    context->child_count++;
    *out = memory;
    return VK_SUCCESS;
}

void
cuda_vk_sparse_memory_destroy(CudaVkSparseMemory *memory)
{
    CudaVkContext *context = memory->context;
    if (!context->poisoned)
        context->vk.FreeMemory(context->device, memory->memory, NULL);
    free(memory);
    context_release_child(context);
}

VkResult
cuda_vk_sparse_buffer_bind(CudaVkBuffer *buffer,
                           const CudaVkSparseBinding *bindings, uint32_t count)
{
    if (count == 0)
        return VK_SUCCESS;
    CudaVkContext *context = buffer->context;
    if (!cuda_vk_sparse_vmm_supported(context))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    if (cuda_vk_synchronize(context, NULL, 0) != 0)
        return VK_ERROR_DEVICE_LOST;
    VkSparseMemoryBind *binds = calloc(count, sizeof(*binds));
    if (!binds)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    for (uint32_t i = 0; i < count; ++i) {
        const CudaVkSparseBinding *binding = &bindings[i];
        CudaVkSparseMemory *mem = binding->memory;
        if (mem && (mem->context != context || binding->size > mem->size ||
                    !(buffer->sparse_memory_types & (1u << mem->memory_type)))) {
            free(binds);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        binds[i] = (VkSparseMemoryBind){
            .resourceOffset = binding->offset,
            .size = binding->size,
            .memory = mem ? mem->memory : VK_NULL_HANDLE,
        };
    }
    VkSparseBufferMemoryBindInfo buffer_bind = {
        .buffer = buffer->buffer, .bindCount = count, .pBinds = binds,
    };
    VkBindSparseInfo info = {
        .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
        .bufferBindCount = 1, .pBufferBinds = &buffer_bind,
    };
    VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VkResult result = context->vk.CreateFence(context->device, &fence_info, NULL, &fence);
    if (result == VK_SUCCESS) {
        result = context->vk.QueueBindSparse(context->queue, 1, &info, fence);
        if (result == VK_SUCCESS)
            result = context->vk.WaitForFences(context->device, 1, &fence, VK_TRUE,
                                               CUDA_VK_WAIT_NS);
        /* A failed bind can have modified only part of the batch. */
        if (result == VK_SUCCESS)
            context->vk.DestroyFence(context->device, fence, NULL);
        else
            context->poisoned = 1;
    }
    free(binds);
    return result;
}

static int
buffer_create_internal(CudaVkContext *context,
                       size_t size,
                       int require_coherent,
                       int host_pinned,
                       VkMemoryPropertyFlags forbidden_memory,
                       int prefer_device_local,
                       CudaVkBuffer **out,
                       char *error,
                       size_t error_capacity)
{
    if (out)
        *out = NULL;
    if (!context || !out || size == 0)
        return set_error(error, error_capacity, "buffer creation needs a context, output, and nonzero size");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);

    CudaVkBuffer *buffer = calloc(1, sizeof(*buffer));
    if (!buffer)
        return set_error(error, error_capacity, "out of memory creating Vulkan buffer");
    buffer->context = context;
    buffer->size = size;
    buffer->host_pinned = host_pinned;

    VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult result = context->vk.CreateBuffer(context->device, &buffer_info, NULL, &buffer->buffer);
    if (result != VK_SUCCESS) {
        free(buffer);
        return vk_error(error, error_capacity, "vkCreateBuffer", result);
    }

    VkMemoryRequirements requirements;
    context->vk.GetBufferMemoryRequirements(context->device, buffer->buffer, &requirements);
    uint32_t memory_type_index;
    VkMemoryPropertyFlags memory_flags;
    VkMemoryPropertyFlags required_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (require_coherent)
        required_memory |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (choose_memory_type_with_flags(context, requirements.memoryTypeBits,
                                      required_memory, forbidden_memory,
                                      prefer_device_local,
                                      &memory_type_index, &memory_flags) != 0) {
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        free(buffer);
        return set_error(error, error_capacity,
                         require_coherent
                             ? (forbidden_memory
                                    ? "NVK exposes no host-visible coherent non-device-local memory for the mapped pinned host buffer"
                                    : "NVK exposes no host-visible coherent memory for the pinned host buffer")
                             : "NVK exposes no host-visible memory for the device buffer");
    }

    VkMemoryAllocateFlagsInfo address_flags = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo allocation_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &address_flags,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type_index,
    };
    result = context->vk.AllocateMemory(context->device, &allocation_info, NULL, &buffer->memory);
    if (result != VK_SUCCESS) {
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        free(buffer);
        return vk_error(error, error_capacity, "vkAllocateMemory", result);
    }
    buffer->allocation_size = requirements.size;
    buffer->memory_flags = memory_flags;

    result = context->vk.BindBufferMemory(context->device, buffer->buffer, buffer->memory, 0);
    if (result != VK_SUCCESS) {
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        context->vk.FreeMemory(context->device, buffer->memory, NULL);
        free(buffer);
        return vk_error(error, error_capacity, "vkBindBufferMemory", result);
    }

    VkBufferDeviceAddressInfo address_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer->buffer,
    };
    buffer->address = context->vk.GetBufferDeviceAddress(context->device, &address_info);
    if (buffer->address == 0) {
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        context->vk.FreeMemory(context->device, buffer->memory, NULL);
        free(buffer);
        return set_error(error, error_capacity, "vkGetBufferDeviceAddress returned zero");
    }
    if (!cuda_vk_context_device_address_is_guarded(
            context, buffer->address, buffer->size)) {
        uint64_t address = buffer->address;
        size_t buffer_size = buffer->size;
        uint64_t guard_base = context->va_guard.base;
        uint64_t guard_size = context->va_guard.size;
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        context->vk.FreeMemory(context->device, buffer->memory, NULL);
        free(buffer);
        return set_error(error, error_capacity,
                         "NVK BDA start=0x%llx size=%zu is outside configured "
                         "CUDA VA guard [0x%llx,0x%llx)",
                         (unsigned long long)address,
                         buffer_size,
                         (unsigned long long)guard_base,
                         (unsigned long long)(guard_base + guard_size));
    }

    result = context->vk.MapMemory(context->device, buffer->memory, 0,
                                   VK_WHOLE_SIZE, 0, &buffer->mapped);
    if (result != VK_SUCCESS) {
        context->vk.DestroyBuffer(context->device, buffer->buffer, NULL);
        context->vk.FreeMemory(context->device, buffer->memory, NULL);
        free(buffer);
        return vk_error(error, error_capacity, "vkMapMemory", result);
    }

    context->child_count++;
    *out = buffer;
    return 0;
}

int
cuda_vk_buffer_create(CudaVkContext *context,
                      size_t size,
                      CudaVkBuffer **out,
                      char *error,
                      size_t error_capacity)
{
    return buffer_create_internal(context, size, 0, 0, 0, 1, out,
                                  error, error_capacity);
}

int
cuda_vk_buffer_create_pinned(CudaVkContext *context,
                             size_t size,
                             int require_non_device_local,
                             CudaVkBuffer **out,
                             void **mapped,
                             char *error,
                             size_t error_capacity)
{
    if (out)
        *out = NULL;
    if (mapped)
        *mapped = NULL;
    if (!mapped)
        return set_error(error, error_capacity,
                         "pinned host allocation needs a mapped output pointer");
    if (buffer_create_internal(context, size, 1, 1,
                               require_non_device_local
                                   ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0,
                               require_non_device_local ? 0 : 1, out,
                               error, error_capacity) != 0)
        return -1;
    *mapped = (*out)->mapped;
    return 0;
}

void
cuda_vk_buffer_destroy(CudaVkBuffer *buffer)
{
    if (!buffer)
        return;
    CudaVkContext *context = buffer->context;
    if (!context->poisoned &&
        wait_for_serial(context, context->submitted_serial, 1, NULL, 0) != 0)
        context->poisoned = 1;
    buffer_finalize(buffer);
}

int
cuda_vk_buffer_destroy_completed(CudaVkBuffer *buffer, uint64_t last_use)
{
    if (!buffer || last_use > buffer->context->completed_serial)
        return -1;
    buffer_finalize(buffer);
    return 0;
}

uint64_t
cuda_vk_buffer_reserved_bytes(const CudaVkBuffer *buffer)
{
    return buffer ? buffer->allocation_size : 0;
}

uint64_t
cuda_vk_submitted_serial(const CudaVkContext *context)
{
    return context ? context->submitted_serial : 0;
}

uint64_t
cuda_vk_buffer_address(const CudaVkBuffer *buffer)
{
    return buffer ? (uint64_t)buffer->address : 0;
}

size_t
cuda_vk_buffer_size(const CudaVkBuffer *buffer)
{
    return buffer ? buffer->size : 0;
}

static int
buffer_range_valid(const CudaVkBuffer *buffer, size_t offset, size_t size)
{
    return buffer && offset <= buffer->size && size <= buffer->size - offset;
}

int
cuda_vk_buffer_host_flush(CudaVkBuffer *buffer,
                          size_t offset,
                          size_t size,
                          char *error,
                          size_t error_capacity)
{
    if (!buffer_range_valid(buffer, offset, size) || !buffer->host_pinned)
        return set_error(error, error_capacity,
                         "host flush needs a valid range in a pinned buffer");
    if (buffer->context->poisoned || buffer->context->destroy_requested)
        return context_unavailable_error(buffer->context, error, error_capacity);
    if (size == 0)
        return 0;
    return buffer_cache_operation(buffer, 1, offset, size,
                                  error, error_capacity);
}

int
cuda_vk_buffer_host_invalidate(CudaVkBuffer *buffer,
                               size_t offset,
                               size_t size,
                               char *error,
                               size_t error_capacity)
{
    if (!buffer_range_valid(buffer, offset, size) || !buffer->host_pinned)
        return set_error(error, error_capacity,
                         "host invalidate needs a valid range in a pinned buffer");
    if (buffer->context->poisoned || buffer->context->destroy_requested)
        return context_unavailable_error(buffer->context, error, error_capacity);
    if (size == 0)
        return 0;
    return buffer_cache_operation(buffer, 0, offset, size,
                                  error, error_capacity);
}

static void
transfer_barrier(CudaVkContext *context, VkCommandBuffer command_buffer,
                 int before_transfer)
{
    VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    };
    VkPipelineStageFlags source_stages;
    VkPipelineStageFlags destination_stages;
    if (before_transfer) {
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
        source_stages = VK_PIPELINE_STAGE_HOST_BIT |
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                        VK_PIPELINE_STAGE_TRANSFER_BIT;
        destination_stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT |
                                VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
        source_stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
        destination_stages = VK_PIPELINE_STAGE_HOST_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    context->vk.CmdPipelineBarrier(command_buffer, source_stages,
                                   destination_stages, 0, 1, &barrier,
                                   0, NULL, 0, NULL);
}

static int
submit_copy_command(CudaVkContext *context,
                    CudaVkBuffer *source,
                    size_t source_offset,
                    CudaVkBuffer *destination,
                    size_t destination_offset,
                    size_t size,
                    CudaVkBuffer *retained_buffer,
                    uint64_t *submission_serial,
                    char *error,
                    size_t error_capacity)
{
    if (prepare_submission_slot(context, error, error_capacity) != 0) {
        buffer_finalize(retained_buffer);
        return -1;
    }
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    if (begin_command_buffer(context, &command_buffer,
                             error, error_capacity) != 0) {
        buffer_finalize(retained_buffer);
        return -1;
    }

    transfer_barrier(context, command_buffer, 1);
    VkBufferCopy region = {
        .srcOffset = source_offset,
        .dstOffset = destination_offset,
        .size = size,
    };
    context->vk.CmdCopyBuffer(command_buffer, source->buffer,
                              destination->buffer, 1, &region);
    transfer_barrier(context, command_buffer, 0);

    VkResult result = context->vk.EndCommandBuffer(command_buffer);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, &command_buffer);
        buffer_finalize(retained_buffer);
        return vk_error(error, error_capacity,
                        "vkEndCommandBuffer", result);
    }
    return submit_recorded_command(context, command_buffer, NULL,
                                   retained_buffer, NULL,
                                   NULL,
                                   submission_serial, error, error_capacity);
}

static int
async_copy_buffers(CudaVkBuffer *destination,
                   size_t destination_offset,
                   CudaVkBuffer *source,
                   size_t source_offset,
                   size_t size,
                   CudaVkBuffer *retained_buffer,
                   uint64_t *submission_serial,
                   char *error,
                   size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    if (!submission_serial || !buffer_range_valid(source, source_offset, size) ||
        !buffer_range_valid(destination, destination_offset, size) ||
        source->context != destination->context) {
        buffer_finalize(retained_buffer);
        return set_error(error, error_capacity,
                         "asynchronous buffer copy range or context is invalid");
    }
    CudaVkContext *context = source->context;
    if (context->poisoned || context->destroy_requested) {
        buffer_finalize(retained_buffer);
        return context_unavailable_error(context, error, error_capacity);
    }
    if (size == 0) {
        buffer_finalize(retained_buffer);
        return 0;
    }
    if (source->buffer == destination->buffer) {
        if (source_offset == destination_offset) {
            buffer_finalize(retained_buffer);
            return 0;
        }
        if (source_offset < destination_offset + size &&
            destination_offset < source_offset + size) {
            buffer_finalize(retained_buffer);
            return set_error(error, error_capacity,
                             "overlapping same-buffer Vulkan copies are unsupported");
        }
    }
    return submit_copy_command(context, source, source_offset,
                               destination, destination_offset, size,
                               retained_buffer,
                               submission_serial, error, error_capacity);
}

int
cuda_vk_buffer_upload_async(CudaVkBuffer *destination,
                            size_t destination_offset,
                            const void *source,
                            size_t size,
                            uint64_t *submission_serial,
                            char *error,
                            size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    if (!submission_serial || !buffer_range_valid(destination,
                                                   destination_offset, size) ||
        (!source && size != 0))
        return set_error(error, error_capacity,
                         "asynchronous upload range or source is invalid");
    if (size == 0)
        return 0;
    CudaVkContext *context = destination->context;
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);

    const size_t staging_size =
        size < CUDA_VK_UPLOAD_STAGING_BYTES ? size
                                            : CUDA_VK_UPLOAD_STAGING_BYTES;
    CudaVkBuffer *staging = NULL;
    if (buffer_create_internal(context, staging_size, 0, 0, 0, 0, &staging,
                               error, error_capacity) != 0)
        return -1;

    const uint8_t *source_bytes = source;
    size_t transferred = 0;
    while (transferred < size) {
        size_t chunk = size - transferred;
        if (chunk > staging_size)
            chunk = staging_size;
        memcpy(staging->mapped, source_bytes + transferred, chunk);
        if (buffer_cache_operation(staging, 1, 0, chunk,
                                   error, error_capacity) != 0) {
            buffer_finalize(staging);
            return -1;
        }

        bool final_chunk = transferred + chunk == size;
        uint64_t chunk_serial = 0;
        int result = async_copy_buffers(
            destination, destination_offset + transferred,
            staging, 0, chunk, final_chunk ? staging : NULL,
            &chunk_serial, error, error_capacity);
        if (final_chunk) {
            /* The submission owns the staging buffer, including on error. */
            *submission_serial = chunk_serial;
            return result;
        }
        if (result != 0) {
            buffer_finalize(staging);
            return -1;
        }
        transferred += chunk;
        if (wait_for_serial(context, chunk_serial, 1,
                            error, error_capacity) != 0) {
            buffer_finalize(staging);
            return -1;
        }
    }
    buffer_finalize(staging);
    return set_error(error, error_capacity,
                     "asynchronous upload did not record a final transfer");
}

int
cuda_vk_buffer_upload_from_host_async(CudaVkBuffer *destination,
                                      size_t destination_offset,
                                      CudaVkBuffer *host_source,
                                      size_t source_offset,
                                      size_t size,
                                      uint64_t *submission_serial,
                                      char *error,
                                      size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    if (!submission_serial || !host_source || !host_source->host_pinned ||
        !buffer_range_valid(destination, destination_offset, size) ||
        !buffer_range_valid(host_source, source_offset, size) ||
        destination->context != host_source->context)
        return set_error(error, error_capacity,
                         "pinned upload range, host allocation, or context is invalid");
    if (size == 0) {
        *submission_serial = 0;
        return 0;
    }
    return async_copy_buffers(destination, destination_offset, host_source,
                              source_offset, size, NULL,
                              submission_serial, error, error_capacity);
}

int
cuda_vk_buffer_download_to_host_async(CudaVkBuffer *source,
                                      size_t source_offset,
                                      CudaVkBuffer *host_destination,
                                      size_t destination_offset,
                                      size_t size,
                                      uint64_t *submission_serial,
                                      char *error,
                                      size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    if (!submission_serial || !host_destination ||
        !host_destination->host_pinned ||
        !buffer_range_valid(source, source_offset, size) ||
        !buffer_range_valid(host_destination, destination_offset, size) ||
        source->context != host_destination->context)
        return set_error(error, error_capacity,
                         "pinned download range, host allocation, or context is invalid");
    if (size == 0) {
        *submission_serial = 0;
        return 0;
    }
    return async_copy_buffers(host_destination, destination_offset,
                              source, source_offset, size, NULL,
                              submission_serial, error, error_capacity);
}

int
cuda_vk_buffer_is_host_pinned(const CudaVkBuffer *buffer)
{
    return buffer && buffer->host_pinned;
}

int
cuda_vk_buffer_download_staged(CudaVkBuffer *source,
                               size_t source_offset,
                               void *destination,
                               size_t size,
                               uint64_t *submission_serial,
                               char *error,
                               size_t error_capacity)
{
    CudaVkContext *context = source->context;
    CudaVkBuffer *staging = NULL;
    *submission_serial = 0;
    if (buffer_create_internal(context, size, 0, 0, 0, 0, &staging,
                               error, error_capacity) != 0)
        return -1;

    int result = async_copy_buffers(staging, 0, source, source_offset, size, NULL,
                                    submission_serial, error, error_capacity);
    if (result == 0)
        result = wait_for_serial(context, *submission_serial, 1, error, error_capacity);
    if (result == 0)
        result = buffer_cache_operation(staging, 0, 0, size, error, error_capacity);
    if (result == 0)
        memcpy(destination, staging->mapped, size);

    /* A failed fence leaves the still-referenced Vulkan storage quarantined. */
    if (*submission_serial > context->completed_serial)
        context->poisoned = 1;
    buffer_finalize(staging);
    return result;
}

int
cuda_vk_buffer_copy_async(CudaVkBuffer *destination,
                          size_t destination_offset,
                          CudaVkBuffer *source,
                          size_t source_offset,
                          size_t size,
                          uint64_t *submission_serial,
                          char *error,
                          size_t error_capacity)
{
    return async_copy_buffers(destination, destination_offset, source,
                              source_offset, size, NULL,
                              submission_serial, error, error_capacity);
}

static void
record_fill_row(CudaVkBuffer *buffer, VkCommandBuffer command_buffer,
                CudaVkBuffer *staging, size_t offset, size_t size,
                uint32_t word)
{
    CudaVkContext *context = buffer->context;
    size_t prefix = (4 - (offset & 3u)) & 3u;
    if (prefix > size)
        prefix = size;
    size_t remaining = size - prefix;
    size_t middle = remaining & ~(size_t)3u;
    size_t suffix = remaining - middle;

    if (prefix != 0) {
        VkBufferCopy region = { .dstOffset = offset, .size = prefix };
        context->vk.CmdCopyBuffer(command_buffer, staging->buffer,
                                  buffer->buffer, 1, &region);
    }
    if (middle != 0)
        context->vk.CmdFillBuffer(command_buffer, buffer->buffer,
                                  offset + prefix, middle, word);
    if (suffix != 0) {
        VkBufferCopy region = {
            .dstOffset = offset + prefix + middle, .size = suffix,
        };
        context->vk.CmdCopyBuffer(command_buffer, staging->buffer,
                                  buffer->buffer, 1, &region);
    }
}

int
cuda_vk_buffer_fill_pitched_pattern_async(
    CudaVkBuffer *buffer, size_t offset, uint32_t pattern, size_t element_size,
    size_t width, size_t height, size_t depth, size_t pitch, size_t slice_pitch,
    size_t span, uint64_t *submission_serial, char *error, size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    if (!submission_serial || !buffer_range_valid(buffer, offset, span) ||
        (element_size != 1 && element_size != 2 && element_size != 4) ||
        offset % element_size != 0 || width % element_size != 0 ||
        (height > 1 && pitch % element_size != 0) ||
        (depth > 1 && slice_pitch % element_size != 0))
        return set_error(error, error_capacity,
                         "asynchronous fill range is invalid");
    if (span == 0)
        return 0;
    CudaVkContext *context = buffer->context;
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);

    if (pitch == width || height == 1) {
        width += (height - 1) * pitch;
        height = 1;
        if (slice_pitch == width) {
            width = span;
            depth = 1;
        }
    }

    CudaVkBuffer *staging = NULL;
    if (((offset | width) & 3u) || (height > 1 && (pitch & 3u)) ||
        (depth > 1 && (slice_pitch & 3u))) {
        /* Edge bytes repeat the element pattern used by vkCmdFillBuffer. */
        const size_t edge_size = sizeof(pattern);
        if (buffer_create_internal(context, edge_size, 0, 0, 0, 0, &staging,
                                   error, error_capacity) != 0)
            return -1;
        memcpy(staging->mapped, &pattern, edge_size);
        if (buffer_cache_operation(staging, 1, 0, edge_size,
                                   error, error_capacity) != 0) {
            buffer_finalize(staging);
            return -1;
        }
    }
    if (prepare_submission_slot(context, error, error_capacity) != 0) {
        buffer_finalize(staging);
        return -1;
    }
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    if (begin_command_buffer(context, &command_buffer,
                             error, error_capacity) != 0) {
        buffer_finalize(staging);
        return -1;
    }
    transfer_barrier(context, command_buffer, 1);
    for (size_t slice = 0; slice < depth; ++slice) {
        size_t slice_offset = offset + slice * slice_pitch;
        for (size_t row = 0; row < height; ++row)
            record_fill_row(buffer, command_buffer, staging,
                            slice_offset + row * pitch, width, pattern);
    }
    transfer_barrier(context, command_buffer, 0);
    VkResult result = context->vk.EndCommandBuffer(command_buffer);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool,
                                       1, &command_buffer);
        buffer_finalize(staging);
        return vk_error(error, error_capacity,
                        "vkEndCommandBuffer", result);
    }
    return submit_recorded_command(context, command_buffer, NULL,
                                   staging, NULL,
                                   NULL,
                                   submission_serial, error, error_capacity);
}

int
cuda_vk_buffer_fill_pitched_async(CudaVkBuffer *buffer, size_t offset,
                                  uint8_t value, size_t width, size_t height,
                                  size_t depth, size_t pitch, size_t slice_pitch,
                                  size_t span, uint64_t *submission_serial,
                                  char *error, size_t error_capacity)
{
    uint32_t pattern = (uint32_t)value * UINT32_C(0x01010101);
    return cuda_vk_buffer_fill_pitched_pattern_async(
        buffer, offset, pattern, 1, width, height, depth, pitch, slice_pitch,
        span, submission_serial, error, error_capacity);
}

int
cuda_vk_buffer_fill_async(CudaVkBuffer *buffer, size_t offset, uint8_t value,
                          size_t size, uint64_t *submission_serial, char *error,
                          size_t error_capacity)
{
    return cuda_vk_buffer_fill_pitched_async(buffer, offset, value, size, 1, 1,
                                            size, 0, size, submission_serial,
                                            error, error_capacity);
}

static int
validate_launch_limits(const CudaVkContext *context,
                       uint32_t grid_x,
                       uint32_t grid_y,
                       uint32_t grid_z,
                       uint32_t block_x,
                       uint32_t block_y,
                       uint32_t block_z,
                       uint32_t shared_memory_bytes,
                       char *error,
                       size_t error_capacity)
{
    const VkPhysicalDeviceLimits *limits = &context->properties.limits;
    const uint32_t grid[3] = { grid_x, grid_y, grid_z };
    const uint32_t block[3] = { block_x, block_y, block_z };

    for (uint32_t axis = 0; axis < 3; axis++) {
        if (grid[axis] > limits->maxComputeWorkGroupCount[axis])
            return set_error(error, error_capacity,
                             "grid dimension %u on axis %u exceeds NVK limit %u",
                             grid[axis], axis, limits->maxComputeWorkGroupCount[axis]);
        if (block[axis] > limits->maxComputeWorkGroupSize[axis])
            return set_error(error, error_capacity,
                             "block dimension %u on axis %u exceeds NVK limit %u",
                             block[axis], axis, limits->maxComputeWorkGroupSize[axis]);
    }

    const uint64_t block_xy = (uint64_t)block_x * block_y;
    if (block_z != 0 && block_xy > UINT64_MAX / block_z)
        return set_error(error, error_capacity, "block thread-count product overflows 64 bits");
    const uint64_t block_threads = block_xy * block_z;
    if (block_threads > limits->maxComputeWorkGroupInvocations)
        return set_error(error, error_capacity,
                         "block has %llu threads, exceeding NVK limit %u",
                         (unsigned long long)block_threads,
                         limits->maxComputeWorkGroupInvocations);

    if (shared_memory_bytes > limits->maxComputeSharedMemorySize)
        return set_error(error, error_capacity,
                         "dynamic shared memory request %u exceeds NVK limit %u bytes",
                         shared_memory_bytes, limits->maxComputeSharedMemorySize);

    return 0;
}

int
cuda_vk_buffer_upload(CudaVkBuffer *buffer,
                      size_t offset,
                      const void *source,
                      size_t size,
                      char *error,
                      size_t error_capacity)
{
    if (!buffer_range_valid(buffer, offset, size) || (!source && size != 0))
        return set_error(error, error_capacity, "upload range is outside the Vulkan buffer");
    if (buffer->context->poisoned || buffer->context->destroy_requested)
        return context_unavailable_error(buffer->context, error, error_capacity);


    if (buffer->sparse_memory_types || buffer->borrowed) {
        uint64_t serial;
        int result = cuda_vk_buffer_upload_async(buffer, offset, source, size, &serial,
                                                error, error_capacity);
        return result == 0 ? cuda_vk_wait_serial(buffer->context, serial, error, error_capacity)
                           : result;
    }

    if (size != 0 &&
        cuda_vk_synchronize(buffer->context, error, error_capacity) != 0)
        return -1;
    if (size != 0)
        memcpy((uint8_t *)buffer->mapped + offset, source, size);
    if ((buffer->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = buffer->memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VkResult result = buffer->context->vk.FlushMappedMemoryRanges(
            buffer->context->device, 1, &range);
        if (result != VK_SUCCESS)
            return vk_error(error, error_capacity, "vkFlushMappedMemoryRanges", result);
    }
    return 0;
}

int
cuda_vk_buffer_download(CudaVkBuffer *buffer,
                        size_t offset,
                        void *destination,
                        size_t size,
                        char *error,
                        size_t error_capacity)
{
    if (!buffer_range_valid(buffer, offset, size) || (!destination && size != 0))
        return set_error(error, error_capacity, "download range is outside the Vulkan buffer");
    if (buffer->context->poisoned || buffer->context->destroy_requested)
        return context_unavailable_error(buffer->context, error, error_capacity);


    if (buffer->sparse_memory_types || buffer->borrowed) {
        uint64_t serial;
        return size == 0 ? 0 : cuda_vk_buffer_download_staged(buffer, offset, destination, size,
                                                              &serial, error, error_capacity);
    }

    if (size != 0 &&
        cuda_vk_synchronize(buffer->context, error, error_capacity) != 0)
        return -1;
    if ((buffer->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = buffer->memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VkResult result = buffer->context->vk.InvalidateMappedMemoryRanges(
            buffer->context->device, 1, &range);
        if (result != VK_SUCCESS)
            return vk_error(error, error_capacity, "vkInvalidateMappedMemoryRanges", result);
    }

    if (size != 0)
        memcpy(destination, (uint8_t *)buffer->mapped + offset, size);
    return 0;
}

int
cuda_vk_buffer_copy(CudaVkBuffer *destination,
                    size_t destination_offset,
                    CudaVkBuffer *source,
                    size_t source_offset,
                    size_t size,
                    char *error,
                    size_t error_capacity)
{
    if (!buffer_range_valid(destination, destination_offset, size) ||
        !buffer_range_valid(source, source_offset, size) ||
        destination->context != source->context)
        return set_error(error, error_capacity,
                         "device-to-device copy range or context is invalid");

    CudaVkContext *context = source->context;
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    if (size == 0 ||
        (destination == source && destination_offset == source_offset))
        return 0;

    if (source->sparse_memory_types || destination->sparse_memory_types ||
        source->borrowed || destination->borrowed) {
        uint64_t serial;
        int result = cuda_vk_buffer_copy_async(destination, destination_offset, source,
                                              source_offset, size, &serial, error, error_capacity);
        return result == 0 ? cuda_vk_wait_serial(context, serial, error, error_capacity)
                           : result;
    }

    if (cuda_vk_synchronize(context, error, error_capacity) != 0)
        return -1;

    if ((source->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = source->memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VkResult result = context->vk.InvalidateMappedMemoryRanges(
            context->device, 1, &range);
        if (result != VK_SUCCESS)
            return vk_error(error, error_capacity,
                            "vkInvalidateMappedMemoryRanges", result);
    }

    uint8_t *source_bytes = (uint8_t *)source->mapped + source_offset;
    uint8_t *destination_bytes = (uint8_t *)destination->mapped + destination_offset;
    if (destination == source)
        memmove(destination_bytes, source_bytes, size);
    else
        memcpy(destination_bytes, source_bytes, size);

    if ((destination->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = destination->memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VkResult result = context->vk.FlushMappedMemoryRanges(
            context->device, 1, &range);
        if (result != VK_SUCCESS)
            return vk_error(error, error_capacity,
                            "vkFlushMappedMemoryRanges", result);
    }
    return 0;
}

int
cuda_vk_buffer_fill(CudaVkBuffer *buffer,
                    size_t offset,
                    uint8_t value,
                    size_t size,
                    char *error,
                    size_t error_capacity)
{
    if (!buffer_range_valid(buffer, offset, size))
        return set_error(error, error_capacity,
                         "device fill range is outside the Vulkan buffer");
    if (buffer->context->poisoned || buffer->context->destroy_requested)
        return context_unavailable_error(buffer->context, error, error_capacity);
    if (size == 0)
        return 0;

    if (buffer->sparse_memory_types || buffer->borrowed) {
        uint64_t serial;
        int result = cuda_vk_buffer_fill_async(buffer, offset, value, size, &serial,
                                              error, error_capacity);
        return result == 0 ? cuda_vk_wait_serial(buffer->context, serial, error, error_capacity)
                           : result;
    }

    if (cuda_vk_synchronize(buffer->context, error, error_capacity) != 0)
        return -1;

    memset((uint8_t *)buffer->mapped + offset, value, size);
    if ((buffer->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = buffer->memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VkResult result = buffer->context->vk.FlushMappedMemoryRanges(
            buffer->context->device, 1, &range);
        if (result != VK_SUCCESS)
            return vk_error(error, error_capacity,
                            "vkFlushMappedMemoryRanges", result);
    }
    return 0;
}

int
cuda_vk_module_create(CudaVkContext *context,
                      const void *cubin,
                      size_t cubin_size,
                      CudaVkModule **out,
                      char *error,
                      size_t error_capacity)
{
    if (out)
        *out = NULL;
    if (!context || !out || !cubin || cubin_size == 0)
        return set_error(error, error_capacity, "module creation needs a context and cubin data");
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);

    CudaVkModule *module = calloc(1, sizeof(*module));
    if (!module)
        return set_error(error, error_capacity, "out of memory creating CUDA module handle");
    module->context = context;
    VkCuModuleCreateInfoNVX info = {
        .sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX,
        .dataSize = cubin_size,
        .pData = cubin,
    };
    VkResult result = context->vk.CreateCuModuleNVX(context->device, &info, NULL, &module->handle);
    if (result != VK_SUCCESS) {
        free(module);
        return vk_error(error, error_capacity, "vkCreateCuModuleNVX", result);
    }
    context->child_count++;
    *out = module;
    return 0;
}

void
cuda_vk_module_destroy(CudaVkModule *module)
{
    if (!module)
        return;
    module->destroy_requested = 1;
    if (module->live_functions == 0)
        module_finalize(module);
}

CudaVkModuleGlobalStatus
cuda_vk_module_global(CudaVkModule *module, const char *name,
                      CudaVkModuleGlobal *global)
{
    /* This is a private, versioned ICD ABI, not a VK_NVX_binary_import command. */
    typedef int (*NvkCudaModuleGlobalV1)(VkDevice, VkCuModuleNVX, const char *,
                                         uint64_t *, uint64_t *, VkBuffer *,
                                         uint64_t *, uint64_t *);
    CudaVkContext *context = module->context;
    if (context->poisoned || context->destroy_requested || module->destroy_requested)
        return CUDA_VK_MODULE_GLOBAL_INVALID;
    NvkCudaModuleGlobalV1 query = (NvkCudaModuleGlobalV1)
        dlsym(context->icd_library, "nvmtl_nvk_cuda_module_global_v1");
    if (!query)
        return CUDA_VK_MODULE_GLOBAL_UNAVAILABLE;

    uint64_t address = 0, size = 0, offset = 0, view_size = 0;
    VkBuffer view = VK_NULL_HANDLE;
    int status = query(context->device, module->handle, name, &address, &size,
                       &view, &offset, &view_size);
    if (status == 1)
        return CUDA_VK_MODULE_GLOBAL_NOT_FOUND;
    if (status == -3)
        return CUDA_VK_MODULE_GLOBAL_UNAVAILABLE;
    if (status != 0 || view == VK_NULL_HANDLE || !size || address <= offset ||
        offset > view_size || size > view_size - offset ||
        view_size > UINT64_MAX - (address - offset))
        return CUDA_VK_MODULE_GLOBAL_INVALID;
    if (!cuda_vk_context_device_address_is_guarded(context, address - offset,
                                                    view_size))
        return CUDA_VK_MODULE_GLOBAL_UNAVAILABLE;

    *global = (CudaVkModuleGlobal){
        .section = view,
        .address = address,
        .size = size,
        .section_offset = offset,
        .section_size = view_size,
    };
    return CUDA_VK_MODULE_GLOBAL_FOUND;
}

CudaVkBuffer *
cuda_vk_module_global_buffer(CudaVkModule *module, const CudaVkModuleGlobal *global)
{
    CudaVkBuffer *buffer = calloc(1, sizeof(*buffer));
    if (!buffer)
        return NULL;
    buffer->context = module->context;
    buffer->buffer = global->section;
    buffer->address = global->address - global->section_offset;
    buffer->size = global->section_size;
    buffer->borrowed = true;
    buffer->context->child_count++;
    return buffer;
}

int
cuda_vk_function_create(CudaVkModule *module,
                        const char *name,
                        CudaVkFunction **out,
                        char *error,
                        size_t error_capacity)
{
    if (out)
        *out = NULL;
    if (!module || !out || !name || name[0] == '\0')
        return set_error(error, error_capacity, "function creation needs a module and kernel name");
    if (module->destroy_requested)
        return set_error(error, error_capacity, "CUDA module is closing");
    if (module->context->poisoned || module->context->destroy_requested)
        return context_unavailable_error(module->context, error, error_capacity);

    CudaVkFunction *function = calloc(1, sizeof(*function));
    if (!function)
        return set_error(error, error_capacity, "out of memory creating CUDA function handle");
    function->module = module;
    function->name = strdup(name);
    if (!function->name) {
        free(function);
        return set_error(error, error_capacity,
                         "out of memory copying CUDA function name");
    }
    VkCuFunctionCreateInfoNVX info = {
        .sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX,
        .module = module->handle,
        .pName = name,
    };
    VkResult result = module->context->vk.CreateCuFunctionNVX(
        module->context->device, &info, NULL, &function->handle);
    if (result != VK_SUCCESS) {
        free(function->name);
        free(function);
        return vk_error(error, error_capacity, "vkCreateCuFunctionNVX", result);
    }
    module->live_functions++;
    *out = function;
    return 0;
}

void
cuda_vk_function_destroy(CudaVkFunction *function)
{
    if (!function)
        return;
    function->destroy_requested = 1;
    if (function->live_submissions == 0)
        function_finalize(function);
}

int
cuda_vk_launch_async(CudaVkFunction *function,
                     uint32_t grid_x,
                     uint32_t grid_y,
                     uint32_t grid_z,
                     uint32_t block_x,
                     uint32_t block_y,
                     uint32_t block_z,
                     uint32_t shared_memory_bytes,
                     size_t parameter_count,
                     const void *const *params,
                     const struct CudaVkKernelTraceInfo *trace_info,
                     int graph_replay,
                     uint64_t *submission_serial,
                     char *error,
                     size_t error_capacity)
{
    if (submission_serial)
        *submission_serial = 0;
    if (!function || grid_x == 0 || grid_y == 0 || grid_z == 0 ||
        block_x == 0 || block_y == 0 || block_z == 0 || !submission_serial)
        return set_error(error, error_capacity,
                         "launch dimensions, function, parameters, and serial output are required");
    if (parameter_count > CUDA_VK_MAX_KERNEL_PARAMETERS)
        return set_error(error, error_capacity,
                         "kernel parameter count %zu exceeds the supported limit %u",
                         parameter_count, CUDA_VK_MAX_KERNEL_PARAMETERS);
    if (parameter_count != 0 && !params)
        return set_error(error, error_capacity, "kernel parameter array is null");
    for (size_t i = 0; i < parameter_count; i++) {
        if (!params[i])
            return set_error(error, error_capacity, "kernel parameter %zu is null", i);
    }
    CudaVkContext *context = function->module->context;
    if (context->poisoned || context->destroy_requested)
        return context_unavailable_error(context, error, error_capacity);
    if (function->destroy_requested || function->module->destroy_requested)
        return set_error(error, error_capacity, "CUDA function or module is closing");
    if (validate_launch_limits(context,
                               grid_x, grid_y, grid_z,
                               block_x, block_y, block_z,
                               shared_memory_bytes,
                               error, error_capacity) != 0)
        return -1;

    size_t batch_limit = graph_replay && context->graph_launch_batch_limit
        ? context->graph_launch_batch_limit : context->launch_batch_limit;
    if (!context->kernel_trace_enabled && batch_limit != 0) {
        if (context->launch_batch.command_buffer != VK_NULL_HANDLE &&
            context->launch_batch.launch_count >= batch_limit) {
            if (flush_launch_batch(context, error, error_capacity) != 0)
                return -1;
        }
        if (context->launch_batch.command_buffer == VK_NULL_HANDLE) {
            if (prepare_submission_slot(context, error, error_capacity) != 0)
                return -1;
            if (begin_command_buffer(context,
                                     &context->launch_batch.command_buffer,
                                     error, error_capacity) != 0)
                return -1;
        }

        VkMemoryBarrier host_to_device = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT,
        };
        context->vk.CmdPipelineBarrier(
            context->launch_batch.command_buffer,
            VK_PIPELINE_STAGE_HOST_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &host_to_device, 0, NULL, 0, NULL);

        if (append_launch_batch_function(context, function) != 0)
            return set_error(error, error_capacity,
                             "out of memory tracking batched GPU launch");
        VkCuLaunchInfoNVX launch_info = {
            .sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX,
            .function = function->handle,
            .gridDimX = grid_x,
            .gridDimY = grid_y,
            .gridDimZ = grid_z,
            .blockDimX = block_x,
            .blockDimY = block_y,
            .blockDimZ = block_z,
            .sharedMemBytes = shared_memory_bytes,
            .paramCount = parameter_count,
            .pParams = params,
        };
        context->vk.CmdCuLaunchKernelNVX(
            context->launch_batch.command_buffer, &launch_info);
        context->launch_batch.launch_count++;
        *submission_serial = context->submitted_serial + 1;
        return 0;
    }

    if (prepare_submission_slot(context, error, error_capacity) != 0)
        return -1;
    struct CudaVkKernelTrace *kernel_trace = NULL;
    if (context->kernel_trace_enabled) {
        if (trace_info) {
            (void)kernel_trace_create(context, function, trace_info,
                                grid_x, grid_y, grid_z,
                                block_x, block_y, block_z,
                                shared_memory_bytes, &kernel_trace);
        } else {
            nvk_kernel_trace_queue_note_drop();
        }
    }
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    if (begin_command_buffer(context, &command_buffer,
                             error, error_capacity) != 0) {
        kernel_trace_discard(context, kernel_trace);
        return -1;
    }

    VkMemoryBarrier host_to_device = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                         VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    context->vk.CmdPipelineBarrier(command_buffer,
                                   VK_PIPELINE_STAGE_HOST_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &host_to_device, 0, NULL, 0, NULL);

    if (kernel_trace) {
        context->vk.CmdResetQueryPool(command_buffer, kernel_trace->pool, 0, 2);
        context->vk.CmdWriteTimestamp(command_buffer,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      kernel_trace->pool, 0);
    }

    VkCuLaunchInfoNVX launch_info = {
        .sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX,
        .function = function->handle,
        .gridDimX = grid_x,
        .gridDimY = grid_y,
        .gridDimZ = grid_z,
        .blockDimX = block_x,
        .blockDimY = block_y,
        .blockDimZ = block_z,
        .sharedMemBytes = shared_memory_bytes,
        .paramCount = parameter_count,
        .pParams = params,
    };
    context->vk.CmdCuLaunchKernelNVX(command_buffer, &launch_info);
    if (kernel_trace)
        context->vk.CmdWriteTimestamp(command_buffer,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      kernel_trace->pool, 1);

    VkMemoryBarrier device_to_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    context->vk.CmdPipelineBarrier(command_buffer,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_HOST_BIT,
                                   0, 1, &device_to_host, 0, NULL, 0, NULL);
    VkResult result = context->vk.EndCommandBuffer(command_buffer);
    if (result != VK_SUCCESS) {
        context->vk.FreeCommandBuffers(context->device, context->command_pool, 1, &command_buffer);
        kernel_trace_discard(context, kernel_trace);
        return vk_error(error, error_capacity, "vkEndCommandBuffer", result);
    }
    if (kernel_trace) {
        kernel_trace->before_submit_valid =
            nvk_calibrated_clock_take_sample(
                &context->calibrated_clock, context->device,
                &kernel_trace->before_submit) == NVK_CALIBRATED_CLOCK_READY;
    }
    return submit_recorded_command(context, command_buffer, function,
                                   NULL, NULL,
                                   kernel_trace,
                                   submission_serial, error, error_capacity);
}

int
cuda_vk_launch(CudaVkFunction *function,
               uint32_t grid_x,
               uint32_t grid_y,
               uint32_t grid_z,
               uint32_t block_x,
               uint32_t block_y,
               uint32_t block_z,
               uint32_t shared_memory_bytes,
               size_t parameter_count,
               const void *const *params,
               char *error,
               size_t error_capacity)
{
    if (!function)
        return set_error(error, error_capacity, "kernel function is null");
    uint64_t submission_serial = 0;
    if (cuda_vk_launch_async(function, grid_x, grid_y, grid_z,
                             block_x, block_y, block_z,
                             shared_memory_bytes, parameter_count, params,
                             NULL, 0,
                             &submission_serial, error, error_capacity) != 0)
        return -1;
    return cuda_vk_wait_serial(function->module->context, submission_serial,
                               error, error_capacity);
}
