#include "cuda_subset.h"
#include "cuda_launch_params_internal.h"
#include "driver_state_lock.h"
#include "cupti_activity_bridge.h"
#include "trace_correlation.h"
#include "stream_metadata_ids.h"

#include "backend.h"
#include "cubin_elf.h"
#include "device_target.h"
#include "context_thread_state.h"
#include "cubin_entries.h"
#include "cuda_graph_internal.h"
#include "context_local_storage.h"
#include "driver_library_internal.h"
#include "driver_link_internal.h"
#include "fatbin_image.h"
#include "init_coordinator.h"
#include "ptx_loader.h"
#include "module_image_internal.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_map.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

#define CUDA_CUBIN_MAX_SIZE (256u * 1024u * 1024u)

struct CudaVmmPhysical {
    CUmemGenericAllocationHandle handle;
    CudaVkSparseMemory *memory;
    CUmemAllocationProp properties;
    size_t size;
    size_t references;
    size_t mappings;
    struct CudaVmmPhysical *next;
};

struct CudaVmmMapping {
    CUdeviceptr address;
    struct CudaVmmPhysical *physical;
    bool writable;
    struct CudaVmmMapping *next;
};

struct CUctx_st {
    CUcontext handle;
    CudaVkContext *vk;
    bool live;
    bool primary;
    unsigned long long legacy_stream_id;
    bool preserved_async_allocations;
    unsigned int primary_retain_count;
    unsigned int flags;
    uint64_t default_submission;
    uint64_t legacy_barrier;
    struct CudaVmmPhysical *vmm_physical;
};

struct CUstream_st {
    CUstream handle;
    CUcontext context;
    unsigned long long id;
    unsigned int flags;
    int priority;
    uint64_t last_submission;
    struct CUstream_st *next;
};

struct CUevent_st {
    CUevent handle;
    CUcontext context;
    unsigned int flags;
    uint64_t submission;
    CudaVkTimestamp *timestamp;
    bool recorded;
    struct CUevent_st *next;
};

struct CUmod_st {
    CUmodule handle;
    CUcontext context;
    CUlibrary library;
    CudaVkModule *vk;
    uint8_t *image;
    uint8_t *import_image;
    size_t image_size;
    bool live;
    struct CUmod_st *next;
};

struct CUfunc_st {
    CUfunction handle;
    CUmodule module;
    CudaVkFunction *vk;
    const void *graph_identity;
    uint32_t parameter_count;
    struct CudaKernelParameter parameters[CUDA_KERNEL_MAX_PARAMETERS];
    int resource_values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES + 1];
    CUresult resource_status[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES + 1];
    CUresult resource_scan_status;
    bool max_dynamic_shared_function_override_set;
    bool live;
    struct CUfunc_st *next;
    char name[];
};

struct CUmemoryPool_st {
    CUmemoryPool handle;
    CUmemoryPool next;
    uint64_t reserved;
    uint64_t reserved_high;
    uint64_t used_high;
    uint64_t release_threshold;
    uint64_t limit;
    int reuse_follow_events;
    int reuse_opportunistic;
    int reuse_internal_dependencies;
};

struct CudaAllocation {
    CUcontext context;
    CUdeviceptr address;
    size_t size;
    CudaVkBuffer *vk;
    size_t buffer_offset;
    CUmodule module_owner;
    bool live;
    CUmemoryPool pool;
    uint64_t release_serial;
    CUstream release_stream;
    CUgraph graph_owner;
    CUgraph capture_owner;
    CUgraph free_node_owner;
    size_t graph_references;
    bool validation_set;
    bool validation_live;
    bool vmm_reserved;
    struct CudaVmmMapping *vmm_mappings;
    struct CudaAllocation *next;
};

struct CudaHostAllocation {
    CUcontext context;
    void *pointer;
    size_t size;
    unsigned int flags;
    CudaVkBuffer *vk;
    struct CudaAllocation device_alias;
    uintptr_t lock_start;
    size_t lock_size;
    bool registered;
    struct CudaHostAllocation *next;
};

static atomic_bool g_initialized = ATOMIC_VAR_INIT(false);
static CudaInitCoordinator g_init_coordinator =
    CUDA_INIT_COORDINATOR_INITIALIZER;
/* Device attributes describe the selected physical GPU. Publish them once,
 * independently of the Vulkan context that is recreated on CUDA reset. */
static struct {
    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkPhysicalDeviceIDProperties identity;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci;
    int pci_available;
    uint32_t sm_count;
    size_t max_allocation;
    bool sparse_vmm;
} g_device;
static CudaVkContext *g_vk_context;
static CUcontext g_explicit_context;
static CUcontext g_primary_context;
static bool g_runtime_primary_retained;
static unsigned int g_primary_context_flags;
/* Per-thread current-context stacks and PTDS serials live in
 * context_thread_state.c. It stores monotonic context handle tokens rather
 * than CUcontext object pointers so invalidation cannot leave dangling TLS. */
static CUmodule g_modules;
static CUfunction g_functions;
static struct CudaAllocation *g_allocations;
static size_t g_pending_frees;
static uint64_t g_graph_used, g_graph_used_high;
static uint64_t g_graph_reserved, g_graph_reserved_high;
static CUmemoryPool g_pools;
static struct CUmemoryPool_st g_default_pool = {
    .limit = UINT64_MAX,
    .reuse_follow_events = 1,
    .reuse_opportunistic = 1,
    .reuse_internal_dependencies = 1
};
static CUmemoryPool g_current_pool;
static struct CudaHostAllocation *g_host_allocations;
static CUstream g_streams;
static CUevent g_events;
static uintptr_t g_next_handle_token = (uintptr_t)0x10000u;
static atomic_ullong g_next_stream_id = ATOMIC_VAR_INIT(1);
static atomic_uint g_next_kernel_trace_correlation_id = ATOMIC_VAR_INIT(1);

static CUresult context_thread_state_result(int result);
static bool context_is_live(CUcontext context);

static CUresult allocate_stream_id(unsigned long long *stream_id)
{
    return nvk_stream_id_allocate(&g_next_stream_id, stream_id)
               ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}

static CUresult get_special_stream_id(CUstream stream, CUcontext context,
                                      unsigned long long *stream_id)
{
    if (!context_is_live(context))
        return CUDA_ERROR_INVALID_CONTEXT;

    if (stream == CU_STREAM_PER_THREAD) {
        uint64_t context_stream_id = 0;
        int status = cuda_thread_context_ptds_get_stream_id(
            (uintptr_t)context->handle, &context_stream_id);
        if (status != CUDA_THREAD_STATE_SUCCESS)
            return context_thread_state_result(status);
        if (!context_stream_id) {
            unsigned long long allocated = 0;
            if (!nvk_stream_id_allocate(&g_next_stream_id, &allocated))
                return CUDA_ERROR_OUT_OF_MEMORY;
            status = cuda_thread_context_ptds_set_stream_id(
                (uintptr_t)context->handle, allocated, &context_stream_id);
            if (status != CUDA_THREAD_STATE_SUCCESS)
                return context_thread_state_result(status);
        }
        *stream_id = context_stream_id;
        return CUDA_SUCCESS;
    }

    return nvk_stream_id_get_cached(&g_next_stream_id,
                                    &context->legacy_stream_id, stream_id)
               ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}

static CUresult stream_get_last_submission(CUstream stream,
                                           CUcontext context,
                                           uint64_t *serial);
static uint64_t record_stream_operation(CUcontext context,
                                       CUstream handle,
                                       uint64_t dependency);
static CUresult reap_memory_pools(CUmemoryPool trim_pool, uint64_t keep,
                                 bool apply_threshold, uint64_t *completed);
static CUresult create_vulkan_context(void);
static CUresult release_inactive_primary_context(void);
static CUresult destroy_context_resources(CUcontext context,
                                           CUcontext replacement,
                                           bool preserve_async_allocations);
static void unload_context_modules(CUcontext context);
static bool host_allocation_context_matches(
    const struct CudaHostAllocation *allocation, CUcontext context);
static bool context_stack_contains(CUcontext context);

static CUresult context_thread_state_result(int result)
{
    switch (result) {
    case CUDA_THREAD_STATE_SUCCESS:
        return CUDA_SUCCESS;
    case CUDA_THREAD_STATE_OUT_OF_MEMORY:
        return CUDA_ERROR_OUT_OF_MEMORY;
    default:
        return CUDA_ERROR_UNKNOWN;
    }
}

static bool primary_has_live_pool_allocations(CUcontext context)
{
    for (struct CudaAllocation *allocation = g_allocations;
         allocation; allocation = allocation->next) {
        if (allocation->context == context && allocation->pool &&
            allocation->live && !allocation->graph_owner)
            return true;
    }
    return false;
}

static bool valid_context_flags(unsigned int flags)
{
    const unsigned int supported = CU_CTX_SCHED_MASK | CU_CTX_MAP_HOST |
                                   CU_CTX_LMEM_RESIZE_TO_MAX |
                                   CU_CTX_SYNC_MEMOPS;
    const unsigned int schedule = flags & CU_CTX_SCHED_MASK;
    if ((flags & ~supported) != 0)
        return false;
    return schedule == CU_CTX_SCHED_AUTO || schedule == CU_CTX_SCHED_SPIN ||
           schedule == CU_CTX_SCHED_YIELD ||
           schedule == CU_CTX_SCHED_BLOCKING_SYNC;
}

static int configured_wait_mode(void)
{
    const char *value = getenv("NVK_CUDA_WAIT_MODE");
    if (!value || !*value)
        return 0;
    if (strcmp(value, "spin") == 0)
        return CUDA_VK_WAIT_SPIN;
    if (strcmp(value, "yield") == 0)
        return CUDA_VK_WAIT_YIELD;
    if (strcmp(value, "blocking") == 0)
        return CUDA_VK_WAIT_BLOCKING;
    return 0;
}

static int context_wait_mode(CUcontext context)
{
    int configured = configured_wait_mode();
    if (configured)
        return configured;
    switch (context->flags & CU_CTX_SCHED_MASK) {
    case CU_CTX_SCHED_SPIN:
        return CUDA_VK_WAIT_SPIN;
    case CU_CTX_SCHED_YIELD:
        return CUDA_VK_WAIT_YIELD;
    case CU_CTX_SCHED_BLOCKING_SYNC:
        return CUDA_VK_WAIT_BLOCKING;
    default: {
        unsigned int active_contexts = 0;
        if (g_primary_context && g_primary_context->live &&
            (g_primary_context->primary_retain_count != 0 ||
             context_stack_contains(g_primary_context)))
            active_contexts++;
        if (g_explicit_context && g_explicit_context->live &&
            context_stack_contains(g_explicit_context))
            active_contexts++;
        long logical_processors = sysconf(_SC_NPROCESSORS_ONLN);
        if (logical_processors < 1)
            logical_processors = 1;
        return active_contexts > (unsigned long)logical_processors
                   ? CUDA_VK_WAIT_YIELD : CUDA_VK_WAIT_SPIN;
    }
    }
}

static bool context_is_live(CUcontext context)
{
    return context && context->live &&
           (context == g_explicit_context || context == g_primary_context);
}

static CUcontext find_context_by_handle(CUcontext handle)
{
    if (!handle)
        return NULL;
    if (g_explicit_context && g_explicit_context->live &&
        g_explicit_context->handle == handle)
        return g_explicit_context;
    if (g_primary_context && g_primary_context->live &&
        g_primary_context->handle == handle)
        return g_primary_context;
    return NULL;
}

void *nvk_cuda_handle_token(void)
{
    if (g_next_handle_token == UINTPTR_MAX)
        return NULL;
    uintptr_t token = g_next_handle_token++;
    return (void *)token;
}

static CUstream find_live_stream(CUstream candidate)
{
    for (CUstream stream = g_streams; stream; stream = stream->next)
        if (stream->handle == candidate)
            return stream;
    return NULL;
}

static CUevent find_live_event(CUevent candidate)
{
    for (CUevent event = g_events; event; event = event->next)
        if (event->handle == candidate)
            return event;
    return NULL;
}

static CUresult validate_stream_for_context(CUstream candidate, CUcontext context)
{
    if (!candidate || candidate == CU_STREAM_LEGACY ||
        candidate == CU_STREAM_PER_THREAD)
        return context_is_live(context) ? CUDA_SUCCESS
                                        : CUDA_ERROR_INVALID_CONTEXT;
    CUstream stream = find_live_stream(candidate);
    if (!stream)
        return CUDA_ERROR_INVALID_HANDLE;
    return stream->context == context ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

static CUresult validate_event_for_context(CUevent candidate, CUcontext context,
                                           CUevent *event_out)
{
    CUevent event = find_live_event(candidate);
    if (!event)
        return CUDA_ERROR_INVALID_HANDLE;
    if (event->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (event_out)
        *event_out = event;
    return CUDA_SUCCESS;
}

static CUresult validate_wait_event(CUevent candidate, CUcontext context, CUevent *out)
{
    CUevent event = find_live_event(candidate);
    if (!event)
        return CUDA_ERROR_INVALID_HANDLE;
    /* The primary and explicit contexts share submission serials on the
     * device queue. A wait can consume an event from either context. */
    if (event->context->vk != context->vk)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (out)
        *out = event;
    return CUDA_SUCCESS;
}

static CUresult query_submission(CUcontext context, uint64_t serial)
{
    char error[512] = {0};
    uint64_t completed = 0;
    if (serial == 0)
        return CUDA_SUCCESS;
    if (cuda_vk_completed_serial(context->vk, &completed, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: GPU completion query failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    nvk_graph_reap_user_object_leases(context->handle, completed);
    return completed >= serial ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

static CUresult wait_for_submission(CUcontext context, uint64_t serial)
{
    char error[512] = {0};
    if (serial == 0)
        return CUDA_SUCCESS;
    if (cuda_vk_wait_serial(context->vk, serial, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: GPU completion wait failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    nvk_graph_reap_user_object_leases(context->handle, serial);
    return CUDA_SUCCESS;
}

/* Explicit synchronization waits on a snapshot of the queue. Its pinned
 * backend fence stays valid even if another thread reaps work or resets the
 * context while the Driver state mutex is released. */
static CUresult wait_for_gpu(CUcontext context, uint64_t serial, int wait_mode)
{
    CUcontext handle = context->handle;
    CudaVkWaitTicket *ticket = NULL;
    char error[512] = {0};
    int result = cuda_vk_wait_ticket_prepare(context->vk, serial, wait_mode,
                                             &ticket, error, sizeof(error));
    if (result == 0 && ticket) {
        unsigned int depth = nvk_cuda_driver_state_suspend();
        (void)cuda_vk_wait_ticket_wait(ticket, error, sizeof(error));
        nvk_cuda_driver_state_resume(depth);
        result = cuda_vk_wait_ticket_finish(&ticket, error, sizeof(error));
    }
    if (result != 0) {
        fprintf(stderr, "cuda_subset: GPU completion wait failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    if (!find_context_by_handle(handle))
        return CUDA_ERROR_INVALID_CONTEXT;
    nvk_graph_reap_user_object_leases(handle, serial);
    return CUDA_SUCCESS;
}

static CUresult require_initialized(void)
{
    if (!atomic_load_explicit(&g_initialized, memory_order_acquire))
        return CUDA_ERROR_NOT_INITIALIZED;
    return CUDA_SUCCESS;
}

void nvk_graph_reap_completed_user_objects(CUcontext handle)
{
    if (require_initialized() != CUDA_SUCCESS)
        return;
    CUcontext context = find_context_by_handle(handle);
    if (!context)
        return;
    uint64_t completed = 0;
    if (cuda_vk_completed_serial(context->vk, &completed, NULL, 0) == 0)
        nvk_graph_reap_user_object_leases(handle, completed);
}

struct ElfSectionView {
    const uint8_t *bytes;
    size_t size;
    uint32_t type;
    uint32_t info;
};

static uint16_t read_u16_le(const uint8_t *bytes)
{
    return (uint16_t)bytes[0] | (uint16_t)((uint16_t)bytes[1] << 8);
}

static uint64_t read_u64_le(const uint8_t *bytes)
{
    uint64_t value = 0;
    for (unsigned int index = 0; index < 8; ++index)
        value |= (uint64_t)bytes[index] << (index * 8);
    return value;
}

static uint32_t read_u32_le(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] |
           ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) |
           ((uint32_t)bytes[3] << 24);
}

static bool valid_cubin_elf(const uint8_t *image, size_t image_size)
{
    if (!nvk_cubin_elf_has_native_target(image, image_size))
        return false;

    const uint64_t section_table_offset = read_u64_le(image + 0x28);
    const uint16_t section_entry_size = read_u16_le(image + 0x3a);
    const uint16_t section_count = read_u16_le(image + 0x3c);
    const uint16_t string_table_index = read_u16_le(image + 0x3e);
    if (section_entry_size < 0x40 || section_count == 0 ||
        string_table_index >= section_count || section_table_offset > image_size ||
        (uint64_t)section_entry_size * section_count > image_size - section_table_offset)
        return false;

    const uint8_t *string_table_header = image + section_table_offset +
                                         (uint64_t)section_entry_size * string_table_index;
    const uint32_t string_table_type = read_u32_le(string_table_header + 0x04);
    const uint64_t string_table_offset = read_u64_le(string_table_header + 0x18);
    const uint64_t string_table_size = read_u64_le(string_table_header + 0x20);
    if (string_table_type != 3 || string_table_size == 0 ||
        string_table_offset > image_size || string_table_size > image_size - string_table_offset)
        return false;

    const char *strings = (const char *)image + string_table_offset;
    for (uint16_t index = 0; index < section_count; ++index) {
        const uint8_t *header = image + section_table_offset +
                                (uint64_t)section_entry_size * index;
        const uint32_t name_offset = read_u32_le(header);
        const uint32_t type = read_u32_le(header + 0x04);
        const uint64_t offset = read_u64_le(header + 0x18);
        const uint64_t size = read_u64_le(header + 0x20);
        if (name_offset >= string_table_size ||
            !memchr(strings + name_offset, '\0', (size_t)(string_table_size - name_offset)))
            return false;
        if (type != 8 &&
            (offset > image_size || size > image_size - offset))
            return false;
    }
    return true;
}

static CUcontext context_stack_top(void)
{
    uintptr_t token = 0;
    if (cuda_thread_context_stack_top(&token) != CUDA_THREAD_STATE_SUCCESS ||
        token == 0)
        return NULL;
    return find_context_by_handle((CUcontext)token);
}

/* Current-context handles are opaque tokens. A nonzero token that no longer
 * resolves through the live-context registry is a destroyed context still
 * bound on this host thread; never dereference the token itself. */
static CUresult context_stack_binding(CUcontext *context, bool *has_binding)
{
    if (!context || !has_binding)
        return CUDA_ERROR_INVALID_VALUE;
    uintptr_t token = 0;
    CUresult result = context_thread_state_result(
        cuda_thread_context_stack_top(&token));
    if (result != CUDA_SUCCESS)
        return result;
    *context = NULL;
    *has_binding = false;
    if (token == 0)
        return CUDA_SUCCESS;

    CUcontext active = find_context_by_handle((CUcontext)token);
    if (!context_is_live(active))
        return CUDA_ERROR_CONTEXT_IS_DESTROYED;
    *context = active;
    *has_binding = true;
    return CUDA_SUCCESS;
}

static CUresult current_context(CUcontext *context)
{
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    CUcontext active = NULL;
    bool has_binding = false;
    CUresult result = context_stack_binding(&active, &has_binding);
    if (result != CUDA_SUCCESS)
        return result;
    if (!has_binding)
        return CUDA_ERROR_INVALID_CONTEXT;
    cuda_vk_context_set_wait_mode(active->vk, context_wait_mode(active));
    if (context)
        *context = active;
    return CUDA_SUCCESS;
}

static bool context_stack_contains(CUcontext context)
{
    if (!context)
        return false;
    size_t references = 0;
    int status = cuda_thread_context_stack_references(
        (uintptr_t)context->handle, &references);
    /* A registry lock failure must never be mistaken for a context that is
     * unused; retaining it is the conservative result. */
    return status != CUDA_THREAD_STATE_SUCCESS || references != 0;
}

static void invalidate_context_in_thread_states(CUcontext context)
{
    if (context &&
        cuda_thread_context_invalidate((uintptr_t)context->handle) !=
            CUDA_THREAD_STATE_SUCCESS) {
        /* Stacks contain only opaque tokens, so failed cleanup cannot leave a
         * dangling CUcontext object pointer. */
        fprintf(stderr, "cuda_subset: could not invalidate context TLS token\n");
    }
}

static void retire_destroyed_explicit_context_from_thread_states(
    CUcontext context)
{
    if (!context)
        return;
    const uintptr_t token = (uintptr_t)context->handle;
    if (cuda_thread_context_ptds_invalidate(token) !=
        CUDA_THREAD_STATE_SUCCESS) {
        fprintf(stderr,
                "cuda_subset: could not invalidate destroyed-context PTDS state\n");
    }
    bool popped = false;
    if (cuda_thread_context_stack_pop_if_top(token, &popped) !=
        CUDA_THREAD_STATE_SUCCESS) {
        fprintf(stderr,
                "cuda_subset: could not pop destroyed current context token\n");
    }
}

static CUresult ensure_vulkan_context(void)
{
    if (!atomic_load_explicit(&g_initialized, memory_order_acquire))
        return CUDA_ERROR_NOT_INITIALIZED;
    return create_vulkan_context();
}

static CUresult create_vulkan_context(void)
{
    char error[512] = {0};

    if (g_vk_context)
        return CUDA_SUCCESS;

    if (cuda_vk_context_create(&g_vk_context, NULL, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: NVK context creation failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        g_vk_context = NULL;
        return CUDA_ERROR_NO_DEVICE;
    }
    return CUDA_SUCCESS;
}

static bool valid_device(CUdevice device)
{
    return device == 0;
}

static bool add_size_is_in_bounds(uint64_t offset, uint64_t length, uint64_t capacity)
{
    return offset <= capacity && length <= capacity - offset;
}

static int find_elf_section(const uint8_t *image,
                            size_t image_size,
                            const char *wanted_name,
                            struct ElfSectionView *section)
{
    uint64_t section_table_offset;
    uint16_t section_entry_size;
    uint16_t section_count;
    uint16_t string_table_index;
    uint64_t string_table_offset;
    uint64_t string_table_size;

    if (!valid_cubin_elf(image, image_size))
        return 0;

    section_table_offset = read_u64_le(image + 0x28);
    section_entry_size = read_u16_le(image + 0x3a);
    section_count = read_u16_le(image + 0x3c);
    string_table_index = read_u16_le(image + 0x3e);

    if (section_entry_size < 0x40 || section_count == 0 ||
        string_table_index >= section_count ||
        section_table_offset > image_size ||
        (uint64_t)section_entry_size * section_count > image_size - section_table_offset)
        return 0;

    const uint8_t *string_table_header = image + section_table_offset +
                                         (uint64_t)section_entry_size * string_table_index;
    string_table_offset = read_u64_le(string_table_header + 0x18);
    string_table_size = read_u64_le(string_table_header + 0x20);
    if (string_table_offset > image_size || string_table_size > image_size - string_table_offset)
        return 0;

    const char *strings = (const char *)image + string_table_offset;
    for (uint16_t index = 0; index < section_count; ++index) {
        const uint8_t *header = image + section_table_offset +
                                (uint64_t)section_entry_size * index;
        const uint32_t name_offset = read_u32_le(header);
        const uint32_t type = read_u32_le(header + 0x04);
        const uint64_t offset = read_u64_le(header + 0x18);
        const uint64_t size = read_u64_le(header + 0x20);
        if (name_offset >= string_table_size ||
            (type != 8 &&
             (offset > image_size || size > image_size - offset)))
            continue;

        const char *name = strings + name_offset;
        const size_t name_room = (size_t)(string_table_size - name_offset);
        const char *end = memchr(name, '\0', name_room);
        if (!end)
            continue;
        const size_t name_size = (size_t)(end - name);
        if (strlen(wanted_name) != name_size || memcmp(name, wanted_name, name_size) != 0)
            continue;

        section->bytes = type == 8 ? NULL : image + offset;
        section->size = (size_t)size;
        section->type = type;
        section->info = read_u32_le(header + 0x2c);
        return 1;
    }
    return 0;
}

/* CUDA's kernelParams form is a pointer array, but Vulkan's NVX launch also
 * needs the array length. NVIDIA stores that count as EIATTR_KPARAM_INFO
 * records in each cubin function's .nv.info.<name> section. */
static CUresult read_kernel_parameters(const uint8_t *image,
                                       size_t image_size,
                                       const char *name,
                                       struct CudaKernelParameter *parameters,
                                       uint32_t *parameter_count)
{
    char section_name[512];
    struct ElfSectionView section = {0};
    bool seen_ordinals[CUDA_KERNEL_MAX_PARAMETERS] = {false};
    uint32_t count = 0;

    if (!parameters || !parameter_count ||
        strlen(name) > sizeof(section_name) - sizeof(".nv.info."))
        return CUDA_ERROR_INVALID_VALUE;
    memset(parameters, 0,
           CUDA_KERNEL_MAX_PARAMETERS * sizeof(parameters[0]));
    snprintf(section_name, sizeof(section_name), ".text.%s", name);
    if (!find_elf_section(image, image_size, section_name, &section))
        return CUDA_ERROR_NOT_FOUND;

    snprintf(section_name, sizeof(section_name), ".nv.info.%s", name);
    if (!find_elf_section(image, image_size, section_name, &section))
        return CUDA_ERROR_INVALID_IMAGE;

    size_t offset = 0;
    while (offset + 4 <= section.size) {
        const uint8_t format = section.bytes[offset];
        const uint8_t attribute = section.bytes[offset + 1];
        const uint16_t payload_size = read_u16_le(section.bytes + offset + 2);
        offset += 4;

        if (format == 0x04) {
            if (payload_size > section.size - offset)
                return CUDA_ERROR_INVALID_IMAGE;
            if (attribute == 0x17) {
                if (payload_size != 12 || count == CUDA_KERNEL_MAX_PARAMETERS)
                    return CUDA_ERROR_INVALID_IMAGE;
                const uint16_t ordinal = read_u16_le(section.bytes + offset + 4);
                const uint16_t parameter_offset = read_u16_le(section.bytes + offset + 6);
                const uint32_t flags = read_u32_le(section.bytes + offset + 8);
                /* EIATTR_KPARAM_INFO records the byte count in bits 18..31. */
                const uint32_t size_bytes = (flags >> 18) & 0x3fffu;
                if (ordinal >= CUDA_KERNEL_MAX_PARAMETERS || seen_ordinals[ordinal])
                    return CUDA_ERROR_INVALID_IMAGE;
                seen_ordinals[ordinal] = true;
                parameters[ordinal].offset = parameter_offset;
                /* The current Driver launch path needs only the ordinal count.
                 * Preserve that path when the exact legacy argument size cannot
                 * be decoded; cudaLaunch rejects unknown sizes explicitly. */
                if (size_bytes != 0 &&
                    (uint32_t)parameter_offset + size_bytes <= UINT16_MAX + 1u)
                    parameters[ordinal].size = size_bytes;
                ++count;
            }
            offset += payload_size;
        } else if (format == 0x01 || format == 0x02 || format == 0x03) {
            /* NVAL, BVAL, and HVAL carry their value in the header. */
            continue;
        } else {
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }

    if (offset != section.size)
        return CUDA_ERROR_INVALID_IMAGE;
    for (uint32_t ordinal = 0; ordinal < count; ++ordinal)
        if (!seen_ordinals[ordinal])
            return CUDA_ERROR_INVALID_IMAGE;
    for (uint32_t left = 0; left < count; ++left) {
        const uint64_t left_end = (uint64_t)parameters[left].offset + parameters[left].size;
        for (uint32_t right = left + 1; right < count; ++right) {
            if (parameters[left].offset == parameters[right].offset)
                return CUDA_ERROR_INVALID_IMAGE;
            if (parameters[left].size == 0 || parameters[right].size == 0)
                continue;
            const uint64_t right_end = (uint64_t)parameters[right].offset + parameters[right].size;
            if (parameters[left].offset < right_end && parameters[right].offset < left_end)
                return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    *parameter_count = count;
    return CUDA_SUCCESS;
}

struct CudaFunctionMetadata {
    bool register_count_known;
    uint32_t register_count;
    bool frame_size_known;
    uint32_t frame_size;
    bool minimum_stack_known;
    uint32_t minimum_stack_size;
    bool maximum_stack_known;
    uint32_t maximum_stack_size;
};

static CUresult read_function_metadata(const uint8_t *image,
                                       size_t image_size,
                                       uint32_t symbol_index,
                                       struct CudaFunctionMetadata *metadata)
{
    struct ElfSectionView info = {0};

    if (!metadata || symbol_index == 0)
        return CUDA_ERROR_INVALID_VALUE;
    memset(metadata, 0, sizeof(*metadata));
    if (!find_elf_section(image, image_size, ".nv.info", &info) ||
        info.type != 0x70000000u || !info.bytes)
        return CUDA_ERROR_NOT_SUPPORTED;

    size_t offset = 0;
    while (offset + 4 <= info.size) {
        const uint8_t format = info.bytes[offset];
        const uint8_t attribute = info.bytes[offset + 1];
        const uint16_t payload_size = read_u16_le(info.bytes + offset + 2);
        offset += 4;

        if (format == 0x04) {
            if (payload_size > info.size - offset)
                return CUDA_ERROR_INVALID_IMAGE;
            if (attribute == 0x2f || attribute == 0x11 ||
                attribute == 0x12 || attribute == 0x23) {
                if (payload_size != 8)
                    return CUDA_ERROR_INVALID_IMAGE;
                const uint32_t record_symbol = read_u32_le(info.bytes + offset);
                const uint32_t record_value = read_u32_le(info.bytes + offset + 4);
                if (record_symbol == symbol_index) {
                    bool *known = NULL;
                    uint32_t *value = NULL;
                    if (attribute == 0x2f) {
                        known = &metadata->register_count_known;
                        value = &metadata->register_count;
                    } else if (attribute == 0x11) {
                        known = &metadata->frame_size_known;
                        value = &metadata->frame_size;
                    } else if (attribute == 0x12) {
                        known = &metadata->minimum_stack_known;
                        value = &metadata->minimum_stack_size;
                    } else {
                        known = &metadata->maximum_stack_known;
                        value = &metadata->maximum_stack_size;
                    }
                    if (*known && *value != record_value)
                        return CUDA_ERROR_INVALID_IMAGE;
                    *known = true;
                    *value = record_value;
                }
            }
            offset += payload_size;
        } else if (format == 0x01 || format == 0x02 || format == 0x03) {
            /* NVAL, BVAL, and HVAL store their value in the four-byte header. */
            continue;
        } else {
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    if (offset != info.size)
        return CUDA_ERROR_INVALID_IMAGE;
    return CUDA_SUCCESS;
}

static CUresult read_kernel_register_count(const uint8_t *image,
                                           size_t image_size,
                                           const struct ElfSectionView *text,
                                           int *register_count,
                                           bool *frame_size_known,
                                           uint32_t *frame_size,
                                           bool *minimum_stack_known,
                                           uint32_t *minimum_stack_size,
                                           bool *maximum_stack_known,
                                           uint32_t *maximum_stack_size)
{
    struct CudaFunctionMetadata metadata;
    if (!text || !register_count || !frame_size_known || !frame_size ||
        !minimum_stack_known || !minimum_stack_size || !maximum_stack_known ||
        !maximum_stack_size || text->type != 1 || !text->bytes ||
        text->size == 0)
        return CUDA_ERROR_INVALID_IMAGE;

    const uint32_t symbol_index = text->info & 0x00ffffffu;
    if (symbol_index == 0)
        return CUDA_ERROR_INVALID_IMAGE;
    CUresult result = read_function_metadata(image, image_size, symbol_index,
                                             &metadata);
    if (result != CUDA_SUCCESS)
        return result;
    if (!metadata.register_count_known)
        return CUDA_ERROR_NOT_SUPPORTED;
    /* EIATTR_REGCOUNT is keyed by ELF symbol index and is the authoritative
     * count. This vendor cubin has a different high byte in .text.sh_info
     * (26) than EIATTR_REGCOUNT (44); comparing the two rejects valid code. */
    if (metadata.register_count > INT_MAX)
        return CUDA_ERROR_INVALID_IMAGE;

    *register_count = (int)metadata.register_count;
    *frame_size_known = metadata.frame_size_known;
    *frame_size = metadata.frame_size;
    *minimum_stack_known = metadata.minimum_stack_known;
    *minimum_stack_size = metadata.minimum_stack_size;
    *maximum_stack_known = metadata.maximum_stack_known;
    *maximum_stack_size = metadata.maximum_stack_size;
    return CUDA_SUCCESS;
}

struct CudaDirectCallSet {
    bool callgraph_present;
    bool has_unrelocated_targets;
    uint32_t *symbols;
    size_t count;
};

static void free_direct_call_set(struct CudaDirectCallSet *calls)
{
    if (!calls)
        return;
    free(calls->symbols);
    memset(calls, 0, sizeof(*calls));
}

static CUresult append_unique_call_target(struct CudaDirectCallSet *calls,
                                          uint32_t symbol_index)
{
    for (size_t index = 0; index < calls->count; ++index)
        if (calls->symbols[index] == symbol_index)
            return CUDA_SUCCESS;
    if (calls->count >= SIZE_MAX / sizeof(*calls->symbols))
        return CUDA_ERROR_OUT_OF_MEMORY;
    uint32_t *symbols = realloc(calls->symbols,
                                (calls->count + 1) * sizeof(*symbols));
    if (!symbols)
        return CUDA_ERROR_OUT_OF_MEMORY;
    calls->symbols = symbols;
    calls->symbols[calls->count++] = symbol_index;
    return CUDA_SUCCESS;
}

static bool call_set_contains(const struct CudaDirectCallSet *calls,
                              uint32_t symbol_index)
{
    for (size_t index = 0; index < calls->count; ++index)
        if (calls->symbols[index] == symbol_index)
            return true;
    return false;
}

static CUresult read_call_relocation_section(
    const struct ElfSectionView *section,
    struct CudaDirectCallSet *calls)
{
    size_t entry_size;
    if (!section || !calls)
        return CUDA_ERROR_INVALID_VALUE;
    if (section->type == 9)
        entry_size = 16;
    else if (section->type == 4)
        entry_size = 24;
    else
        return CUDA_ERROR_NOT_SUPPORTED;
    if ((section->size && !section->bytes) ||
        section->size % entry_size != 0)
        return CUDA_ERROR_INVALID_IMAGE;

    for (size_t offset = 0; offset < section->size; offset += entry_size) {
        const uint64_t relocation_info =
            read_u64_le(section->bytes + offset + 8);
        const uint32_t relocation_type = (uint32_t)relocation_info;
        /* Type 75 can patch a control-flow target. This stack calculator
         * currently identifies explicit direct callees from type 58 only. */
        if (relocation_type == 75u)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (relocation_type != 58u)
            continue;
        const uint32_t target_symbol = (uint32_t)(relocation_info >> 32);
        if (target_symbol == 0)
            return CUDA_ERROR_NOT_SUPPORTED;
        CUresult result = append_unique_call_target(calls, target_symbol);
        if (result != CUDA_SUCCESS)
            return result;
    }
    return CUDA_SUCCESS;
}

static CUresult read_direct_call_set(const uint8_t *image,
                                     size_t image_size,
                                     const char *name,
                                     uint32_t caller_symbol,
                                     struct CudaDirectCallSet *calls)
{
    char section_name[512];
    struct ElfSectionView section = {0};
    struct CudaDirectCallSet graph_calls = {0};
    struct CudaDirectCallSet relocation_calls = {0};
    CUresult result = CUDA_SUCCESS;

    if (!name || !calls || caller_symbol == 0 ||
        strlen(name) > sizeof(section_name) - sizeof(".rela.text."))
        return CUDA_ERROR_INVALID_VALUE;
    memset(calls, 0, sizeof(*calls));

    if (find_elf_section(image, image_size, ".nv.callgraph", &section)) {
        graph_calls.callgraph_present = true;
        if (section.type != 0x70000001u ||
            (section.size && !section.bytes) || section.size % 8u != 0) {
            result = CUDA_ERROR_INVALID_IMAGE;
            goto done;
        }
        for (size_t offset = 0; offset < section.size; offset += 8u) {
            const uint32_t caller = read_u32_le(section.bytes + offset);
            const uint32_t callee = read_u32_le(section.bytes + offset + 4);
            if (caller != caller_symbol)
                continue;
            /* Null and reserved callgraph targets do not identify a bounded
             * direct callee, so stack use remains unknown. */
            if (callee == 0 || callee >= 0xfffffffcu) {
                result = CUDA_ERROR_NOT_SUPPORTED;
                goto done;
            }
            result = append_unique_call_target(&graph_calls, callee);
            if (result != CUDA_SUCCESS)
                goto done;
        }
    }

    const char *prefixes[] = {".rel.text.", ".rela.text."};
    for (size_t index = 0; index < sizeof(prefixes) / sizeof(prefixes[0]);
         ++index) {
        int length = snprintf(section_name, sizeof(section_name), "%s%s",
                              prefixes[index], name);
        if (length < 0 || (size_t)length >= sizeof(section_name)) {
            result = CUDA_ERROR_INVALID_VALUE;
            goto done;
        }
        memset(&section, 0, sizeof(section));
        if (!find_elf_section(image, image_size, section_name, &section))
            continue;
        result = read_call_relocation_section(&section, &relocation_calls);
        if (result != CUDA_SUCCESS)
            goto done;
    }

    if (relocation_calls.count && !graph_calls.callgraph_present) {
        result = CUDA_ERROR_NOT_SUPPORTED;
        goto done;
    }
    for (size_t index = 0; index < relocation_calls.count; ++index) {
        if (!call_set_contains(&graph_calls, relocation_calls.symbols[index])) {
            result = CUDA_ERROR_NOT_SUPPORTED;
            goto done;
        }
    }

    graph_calls.has_unrelocated_targets = graph_calls.count > relocation_calls.count;
    *calls = graph_calls;
    memset(&graph_calls, 0, sizeof(graph_calls));

done:
    free_direct_call_set(&graph_calls);
    free_direct_call_set(&relocation_calls);
    return result;
}

static CUresult find_text_function_by_symbol(const uint8_t *image,
                                             size_t image_size,
                                             uint32_t symbol_index,
                                             char *name,
                                             size_t name_capacity,
                                             struct ElfSectionView *text)
{
    static const char prefix[] = ".text.";
    if (!name || !name_capacity || !text || symbol_index == 0 ||
        !valid_cubin_elf(image, image_size))
        return CUDA_ERROR_INVALID_IMAGE;
    name[0] = '\0';

    const uint64_t table_offset = read_u64_le(image + 0x28);
    const uint16_t entry_size = read_u16_le(image + 0x3a);
    const uint16_t section_count = read_u16_le(image + 0x3c);
    const uint16_t strings_index = read_u16_le(image + 0x3e);
    const uint8_t *strings_header = image + table_offset +
                                    (uint64_t)entry_size * strings_index;
    const uint64_t strings_offset = read_u64_le(strings_header + 0x18);
    const uint64_t strings_size = read_u64_le(strings_header + 0x20);
    const char *strings = (const char *)image + strings_offset;
    bool found = false;

    for (uint16_t index = 0; index < section_count; ++index) {
        const uint8_t *header = image + table_offset +
                                (uint64_t)entry_size * index;
        const uint32_t name_offset = read_u32_le(header);
        const uint32_t type = read_u32_le(header + 0x04);
        const uint64_t offset = read_u64_le(header + 0x18);
        const uint64_t size = read_u64_le(header + 0x20);
        const uint32_t info = read_u32_le(header + 0x2c);
        if (name_offset >= strings_size ||
            (info & 0x00ffffffu) != symbol_index || type != 1 ||
            (offset > image_size || size > image_size - offset))
            continue;
        const char *section_name = strings + name_offset;
        const size_t remaining = (size_t)(strings_size - name_offset);
        const char *end = memchr(section_name, '\0', remaining);
        if (!end)
            return CUDA_ERROR_INVALID_IMAGE;
        const size_t section_name_length = (size_t)(end - section_name);
        if (section_name_length <= sizeof(prefix) - 1 ||
            memcmp(section_name, prefix, sizeof(prefix) - 1) != 0)
            continue;
        if (found)
            return CUDA_ERROR_INVALID_IMAGE;
        const char *suffix = section_name + sizeof(prefix) - 1;
        const size_t suffix_length = section_name_length -
                                     (sizeof(prefix) - 1);
        if (suffix_length == 0 || suffix_length >= name_capacity)
            return CUDA_ERROR_NOT_SUPPORTED;
        memcpy(name, suffix, suffix_length);
        name[suffix_length] = '\0';
        text->bytes = image + offset;
        text->size = (size_t)size;
        text->type = type;
        text->info = info;
        found = true;
    }
    return found ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
}

static CUresult read_kernel_local_size(const uint8_t *image,
                                       size_t image_size,
                                       const char *name,
                                       bool frame_size_known,
                                       uint32_t frame_size,
                                       bool minimum_stack_known,
                                       uint32_t minimum_stack_size,
                                       bool maximum_stack_known,
                                       uint32_t maximum_stack_size,
                                       uint32_t symbol_index,
                                       int *local_size)
{
    char section_name[512];
    struct ElfSectionView section = {0};
    struct CudaDirectCallSet direct_calls = {0};
    uint64_t stack_bytes = 0;
    CUresult result;

    if (!name || !local_size ||
        strlen(name) > sizeof(section_name) - sizeof(".nv.local."))
        return CUDA_ERROR_INVALID_VALUE;
    if (!frame_size_known || !minimum_stack_known)
        return CUDA_ERROR_NOT_SUPPORTED;

    result = read_direct_call_set(image, image_size, name, symbol_index,
                                  &direct_calls);
    if (result != CUDA_SUCCESS)
        return result;

    if (direct_calls.count == 0) {
        if (frame_size > minimum_stack_size ||
            (maximum_stack_known &&
             maximum_stack_size != minimum_stack_size)) {
            result = CUDA_ERROR_NOT_SUPPORTED;
            goto done;
        }
        stack_bytes = minimum_stack_size;
    } else {
        uint64_t maximum_callee_frame = 0;
        for (size_t index = 0; index < direct_calls.count; ++index) {
            char callee_name[512];
            struct ElfSectionView callee_text = {0};
            struct CudaFunctionMetadata callee_metadata;
            struct CudaDirectCallSet child_calls = {0};

            result = find_text_function_by_symbol(
                image, image_size, direct_calls.symbols[index],
                callee_name, sizeof(callee_name), &callee_text);
            if (result != CUDA_SUCCESS)
                goto done;
            result = read_function_metadata(image, image_size,
                                            direct_calls.symbols[index],
                                            &callee_metadata);
            if (result != CUDA_SUCCESS)
                goto done;
            if (!callee_metadata.frame_size_known) {
                result = CUDA_ERROR_NOT_SUPPORTED;
                goto done;
            }
            result = read_direct_call_set(image, image_size, callee_name,
                                          direct_calls.symbols[index],
                                          &child_calls);
            if (result != CUDA_SUCCESS) {
                free_direct_call_set(&child_calls);
                goto done;
            }
            /* This SDK proves only direct calls to leaf helpers. A child with
             * outgoing calls could be recursive or require deeper metadata. */
            if (child_calls.count != 0 ||
                (callee_metadata.minimum_stack_known &&
                 callee_metadata.minimum_stack_size !=
                     callee_metadata.frame_size) ||
                (callee_metadata.maximum_stack_known &&
                 callee_metadata.maximum_stack_size !=
                     callee_metadata.frame_size)) {
                free_direct_call_set(&child_calls);
                result = CUDA_ERROR_NOT_SUPPORTED;
                goto done;
            }
            free_direct_call_set(&child_calls);
            if (callee_metadata.frame_size > maximum_callee_frame)
                maximum_callee_frame = callee_metadata.frame_size;
        }

        /* nvJitLink may retain extra zero-frame leaf targets in .nv.callgraph
         * (e.g. the sm_70 warp shuffle helper) after resolving call sites.
         * A subset of these edges has the same stack footprint only when all
         * candidate leaves require zero bytes. */
        if (direct_calls.has_unrelocated_targets && maximum_callee_frame != 0) {
            result = CUDA_ERROR_NOT_SUPPORTED;
            goto done;
        }
        stack_bytes = (uint64_t)frame_size + maximum_callee_frame;
        if (stack_bytes != minimum_stack_size ||
            (maximum_stack_known && maximum_stack_size != stack_bytes)) {
            result = CUDA_ERROR_NOT_SUPPORTED;
            goto done;
        }
    }

    snprintf(section_name, sizeof(section_name), ".nv.local.%s", name);
    if (find_elf_section(image, image_size, section_name, &section)) {
        if ((section.type != 1 && section.type != 8) || section.size != 0) {
            result = CUDA_ERROR_NOT_SUPPORTED;
            goto done;
        }
    }
    if (stack_bytes > INT_MAX) {
        result = CUDA_ERROR_INVALID_IMAGE;
        goto done;
    }

    *local_size = (int)stack_bytes;
    result = CUDA_SUCCESS;

done:
    free_direct_call_set(&direct_calls);
    return result;
}

static CUresult read_function_constant_bytes(const uint8_t *image,
                                             size_t image_size,
                                             const char *function_name,
                                             int *constant_bytes)
{
    static const char section_prefix[] = ".nv.constant";
    const size_t prefix_size = sizeof(section_prefix) - 1;
    uint64_t section_table_offset;
    uint16_t section_entry_size;
    uint16_t section_count;
    uint16_t string_table_index;
    uint64_t string_table_offset;
    uint64_t total_bytes = 0;
    bool has_unattributed_constants = false;

    if (!function_name || !constant_bytes || !valid_cubin_elf(image, image_size))
        return CUDA_ERROR_INVALID_IMAGE;
    section_table_offset = read_u64_le(image + 0x28);
    section_entry_size = read_u16_le(image + 0x3a);
    section_count = read_u16_le(image + 0x3c);
    string_table_index = read_u16_le(image + 0x3e);
    const uint8_t *string_table_header = image + section_table_offset +
                                         (uint64_t)section_entry_size * string_table_index;
    string_table_offset = read_u64_le(string_table_header + 0x18);
    const char *strings = (const char *)image + string_table_offset;

    for (uint16_t index = 0; index < section_count; ++index) {
        const uint8_t *header = image + section_table_offset +
                                (uint64_t)section_entry_size * index;
        const uint32_t name_offset = read_u32_le(header);
        const uint32_t type = read_u32_le(header + 0x04);
        const uint64_t size = read_u64_le(header + 0x20);
        const char *name = strings + name_offset;
        if (strncmp(name, section_prefix, prefix_size) != 0)
            continue;

        const char *bank_text = name + prefix_size;
        if (*bank_text < '0' || *bank_text > '9') {
            has_unattributed_constants = true;
            continue;
        }
        while (*bank_text >= '0' && *bank_text <= '9')
            ++bank_text;
        if (*bank_text == '\0') {
            if (size != 0)
                has_unattributed_constants = true;
            continue;
        }
        if (*bank_text != '.')
            continue;
        ++bank_text;
        if (strcmp(bank_text, function_name) != 0)
            continue;
        if (type != 1)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (size > INT_MAX || total_bytes > (uint64_t)INT_MAX - size)
            return CUDA_ERROR_INVALID_IMAGE;
        total_bytes += size;
    }
    if (has_unattributed_constants)
        return CUDA_ERROR_NOT_SUPPORTED;
    *constant_bytes = (int)total_bytes;
    return CUDA_SUCCESS;
}

static CUresult read_kernel_max_threads(const uint8_t *image,
                                        size_t image_size,
                                        const char *name,
                                        int device_max_threads,
                                        int *max_threads)
{
    char section_name[512];
    struct ElfSectionView info = {0};
    uint64_t maximum = (uint64_t)device_max_threads;
    uint64_t recorded_bound = 0;
    uint8_t bound_attribute = 0;

    if (!name || !max_threads || device_max_threads <= 0 ||
        strlen(name) > sizeof(section_name) - sizeof(".nv.info."))
        return CUDA_ERROR_INVALID_VALUE;
    snprintf(section_name, sizeof(section_name), ".nv.info.%s", name);
    if (!find_elf_section(image, image_size, section_name, &info) ||
        info.type != 0x70000000u || !info.bytes)
        return CUDA_ERROR_INVALID_IMAGE;

    size_t offset = 0;
    while (offset + 4 <= info.size) {
        const uint8_t format = info.bytes[offset];
        const uint8_t attribute = info.bytes[offset + 1];
        const uint16_t payload_size = read_u16_le(info.bytes + offset + 2);
        offset += 4;

        if (format == 0x04) {
            if (payload_size > info.size - offset)
                return CUDA_ERROR_INVALID_IMAGE;
            /* EIATTR_MAX_THREADS and EIATTR_REQNTID encode a per-axis
             * maximum/exact launch size. PTX defines the total as the
             * product of these dimensions. */
            if (attribute == 0x05 || attribute == 0x10) {
                if (payload_size != 12)
                    return CUDA_ERROR_NOT_SUPPORTED;
                const uint32_t x = read_u32_le(info.bytes + offset);
                const uint32_t y = read_u32_le(info.bytes + offset + 4);
                const uint32_t z = read_u32_le(info.bytes + offset + 8);
                if (x == 0 || y == 0 || z == 0)
                    return CUDA_ERROR_INVALID_IMAGE;
                if ((uint64_t)y > UINT64_MAX / x ||
                    (uint64_t)z > UINT64_MAX / ((uint64_t)x * y))
                    return CUDA_ERROR_INVALID_IMAGE;
                const uint64_t product = (uint64_t)x * y * z;
                if ((bound_attribute && bound_attribute != attribute) ||
                    (bound_attribute == attribute &&
                     recorded_bound != product))
                    return CUDA_ERROR_INVALID_IMAGE;
                bound_attribute = attribute;
                recorded_bound = product;
                if (product < maximum)
                    maximum = product;
            }
            offset += payload_size;
        } else if (format == 0x01 || format == 0x02 || format == 0x03) {
            continue;
        } else {
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    if (offset != info.size)
        return CUDA_ERROR_INVALID_IMAGE;
    if (maximum > INT_MAX)
        return CUDA_ERROR_INVALID_IMAGE;
    *max_threads = (int)maximum;
    return CUDA_SUCCESS;
}

/* CUDA 12.9's occupancy calculator uses a 256-register allocation quantum
 * per warp and four register-file sub-partitions on sm_86. Match its
 * cudaOccMaxBlocksPerSMRegsLimit checks to find the largest CTA for which at
 * least one block can reside on a GA102 SM. The device is the supported RTX
 * 3080: 64K registers per block/SM and 1536 threads per SM. */
static CUresult sm86_register_limited_max_threads(int register_count,
                                                  int device_max_threads,
                                                  int *max_threads)
{
    const int warp_size = 32;
    const int allocation_granularity = 256;
    const int subpartitions = 4;
    const int registers_per_block = 65536;
    const int registers_per_sm = 65536;
    const int max_threads_per_sm = 1536;

    if (!max_threads || register_count <= 0 || device_max_threads <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    /* CUDA 12.9's sm_8x occupancy model documents a 256-register per-thread
     * cap. Missing or out-of-range register metadata cannot produce a
     * trustworthy function limit. */
    if (register_count > 256)
        return CUDA_ERROR_NOT_SUPPORTED;

    int thread_limit = device_max_threads;
    if (thread_limit > 1024)
        thread_limit = 1024;
    if (thread_limit > max_threads_per_sm)
        thread_limit = max_threads_per_sm;

    const int registers_per_warp = register_count * warp_size;
    const int registers_allocated_per_warp =
        ((registers_per_warp + allocation_granularity - 1) /
         allocation_granularity) * allocation_granularity;
    if (registers_allocated_per_warp <= 0)
        return CUDA_ERROR_NOT_SUPPORTED;

    const int max_warps = (thread_limit + warp_size - 1) / warp_size;
    const int registers_per_subpartition = registers_per_sm / subpartitions;
    const int warps_per_subpartition =
        registers_per_subpartition / registers_allocated_per_warp;
    const int warps_per_sm = warps_per_subpartition * subpartitions;
    int maximum = 0;

    for (int warps = 1; warps <= max_warps; ++warps) {
        const int candidate = warps * warp_size < thread_limit
                                  ? warps * warp_size : thread_limit;
        const int rounded_warps =
            ((warps + subpartitions - 1) / subpartitions) * subpartitions;
        const int registers_allocated_per_cta =
            registers_allocated_per_warp * warps;
        const int registers_assumed_per_cta =
            registers_allocated_per_warp * rounded_warps;

        /* cudaOccMaxBlocksPerSMRegsLimit checks both the CTA allocation and
         * the hardware's historical allocation rounded across partitions,
         * then checks whether at least one CTA's warps fit on the SM. */
        if (registers_per_block < registers_allocated_per_cta ||
            registers_per_block < registers_assumed_per_cta ||
            warps_per_sm / warps == 0)
            continue;
        maximum = candidate;
    }

    if (maximum <= 0)
        return CUDA_ERROR_NOT_SUPPORTED;
    *max_threads = maximum;
    return CUDA_SUCCESS;
}

/* ABI 8 uses NVIDIA-owned ELF notes for the virtual architecture and
 * assembler invocation. Each recognized section holds a single ELF64 note. */
static const uint8_t *cuda_note_descriptor(const uint8_t *image, size_t image_size,
                                           const char *name, uint32_t type,
                                           uint32_t *descriptor_size)
{
    struct ElfSectionView section = {0};
    if (!find_elf_section(image, image_size, name, &section) ||
        section.type != 7 || section.size < 24 || !section.bytes)
        return NULL;
    const uint8_t *note = section.bytes;
    uint32_t size = read_u32_le(note + 4);
    if (read_u32_le(note) != sizeof("NVIDIA Corp") ||
        read_u32_le(note + 8) != type ||
        memcmp(note + 12, "NVIDIA Corp", sizeof("NVIDIA Corp")) != 0 ||
        size > section.size - 24)
        return NULL;
    *descriptor_size = size;
    return note + 24;
}

/* tkinfo v2 contains four offsets into its bounded NUL-separated string
 * table. Only the command line of the actual ptxas record describes dlcm. */
static bool ptxas_cache_mode(const uint8_t *image, size_t image_size, int *ca)
{
    uint32_t size = 0;
    const uint8_t *note = cuda_note_descriptor(image, image_size, ".note.nv.tkinfo",
                                               2000, &size);
    if (!note || size <= 24 || read_u32_le(note) != 2)
        return false;
    const char *strings = (const char *)note + 24;
    size_t room = size - 24;
    uint32_t tool = read_u32_le(note + 8), args = read_u32_le(note + 20);
    if (tool >= room || sizeof("ptxas") > room - tool ||
        memcmp(strings + tool, "ptxas", sizeof("ptxas")) || args >= room ||
        !memchr(strings + args, 0, room - args))
        return false;

    *ca = 0;
    const char *cursor = strings + args;
    while (*cursor) {
        cursor += strspn(cursor, " \t");
        size_t count = strcspn(cursor, " \t");
        if (!count)
            break;
        if ((count == 5 && !memcmp(cursor, "-dlcm", 5)) ||
            (count == 16 && !memcmp(cursor, "--def-load-cache", 16))) {
            cursor += count;
            cursor += strspn(cursor, " \t");
            count = strcspn(cursor, " \t");
            if (!count)
                return false;
            *ca = count == 2 && !memcmp(cursor, "ca", 2);
        } else if ((count > 6 && !memcmp(cursor, "-dlcm=", 6)) ||
                   (count > 17 && !memcmp(cursor, "--def-load-cache=", 17))) {
            const char *value = (const char *)memchr(cursor, '=', count) + 1;
            *ca = cursor + count - value == 2 && !memcmp(value, "ca", 2);
        }
        cursor += count;
    }
    return true;
}

static CUresult read_kernel_resources(const uint8_t *image,
                                      size_t image_size,
                                      const char *name,
                                      struct CUfunc_st *function)
{
    char section_name[512];
    struct ElfSectionView section = {0};
    CUresult result;
    int device_max_threads = 0;
    int register_count = 0;
    int constant_bytes = 0;
    bool frame_size_known = false;
    bool minimum_stack_known = false;
    bool maximum_stack_known = false;
    uint32_t frame_size = 0;
    uint32_t minimum_stack_size = 0;
    uint32_t maximum_stack_size = 0;
    uint32_t function_symbol_index = 0;

    if (!function || !name || !*name ||
        strlen(name) > sizeof(section_name) - sizeof(".nv.constant0."))
        return CUDA_ERROR_INVALID_VALUE;

    for (int index = 0; index <= CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES; ++index)
        function->resource_status[index] = CUDA_ERROR_NOT_SUPPORTED;

    snprintf(section_name, sizeof(section_name), ".text.%s", name);
    if (!find_elf_section(image, image_size, section_name, &section))
        return CUDA_ERROR_NOT_FOUND;
    function_symbol_index = section.info & 0x00ffffffu;
    if (function_symbol_index == 0)
        return CUDA_ERROR_INVALID_IMAGE;
    result = read_kernel_register_count(image, image_size, &section,
                                        &register_count, &frame_size_known,
                                        &frame_size, &minimum_stack_known,
                                        &minimum_stack_size,
                                        &maximum_stack_known,
                                        &maximum_stack_size);
    if (result == CUDA_SUCCESS) {
        function->resource_values[CU_FUNC_ATTRIBUTE_NUM_REGS] = register_count;
        function->resource_status[CU_FUNC_ATTRIBUTE_NUM_REGS] = CUDA_SUCCESS;
    } else if (result == CUDA_ERROR_INVALID_IMAGE) {
        return result;
    }

    snprintf(section_name, sizeof(section_name), ".nv.shared.%s", name);
    if (!find_elf_section(image, image_size, section_name, &section)) {
        function->resource_values[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] = 0;
        function->resource_status[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] = CUDA_SUCCESS;
    } else if (section.type == 8 && section.size <= INT_MAX) {
        function->resource_values[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] = (int)section.size;
        function->resource_status[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] = CUDA_SUCCESS;
    } else if (section.type == 8) {
        return CUDA_ERROR_INVALID_IMAGE;
    }

    /* Module admission already checks the physical architecture. ABI 7
     * records the PTX target independently, so sm_52 PTX can produce sm_86 SASS. */
    const uint32_t flags = read_u32_le(image + 0x30);
    function->resource_values[CU_FUNC_ATTRIBUTE_BINARY_VERSION] =
        image[8] == NVK_CUDA_ELF_ABI_VERSION_V1
            ? (int)(flags & NVK_EF_CUDA_SM_MASK)
            : (int)((flags & NVK_EF_CUDA_SM_V2_MASK) >> 8);
    function->resource_status[CU_FUNC_ATTRIBUTE_BINARY_VERSION] = CUDA_SUCCESS;
    if (image[8] == NVK_CUDA_ELF_ABI_VERSION_V1) {
        function->resource_values[CU_FUNC_ATTRIBUTE_PTX_VERSION] =
            (int)((flags & NVK_EF_CUDA_VIRTUAL_SM_MASK) >> 16);
        function->resource_status[CU_FUNC_ATTRIBUTE_PTX_VERSION] = CUDA_SUCCESS;
    } else {
        uint32_t note_size = 0;
        const uint8_t *note = cuda_note_descriptor(image, image_size, ".note.nv.cuinfo",
                                                   1000, &note_size);
        if (note && note_size == 8 && read_u16_le(note) == 2) {
            function->resource_values[CU_FUNC_ATTRIBUTE_PTX_VERSION] = read_u16_le(note + 2);
            function->resource_status[CU_FUNC_ATTRIBUTE_PTX_VERSION] = CUDA_SUCCESS;
        }
    }
    if (ptxas_cache_mode(image, image_size,
                         &function->resource_values[CU_FUNC_ATTRIBUTE_CACHE_MODE_CA]))
        function->resource_status[CU_FUNC_ATTRIBUTE_CACHE_MODE_CA] = CUDA_SUCCESS;

    int shared_limit = 0;
    bool shared_limit_known =
        function->resource_status[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&shared_limit, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                             0) == CUDA_SUCCESS && shared_limit > 0;
    if (shared_limit_known) {
        int static_bytes = function->resource_values[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES];
        function->resource_values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] =
            static_bytes <= shared_limit ? shared_limit - static_bytes : 0;
        function->resource_status[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = CUDA_SUCCESS;
    }

    result = read_function_constant_bytes(image, image_size, name,
                                          &constant_bytes);
    if (result == CUDA_SUCCESS) {
        function->resource_values[CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES] = constant_bytes;
        function->resource_status[CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES] = CUDA_SUCCESS;
    } else if (result == CUDA_ERROR_INVALID_IMAGE) {
        return result;
    }

    int local_bytes = 0;
    result = read_kernel_local_size(image, image_size, name,
                                    frame_size_known, frame_size,
                                    minimum_stack_known, minimum_stack_size,
                                    maximum_stack_known, maximum_stack_size,
                                    function_symbol_index,
                                    &local_bytes);
    if (result == CUDA_SUCCESS) {
        function->resource_values[CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES] = local_bytes;
        function->resource_status[CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES] = CUDA_SUCCESS;
    } else if (result == CUDA_ERROR_INVALID_IMAGE) {
        return result;
    }

    result = cuDeviceGetAttribute(&device_max_threads,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  0);
    /* Local stack storage is per-thread device memory, not part of the
     * per-block shared-memory budget. The function's CTA thread limit is
     * bounded independently by the exact sm_86 register allocation rule and
     * any launch bound recorded in its cubin. */
    if (result == CUDA_SUCCESS &&
        function->resource_status[CU_FUNC_ATTRIBUTE_NUM_REGS] == CUDA_SUCCESS &&
        function->resource_status[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] == CUDA_SUCCESS &&
        register_count > 0) {
        int max_threads = 0;
        int register_limited_threads = 0;
        int compute_major = 0;
        int compute_minor = 0;
        if (g_device.properties.vendorID != 0x10de ||
            g_device.properties.deviceID != 0x2206)
            result = CUDA_ERROR_NOT_SUPPORTED;
        if (result == CUDA_SUCCESS)
            result = cuDeviceGetAttribute(&compute_major,
                                          CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                          0);
        if (result == CUDA_SUCCESS)
            result = cuDeviceGetAttribute(&compute_minor,
                                          CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                          0);
        if (result == CUDA_SUCCESS && (compute_major != 8 || compute_minor != 6))
            result = CUDA_ERROR_NOT_SUPPORTED;
        if (result == CUDA_SUCCESS)
            result = sm86_register_limited_max_threads(register_count,
                                                       device_max_threads,
                                                       &register_limited_threads);
        if (result == CUDA_SUCCESS)
            result = read_kernel_max_threads(image, image_size, name,
                                             register_limited_threads,
                                             &max_threads);
        if (result == CUDA_SUCCESS) {
            function->resource_values[CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK] =
                max_threads;
            function->resource_status[CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK] =
                CUDA_SUCCESS;
        } else if (result == CUDA_ERROR_INVALID_IMAGE) {
            return result;
        }
    }
    return CUDA_SUCCESS;
}

static CUresult read_module_image_file(const char *path, uint8_t **image, size_t *image_size)
{
    struct stat file_status;
    int file_descriptor = -1;
    uint8_t *bytes = NULL;
    size_t bytes_read = 0;
    CUresult result = CUDA_ERROR_INVALID_IMAGE;

    if (!path || !*path || !image || !image_size)
        return CUDA_ERROR_INVALID_VALUE;

    file_descriptor = open(path, O_RDONLY | O_CLOEXEC);
    if (file_descriptor < 0)
        return errno == ENOENT ? CUDA_ERROR_FILE_NOT_FOUND : CUDA_ERROR_INVALID_VALUE;
    if (fstat(file_descriptor, &file_status) != 0 || !S_ISREG(file_status.st_mode) ||
        file_status.st_size < (off_t)CUDA_FATBIN_HEADER_SIZE ||
        (uint64_t)file_status.st_size > CUDA_FATBIN_MAX_SIZE + CUDA_FATBIN_MAX_HEADER_SIZE)
        goto done;

    bytes = malloc((size_t)file_status.st_size);
    if (!bytes) {
        result = CUDA_ERROR_OUT_OF_MEMORY;
        goto done;
    }

    while (bytes_read < (size_t)file_status.st_size) {
        ssize_t amount = read(file_descriptor, bytes + bytes_read,
                              (size_t)file_status.st_size - bytes_read);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            goto done;
        bytes_read += (size_t)amount;
    }

    if (read_u32_le(bytes) != CUDA_FATBIN_MAGIC &&
        (bytes_read > CUDA_CUBIN_MAX_SIZE || !valid_cubin_elf(bytes, bytes_read)))
        goto done;

    *image = bytes;
    *image_size = bytes_read;
    bytes = NULL;
    result = CUDA_SUCCESS;

done:
    free(bytes);
    close(file_descriptor);
    return result;
}

static CUmodule find_live_module(CUmodule module)
{
    for (CUmodule candidate = g_modules; candidate; candidate = candidate->next)
        if (candidate->handle == module && candidate->live)
            return candidate;
    return NULL;
}

static CUfunction find_live_function(CUfunction function)
{
    for (CUfunction candidate = g_functions; candidate; candidate = candidate->next)
        if (candidate->handle == function && candidate->live)
            return candidate;
    return NULL;
}

static bool device_allocation_live(const struct CudaAllocation *allocation)
{
    if (allocation->validation_set && nvk_graph_replay_phase() == GRAPH_REPLAY_VALIDATE)
        return allocation->validation_live;
    return allocation->live;
}

static bool vmm_range_writable(const struct CudaAllocation *allocation,
                               CUdeviceptr ptr, size_t bytes)
{
    CUdeviceptr cursor = ptr;
    for (const struct CudaVmmMapping *m = allocation->vmm_mappings; m; m = m->next) {
        CUdeviceptr end = m->address + m->physical->size;
        if (cursor >= end)
            continue;
        if (cursor < m->address || !m->writable)
            return false;
        if (ptr + bytes <= end)
            return true;
        cursor = end;
    }
    return false;
}

static CUresult find_buffer_range_scoped(CUcontext context, CUdeviceptr device_pointer,
                                         size_t bytes, struct CudaAllocation **allocation,
                                         size_t *offset, CUgraph capture, bool query)
{
    for (struct CudaAllocation *candidate = g_allocations; candidate; candidate = candidate->next) {
        if (candidate->context != context || device_pointer < candidate->address)
            continue;
        bool capture_visible = candidate->capture_owner &&
            (query || capture == candidate->capture_owner);
        if (!capture_visible && !device_allocation_live(candidate))
            continue;
        const uint64_t range_offset = device_pointer - candidate->address;
        if (!add_size_is_in_bounds(range_offset, bytes, candidate->size))
            continue;
        if (candidate->vmm_reserved && !query && !vmm_range_writable(candidate, device_pointer, bytes))
            return CUDA_ERROR_INVALID_VALUE;
        if (!cuda_vk_context_device_address_is_guarded(
                context->vk, device_pointer, bytes))
            return CUDA_ERROR_INVALID_VALUE;
        if (allocation)
            *allocation = candidate;
        if (offset)
            *offset = (size_t)range_offset + candidate->buffer_offset;
        return CUDA_SUCCESS;
    }
    for (struct CudaHostAllocation *candidate = g_host_allocations;
         candidate; candidate = candidate->next) {
        uint64_t address = candidate->vk
                               ? cuda_vk_buffer_address(candidate->vk) : 0;
        if (!address || !host_allocation_context_matches(candidate, context) ||
            device_pointer < address)
            continue;
        const uint64_t range_offset = device_pointer - address;
        if (!add_size_is_in_bounds(range_offset, bytes, candidate->size))
            continue;
        if (!cuda_vk_context_device_address_is_guarded(
                context->vk, device_pointer, bytes))
            return CUDA_ERROR_INVALID_VALUE;
        candidate->device_alias.context = context;
        candidate->device_alias.address = address;
        candidate->device_alias.size = candidate->size;
        candidate->device_alias.vk = candidate->vk;
        candidate->device_alias.live = true;
        if (allocation)
            *allocation = &candidate->device_alias;
        if (offset)
            *offset = (size_t)range_offset;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult find_buffer_range(CUcontext context, CUdeviceptr pointer, size_t bytes,
                                  struct CudaAllocation **allocation, size_t *offset)
{
    return find_buffer_range_scoped(context, pointer, bytes, allocation, offset, NULL, false);
}

static bool host_range_wraps(const void *pointer, size_t bytes)
{
    return bytes > UINTPTR_MAX - (uintptr_t)pointer;
}

static struct CudaHostAllocation *find_host_range(const void *pointer,
                                                   size_t bytes,
                                                   bool *intersects)
{
    uintptr_t begin = (uintptr_t)pointer;
    uintptr_t end;
    if (intersects)
        *intersects = false;
    if (!pointer || bytes > UINTPTR_MAX - begin)
        return NULL;
    end = begin + bytes;

    for (struct CudaHostAllocation *item = g_host_allocations;
         item; item = item->next) {
        uintptr_t allocation_begin = (uintptr_t)item->pointer;
        uintptr_t allocation_end;
        if (item->size > UINTPTR_MAX - allocation_begin)
            continue;
        allocation_end = allocation_begin + item->size;
        bool overlap = bytes == 0
                           ? begin >= allocation_begin && begin <= allocation_end
                           : begin < allocation_end && allocation_begin < end;
        if (intersects && overlap)
            *intersects = true;
        bool starts_inside = begin >= allocation_begin && begin < allocation_end;
        if (starts_inside && end <= allocation_end)
            return item;
    }
    return NULL;
}

static bool host_allocation_context_matches(
    const struct CudaHostAllocation *allocation, CUcontext context)
{
    return allocation &&
           (allocation->context == context ||
            (allocation->registered &&
             (allocation->flags & CU_MEMHOSTREGISTER_PORTABLE) != 0) ||
            (!allocation->registered &&
             (allocation->flags & CU_MEMHOSTALLOC_PORTABLE) != 0));
}

/*
 * CUDA's unified addressing makes a pinned host pointer usable as a kernel
 * argument. NVK maps that allocation at a separate device address, so kernel
 * parameters that contain the host virtual address must be rebased before the
 * Vulkan launch. The metadata exposes the argument sizes but not their C
 * types. A 64-bit value that falls inside a live pinned allocation identifies
 * a pointer argument without treating ordinary integers as addresses.
 */
static void resolve_host_kernel_parameters(
    CUcontext context, const struct CUfunc_st *function,
    void **arguments, void **resolved_arguments,
    uint64_t *resolved_values)
{
    for (uint32_t index = 0; index < function->parameter_count; ++index) {
        resolved_arguments[index] = arguments[index];
        if (function->parameters[index].size != sizeof(uint64_t))
            continue;

        uint64_t host_address = 0;
        memcpy(&host_address, arguments[index], sizeof(host_address));
        struct CudaHostAllocation *allocation =
            find_host_range((const void *)(uintptr_t)host_address, 1, NULL);
        if (!allocation || !allocation->vk ||
            !host_allocation_context_matches(allocation, context))
            continue;

        uint64_t device_address = cuda_vk_buffer_address(allocation->vk);
        uint64_t offset = host_address - (uintptr_t)allocation->pointer;
        if (!device_address || offset >= allocation->size ||
            offset > UINT64_MAX - device_address)
            continue;

        resolved_values[index] = device_address + offset;
        resolved_arguments[index] = &resolved_values[index];
    }
}

static bool host_range_has_protection(const void *pointer,
                                      size_t bytes,
                                      vm_prot_t required_protection)
{
    uintptr_t begin = (uintptr_t)pointer;
    if (!pointer || bytes == 0 || bytes > UINTPTR_MAX - begin)
        return false;
    uintptr_t end = begin + bytes;
    uintptr_t cursor = begin;
    while (cursor < end) {
        mach_vm_address_t region_address = (mach_vm_address_t)cursor;
        mach_vm_size_t region_size = 0;
        vm_region_basic_info_data_64_t information = {0};
        mach_msg_type_number_t information_count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object_name = MACH_PORT_NULL;
        kern_return_t status = mach_vm_region(
            mach_task_self(), &region_address, &region_size,
            VM_REGION_BASIC_INFO_64, (vm_region_info_t)&information,
            &information_count, &object_name);
        if (object_name != MACH_PORT_NULL)
            (void)mach_port_deallocate(mach_task_self(), object_name);
        if (status != KERN_SUCCESS || region_address > cursor ||
            region_size == 0 ||
            (information.protection & required_protection) !=
                required_protection ||
            region_size > UINTPTR_MAX - (uintptr_t)region_address)
            return false;
        uintptr_t region_end = (uintptr_t)region_address + region_size;
        if (cursor >= region_end)
            return false;
        cursor = region_end < end ? region_end : end;
    }
    return true;
}

static CUresult host_lock_page_range(const void *pointer,
                                     size_t bytes,
                                     uintptr_t *lock_start,
                                     size_t *lock_size)
{
    if (!pointer || !bytes || !lock_start || !lock_size ||
        host_range_wraps(pointer, bytes))
        return CUDA_ERROR_INVALID_VALUE;

    long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0)
        return CUDA_ERROR_UNKNOWN;
    uintptr_t page_size = (uintptr_t)page_value;
    uintptr_t begin = (uintptr_t)pointer;
    uintptr_t end = begin + bytes;
    uintptr_t aligned_begin = begin - begin % page_size;
    uintptr_t remainder = end % page_size;
    uintptr_t aligned_end = end;
    if (remainder) {
        uintptr_t padding = page_size - remainder;
        if (padding > UINTPTR_MAX - aligned_end)
            return CUDA_ERROR_INVALID_VALUE;
        aligned_end += padding;
    }
    if (aligned_end <= aligned_begin ||
        aligned_end - aligned_begin > SIZE_MAX)
        return CUDA_ERROR_INVALID_VALUE;

    *lock_start = aligned_begin;
    *lock_size = (size_t)(aligned_end - aligned_begin);
    if (mlock((const void *)aligned_begin, *lock_size) != 0) {
        if (errno == EAGAIN)
            return CUDA_ERROR_OUT_OF_MEMORY;
        if (errno == EINVAL || errno == ENOMEM)
            return CUDA_ERROR_INVALID_VALUE;
        return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}

static bool host_pointer_intersects_device(CUcontext context,
                                           const void *pointer,
                                           size_t bytes)
{
    uintptr_t begin = (uintptr_t)pointer;
    uintptr_t end;
    if (!pointer || bytes > UINTPTR_MAX - begin)
        return false;
    end = begin + bytes;
    for (struct CudaAllocation *item = g_allocations; item; item = item->next) {
        if (!item->live || item->context != context ||
            item->size > UINTPTR_MAX - (uintptr_t)item->address)
            continue;
        uintptr_t allocation_begin = (uintptr_t)item->address;
        uintptr_t allocation_end = allocation_begin + item->size;
        if (bytes == 0 ? begin >= allocation_begin && begin <= allocation_end
                       : (begin < allocation_end && allocation_begin < end) ||
                             begin == allocation_end)
            return true;
    }
    return false;
}

static int initialize_cuda_driver(void *context)
{
    (void)context;
    CUresult result = create_vulkan_context();
    if (result != CUDA_SUCCESS)
        return result;

    (void)cuda_vk_device_info(g_vk_context, &g_device.properties,
                              &g_device.memory_properties);
    (void)cuda_vk_device_identity(g_vk_context, &g_device.identity,
                                  &g_device.pci, &g_device.pci_available);
    (void)cuda_vk_context_sm_count(g_vk_context, &g_device.sm_count);
    g_device.sparse_vmm = cuda_vk_sparse_vmm_supported(g_vk_context) != 0;

    VkDeviceSize max_buffer_size, max_memory_allocation_size;
    if (cuda_vk_device_allocation_limits(g_vk_context, &max_buffer_size,
                                        &max_memory_allocation_size) == 0) {
        VkDeviceSize limit = max_buffer_size < max_memory_allocation_size
                                 ? max_buffer_size : max_memory_allocation_size;
        g_device.max_allocation = limit > (VkDeviceSize)SIZE_MAX
                                      ? SIZE_MAX : (size_t)limit;
    }

    atomic_store_explicit(&g_initialized, true, memory_order_release);
    return CUDA_SUCCESS;
}

static CUresult wait_for_device(void)
{
    if (atomic_load_explicit(&g_initialized, memory_order_acquire))
        return CUDA_SUCCESS;
    return (CUresult)cuda_init_coordinator_wait_ready(
        &g_init_coordinator, CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_UNKNOWN);
}

CUresult cuInit(unsigned int flags)
{
    if (flags != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (atomic_load_explicit(&g_initialized, memory_order_acquire))
        return CUDA_SUCCESS;
    return (CUresult)cuda_init_coordinator_run(
        &g_init_coordinator, initialize_cuda_driver, NULL, CUDA_ERROR_UNKNOWN);
}

/* Older SDK companion binaries use this entry point to initialize the Driver. */
CUresult nvkCuRequireContextThread(void)
{
    return cuInit(0);
}

CUresult cuDeviceGetCount(int *count)
{
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = wait_for_device();
    if (result != CUDA_SUCCESS)
        return result;
    *count = 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal)
{
    if (!device)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = wait_for_device();
    if (result != CUDA_SUCCESS)
        return result;
    if (!valid_device(ordinal))
        return CUDA_ERROR_INVALID_DEVICE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int length, CUdevice device)
{
    if (!name || length <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = wait_for_device();
    if (result != CUDA_SUCCESS)
        return result;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;
    const char *device_name = g_device.properties.deviceName;
    snprintf(name, (size_t)length, "%s",
             *device_name ? device_name : "NVIDIA GPU via NVK");
    return CUDA_SUCCESS;
}

static CUresult create_primary_context(unsigned int retain_count,
                                       bool preserved_async_allocations, CUcontext *out)
{
    CUcontext context = calloc(1, sizeof(*context));
    if (!context)
        return CUDA_ERROR_OUT_OF_MEMORY;
    context->handle = nvk_cuda_handle_token();
    if (!context->handle) {
        free(context);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    context->vk = g_vk_context;
    context->live = true;
    context->primary = true;
    context->primary_retain_count = retain_count;
    context->flags = g_primary_context_flags;
    context->preserved_async_allocations = preserved_async_allocations;
    CUresult result = nvk_cuda_library_prepare_context(context);
    if (result != CUDA_SUCCESS) {
        unload_context_modules(context);
        free(context);
        return result;
    }
    *out = context;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext *context, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    *context = NULL;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;

    if (g_primary_context && g_primary_context->live) {
        if (g_primary_context->primary_retain_count == UINT_MAX)
            return CUDA_ERROR_INVALID_VALUE;
        g_primary_context->primary_retain_count++;
        *context = g_primary_context->handle;
        return CUDA_SUCCESS;
    }

    CUresult result = ensure_vulkan_context();
    if (result != CUDA_SUCCESS)
        return result;

    CUcontext created;
    result = create_primary_context(1, false, &created);
    if (result != CUDA_SUCCESS)
        return result;
    g_primary_context = created;
    *context = created->handle;
    return CUDA_SUCCESS;
}

static CUresult reset_primary_context(CUdevice device, bool from_runtime, CUcontext *old_handle)
{
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;

    CUcontext old = g_primary_context;
    if (!old) {
        if (from_runtime)
            g_runtime_primary_retained = false;
        if (old_handle)
            *old_handle = NULL;
        return CUDA_SUCCESS;
    }

    const CUcontext previous_handle = old->handle;
    unsigned int retained = old->primary_retain_count;
    const bool runtime_retain = from_runtime &&
                                g_runtime_primary_retained && retained != 0;
    if (runtime_retain)
        retained--;
    const bool preserve_pool_allocations = from_runtime &&
                                           primary_has_live_pool_allocations(old);
    const bool needs_replacement = retained != 0 || preserve_pool_allocations;
    CUcontext replacement = NULL;
    if (needs_replacement) {
        result = create_primary_context(retained, preserve_pool_allocations, &replacement);
        if (result != CUDA_SUCCESS)
            return result;
    }

    old->primary_retain_count = 0;
    result = destroy_context_resources(old, replacement, preserve_pool_allocations);
    if (result != CUDA_SUCCESS) {
        old->primary_retain_count = retained + (runtime_retain ? 1u : 0u);
        if (replacement)
            unload_context_modules(replacement);
        free(replacement);
        return result;
    }

    g_primary_context = replacement;
    g_current_pool = &g_default_pool;
    if (from_runtime)
        g_runtime_primary_retained = false;
    if (old_handle)
        *old_handle = previous_handle;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxReset_v2(CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    return reset_primary_context(device, false, NULL);
}

#undef cuDevicePrimaryCtxReset
CUresult cuDevicePrimaryCtxReset(CUdevice device);
CUresult cuDevicePrimaryCtxReset(CUdevice device)
{
    return cuDevicePrimaryCtxReset_v2(device);
}
#define cuDevicePrimaryCtxReset cuDevicePrimaryCtxReset_v2

CUresult nvkCuRuntimeRetainPrimary(CUcontext *context, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    *context = NULL;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;

    if (g_runtime_primary_retained && g_primary_context &&
        g_primary_context->live) {
        *context = g_primary_context->handle;
        return CUDA_SUCCESS;
    }

    g_runtime_primary_retained = false;
    result = cuDevicePrimaryCtxRetain(context, device);
    if (result == CUDA_SUCCESS) {
        g_runtime_primary_retained = true;
        g_primary_context_flags |= CU_CTX_MAP_HOST;
        g_primary_context->flags |= CU_CTX_MAP_HOST;
    }
    return result;
}

CUresult nvkCuRuntimeReset(CUdevice device, CUcontext *reset_context,
                           int *primary_reset)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!reset_context || !primary_reset)
        return CUDA_ERROR_INVALID_VALUE;
    *reset_context = NULL;
    *primary_reset = 0;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;

    CUcontext current = NULL;
    bool has_current = false;
    result = context_stack_binding(&current, &has_current);
    if (result != CUDA_SUCCESS)
        return result;
    if (has_current && !current->primary) {
        *reset_context = current->handle;
        return CUDA_SUCCESS;
    }

    result = reset_primary_context(device, true, reset_context);
    if (result == CUDA_SUCCESS)
        *primary_reset = 1;
    return result;
}

static CUresult release_primary_context(CUdevice device, bool keep_current)
{
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;
    if (!g_primary_context || !g_primary_context->live ||
        g_primary_context->primary_retain_count == 0)
        return CUDA_ERROR_INVALID_CONTEXT;

    if (g_primary_context->primary_retain_count > 1) {
        g_primary_context->primary_retain_count--;
        return CUDA_SUCCESS;
    }
    if (keep_current && context_stack_contains(g_primary_context)) {
        g_primary_context->primary_retain_count = 0;
        g_runtime_primary_retained = false;
        return CUDA_SUCCESS;
    }
    CUcontext context = g_primary_context;
    context->primary_retain_count = 0;
    CUresult result = destroy_context_resources(context, NULL, false);
    if (result != CUDA_SUCCESS && g_primary_context == context) {
        context->primary_retain_count = 1;
    } else if (result == CUDA_SUCCESS) {
        g_runtime_primary_retained = false;
    }
    return result;
}

CUresult cuDevicePrimaryCtxRelease_v2(CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    return release_primary_context(device, true);
}

#undef cuDevicePrimaryCtxRelease
CUresult cuDevicePrimaryCtxRelease(CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    return release_primary_context(device, false);
}
#define cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease_v2

static bool primary_context_is_active(void)
{
    return g_primary_context && g_primary_context->live &&
           (g_primary_context->primary_retain_count != 0 ||
            context_stack_contains(g_primary_context));
}

static CUresult set_primary_context_flags(CUdevice device, unsigned int flags,
                                          bool allow_active)
{
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;
    if (!valid_context_flags(flags))
        return CUDA_ERROR_INVALID_VALUE;
    if (!allow_active && primary_context_is_active())
        return CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE;

    g_primary_context_flags = flags;
    if (g_primary_context && g_primary_context->live) {
        g_primary_context->flags = flags;
        if (context_stack_top() == g_primary_context)
            cuda_vk_context_set_wait_mode(g_primary_context->vk,
                                          context_wait_mode(g_primary_context));
    }
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice device, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    return set_primary_context_flags(device, flags, true);
}

#undef cuDevicePrimaryCtxSetFlags
CUresult cuDevicePrimaryCtxSetFlags(CUdevice device, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    return set_primary_context_flags(device, flags, false);
}
#define cuDevicePrimaryCtxSetFlags cuDevicePrimaryCtxSetFlags_v2

CUresult cuDevicePrimaryCtxGetState(CUdevice device,
                                    unsigned int *flags,
                                    int *active)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;
    if (!flags || !active)
        return CUDA_ERROR_INVALID_VALUE;

    *flags = g_primary_context && g_primary_context->live
                 ? g_primary_context->flags : g_primary_context_flags;
    *active = primary_context_is_active();
    return CUDA_SUCCESS;
}

CUresult nvkCuDeviceGetVulkanInfo(VkPhysicalDeviceProperties *properties,
                                  VkPhysicalDeviceMemoryProperties *memory_properties)
{
    CUresult result = wait_for_device();
    if (result != CUDA_SUCCESS)
        return result;
    if (properties)
        *properties = g_device.properties;
    if (memory_properties)
        *memory_properties = g_device.memory_properties;
    return CUDA_SUCCESS;
}

CUresult
nvkCudaDeviceGetMaxAllocationSize(size_t *bytes, CUdevice device)
{
    if (!bytes)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = wait_for_device();
    if (result != CUDA_SUCCESS)
        return result;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;
    if (!g_device.max_allocation)
        return CUDA_ERROR_NOT_SUPPORTED;
    *bytes = g_device.max_allocation;
    return CUDA_SUCCESS;
}

int nvkCuDeviceSupportsSparseVmm(void)
{
    return wait_for_device() == CUDA_SUCCESS && g_device.sparse_vmm;
}

int nvkCuDeviceGetShaderSMCount(uint32_t *sm_count)
{
    if (!sm_count || wait_for_device() != CUDA_SUCCESS || !g_device.sm_count)
        return -1;
    *sm_count = g_device.sm_count;
    return 0;
}

CUresult nvkCuDeviceGetMemoryInfo(size_t *free_bytes, size_t *total_bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!free_bytes || !total_bytes)
        return CUDA_ERROR_INVALID_VALUE;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;

    CUcontext context = NULL;
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    return cuda_vk_context_memory_info(context->vk, free_bytes, total_bytes) == 0
               ? CUDA_SUCCESS
               : CUDA_ERROR_NOT_SUPPORTED;
}

int nvkCuGetDeviceIdentity(
    VkPhysicalDeviceIDProperties *id_properties,
    VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info,
    int *pci_bus_info_available)
{
    if (!id_properties || !pci_bus_info_available ||
        wait_for_device() != CUDA_SUCCESS)
        return -1;
    *id_properties = g_device.identity;
    *pci_bus_info_available = g_device.pci_available;
    if (pci_bus_info)
        *pci_bus_info = g_device.pci;
    return 0;
}

CUresult cuCtxCreate_v2(CUcontext *context, unsigned int flags, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext created;
    CUresult result;

    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;

    if (!context || !valid_context_flags(flags))
        return CUDA_ERROR_INVALID_VALUE;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_device(device))
        return CUDA_ERROR_INVALID_DEVICE;
    if (g_explicit_context && g_explicit_context->live)
        return CUDA_ERROR_NOT_SUPPORTED;

    result = ensure_vulkan_context();
    if (result != CUDA_SUCCESS)
        return result;

    created = calloc(1, sizeof(*created));
    if (!created)
        return CUDA_ERROR_OUT_OF_MEMORY;
    created->handle = nvk_cuda_handle_token();
    if (!created->handle) {
        free(created);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    created->vk = g_vk_context;
    created->live = true;
    created->primary = false;
    created->flags = flags;
    result = nvk_cuda_library_prepare_context(created);
    if (result != CUDA_SUCCESS) {
        unload_context_modules(created);
        free(created);
        return result;
    }
    g_explicit_context = created;
    result = context_thread_state_result(cuda_thread_context_ptds_ensure(
        (uintptr_t)created->handle));
    if (result == CUDA_SUCCESS)
        result = context_thread_state_result(cuda_thread_context_stack_push(
            (uintptr_t)created->handle));
    if (result != CUDA_SUCCESS) {
        invalidate_context_in_thread_states(created);
        g_explicit_context = NULL;
        unload_context_modules(created);
        created->vk = NULL;
        created->live = false;
        free(created);
        return result;
    }
    result = release_inactive_primary_context();
    if (result != CUDA_SUCCESS) {
        invalidate_context_in_thread_states(created);
        g_explicit_context = NULL;
        unload_context_modules(created);
        created->vk = NULL;
        created->live = false;
        free(created);
        return result;
    }
    *context = created->handle;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext *context)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = wait_for_device();
    if (result != CUDA_SUCCESS)
        return result;
    uintptr_t token = 0;
    result = context_thread_state_result(
        cuda_thread_context_stack_top(&token));
    if (result != CUDA_SUCCESS)
        return result;
    /* CUDA keeps a context bound on other threads after cuCtxDestroy. Return
     * that opaque handle here; an operation that uses it reports error 709. */
    *context = (CUcontext)token;
    return CUDA_SUCCESS;
}

static CUresult validate_profiler_context(void)
{
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    return current_context(NULL);
}

/* This backend has no attached profiling provider. With a valid context
 * the profiler controls complete without collecting activity records. */
CUresult cuProfilerStart(void)
{
    NVK_CUDA_DRIVER_GUARD();
    return validate_profiler_context();
}

CUresult cuProfilerStop(void)
{
    NVK_CUDA_DRIVER_GUARD();
    return validate_profiler_context();
}

CUresult cuCtxGetFlags(unsigned int *flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!flags)
        return CUDA_ERROR_INVALID_VALUE;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    *flags = context->flags;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetFlags(unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!valid_context_flags(flags))
        return CUDA_ERROR_INVALID_VALUE;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    context->flags = flags;
    if (context->primary)
        g_primary_context_flags = flags;
    cuda_vk_context_set_wait_mode(context->vk, context_wait_mode(context));
    return CUDA_SUCCESS;
}

CUresult nvkCuRuntimeSetDeviceFlags(unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!valid_context_flags(flags))
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;

    flags |= CU_CTX_MAP_HOST;
    CUcontext context = NULL;
    bool has_current = false;
    result = context_stack_binding(&context, &has_current);
    if (result != CUDA_SUCCESS)
        return result;
    if (has_current) {
        context->flags = flags;
        if (context->primary)
            g_primary_context_flags = flags;
        cuda_vk_context_set_wait_mode(context->vk, context_wait_mode(context));
        return CUDA_SUCCESS;
    }
    if (g_primary_context && g_primary_context->live)
        g_primary_context->flags = flags;
    g_primary_context_flags = flags;
    return CUDA_SUCCESS;
}

CUresult nvkCuRuntimeEnsureMapHost(void)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    CUcontext context = NULL;
    bool has_current = false;
    result = context_stack_binding(&context, &has_current);
    if (result != CUDA_SUCCESS)
        return result;
    if (has_current)
        return CUDA_SUCCESS;
    g_primary_context_flags |= CU_CTX_MAP_HOST;
    if (g_primary_context && g_primary_context->live)
        g_primary_context->flags |= CU_CTX_MAP_HOST;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice *device)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!device)
        return CUDA_ERROR_INVALID_VALUE;

    CUresult result = current_context(NULL);
    if (result != CUDA_SUCCESS)
        return result;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetId(CUcontext context, unsigned long long *id)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!id)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext state = context ? find_context_by_handle(context) : NULL;
    if (!context) {
        bool has_current = false;
        result = context_stack_binding(&state, &has_current);
        if (result != CUDA_SUCCESS)
            return result;
        if (!has_current)
            return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (!context_is_live(state))
        return CUDA_ERROR_INVALID_CONTEXT;
    *id = (unsigned long long)(uintptr_t)state->handle;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext context)
{
    NVK_CUDA_DRIVER_GUARD();
    uintptr_t previous_token = 0;
    bool had_previous = false;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!context) {
        size_t depth = 0;
        CUresult result = context_thread_state_result(
            cuda_thread_context_stack_depth(&depth));
        if (result != CUDA_SUCCESS)
            return result;
        if (depth == 0)
            return CUDA_SUCCESS;
        result = context_thread_state_result(
            cuda_thread_context_stack_pop(&previous_token));
        if (result != CUDA_SUCCESS)
            return result;
        init_result = release_inactive_primary_context();
        if (init_result != CUDA_SUCCESS) {
            (void)cuda_thread_context_stack_push(previous_token);
        }
        return init_result;
    }
    CUcontext selected = find_context_by_handle(context);
    if (!selected)
        return CUDA_ERROR_INVALID_CONTEXT;
    init_result = context_thread_state_result(
        cuda_thread_context_ptds_ensure((uintptr_t)selected->handle));
    if (init_result != CUDA_SUCCESS)
        return init_result;
    init_result = context_thread_state_result(
        cuda_thread_context_stack_replace_top((uintptr_t)selected->handle,
                                             &previous_token,
                                             &had_previous));
    if (init_result != CUDA_SUCCESS)
        return init_result;
    init_result = release_inactive_primary_context();
    if (init_result != CUDA_SUCCESS) {
        if (had_previous) {
            uintptr_t replaced_token = 0;
            bool replaced_had_previous = false;
            (void)cuda_thread_context_stack_replace_top(previous_token,
                                                       &replaced_token,
                                                       &replaced_had_previous);
        } else {
            (void)cuda_thread_context_stack_pop(&previous_token);
        }
    }
    return init_result;
}

CUresult cuCtxPushCurrent_v2(CUcontext handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;

    CUcontext context = find_context_by_handle(handle);
    if (!context)
        return CUDA_ERROR_INVALID_CONTEXT;
    CUresult result = context_thread_state_result(
        cuda_thread_context_ptds_ensure((uintptr_t)context->handle));
    if (result != CUDA_SUCCESS)
        return result;
    return context_thread_state_result(cuda_thread_context_stack_push(
        (uintptr_t)context->handle));
}

CUresult cuCtxPopCurrent_v2(CUcontext *handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!handle)
        return CUDA_ERROR_INVALID_VALUE;
    size_t depth = 0;
    CUresult result = context_thread_state_result(
        cuda_thread_context_stack_depth(&depth));
    if (result != CUDA_SUCCESS)
        return result;
    if (depth == 0)
        return CUDA_ERROR_INVALID_CONTEXT;

    uintptr_t popped_token = 0;
    result = context_thread_state_result(
        cuda_thread_context_stack_pop(&popped_token));
    if (result != CUDA_SUCCESS)
        return result;
    result = release_inactive_primary_context();
    if (result != CUDA_SUCCESS) {
        (void)cuda_thread_context_stack_push(popped_token);
        return result;
    }

    *handle = (CUcontext)popped_token;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (current_context(&context) != CUDA_SUCCESS)
        return g_initialized ? CUDA_ERROR_INVALID_CONTEXT : CUDA_ERROR_NOT_INITIALIZED;
    CUresult result = nvk_graph_check_context(context->handle, true);
    if (result != CUDA_SUCCESS)
        return result;
    uint64_t serial = cuda_vk_submitted_serial(context->vk);
    result = wait_for_gpu(context, serial, context_wait_mode(context));
    return result == CUDA_SUCCESS
        ? reap_memory_pools(NULL, 0, true, NULL) : result;
}

CUresult cuCtxGetStreamPriorityRange(int *least_priority, int *greatest_priority)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(NULL);
    if (result != CUDA_SUCCESS)
        return result;
    /* All streams use one ordered Vulkan queue with a single priority. */
    if (least_priority)
        *least_priority = 0;
    if (greatest_priority)
        *greatest_priority = 0;
    return CUDA_SUCCESS;
}

CUresult cuStreamCreate(CUstream *stream, unsigned int flags)
{
    return cuStreamCreateWithPriority(stream, flags, 0);
}

CUresult cuStreamCreateWithPriority(CUstream *stream,
                                    unsigned int flags,
                                    int priority)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result;
    if (!stream)
        return CUDA_ERROR_INVALID_VALUE;
    *stream = NULL;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if ((flags & ~(unsigned int)CU_STREAM_NON_BLOCKING) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    /* Clamp every requested priority to the device's supported range [0, 0]. */
    (void)priority;

    CUstream created = calloc(1, sizeof(*created));
    if (!created)
        return CUDA_ERROR_OUT_OF_MEMORY;
    created->context = context;
    result = allocate_stream_id(&created->id);
    if (result != CUDA_SUCCESS) {
        free(created);
        return result;
    }
    created->flags = flags;
    created->priority = 0;
    created->handle = nvk_cuda_handle_token();
    if (!created->handle) {
        free(created);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    created->next = g_streams;
    g_streams = created;
    *stream = created->handle;
    return CUDA_SUCCESS;
}

CUresult cuStreamDestroy_v2(CUstream candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!candidate || candidate == CU_STREAM_LEGACY ||
        candidate == CU_STREAM_PER_THREAD)
        return CUDA_ERROR_INVALID_HANDLE;
    CUstream *link = &g_streams;
    while (*link && (*link)->handle != candidate)
        link = &(*link)->next;
    if (!*link)
        return CUDA_ERROR_INVALID_HANDLE;
    CUstream stream = *link;
    if (stream->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    /* Vulkan retains submitted command buffers independently of this handle.
     * Destroy therefore invalidates the host token without waiting. */
    nvk_graph_destroy_stream(context->handle, candidate);
    *link = stream->next;
    free(stream);
    return CUDA_SUCCESS;
}

CUresult cuStreamQuery(CUstream candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    uint64_t serial;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = stream_get_last_submission(candidate, context, &serial);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_stream(context->handle, candidate);
    if (result != CUDA_SUCCESS)
        return result;
    return query_submission(context, serial);
}

CUresult cuStreamSynchronize(CUstream candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    uint64_t serial;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = stream_get_last_submission(candidate, context, &serial);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_stream(context->handle, candidate);
    if (result != CUDA_SUCCESS)
        return result;
    result = wait_for_gpu(context, serial, context_wait_mode(context));
    return result == CUDA_SUCCESS
        ? reap_memory_pools(NULL, 0, true, NULL) : result;
}

CUresult cuStreamGetFlags(CUstream candidate, unsigned int *flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result;
    if (!flags)
        return CUDA_ERROR_INVALID_VALUE;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUstream stream = find_live_stream(candidate);
    result = validate_stream_for_context(candidate, context);
    if (result != CUDA_SUCCESS)
        return result;
    *flags = stream ? stream->flags : CU_STREAM_DEFAULT;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetPriority(CUstream candidate, int *priority)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result;
    if (!priority)
        return CUDA_ERROR_INVALID_VALUE;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUstream stream = find_live_stream(candidate);
    result = validate_stream_for_context(candidate, context);
    if (result != CUDA_SUCCESS)
        return result;
    *priority = stream ? stream->priority : 0;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetId(CUstream candidate, unsigned long long *stream_id)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!stream_id)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!candidate || candidate == CU_STREAM_LEGACY ||
        candidate == CU_STREAM_PER_THREAD) {
        CUcontext context;
        result = current_context(&context);
        if (result != CUDA_SUCCESS)
            return result;
        return get_special_stream_id(candidate == CU_STREAM_PER_THREAD
                                         ? CU_STREAM_PER_THREAD
                                         : CU_STREAM_LEGACY,
                                     context, stream_id);
    }

    CUstream stream = find_live_stream(candidate);
    if (!stream)
        return CUDA_ERROR_INVALID_HANDLE;
    if (!context_is_live(stream->context))
        return CUDA_ERROR_INVALID_CONTEXT;
    *stream_id = stream->id;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetDevice(CUstream candidate, CUdevice *device)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!device)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;

    CUcontext context = NULL;
    if (!candidate || candidate == CU_STREAM_LEGACY ||
        candidate == CU_STREAM_PER_THREAD) {
        result = current_context(&context);
        if (result != CUDA_SUCCESS)
            return result;
    } else {
        CUstream stream = find_live_stream(candidate);
        if (!stream)
            return CUDA_ERROR_INVALID_HANDLE;
        context = stream->context;
        if (!context_is_live(context))
            return CUDA_ERROR_INVALID_CONTEXT;
    }

    /* This backend currently exposes the RTX 3080 as device zero. */
    (void)context;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetCtx(CUstream candidate, CUcontext *context)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    *context = NULL;

    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;

    /* The NULL, legacy, and per-thread streams are resolved through the
     * calling thread's current context. A real stream carries its own. */
    if (!candidate || candidate == CU_STREAM_LEGACY ||
        candidate == CU_STREAM_PER_THREAD) {
        CUcontext current;
        result = current_context(&current);
        if (result != CUDA_SUCCESS)
            return result;
        *context = current->handle;
        return CUDA_SUCCESS;
    }

    CUstream stream = find_live_stream(candidate);
    if (!stream)
        return CUDA_ERROR_INVALID_HANDLE;
    if (!context_is_live(stream->context))
        return CUDA_ERROR_INVALID_CONTEXT;
    *context = stream->context->handle;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetCtx_v2(CUstream candidate,
                           CUcontext *context,
                           CUgreenCtx *green_context)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!green_context)
        return CUDA_ERROR_INVALID_VALUE;
    *green_context = NULL;
    return cuStreamGetCtx(candidate, context);
}

CUresult cuLaunchHostFunc(CUstream stream, CUhostFn function, void *data)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(&context);
    if (result == CUDA_SUCCESS)
        result = validate_stream_for_context(stream, context);
    CudaCaptureStream *capture = NULL;
    if (result == CUDA_SUCCESS)
        result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    if (!cuda_vk_supports_host_functions(context->vk))
        return CUDA_ERROR_NOT_SUPPORTED;
    if (capture)
        return nvk_graph_capture_host(capture, function, data);
    if (nvk_graph_replay_phase() == GRAPH_REPLAY_VALIDATE)
        return CUDA_SUCCESS;

    uint64_t serial = 0;
    char error[256] = {0};
    if (cuda_vk_launch_host(context->vk, function, data, &serial,
                            error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: host function enqueue failed: %s\n", error);
        return CUDA_ERROR_UNKNOWN;
    }
    record_stream_operation(context, stream, serial);
    return CUDA_SUCCESS;
}

CUresult nvk_graph_validate_event(CUevent candidate, bool wait)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    return wait ? validate_wait_event(candidate, context, NULL)
                : validate_event_for_context(candidate, context, NULL);
}

CUresult cuStreamWaitEvent(CUstream stream_candidate,
                           CUevent event_candidate,
                           unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUevent event;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream_candidate, context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_wait_event(event_candidate, context, &event);
    if (result != CUDA_SUCCESS)
        return result;
    if (flags != CU_EVENT_WAIT_DEFAULT && flags != CU_EVENT_WAIT_EXTERNAL)
        return CUDA_ERROR_INVALID_VALUE;
    bool captured;
    result = nvk_graph_wait_event(context->handle, stream_candidate, event_candidate,
                                  event->recorded, flags == CU_EVENT_WAIT_EXTERNAL, &captured);
    if (result != CUDA_SUCCESS || captured)
        return result;
    if (event->recorded)
        record_stream_operation(context, stream_candidate, event->submission);
    return CUDA_SUCCESS;
}

CUresult cuEventCreate(CUevent *event_out, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result;
    if (!event_out)
        return CUDA_ERROR_INVALID_VALUE;
    *event_out = NULL;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    const unsigned int supported_flags =
        CU_EVENT_DEFAULT | CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING;
    const unsigned int recognized_flags =
        CU_EVENT_DEFAULT | CU_EVENT_BLOCKING_SYNC |
        CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS;
    if ((flags & ~recognized_flags) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if ((flags & ~supported_flags) != 0)
        return CUDA_ERROR_NOT_SUPPORTED;

    CUevent created = calloc(1, sizeof(*created));
    if (!created)
        return CUDA_ERROR_OUT_OF_MEMORY;
    created->context = context;
    created->flags = flags;
    created->handle = nvk_cuda_handle_token();
    if (!created->handle) {
        free(created);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    created->next = g_events;
    g_events = created;
    *event_out = created->handle;
    return CUDA_SUCCESS;
}

CUresult cuEventDestroy_v2(CUevent candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUevent *link = &g_events;
    while (*link && (*link)->handle != candidate)
        link = &(*link)->next;
    if (!*link)
        return CUDA_ERROR_INVALID_HANDLE;
    CUevent event = *link;
    if (event->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    nvk_graph_destroy_event(context->handle, candidate);
    *link = event->next;
    cuda_vk_timestamp_release(event->timestamp);
    free(event);
    return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent candidate, CUstream stream_candidate)
{
    return cuEventRecordWithFlags(candidate, stream_candidate, CU_EVENT_RECORD_DEFAULT);
}

static CUresult flush_gpu_kernel_batch(CUcontext context)
{
    char error[512] = {0};
    if (cuda_vk_flush_kernel_batch(context->vk, error, sizeof(error)) == 0)
        return CUDA_SUCCESS;
    fprintf(stderr, "cuda_subset: grouped kernel submission failed: %s\n", error);
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuEventRecordWithFlags(CUevent candidate, CUstream stream_candidate,
                                 unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUevent event;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream_candidate, context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_event_for_context(candidate, context, &event);
    if (result != CUDA_SUCCESS)
        return result;
    if (flags != CU_EVENT_RECORD_DEFAULT && flags != CU_EVENT_RECORD_EXTERNAL)
        return CUDA_ERROR_INVALID_VALUE;
    bool captured;
    result = nvk_graph_record_event(context->handle, stream_candidate, candidate,
                                    flags == CU_EVENT_RECORD_EXTERNAL, &captured);
    if (result != CUDA_SUCCESS || captured)
        return result;
    /* Even an event without a Vulkan timestamp must finish its command
     * group here. Later launches must not become part of its fence. */
    result = flush_gpu_kernel_batch(context);
    if (result != CUDA_SUCCESS)
        return result;
    uint64_t serial = 0;
    if ((event->flags & CU_EVENT_DISABLE_TIMING) == 0 &&
        cuda_vk_supports_timestamps(context->vk)) {
        char error[512] = {0};
        if (cuda_vk_record_timestamp(context->vk, &event->timestamp, &serial,
                                    error, sizeof(error)) != 0) {
            fprintf(stderr, "cuda_subset: event timestamp record failed: %s\n", error);
            return CUDA_ERROR_UNKNOWN;
        }
    }
    event->submission = record_stream_operation(context, stream_candidate, serial);
    event->recorded = true;
    return CUDA_SUCCESS;
}

CUresult cuEventQuery(CUevent candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUevent event;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_event_for_context(candidate, context, &event);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_event(context->handle, candidate);
    if (result != CUDA_SUCCESS)
        return result;
    return event->recorded ? query_submission(context, event->submission)
                           : CUDA_SUCCESS;
}

CUresult cuEventSynchronize(CUevent candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUevent event;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_event_for_context(candidate, context, &event);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_event(context->handle, candidate);
    if (result != CUDA_SUCCESS)
        return result;
    if (event->recorded) {
        int mode = (event->flags & CU_EVENT_BLOCKING_SYNC)
                       ? CUDA_VK_WAIT_BLOCKING : context_wait_mode(context);
        result = wait_for_gpu(context, event->submission, mode);
    }
    return result == CUDA_SUCCESS
        ? reap_memory_pools(NULL, 0, true, NULL) : result;
}

CUresult cuEventElapsedTime(float *milliseconds,
                            CUevent start_candidate,
                            CUevent end_candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUevent start, end;
    CUresult result;
    if (!milliseconds)
        return CUDA_ERROR_INVALID_VALUE;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_event_for_context(start_candidate, context, &start);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_event_for_context(end_candidate, context, &end);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_event(context->handle, start_candidate);
    if (result == CUDA_SUCCESS)
        result = nvk_graph_check_event(context->handle, end_candidate);
    if (result != CUDA_SUCCESS)
        return result;
    if (!start->recorded || !end->recorded ||
        ((start->flags | end->flags) & CU_EVENT_DISABLE_TIMING) != 0)
        return CUDA_ERROR_INVALID_HANDLE;
    if (!start->timestamp || !end->timestamp)
        return CUDA_ERROR_NOT_SUPPORTED;

    const uint64_t later = start->submission > end->submission
                               ? start->submission : end->submission;
    result = query_submission(context, later);
    if (result != CUDA_SUCCESS)
        return result;
    switch (cuda_vk_elapsed_time(start->timestamp, end->timestamp, milliseconds)) {
    case VK_SUCCESS: return CUDA_SUCCESS;
    case VK_NOT_READY: return CUDA_ERROR_NOT_READY;
    default: return CUDA_ERROR_UNKNOWN;
    }
}

CUresult cuEventElapsedTime_v2(float *milliseconds, CUevent start, CUevent end)
{
    return cuEventElapsedTime(milliseconds, start, end);
}

static CUresult validate_stream_handle(CUstream stream, CUcontext context)
{
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!context_is_live(context))
        return CUDA_ERROR_INVALID_CONTEXT;
    return validate_stream_for_context(stream, context);
}

static CUresult stream_get_last_submission(CUstream stream,
                                      CUcontext context,
                                      uint64_t *serial)
{
    CUresult result;
    if (!serial)
        return CUDA_ERROR_INVALID_VALUE;
    result = validate_stream_handle(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!stream || stream == CU_STREAM_LEGACY) {
        *serial = context->default_submission;
        return CUDA_SUCCESS;
    }
    if (stream == CU_STREAM_PER_THREAD) {
        return context_thread_state_result(cuda_thread_context_ptds_get(
            (uintptr_t)context->handle, serial));
    }
    CUstream state = find_live_stream(stream);
    if (!state)
        return CUDA_ERROR_INVALID_HANDLE;
    *serial = state->last_submission;
    return CUDA_SUCCESS;
}

CUresult nvk_graph_stream_last_submission(CUcontext handle, CUstream stream,
                                          uint64_t *serial)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUcontext context = find_context_by_handle(handle);
    if (!context)
        return CUDA_ERROR_INVALID_CONTEXT;
    return stream_get_last_submission(stream, context, serial);
}

CUresult nvk_graph_flush_launches(CUcontext handle)
{
    CUcontext context = find_context_by_handle(handle);
    if (!context)
        return CUDA_ERROR_INVALID_CONTEXT;
    return flush_gpu_kernel_batch(context);
}

/* Callers have already validated the handle under the Driver state lock.
 * A marker records the dependencies of its stream even when it needs no new
 * Vulkan submission. A wait snapshots the event at the time of the call. */
static uint64_t record_stream_operation(CUcontext context,
                                       CUstream handle,
                                       uint64_t dependency)
{
    if (!handle || handle == CU_STREAM_LEGACY) {
        if (dependency > context->default_submission)
            context->default_submission = dependency;
        context->legacy_barrier = context->default_submission;
        return context->legacy_barrier;
    }
    if (handle == CU_STREAM_PER_THREAD) {
        if (dependency < context->legacy_barrier)
            dependency = context->legacy_barrier;
        uint64_t serial = 0;
        if (cuda_thread_context_ptds_record((uintptr_t)context->handle,
                                            dependency, &serial) !=
            CUDA_THREAD_STATE_SUCCESS)
            return 0;
        if (context->default_submission < serial)
            context->default_submission = serial;
        return serial;
    }
    CUstream stream = find_live_stream(handle);
    if (!stream)
        return 0;
    bool blocking = (stream->flags & CU_STREAM_NON_BLOCKING) == 0;
    if (blocking && dependency < context->legacy_barrier)
        dependency = context->legacy_barrier;
    if (dependency > stream->last_submission)
        stream->last_submission = dependency;
    if (blocking && context->default_submission < stream->last_submission)
        context->default_submission = stream->last_submission;
    return stream->last_submission;
}

static void collect_destroyed_pools(void)
{
    CUmemoryPool *link = &g_pools;
    while (*link) {
        CUmemoryPool pool = *link;
        if (pool->handle || pool->reserved != 0) {
            link = &pool->next;
            continue;
        }
        *link = pool->next;
        free(pool);
    }
}

static CUresult reap_memory_pools(CUmemoryPool trim_pool, uint64_t keep,
                                 bool apply_threshold, uint64_t *completed)
{
    uint64_t serial = 0;
    if (g_vk_context && (g_pending_frees || completed) &&
        cuda_vk_completed_serial(g_vk_context, &serial, NULL, 0) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (completed)
        *completed = serial;

    for (struct CudaAllocation **link = &g_allocations;
         *link && g_pending_frees;) {
        struct CudaAllocation *allocation = *link;
        CUmemoryPool pool = allocation->pool;
        uint64_t reserved = cuda_vk_buffer_reserved_bytes(allocation->vk);
        if (allocation->live || allocation->graph_references || allocation->release_serial > serial ||
            (pool && pool->handle &&
             !(trim_pool == pool && pool->reserved - reserved >= keep) &&
             !(apply_threshold && pool->reserved > pool->release_threshold))) {
            link = &allocation->next;
            continue;
        }
        if (cuda_vk_buffer_destroy_completed(allocation->vk,
                                             allocation->release_serial) != 0)
            return CUDA_ERROR_UNKNOWN;
        if (pool)
            pool->reserved -= reserved;
        if (allocation->graph_owner)
            g_graph_reserved -= reserved;
        *link = allocation->next;
        free(allocation);
        g_pending_frees--;
    }
    collect_destroyed_pools();
    if (g_primary_context && g_primary_context->preserved_async_allocations)
        return release_inactive_primary_context();
    return CUDA_SUCCESS;
}

static CUresult validate_pool_device(CUdevice device)
{
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    return device == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

static CUresult get_default_pool(CUdevice device)
{
    CUresult result = validate_pool_device(device);
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_default_pool.handle) {
        g_default_pool.handle = nvk_cuda_handle_token();
        if (!g_default_pool.handle)
            return CUDA_ERROR_OUT_OF_MEMORY;
        g_current_pool = &g_default_pool;
    }
    return CUDA_SUCCESS;
}

static CUresult find_memory_pool(CUmemoryPool handle, CUmemoryPool *out)
{
    CUresult result = validate_pool_device(0);
    if (result != CUDA_SUCCESS)
        return result;
    if (handle && handle == g_default_pool.handle) {
        *out = &g_default_pool;
        return CUDA_SUCCESS;
    }
    for (CUmemoryPool pool = g_pools; handle && pool; pool = pool->next) {
        if (pool->handle == handle) {
            *out = pool;
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuDeviceGetDefaultMemPool(CUmemoryPool *out, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = get_default_pool(device);
    if (result == CUDA_SUCCESS)
        *out = g_default_pool.handle;
    return result;
}

CUresult cuDeviceGetMemPool(CUmemoryPool *out, CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = get_default_pool(device);
    if (result == CUDA_SUCCESS)
        *out = g_current_pool->handle;
    return result;
}

CUresult cuDeviceSetMemPool(CUdevice device, CUmemoryPool handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = get_default_pool(device);
    if (result == CUDA_SUCCESS)
        result = find_memory_pool(handle, &pool);
    if (result == CUDA_SUCCESS)
        g_current_pool = pool;
    return result;
}

CUresult cuMemPoolCreate(CUmemoryPool *out, const CUmemPoolProps *props)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out || !props || props->allocType != CU_MEM_ALLOCATION_TYPE_PINNED)
        return CUDA_ERROR_INVALID_VALUE;
    if (props->location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
        props->handleTypes != CU_MEM_HANDLE_TYPE_NONE ||
        props->win32SecurityAttributes || props->usage)
        return CUDA_ERROR_NOT_SUPPORTED;
    const unsigned char zero[sizeof(props->reserved)] = {0};
    if (memcmp(props->reserved, zero, sizeof(zero)) != 0)
        return CUDA_ERROR_INVALID_VALUE;

    CUresult result = get_default_pool(props->location.id);
    if (result != CUDA_SUCCESS)
        return result;
    CUmemoryPool pool = calloc(1, sizeof(*pool));
    if (!pool)
        return CUDA_ERROR_OUT_OF_MEMORY;
    pool->handle = nvk_cuda_handle_token();
    if (!pool->handle) {
        free(pool);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    pool->limit = props->maxSize ? props->maxSize : UINT64_MAX;
    pool->reuse_follow_events = 1;
    pool->reuse_opportunistic = 1;
    pool->reuse_internal_dependencies = 1;
    pool->next = g_pools;
    g_pools = pool;
    *out = pool->handle;
    return CUDA_SUCCESS;
}

CUresult cuMemPoolDestroy(CUmemoryPool handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = find_memory_pool(handle, &pool);
    if (result != CUDA_SUCCESS)
        return result;
    if (pool == &g_default_pool)
        return CUDA_ERROR_INVALID_VALUE;
    if (g_current_pool == pool)
        g_current_pool = &g_default_pool;
    pool->handle = NULL;
    return reap_memory_pools(NULL, 0, false, NULL);
}

CUresult cuMemPoolTrimTo(CUmemoryPool handle, size_t keep)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = find_memory_pool(handle, &pool);
    return result == CUDA_SUCCESS
        ? reap_memory_pools(pool, keep, false, NULL) : result;
}

static uint64_t pool_used_bytes(CUmemoryPool pool, uint64_t completed)
{
    uint64_t used = 0;
    for (struct CudaAllocation *a = g_allocations; a; a = a->next) {
        if (a->pool == pool && (a->live || a->release_serial > completed))
            used += a->size;
    }
    return used;
}

static int *pool_reuse_flag(CUmemoryPool pool, CUmemPool_attribute attribute)
{
    switch (attribute) {
    case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES:
        return &pool->reuse_follow_events;
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC:
        return &pool->reuse_opportunistic;
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES:
        return &pool->reuse_internal_dependencies;
    default:
        return NULL;
    }
}

CUresult cuMemPoolGetAttribute(CUmemoryPool handle, CUmemPool_attribute attr, void *value)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = find_memory_pool(handle, &pool);
    if (result != CUDA_SUCCESS)
        return result;
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    int *flag = pool_reuse_flag(pool, attr);
    if (flag) {
        memcpy(value, flag, sizeof(*flag));
        return CUDA_SUCCESS;
    }
    uint64_t bytes;
    switch (attr) {
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD:
        bytes = pool->release_threshold;
        break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT:
        bytes = pool->reserved;
        break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH:
        bytes = pool->reserved_high;
        break;
    case CU_MEMPOOL_ATTR_USED_MEM_CURRENT: {
        uint64_t completed;
        result = reap_memory_pools(NULL, 0, false, &completed);
        if (result != CUDA_SUCCESS)
            return result;
        bytes = pool_used_bytes(pool, completed);
        break;
    }
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH:
        bytes = pool->used_high;
        break;
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
    memcpy(value, &bytes, sizeof(bytes));
    return CUDA_SUCCESS;
}

CUresult cuMemPoolSetAttribute(CUmemoryPool handle, CUmemPool_attribute attr, void *value)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = find_memory_pool(handle, &pool);
    if (result != CUDA_SUCCESS)
        return result;
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    int *flag = pool_reuse_flag(pool, attr);
    if (flag) {
        int enabled;
        memcpy(&enabled, value, sizeof(enabled));
        if (enabled != 0 && enabled != 1)
            return CUDA_ERROR_INVALID_VALUE;
        *flag = enabled;
        return CUDA_SUCCESS;
    }
    if (attr != CU_MEMPOOL_ATTR_RELEASE_THRESHOLD &&
        attr != CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH && attr != CU_MEMPOOL_ATTR_USED_MEM_HIGH)
        return CUDA_ERROR_INVALID_VALUE;
    uint64_t bytes;
    memcpy(&bytes, value, sizeof(bytes));
    if (attr == CU_MEMPOOL_ATTR_RELEASE_THRESHOLD) {
        pool->release_threshold = bytes;
        return CUDA_SUCCESS;
    }
    if (bytes != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (attr == CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH) {
        pool->reserved_high = pool->reserved;
    } else {
        result = cuMemPoolGetAttribute(handle, CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                                        &pool->used_high);
    }
    return result;
}

CUresult cuMemPoolSetAccess(CUmemoryPool handle, const CUmemAccessDesc *descs, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = find_memory_pool(handle, &pool);
    if (result != CUDA_SUCCESS)
        return result;
    if (count && !descs)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < count; ++i) {
        if (descs[i].location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
            descs[i].location.id != 0 ||
            descs[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemPoolGetAccess(CUmemAccess_flags *flags, CUmemoryPool handle, CUmemLocation *location)
{
    NVK_CUDA_DRIVER_GUARD();
    CUmemoryPool pool;
    CUresult result = find_memory_pool(handle, &pool);
    if (result != CUDA_SUCCESS)
        return result;
    if (!flags || !location || location->type != CU_MEM_LOCATION_TYPE_DEVICE ||
        location->id != 0)
        return CUDA_ERROR_INVALID_VALUE;
    *flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return CUDA_SUCCESS;
}

static CUresult create_device_allocation(CUcontext context, size_t bytes,
                                         struct CudaAllocation **out)
{
    CudaVkBuffer *buffer = NULL;
    char error[512] = {0};
    struct CudaAllocation *allocation = calloc(1, sizeof(*allocation));
    if (!allocation)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (cuda_vk_buffer_create(context->vk, bytes, &buffer, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: device allocation failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        free(allocation);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    uint64_t address = cuda_vk_buffer_address(buffer);
    if (!address || !cuda_vk_buffer_size(buffer)) {
        cuda_vk_buffer_destroy_completed(buffer, 0);
        free(allocation);
        return CUDA_ERROR_UNKNOWN;
    }
    allocation->context = context;
    allocation->address = address;
    allocation->size = bytes;
    allocation->vk = buffer;
    allocation->live = true;
    *out = allocation;
    return CUDA_SUCCESS;
}

static void register_allocation(struct CudaAllocation *allocation)
{
    allocation->next = g_allocations;
    g_allocations = allocation;
}

static CUresult get_vmm_context(CUcontext *context, bool mutates)
{
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!cuda_vk_sparse_vmm_supported((*context)->vk))
        return CUDA_ERROR_NOT_SUPPORTED;
    return mutates ? nvk_graph_check_context((*context)->handle, true) : CUDA_SUCCESS;
}

static CUresult validate_vmm_properties(const CUmemAllocationProp *prop)
{
    if (!prop || prop->win32HandleMetaData ||
        memcmp(prop->allocFlags.reserved, (unsigned char[4]){0}, 4) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
        prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
        prop->requestedHandleTypes != CU_MEM_HANDLE_TYPE_NONE ||
        prop->allocFlags.compressionType || prop->allocFlags.gpuDirectRDMACapable ||
        prop->allocFlags.usage)
        return CUDA_ERROR_NOT_SUPPORTED;
    return valid_device(prop->location.id) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

static CUresult vmm_backend_result(VkResult result)
{
    switch (result) {
    case VK_SUCCESS: return CUDA_SUCCESS;
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    case VK_ERROR_OUT_OF_HOST_MEMORY: return CUDA_ERROR_OUT_OF_MEMORY;
    case VK_ERROR_FEATURE_NOT_PRESENT: return CUDA_ERROR_NOT_SUPPORTED;
    default: return CUDA_ERROR_UNKNOWN;
    }
}

static struct CudaAllocation **find_vmm_reservation(CUcontext context, CUdeviceptr ptr,
                                                    size_t size)
{
    for (struct CudaAllocation **link = &g_allocations; *link; link = &(*link)->next) {
        struct CudaAllocation *entry = *link;
        if (entry->vmm_reserved && entry->context == context && ptr >= entry->address &&
            ptr - entry->address < entry->size &&
            size <= entry->size - (ptr - entry->address))
            return link;
    }
    return NULL;
}

static struct CudaVmmPhysical *find_vmm_physical(CUcontext context,
                                                 CUmemGenericAllocationHandle handle)
{
    for (struct CudaVmmPhysical *p = context->vmm_physical; p; p = p->next)
        if (p->handle == handle)
            return p;
    return NULL;
}

static void destroy_vmm_physical(CUcontext context, struct CudaVmmPhysical *physical)
{
    struct CudaVmmPhysical **link = &context->vmm_physical;
    while (*link != physical)
        link = &(*link)->next;
    *link = physical->next;
    cuda_vk_sparse_memory_destroy(physical->memory);
    free(physical);
}

static struct CudaVmmMapping **find_vmm_mapping_link(struct CudaAllocation *allocation,
                                                     CUdeviceptr ptr)
{
    struct CudaVmmMapping **link = &allocation->vmm_mappings;
    while (*link && (*link)->address + (*link)->physical->size <= ptr)
        link = &(*link)->next;
    return link;
}

CUresult cuMemGetAllocationGranularity(size_t *granularity, const CUmemAllocationProp *prop,
                                        CUmemAllocationGranularity_flags option)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!granularity || (option != CU_MEM_ALLOC_GRANULARITY_MINIMUM &&
                         option != CU_MEM_ALLOC_GRANULARITY_RECOMMENDED))
        return CUDA_ERROR_INVALID_VALUE;
    result = validate_vmm_properties(prop);
    if (result != CUDA_SUCCESS)
        return result;
    result = ensure_vulkan_context();
    if (result != CUDA_SUCCESS)
        return result;
    if (!cuda_vk_sparse_vmm_supported(g_vk_context))
        return CUDA_ERROR_NOT_SUPPORTED;
    *granularity = CUDA_VK_SPARSE_PAGE_SIZE;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment,
                             CUdeviceptr addr, unsigned long long flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    const size_t page = (size_t)getpagesize();
    if (!ptr || !size || size % page || addr % page || flags ||
        (alignment && (alignment & (alignment - 1))))
        return CUDA_ERROR_INVALID_VALUE;

    if (alignment < CUDA_VK_SPARSE_PAGE_SIZE)
        alignment = CUDA_VK_SPARSE_PAGE_SIZE;
    size_t padding = alignment - CUDA_VK_SPARSE_PAGE_SIZE;
    if (size > SIZE_MAX - padding - (CUDA_VK_SPARSE_PAGE_SIZE - 1))
        return CUDA_ERROR_OUT_OF_MEMORY;
    size_t rounded = (size + CUDA_VK_SPARSE_PAGE_SIZE - 1) & ~(size_t)(CUDA_VK_SPARSE_PAGE_SIZE - 1);
    struct CudaAllocation *allocation = calloc(1, sizeof(*allocation));
    if (!allocation)
        return CUDA_ERROR_OUT_OF_MEMORY;
    result = vmm_backend_result(cuda_vk_sparse_buffer_create(context->vk, rounded + padding,
                                                            &allocation->vk));
    if (result != CUDA_SUCCESS) {
        free(allocation);
        return result;
    }
    CUdeviceptr base = cuda_vk_buffer_address(allocation->vk);
    size_t offset = (alignment - (base & (alignment - 1))) & (alignment - 1);
    allocation->address = base + offset;
    allocation->size = size;
    allocation->context = context;
    allocation->buffer_offset = offset;
    allocation->vmm_reserved = true;
    allocation->live = true;
    register_allocation(allocation);
    *ptr = allocation->address;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaAllocation **link = find_vmm_reservation(context, ptr, size);
    if (!link || (*link)->address != ptr || (*link)->size != size || (*link)->vmm_mappings)
        return CUDA_ERROR_INVALID_VALUE;
    struct CudaAllocation *allocation = *link;
    *link = allocation->next;
    cuda_vk_buffer_destroy(allocation->vk);
    free(allocation);
    return CUDA_SUCCESS;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                     const CUmemAllocationProp *prop, unsigned long long flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    if (!handle || !size || size % CUDA_VK_SPARSE_PAGE_SIZE || flags)
        return CUDA_ERROR_INVALID_VALUE;
    result = validate_vmm_properties(prop);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaVmmPhysical *physical = calloc(1, sizeof(*physical));
    if (!physical)
        return CUDA_ERROR_OUT_OF_MEMORY;
    physical->handle = (CUmemGenericAllocationHandle)(uintptr_t)nvk_cuda_handle_token();
    if (!physical->handle) {
        free(physical);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    result = vmm_backend_result(cuda_vk_sparse_memory_create(context->vk, size,
                                                            &physical->memory));
    if (result != CUDA_SUCCESS) {
        free(physical);
        return result;
    }
    physical->properties = *prop;
    physical->size = size;
    physical->references = 1;
    physical->next = context->vmm_physical;
    context->vmm_physical = physical;
    *handle = physical->handle;
    return CUDA_SUCCESS;
}

CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *prop,
                                                 CUmemGenericAllocationHandle handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, false);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaVmmPhysical *physical = find_vmm_physical(context, handle);
    if (!prop || !physical || !physical->references)
        return CUDA_ERROR_INVALID_VALUE;
    *prop = physical->properties;
    return CUDA_SUCCESS;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaVmmPhysical *physical = find_vmm_physical(context, handle);
    if (!physical || !physical->references)
        return CUDA_ERROR_INVALID_VALUE;
    if (--physical->references == 0 && !physical->mappings)
        destroy_vmm_physical(context, physical);
    return CUDA_SUCCESS;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  CUmemGenericAllocationHandle handle, unsigned long long flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    if (ptr % CUDA_VK_SPARSE_PAGE_SIZE || !size || size % CUDA_VK_SPARSE_PAGE_SIZE || offset || flags)
        return CUDA_ERROR_INVALID_VALUE;
    struct CudaAllocation **reservation = find_vmm_reservation(context, ptr, size);
    struct CudaVmmPhysical *physical = find_vmm_physical(context, handle);
    if (!reservation || !physical || !physical->references || size != physical->size)
        return CUDA_ERROR_INVALID_VALUE;
    struct CudaVmmMapping **link = find_vmm_mapping_link(*reservation, ptr);
    if (*link && (*link)->address < ptr + size)
        return CUDA_ERROR_INVALID_VALUE;
    if (physical->mappings && !cuda_vk_sparse_alias_supported(context->vk))
        return CUDA_ERROR_NOT_SUPPORTED;
    if (physical->mappings == SIZE_MAX)
        return CUDA_ERROR_OUT_OF_MEMORY;

    struct CudaVmmMapping *mapping = calloc(1, sizeof(*mapping));
    if (!mapping)
        return CUDA_ERROR_OUT_OF_MEMORY;
    mapping->address = ptr;
    mapping->physical = physical;
    mapping->next = *link;
    *link = mapping;
    physical->mappings++;
    return CUDA_SUCCESS;
}

static CUresult set_vmm_access(struct CudaAllocation *allocation, CUdeviceptr ptr,
                               size_t size, bool writable)
{
    struct CudaVmmMapping *first = *find_vmm_mapping_link(allocation, ptr);
    uint32_t count = 0;
    CUdeviceptr cursor = ptr;
    struct CudaVmmMapping *mapping = first;
    while (cursor < ptr + size) {
        if (!mapping || mapping->address > cursor)
            return CUDA_ERROR_INVALID_VALUE;
        if (mapping->address != cursor || mapping->physical->size > ptr + size - cursor)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (mapping->writable != writable)
            count++;
        cursor += mapping->physical->size;
        mapping = mapping->next;
    }
    if (!count)
        return CUDA_SUCCESS;
    CudaVkSparseBinding *bindings = calloc(count, sizeof(*bindings));
    if (!bindings)
        return CUDA_ERROR_OUT_OF_MEMORY;
    uint32_t index = 0;
    for (mapping = first; mapping && mapping->address < cursor; mapping = mapping->next) {
        if (mapping->writable == writable)
            continue;
        bindings[index++] = (CudaVkSparseBinding){
            .offset = allocation->buffer_offset + mapping->address - allocation->address,
            .size = mapping->physical->size,
            .memory = writable ? mapping->physical->memory : NULL,
        };
    }
    CUresult result = vmm_backend_result(cuda_vk_sparse_buffer_bind(allocation->vk, bindings, count));
    free(bindings);
    if (result == CUDA_SUCCESS)
        for (mapping = first; mapping && mapping->address < cursor; mapping = mapping->next)
            mapping->writable = writable;
    return result;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    if (!desc || count != 1 || !size || ptr % CUDA_VK_SPARSE_PAGE_SIZE || size % CUDA_VK_SPARSE_PAGE_SIZE)
        return CUDA_ERROR_INVALID_VALUE;
    if (desc->location.type != CU_MEM_LOCATION_TYPE_DEVICE || desc->location.id != 0 ||
        (desc->flags != CU_MEM_ACCESS_FLAGS_PROT_NONE &&
         desc->flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE))
        return CUDA_ERROR_NOT_SUPPORTED;
    struct CudaAllocation **reservation = find_vmm_reservation(context, ptr, size);
    return reservation ? set_vmm_access(*reservation, ptr, size,
                                        desc->flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
                       : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemGetAccess(unsigned long long *flags, const CUmemLocation *location, CUdeviceptr ptr)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (!flags || !location || location->type != CU_MEM_LOCATION_TYPE_DEVICE || location->id != 0)
        return CUDA_ERROR_INVALID_VALUE;
    struct CudaAllocation **reservation = find_vmm_reservation(context, ptr, 1);
    if (!reservation)
        return CUDA_ERROR_INVALID_VALUE;
    *flags = vmm_range_writable(*reservation, ptr, 1) ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                                                    : CU_MEM_ACCESS_FLAGS_PROT_NONE;
    return CUDA_SUCCESS;
}

CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle, void *ptr)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, false);
    if (result != CUDA_SUCCESS)
        return result;
    const CUdeviceptr address = (CUdeviceptr)(uintptr_t)ptr;
    struct CudaAllocation **reservation = find_vmm_reservation(context, address, 1);
    if (!handle || !reservation)
        return CUDA_ERROR_INVALID_VALUE;
    struct CudaVmmMapping *mapping = *find_vmm_mapping_link(*reservation, address);
    if (!mapping || address < mapping->address)
        return CUDA_ERROR_INVALID_VALUE;
    if (mapping->physical->references == SIZE_MAX)
        return CUDA_ERROR_OUT_OF_MEMORY;
    mapping->physical->references++;
    *handle = mapping->physical->handle;
    return CUDA_SUCCESS;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_vmm_context(&context, true);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaAllocation **reservation = find_vmm_reservation(context, ptr, size);
    if (!size || !reservation)
        return CUDA_ERROR_INVALID_VALUE;
    struct CudaVmmMapping **link = find_vmm_mapping_link(*reservation, ptr);
    struct CudaVmmMapping *mapping = *link;
    if (!mapping || mapping->address != ptr || mapping->physical->size != size)
        return CUDA_ERROR_INVALID_VALUE;
    result = set_vmm_access(*reservation, ptr, size, false);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaVmmPhysical *physical = mapping->physical;
    physical->mappings--;
    *link = mapping->next;
    free(mapping);
    if (!physical->references && !physical->mappings)
        destroy_vmm_physical(context, physical);
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc_v2(CUdeviceptr *device_pointer, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(&context);
    if (result == CUDA_SUCCESS)
        result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (!device_pointer || bytes == 0)
        return CUDA_ERROR_INVALID_VALUE;
    result = reap_memory_pools(NULL, 0, false, NULL);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaAllocation *allocation;
    result = create_device_allocation(context, bytes, &allocation);
    if (result == CUDA_SUCCESS) {
        register_allocation(allocation);
        *device_pointer = allocation->address;
    }
    return result;
}

static CUresult get_async_allocation_context(CUcontext *context, CUstream stream)
{
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(context);
    if (result == CUDA_SUCCESS)
        result = validate_stream_for_context(stream, *context);
    return result;
}

static struct CudaAllocation *find_pool_block(CUmemoryPool pool, CUcontext context,
                                              CUstream stream, size_t bytes,
                                              uint64_t completed)
{
    uint64_t dependency = record_stream_operation(context, stream, 0);
    CUstream canonical_stream = stream ? stream : CU_STREAM_LEGACY;
    struct CudaAllocation *best = NULL;
    size_t best_capacity = SIZE_MAX;
    for (struct CudaAllocation *a = g_allocations; a; a = a->next) {
        if (a->live || a->pool != pool || a->context != context)
            continue;
        size_t capacity = cuda_vk_buffer_size(a->vk);
        if (capacity < bytes || capacity > best_capacity)
            continue;
        if (a->release_stream != canonical_stream &&
            !(pool->reuse_follow_events && a->release_serial <= dependency) &&
            !(pool->reuse_opportunistic && a->release_serial <= completed) &&
            !pool->reuse_internal_dependencies)
            continue;
        best = a;
        best_capacity = capacity;
        if (capacity == bytes)
            break;
    }
    return best;
}

static CUresult alloc_from_pool(CUdeviceptr *out, size_t bytes, CUmemoryPool handle,
                                bool use_current, CUstream stream)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = get_async_allocation_context(&context, stream);
    if (result != CUDA_SUCCESS)
        return result;
    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    CUmemoryPool pool;
    if (use_current) {
        result = get_default_pool(0);
        pool = g_current_pool;
    } else {
        result = find_memory_pool(handle, &pool);
    }
    if (result != CUDA_SUCCESS)
        return result;
    *out = 0;
    if (bytes == 0)
        return CUDA_SUCCESS;
    if (bytes > pool->limit)
        return CUDA_ERROR_OUT_OF_MEMORY;

    if (capture)
        return nvk_graph_capture_alloc(capture, bytes, out);

    uint64_t completed;
    result = reap_memory_pools(NULL, 0, false, &completed);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaAllocation *allocation = find_pool_block(pool, context, stream,
                                                        bytes, completed);
    if (allocation) {
        record_stream_operation(context, stream, allocation->release_serial);
        allocation->size = bytes;
        allocation->live = true;
        g_pending_frees--;
    } else {
        result = create_device_allocation(context, bytes, &allocation);
        if (result == CUDA_ERROR_OUT_OF_MEMORY) {
            uint64_t previous = pool->reserved;
            result = reap_memory_pools(pool, 0, false, &completed);
            if (result == CUDA_SUCCESS)
                result = pool->reserved < previous
                    ? create_device_allocation(context, bytes, &allocation)
                    : CUDA_ERROR_OUT_OF_MEMORY;
        }
        if (result != CUDA_SUCCESS)
            return result;
        uint64_t backing_size = cuda_vk_buffer_reserved_bytes(allocation->vk);
        if (backing_size > pool->limit - pool->reserved) {
            result = reap_memory_pools(pool, 0, false, &completed);
            if (result != CUDA_SUCCESS || backing_size > pool->limit - pool->reserved) {
                cuda_vk_buffer_destroy_completed(allocation->vk, 0);
                free(allocation);
                return result == CUDA_SUCCESS ? CUDA_ERROR_OUT_OF_MEMORY : result;
            }
        }
        allocation->pool = pool;
        pool->reserved += backing_size;
        if (pool->reserved > pool->reserved_high)
            pool->reserved_high = pool->reserved;
        register_allocation(allocation);
    }
    uint64_t used = pool_used_bytes(pool, completed);
    if (used > pool->used_high)
        pool->used_high = used;
    *out = allocation->address;
    return CUDA_SUCCESS;
}

CUresult cuMemAllocAsync(CUdeviceptr *out, size_t bytes, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return alloc_from_pool(out, bytes, NULL, true, stream);
}

CUresult cuMemAllocFromPoolAsync(CUdeviceptr *out, size_t bytes, CUmemoryPool pool, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return alloc_from_pool(out, bytes, pool, false, stream);
}

static void retire_device_allocation(struct CudaAllocation *allocation, CUstream stream)
{
    CUcontext context = allocation->context;
    /* Kernels receive raw device addresses. The single ordered physical queue
     * lets its last submitted serial cover every earlier use of the address. */
    uint64_t previous_work = cuda_vk_submitted_serial(context->vk);
    allocation->release_serial = record_stream_operation(context, stream, previous_work);
    allocation->release_stream = stream ? stream : CU_STREAM_LEGACY;
    allocation->live = false;
    if (allocation->graph_owner)
        g_graph_used -= allocation->size;
    if (!allocation->graph_references)
        g_pending_frees++;
}

CUresult cuMemFreeAsync(CUdeviceptr address, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = get_async_allocation_context(&context, stream);
    if (result != CUDA_SUCCESS)
        return result;
    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS || address == 0)
        return result;
    if (capture)
        return nvk_graph_capture_free(capture, address);
    for (struct CudaAllocation *a = g_allocations; a; a = a->next) {
        if (a->live && a->context == context && a->address == address) {
            if (a->module_owner || a->vmm_reserved ||
                (a->free_node_owner == a->graph_owner && a->free_node_owner))
                return CUDA_ERROR_INVALID_VALUE;
            retire_device_allocation(a, stream);
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult nvk_graph_reserve_allocation(CUcontext handle, CUgraph owner,
                                      bool capturing, size_t bytes,
                                      CudaGraphAllocation **out, CUdeviceptr *address)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context = find_context_by_handle(handle);
    if (!context)
        return CUDA_ERROR_INVALID_CONTEXT;
    CUresult result = reap_memory_pools(NULL, 0, false, NULL);
    if (result != CUDA_SUCCESS)
        return result;
    CudaGraphAllocation *allocation;
    result = create_device_allocation(context, bytes, &allocation);
    if (result != CUDA_SUCCESS)
        return result;
    uint64_t backing = cuda_vk_buffer_reserved_bytes(allocation->vk);
    if (backing > UINT64_MAX - g_graph_reserved) {
        cuda_vk_buffer_destroy_completed(allocation->vk, 0);
        free(allocation);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    /* A graph node exposes its pointer before launch. Hold the NVK buffer at
     * that address for the node's lifetime; publish its CUDA liveness only
     * when the allocation node executes. */
    allocation->live = false;
    allocation->graph_owner = owner;
    allocation->capture_owner = capturing ? owner : NULL;
    allocation->graph_references = 1;
    g_graph_reserved += backing;
    if (g_graph_reserved > g_graph_reserved_high)
        g_graph_reserved_high = g_graph_reserved;
    register_allocation(allocation);
    *address = allocation->address;
    *out = allocation;
    return CUDA_SUCCESS;
}

CudaGraphAllocation *nvk_graph_find_allocation(CUcontext context, CUdeviceptr address)
{
    for (CudaGraphAllocation *a = g_allocations; a; a = a->next)
        if (a->context->handle == context && a->address == address &&
            a->graph_owner && (a->graph_references || a->live))
            return a;
    return NULL;
}

bool nvk_graph_hold_free(CudaGraphAllocation *block, CUgraph graph, bool capturing)
{
    if (!block || block->free_node_owner ||
        (block->capture_owner ? block->capture_owner != graph : capturing))
        return false;
    block->free_node_owner = graph;
    block->graph_references++;
    return true;
}

void nvk_graph_release_allocation(CudaGraphAllocation *block, bool free_node)
{
    if (free_node)
        block->free_node_owner = NULL;
    if (--block->graph_references == 0 && !block->live) {
        g_pending_frees++;
        (void)reap_memory_pools(NULL, 0, false, NULL);
    }
}

void nvk_graph_end_allocation_capture(CudaGraphAllocation *block)
{
    block->capture_owner = NULL;
}

void nvk_graph_clear_allocation_validation(CudaGraphAllocation *block)
{
    block->validation_set = false;
}

static void graph_allocation_live(CudaGraphAllocation *block, bool live)
{
    if (nvk_graph_replay_phase() == GRAPH_REPLAY_VALIDATE) {
        block->validation_set = true;
        block->validation_live = live;
        return;
    }
    block->live = live;
    if (live) {
        g_graph_used += block->size;
        if (g_graph_used > g_graph_used_high)
            g_graph_used_high = g_graph_used;
    } else {
        g_graph_used -= block->size;
    }
}

CUresult nvk_graph_allocate_on_launch(CudaGraphAllocation *block, CUstream stream,
                                      bool auto_free)
{
    NVK_CUDA_DRIVER_GUARD();
    if (device_allocation_live(block)) {
        if (!auto_free)
            return CUDA_ERROR_INVALID_VALUE;
        /* The old lifetime ends before the new work on the shared submit
         * queue. The reserved buffer retains its address across launches. */
        return CUDA_SUCCESS;
    }
    graph_allocation_live(block, true);
    if (nvk_graph_replay_phase() == GRAPH_REPLAY_ENQUEUE)
        record_stream_operation(block->context, stream, block->release_serial);
    return CUDA_SUCCESS;
}

CUresult nvk_graph_free_on_launch(CudaGraphAllocation *block, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!device_allocation_live(block))
        return CUDA_ERROR_INVALID_VALUE;
    if (nvk_graph_replay_phase() == GRAPH_REPLAY_VALIDATE)
        graph_allocation_live(block, false);
    else
        retire_device_allocation(block, stream);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGraphMemTrim(CUdevice device)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = validate_pool_device(device);
    return result == CUDA_SUCCESS ? reap_memory_pools(NULL, 0, false, NULL) : result;
}

CUresult cuDeviceGetGraphMemAttribute(CUdevice device, CUgraphMem_attribute attr, void *value)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = validate_pool_device(device);
    if (result != CUDA_SUCCESS)
        return result;
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    uint64_t bytes;
    switch (attr) {
    case CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT:
        bytes = g_graph_used;
        break;
    case CU_GRAPH_MEM_ATTR_USED_MEM_HIGH:
        bytes = g_graph_used_high;
        break;
    case CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT:
        bytes = g_graph_reserved;
        break;
    case CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH:
        bytes = g_graph_reserved_high;
        break;
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
    memcpy(value, &bytes, sizeof(bytes));
    return CUDA_SUCCESS;
}

CUresult cuDeviceSetGraphMemAttribute(CUdevice device, CUgraphMem_attribute attr, void *value)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = validate_pool_device(device);
    if (result != CUDA_SUCCESS)
        return result;
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    uint64_t reset;
    memcpy(&reset, value, sizeof(reset));
    if (reset != 0)
        return CUDA_ERROR_INVALID_VALUE;
    switch (attr) {
    case CU_GRAPH_MEM_ATTR_USED_MEM_HIGH:
        g_graph_used_high = g_graph_used;
        return CUDA_SUCCESS;
    case CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH:
        g_graph_reserved_high = g_graph_reserved;
        return CUDA_SUCCESS;
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
}

CUresult cuMemHostAlloc(void **pointer, size_t bytes, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CudaVkBuffer *buffer = NULL;
    void *mapped = NULL;
    char error[512] = {0};
    if (!pointer || bytes == 0)
        return CUDA_ERROR_INVALID_VALUE;
    *pointer = NULL;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    if ((flags & ~(unsigned int)(CU_MEMHOSTALLOC_PORTABLE |
                                 CU_MEMHOSTALLOC_DEVICEMAP |
                                 CU_MEMHOSTALLOC_WRITECOMBINED)) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if ((flags & ~(unsigned int)(CU_MEMHOSTALLOC_PORTABLE |
                                 CU_MEMHOSTALLOC_DEVICEMAP)) != 0)
        return CUDA_ERROR_NOT_SUPPORTED;

    struct CudaHostAllocation *allocation = calloc(1, sizeof(*allocation));
    if (!allocation)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (cuda_vk_buffer_create_pinned(context->vk, bytes,
                                     (flags & CU_MEMHOSTALLOC_DEVICEMAP) != 0,
                                     &buffer, &mapped,
                                     error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: pinned host allocation failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        free(allocation);
        return error[0] &&
                       (strstr(error, "out of memory") ||
                        strstr(error, "VK_ERROR_OUT_OF_HOST_MEMORY") ||
                        strstr(error, "VK_ERROR_OUT_OF_DEVICE_MEMORY"))
                   ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_ERROR_NOT_SUPPORTED;
    }
    allocation->context = context;
    allocation->pointer = mapped;
    allocation->size = bytes;
    allocation->flags = flags;
    allocation->vk = buffer;
    allocation->next = g_host_allocations;
    g_host_allocations = allocation;
    *pointer = mapped;
    return CUDA_SUCCESS;
}

CUresult cuMemAllocHost_v2(void **pointer, size_t bytes)
{
    return cuMemHostAlloc(pointer, bytes, 0);
}

CUresult cuMemFreeHost(void *pointer)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaHostAllocation **link;
    char error[512] = {0};
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (!pointer)
        return CUDA_ERROR_INVALID_VALUE;

    for (link = &g_host_allocations; *link; link = &(*link)->next) {
        struct CudaHostAllocation *allocation = *link;
        if (allocation->pointer != pointer)
            continue;
        if (allocation->registered)
            return CUDA_ERROR_INVALID_VALUE;
        if (allocation->context != context)
            return CUDA_ERROR_INVALID_CONTEXT;
        if (cuda_vk_synchronize(context->vk, error, sizeof(error)) != 0) {
            fprintf(stderr, "cuda_subset: pinned host free could not synchronize: %s\n",
                    error[0] ? error : "unknown Vulkan backend error");
            return CUDA_ERROR_UNKNOWN;
        }
        *link = allocation->next;
        cuda_vk_buffer_destroy(allocation->vk);
        free(allocation);
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemHostRegister_v2(void *pointer, size_t bytes, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    uintptr_t lock_start = 0;
    size_t lock_size = 0;
    bool intersects = false;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (!pointer || !bytes || host_range_wraps(pointer, bytes))
        return CUDA_ERROR_INVALID_VALUE;

    const unsigned int supported_flags = CU_MEMHOSTREGISTER_PORTABLE |
                                         CU_MEMHOSTREGISTER_READ_ONLY;
    const unsigned int known_flags = supported_flags |
                                     CU_MEMHOSTREGISTER_DEVICEMAP |
                                     CU_MEMHOSTREGISTER_IOMEMORY;
    if (flags & ~known_flags)
        return CUDA_ERROR_INVALID_VALUE;
    if (flags & (CU_MEMHOSTREGISTER_DEVICEMAP |
                 CU_MEMHOSTREGISTER_IOMEMORY))
        return CUDA_ERROR_NOT_SUPPORTED;

    (void)find_host_range(pointer, bytes, &intersects);
    if (intersects)
        return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;

    vm_prot_t required_protection = VM_PROT_READ;
    if ((flags & CU_MEMHOSTREGISTER_READ_ONLY) == 0)
        required_protection |= VM_PROT_WRITE;
    if (!host_range_has_protection(pointer, bytes, required_protection))
        return CUDA_ERROR_INVALID_VALUE;

    struct CudaHostAllocation *allocation = calloc(1, sizeof(*allocation));
    if (!allocation)
        return CUDA_ERROR_OUT_OF_MEMORY;
    result = host_lock_page_range(pointer, bytes, &lock_start, &lock_size);
    if (result != CUDA_SUCCESS) {
        free(allocation);
        return result;
    }

    allocation->context = (flags & CU_MEMHOSTREGISTER_PORTABLE)
                              ? NULL : context;
    allocation->pointer = pointer;
    allocation->size = bytes;
    allocation->flags = flags;
    allocation->lock_start = lock_start;
    allocation->lock_size = lock_size;
    allocation->registered = true;
    allocation->next = g_host_allocations;
    g_host_allocations = allocation;
    return CUDA_SUCCESS;
}

CUresult cuMemHostUnregister(void *pointer)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (!pointer)
        return CUDA_ERROR_INVALID_VALUE;

    struct CudaHostAllocation **link = &g_host_allocations;
    while (*link) {
        struct CudaHostAllocation *allocation = *link;
        if (allocation->pointer != pointer) {
            link = &allocation->next;
            continue;
        }
        if (!allocation->registered)
            return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
        if (!host_allocation_context_matches(allocation, context))
            return CUDA_ERROR_INVALID_CONTEXT;
        if (munlock((const void *)allocation->lock_start,
                    allocation->lock_size) != 0)
            return CUDA_ERROR_UNKNOWN;
        *link = allocation->next;
        free(allocation);
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
}

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *device_pointer,
                                      void *host_pointer,
                                      unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!device_pointer)
        return CUDA_ERROR_INVALID_VALUE;
    *device_pointer = 0;
    if (!host_pointer || flags != 0)
        return CUDA_ERROR_INVALID_VALUE;

    struct CudaHostAllocation *allocation = find_host_range(
        host_pointer, 1, NULL);
    if (!allocation)
        return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
    if (!host_allocation_context_matches(allocation, context))
        return CUDA_ERROR_INVALID_CONTEXT;
    if (allocation->registered || !allocation->vk)
        return CUDA_ERROR_NOT_SUPPORTED;

    uintptr_t offset = (uintptr_t)host_pointer -
                       (uintptr_t)allocation->pointer;
    uint64_t address = cuda_vk_buffer_address(allocation->vk);
    if (!address || offset >= allocation->size ||
        offset > UINT64_MAX - address ||
        !cuda_vk_context_device_address_is_guarded(
            context->vk, address + offset, 1))
        return CUDA_ERROR_NOT_SUPPORTED;
    *device_pointer = address + offset;
    return CUDA_SUCCESS;
}

CUresult cuPointerGetAttribute(void *data, CUpointer_attribute attribute,
                               CUdeviceptr pointer)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!data || !pointer)
        return CUDA_ERROR_INVALID_VALUE;

    switch (attribute) {
    case CU_POINTER_ATTRIBUTE_CONTEXT: {
        struct CudaAllocation *device_allocation = NULL;
        size_t offset = 0;
        if (find_buffer_range_scoped(context, pointer, 1, &device_allocation, &offset, NULL, true) ==
            CUDA_SUCCESS) {
            (void)device_allocation;
            (void)offset;
            *(CUcontext *)data = context->handle;
            return CUDA_SUCCESS;
        }
        struct CudaHostAllocation *host_allocation = find_host_range(
            (const void *)(uintptr_t)pointer, 1, NULL);
        if (host_allocation) {
            if (!host_allocation_context_matches(host_allocation, context))
                return CUDA_ERROR_INVALID_CONTEXT;
            *(CUcontext *)data = context->handle;
            return CUDA_SUCCESS;
        }
        return CUDA_ERROR_INVALID_VALUE;
    }
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: {
        struct CudaAllocation *device_allocation = NULL;
        if (find_buffer_range_scoped(context, pointer, 1, &device_allocation, NULL, NULL, true) ==
            CUDA_SUCCESS) {
            *(unsigned int *)data = CU_MEMORYTYPE_DEVICE;
            return CUDA_SUCCESS;
        }
        struct CudaHostAllocation *host_allocation = find_host_range(
            (const void *)(uintptr_t)pointer, 1, NULL);
        if (host_allocation) {
            if (!host_allocation_context_matches(host_allocation, context))
                return CUDA_ERROR_INVALID_CONTEXT;
            *(unsigned int *)data = CU_MEMORYTYPE_HOST;
            return CUDA_SUCCESS;
        }
        return CUDA_ERROR_INVALID_VALUE;
    }
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR:
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE: {
        struct CudaAllocation *device_allocation = NULL;
        struct CudaHostAllocation *host_allocation = NULL;
        uint64_t base = 0;
        size_t size = 0;
        if (find_buffer_range_scoped(context, pointer, 1, &device_allocation, NULL, NULL, true) ==
            CUDA_SUCCESS) {
            base = device_allocation->address;
            size = device_allocation->size;
        } else {
            host_allocation = find_host_range(
                (const void *)(uintptr_t)pointer, 1, NULL);
            if (!host_allocation)
                return CUDA_ERROR_INVALID_VALUE;
            if (!host_allocation_context_matches(host_allocation, context))
                return CUDA_ERROR_INVALID_CONTEXT;
            base = (uintptr_t)host_allocation->pointer;
            size = host_allocation->size;
        }
        if (attribute == CU_POINTER_ATTRIBUTE_RANGE_START_ADDR)
            *(CUdeviceptr *)data = base;
        else
            *(size_t *)data = size;
        return CUDA_SUCCESS;
    }
    default:
        return CUDA_ERROR_NOT_SUPPORTED;
    }
}

CUresult cuMemFree_v2(CUdeviceptr device_pointer)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaAllocation **link;
    char error[512] = {0};
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    CUresult result = current_context(&context);

    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (!device_pointer)
        return CUDA_ERROR_INVALID_VALUE;

    for (link = &g_allocations; *link; link = &(*link)->next) {
        struct CudaAllocation *allocation = *link;
        if (!allocation->live || allocation->context != context || allocation->address != device_pointer)
            continue;
        if (allocation->module_owner || allocation->vmm_reserved)
            return CUDA_ERROR_INVALID_VALUE;
        if (allocation->pool || allocation->graph_owner) {
            if (allocation->free_node_owner == allocation->graph_owner && allocation->free_node_owner)
                return CUDA_ERROR_INVALID_VALUE;
            retire_device_allocation(allocation, CU_STREAM_LEGACY);
            return CUDA_SUCCESS;
        }
        if (cuda_vk_synchronize(context->vk, error, sizeof(error)) != 0)
            return CUDA_ERROR_UNKNOWN;
        *link = allocation->next;
        cuda_vk_buffer_destroy(allocation->vk);
        free(allocation);
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr destination, const void *source, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaAllocation *allocation;
    struct CudaHostAllocation *host_allocation;
    bool host_intersects = false;
    size_t offset;
    char error[512] = {0};
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_stream(context->handle, CU_STREAM_LEGACY);
    if (result != CUDA_SUCCESS)
        return result;
    if (!source || !destination)
        return CUDA_ERROR_INVALID_VALUE;
    host_allocation = find_host_range(source, bytes, &host_intersects);
    if (host_intersects && !host_allocation)
        return CUDA_ERROR_INVALID_VALUE;
    if (host_allocation && host_allocation->registered) {
        if (!host_allocation_context_matches(host_allocation, context))
            return CUDA_ERROR_INVALID_CONTEXT;
        if (!host_range_has_protection(source, bytes, VM_PROT_READ))
            return CUDA_ERROR_INVALID_VALUE;
    }
    result = find_buffer_range(context, destination, bytes, &allocation, &offset);
    if (result != CUDA_SUCCESS)
        return result;
    if (cuda_vk_buffer_upload(allocation->vk, offset, source, bytes, error, sizeof(error)) != 0)
        return CUDA_ERROR_UNKNOWN;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoH_v2(void *destination, CUdeviceptr source, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaAllocation *allocation;
    struct CudaHostAllocation *host_allocation;
    bool host_intersects = false;
    size_t offset;
    char error[512] = {0};
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_stream(context->handle, CU_STREAM_LEGACY);
    if (result != CUDA_SUCCESS)
        return result;
    if (!destination || !source)
        return CUDA_ERROR_INVALID_VALUE;
    host_allocation = find_host_range(destination, bytes, &host_intersects);
    if (host_intersects && !host_allocation)
        return CUDA_ERROR_INVALID_VALUE;
    if (host_allocation && host_allocation->registered) {
        if (!host_allocation_context_matches(host_allocation, context))
            return CUDA_ERROR_INVALID_CONTEXT;
        if (host_allocation->flags & CU_MEMHOSTREGISTER_READ_ONLY)
            return CUDA_ERROR_INVALID_VALUE;
        if (!host_range_has_protection(destination, bytes, VM_PROT_WRITE))
            return CUDA_ERROR_INVALID_VALUE;
    }
    result = find_buffer_range(context, source, bytes, &allocation, &offset);
    if (result != CUDA_SUCCESS)
        return result;
    if (cuda_vk_buffer_download(allocation->vk, offset, destination, bytes, error, sizeof(error)) != 0)
        return CUDA_ERROR_UNKNOWN;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr destination, CUdeviceptr source, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaAllocation *destination_allocation;
    struct CudaAllocation *source_allocation;
    size_t destination_offset;
    size_t source_offset;
    char error[512] = {0};
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;

    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_stream(context->handle, CU_STREAM_LEGACY);
    if (result != CUDA_SUCCESS)
        return result;
    if (!destination || !source)
        return CUDA_ERROR_INVALID_VALUE;

    result = find_buffer_range(context, destination, bytes,
                               &destination_allocation, &destination_offset);
    if (result != CUDA_SUCCESS)
        return result;
    result = find_buffer_range(context, source, bytes,
                               &source_allocation, &source_offset);
    if (result != CUDA_SUCCESS)
        return result;
    if (cuda_vk_buffer_copy(destination_allocation->vk, destination_offset,
                            source_allocation->vk, source_offset, bytes,
                            error, sizeof(error)) != 0)
        return CUDA_ERROR_UNKNOWN;
    return CUDA_SUCCESS;
}

static CUresult finish_async_copy(CUcontext context,
                                  CUstream stream,
                                  uint64_t serial,
                                  int backend_result,
                                  const char *operation,
                                  const char *error)
{
    if (backend_result != 0) {
        fprintf(stderr, "cuda_subset: %s failed: %s\n", operation,
                error && error[0] ? error : "unknown Vulkan backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    record_stream_operation(context, stream, serial);
    return CUDA_SUCCESS;
}

CUresult nvkCuMemcpy3DPreflight(CUstream stream,
                                CUdeviceptr device_source,
                                const void *host_source,
                                CUdeviceptr device_destination,
                                void *host_destination,
                                size_t bytes,
                                int asynchronous)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CudaCaptureStream *capture = NULL;
    struct CudaAllocation *device_allocation = NULL;
    struct CudaHostAllocation *host_allocation = NULL;
    size_t offset = 0;
    bool host_intersects = false;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (bytes == 0)
        return CUDA_SUCCESS;

    bool has_device_source = device_source != 0;
    bool has_host_source = host_source != NULL;
    bool has_device_destination = device_destination != 0;
    bool has_host_destination = host_destination != NULL;
    if (has_device_source == has_host_source ||
        has_device_destination == has_host_destination)
        return CUDA_ERROR_INVALID_VALUE;
    if ((host_source && host_range_wraps(host_source, bytes)) ||
        (host_destination && host_range_wraps(host_destination, bytes)))
        return CUDA_ERROR_INVALID_VALUE;

    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    if (capture && !asynchronous)
        return nvk_graph_unsupported(capture);
    CUgraph owner = nvk_graph_capture_owner(capture);

    if (has_device_source) {
        result = find_buffer_range_scoped(context, device_source, bytes,
                                          &device_allocation, &offset,
                                          owner, false);
        if (result != CUDA_SUCCESS)
            return result;
    }
    if (has_device_destination) {
        result = find_buffer_range_scoped(context, device_destination, bytes,
                                          &device_allocation, &offset,
                                          owner, false);
        if (result != CUDA_SUCCESS)
            return result;
    }

    for (int endpoint = 0; endpoint < 2; ++endpoint) {
        bool is_source = endpoint == 0;
        const void *host_pointer = is_source ? host_source : host_destination;
        if (!host_pointer)
            continue;
        if (host_pointer_intersects_device(context, host_pointer, bytes))
            return CUDA_ERROR_INVALID_VALUE;
        host_allocation = find_host_range(host_pointer, bytes, &host_intersects);
        if (!host_allocation && host_intersects)
            return CUDA_ERROR_INVALID_VALUE;
        if (host_allocation &&
            !host_allocation_context_matches(host_allocation, context))
            return CUDA_ERROR_INVALID_CONTEXT;
        if (is_source) {
            if (!host_range_has_protection(host_pointer, bytes, VM_PROT_READ))
                return CUDA_ERROR_INVALID_VALUE;
        } else {
            if (host_allocation && host_allocation->registered &&
                (host_allocation->flags & CU_MEMHOSTREGISTER_READ_ONLY))
                return CUDA_ERROR_INVALID_VALUE;
            if (!host_range_has_protection(host_pointer, bytes, VM_PROT_WRITE))
                return CUDA_ERROR_INVALID_VALUE;
        }
    }

    CudaGraphReplayPhase phase = nvk_graph_replay_phase();
    if (capture || phase != GRAPH_REPLAY_NONE) {
        if (!has_device_source && !has_device_destination)
            return capture ? nvk_graph_unsupported(capture) : CUDA_ERROR_INVALID_VALUE;
        if (host_source) {
            host_allocation = find_host_range(host_source, bytes, NULL);
            if (!host_allocation || !host_allocation->vk)
                return capture ? nvk_graph_unsupported(capture) : CUDA_ERROR_INVALID_VALUE;
        }
        if (host_destination) {
            host_allocation = find_host_range(host_destination, bytes, NULL);
            if (!host_allocation || !host_allocation->vk)
                return capture ? nvk_graph_unsupported(capture) : CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

static CUresult copy_host_to_device(CUdeviceptr destination,
                                    const void *source,
                                    size_t bytes,
                                    CUstream stream,
                                    bool synchronous)
{
    CUcontext context;
    struct CudaAllocation *device_allocation = NULL;
    struct CudaHostAllocation *host_allocation = NULL;
    size_t device_offset = 0;
    size_t host_offset = 0;
    bool host_intersects = false;
    uint64_t serial = 0;
    char error[512] = {0};
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (bytes == 0)
        return CUDA_SUCCESS;
    if (!destination || !source)
        return CUDA_ERROR_INVALID_VALUE;
    if (host_range_wraps(source, bytes))
        return CUDA_ERROR_INVALID_VALUE;

    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    if (capture && synchronous)
        return nvk_graph_unsupported(capture);
    CUgraph owner = nvk_graph_capture_owner(capture);
    result = find_buffer_range_scoped(context, destination, bytes,
                               &device_allocation, &device_offset, owner, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (host_pointer_intersects_device(context, source, bytes))
        return CUDA_ERROR_INVALID_VALUE;
    host_allocation = find_host_range(source, bytes, &host_intersects);
    if (!host_allocation && host_intersects)
        return CUDA_ERROR_INVALID_VALUE;
    if (host_allocation &&
        !host_allocation_context_matches(host_allocation, context))
        return CUDA_ERROR_INVALID_CONTEXT;
    if (host_allocation && host_allocation->registered &&
        !host_range_has_protection(source, bytes, VM_PROT_READ))
        return CUDA_ERROR_INVALID_VALUE;
    if (host_allocation)
        host_offset = (uintptr_t)source - (uintptr_t)host_allocation->pointer;

    CudaGraphReplayPhase phase = nvk_graph_replay_phase();
    if ((capture || phase != GRAPH_REPLAY_NONE) && (!host_allocation || !host_allocation->vk))
        return capture ? nvk_graph_unsupported(capture) : CUDA_ERROR_INVALID_VALUE;
    if (capture)
        return nvk_graph_capture_memory(capture, &(CudaGraphMemory){
            .operation = GRAPH_COPY_H_TO_D, .destination = destination, .host_source = source, .bytes = bytes});
    if (phase == GRAPH_REPLAY_VALIDATE)
        return CUDA_SUCCESS;

    if (synchronous && (!host_allocation || !host_allocation->vk)) {
        /* Staging reads CPU memory. Retire the selected stream's prior
         * dependencies before touching pageable or externally registered data. */
        result = wait_for_submission(context, record_stream_operation(context, stream, 0));
        if (result != CUDA_SUCCESS)
            return result;
    }
    int backend_result = host_allocation && host_allocation->vk
        ? cuda_vk_buffer_upload_from_host_async(
              device_allocation->vk, device_offset, host_allocation->vk,
              host_offset, bytes, &serial, error, sizeof(error))
        : cuda_vk_buffer_upload_async(
              device_allocation->vk, device_offset, source, bytes, &serial,
              error, sizeof(error));
    result = finish_async_copy(context, stream, serial, backend_result,
                               "host-to-device copy", error);
    if (result == CUDA_SUCCESS && synchronous && host_allocation)
        result = wait_for_submission(context, serial);
    return result;
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr destination, const void *source,
                              size_t bytes, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy_host_to_device(destination, source, bytes, stream, false);
}

CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr destination, const void *source, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy_host_to_device(destination, source, bytes, CU_STREAM_PER_THREAD, true);
}

static CUresult copy_device_to_host(void *destination,
                                    CUdeviceptr source,
                                    size_t bytes,
                                    CUstream stream,
                                    bool synchronous)
{
    CUcontext context;
    struct CudaAllocation *device_allocation = NULL;
    struct CudaHostAllocation *host_allocation = NULL;
    size_t device_offset = 0;
    size_t host_offset = 0;
    bool host_intersects = false;
    uint64_t serial = 0;
    char error[512] = {0};
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (bytes == 0)
        return CUDA_SUCCESS;
    if (!destination || !source)
        return CUDA_ERROR_INVALID_VALUE;
    if (host_range_wraps(destination, bytes))
        return CUDA_ERROR_INVALID_VALUE;

    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    if (capture && synchronous)
        return nvk_graph_unsupported(capture);
    CUgraph owner = nvk_graph_capture_owner(capture);
    result = find_buffer_range_scoped(context, source, bytes,
                               &device_allocation, &device_offset, owner, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (host_pointer_intersects_device(context, destination, bytes))
        return CUDA_ERROR_INVALID_VALUE;
    host_allocation = find_host_range(destination, bytes, &host_intersects);
    if (!host_allocation && host_intersects)
        return CUDA_ERROR_INVALID_VALUE;
    if (host_allocation &&
        !host_allocation_context_matches(host_allocation, context))
        return CUDA_ERROR_INVALID_CONTEXT;
    if (host_allocation && host_allocation->registered) {
        if (host_allocation->flags & CU_MEMHOSTREGISTER_READ_ONLY)
            return CUDA_ERROR_INVALID_VALUE;
        if (!host_range_has_protection(destination, bytes, VM_PROT_WRITE))
            return CUDA_ERROR_INVALID_VALUE;
    }
    CudaGraphReplayPhase phase = nvk_graph_replay_phase();
    if ((capture || phase != GRAPH_REPLAY_NONE) && (!host_allocation || !host_allocation->vk))
        return capture ? nvk_graph_unsupported(capture) : CUDA_ERROR_INVALID_VALUE;
    if (capture)
        return nvk_graph_capture_memory(capture, &(CudaGraphMemory){
            .operation = GRAPH_COPY_D_TO_H, .host_destination = destination, .source = source, .bytes = bytes});
    if (phase == GRAPH_REPLAY_VALIDATE)
        return CUDA_SUCCESS;

    if (host_allocation && host_allocation->vk) {
        host_offset = (uintptr_t)destination -
                      (uintptr_t)host_allocation->pointer;
        int backend_result = cuda_vk_buffer_download_to_host_async(
            device_allocation->vk, device_offset, host_allocation->vk,
            host_offset, bytes, &serial, error, sizeof(error));
        result = finish_async_copy(context, stream, serial, backend_result,
                                   "device-to-pinned-host copy", error);
        if (result == CUDA_SUCCESS && synchronous)
            result = wait_for_submission(context, serial);
        return result;
    }
    if (synchronous) {
        int backend_result = cuda_vk_buffer_download_staged(
            device_allocation->vk, device_offset, destination, bytes, &serial,
            error, sizeof(error));
        return finish_async_copy(context, stream, serial, backend_result,
                                 "staged device-to-host copy", error);
    }

    /* Pageable and OS-registered external destinations are staged through
     * the CPU. Do not let the Vulkan queue retain a caller-owned pointer. */
    result = cuStreamSynchronize(stream);
    if (result != CUDA_SUCCESS)
        return result;
    if (cuda_vk_buffer_download(device_allocation->vk, device_offset,
                                destination, bytes, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: pageable device-to-host copy failed: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoHAsync_v2(void *destination, CUdeviceptr source,
                              size_t bytes, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy_device_to_host(destination, source, bytes, stream, false);
}

CUresult cuMemcpyDtoH_v2_ptds(void *destination, CUdeviceptr source, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy_device_to_host(destination, source, bytes, CU_STREAM_PER_THREAD, true);
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr destination,
                             CUdeviceptr source,
                             size_t bytes,
                             CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaAllocation *destination_allocation = NULL;
    struct CudaAllocation *source_allocation = NULL;
    size_t destination_offset = 0;
    size_t source_offset = 0;
    uint64_t serial = 0;
    char error[512] = {0};
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (bytes == 0)
        return CUDA_SUCCESS;
    if (!destination || !source)
        return CUDA_ERROR_INVALID_VALUE;

    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph owner = nvk_graph_capture_owner(capture);
    result = find_buffer_range_scoped(context, destination, bytes,
                               &destination_allocation, &destination_offset, owner, false);
    if (result != CUDA_SUCCESS)
        return result;
    result = find_buffer_range_scoped(context, source, bytes,
                               &source_allocation, &source_offset, owner, false);
    if (result != CUDA_SUCCESS)
        return result;
    if (destination_allocation == source_allocation &&
        destination_offset < source_offset + bytes &&
        source_offset < destination_offset + bytes)
        return CUDA_ERROR_INVALID_VALUE;

    CudaGraphReplayPhase phase = nvk_graph_replay_phase();
    if (capture)
        return nvk_graph_capture_memory(capture, &(CudaGraphMemory){
            .operation = GRAPH_COPY_D_TO_D, .destination = destination, .source = source, .bytes = bytes});
    if (phase == GRAPH_REPLAY_VALIDATE)
        return CUDA_SUCCESS;

    int backend_result = cuda_vk_buffer_copy_async(
        destination_allocation->vk, destination_offset,
        source_allocation->vk, source_offset, bytes, &serial,
        error, sizeof(error));
    return finish_async_copy(context, stream, serial, backend_result,
                             "asynchronous device-to-device copy", error);
}

CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr destination, CUdeviceptr source, size_t bytes)
{
    return cuMemcpyDtoDAsync_v2(destination, source, bytes, CU_STREAM_PER_THREAD);
}

static CudaGraphFillAllocationKind fill_allocation_kind(
    const struct CudaAllocation *allocation)
{
    if (allocation->vmm_reserved)
        return GRAPH_FILL_VMM;
    if (allocation->graph_owner)
        return GRAPH_FILL_GRAPH_ALLOCATION;
    if (allocation->pool)
        return GRAPH_FILL_MEMORY_POOL;
    if (allocation->module_owner)
        return GRAPH_FILL_MODULE_GLOBAL;
    if (cuda_vk_buffer_is_host_pinned(allocation->vk))
        return GRAPH_FILL_PINNED_HOST;
    return GRAPH_FILL_DEVICE;
}

static CUresult fill_geometry(CUdeviceptr destination, size_t element_size,
                             size_t width, size_t height, size_t depth,
                             size_t *pitch_out, size_t slice_pitch,
                             size_t *width_bytes_out, size_t *span_out)
{
    size_t width_bytes = 0;
    if (!destination || !height || !depth ||
        !nvk_graph_memset_width_bytes(width, element_size, &width_bytes) ||
        destination % element_size != 0)
        return CUDA_ERROR_INVALID_VALUE;

    size_t pitch = width_bytes;
    if (height > 1 || depth > 1) {
        pitch = *pitch_out;
        int max_pitch = 0;
        CUresult result = cuDeviceGetAttribute(
            &max_pitch, CU_DEVICE_ATTRIBUTE_MAX_PITCH, 0);
        if (result != CUDA_SUCCESS)
            return result;
        if (pitch < width_bytes || max_pitch <= 0 ||
            pitch > (size_t)max_pitch || pitch % element_size != 0)
            return CUDA_ERROR_INVALID_VALUE;
    }
    if (height - 1 > (SIZE_MAX - width_bytes) / pitch)
        return CUDA_ERROR_INVALID_VALUE;
    size_t span = (height - 1) * pitch + width_bytes;
    if (depth > 1) {
        if (slice_pitch < span || slice_pitch % element_size != 0 ||
            depth - 1 > (SIZE_MAX - span) / slice_pitch)
            return CUDA_ERROR_INVALID_VALUE;
        span += (depth - 1) * slice_pitch;
    }
    *pitch_out = pitch;
    *width_bytes_out = width_bytes;
    *span_out = span;
    return CUDA_SUCCESS;
}

static CUresult fill_device_stream(CUdeviceptr destination,
                                   uint32_t pattern, size_t element_size,
                                   size_t width, size_t height, size_t depth,
                                   size_t pitch, size_t slice_pitch,
                                   CUstream stream, bool synchronous)
{
    CUcontext context;
    struct CudaAllocation *allocation = NULL;
    size_t offset = 0;
    uint64_t serial = 0;
    char error[512] = {0};
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_stream_for_context(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (element_size != 1 && element_size != 2 && element_size != 4)
        return CUDA_ERROR_INVALID_VALUE;
    if (!width || !height || !depth)
        return CUDA_SUCCESS;
    size_t width_bytes, span;
    result = fill_geometry(destination, element_size, width, height, depth,
                           &pitch, slice_pitch, &width_bytes, &span);
    if (result != CUDA_SUCCESS)
        return result;

    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph owner = nvk_graph_capture_owner(capture);
    result = find_buffer_range_scoped(context, destination, span, &allocation, &offset, owner, false);
    if (result != CUDA_SUCCESS)
        return result;
    const bool wait_for_host =
        synchronous && cuda_vk_buffer_is_host_pinned(allocation->vk);
    if (capture && wait_for_host)
        return nvk_graph_unsupported(capture);

    CudaGraphReplayPhase phase = nvk_graph_replay_phase();
    if (capture)
        return nvk_graph_capture_memory(capture, &(CudaGraphMemory){
            .operation = GRAPH_FILL, .destination = destination,
            .bytes = width_bytes,
            .pitch = pitch, .slice_pitch = slice_pitch, .height = height,
            .depth = depth, .fill_pattern = pattern,
            .element_size = element_size,
            .fill_allocation_kind = fill_allocation_kind(allocation)});
    if (phase == GRAPH_REPLAY_VALIDATE)
        return CUDA_SUCCESS;

    int backend_result = cuda_vk_buffer_fill_pitched_pattern_async(
        allocation->vk, offset, pattern, element_size, width_bytes, height, depth,
        pitch, slice_pitch, span, &serial, error, sizeof(error));
    result = finish_async_copy(context, stream, serial, backend_result, "device memset", error);
    if (result == CUDA_SUCCESS && wait_for_host)
        result = wait_for_submission(context, serial);
    return result;
}

CUresult cuMemsetD8Async(CUdeviceptr destination, unsigned char value,
                         size_t bytes, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    uint32_t pattern = (uint32_t)value * UINT32_C(0x01010101);
    return fill_device_stream(destination, pattern, 1, bytes, 1, 1, 0, 0,
                              stream, false);
}

CUresult cuMemsetD8_v2_ptds(CUdeviceptr destination, unsigned char value, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    uint32_t pattern = (uint32_t)value * UINT32_C(0x01010101);
    return fill_device_stream(destination, pattern, 1, bytes, 1, 1, 0, 0,
                              CU_STREAM_PER_THREAD, true);
}

CUresult nvkCuMemsetPitched(CUdeviceptr destination, unsigned char value,
                            size_t width, size_t height, size_t depth,
                            size_t pitch, size_t slice_pitch,
                            CUstream stream, int synchronous)
{
    NVK_CUDA_DRIVER_GUARD();
    uint32_t pattern = (uint32_t)value * UINT32_C(0x01010101);
    return fill_device_stream(destination, pattern, 1, width, height, depth,
                              pitch, slice_pitch, stream, synchronous != 0);
}

CUresult nvkCuMemsetPitchedPattern(CUdeviceptr destination, uint32_t pattern,
                                   size_t element_size, size_t width_elements,
                                   size_t height, size_t depth, size_t pitch,
                                   size_t slice_pitch, CUstream stream,
                                   int synchronous)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, pattern, element_size, width_elements,
                              height, depth, pitch, slice_pitch, stream,
                              synchronous != 0);
}

CUresult nvk_graph_validate_memset_destination(
    const CUDA_MEMSET_NODE_PARAMS *params, CUgraph owner, size_t *width_bytes,
    CudaGraphFillAllocationKind *kind)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context = NULL;
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    size_t pitch = params->pitch, span;
    result = fill_geometry(params->dst, params->elementSize, params->width,
                           params->height, 1, &pitch, 0, width_bytes, &span);
    if (result != CUDA_SUCCESS)
        return result;
    struct CudaAllocation *allocation = NULL;
    result = find_buffer_range_scoped(context, params->dst, span,
                                      &allocation, NULL, owner, false);
    if (result == CUDA_SUCCESS)
        *kind = fill_allocation_kind(allocation);
    return result;
}

CUresult cuMemsetD2D8Async(CUdeviceptr destination, size_t pitch,
                           unsigned char value, size_t width, size_t height,
                           CUstream stream)
{
    return nvkCuMemsetPitched(destination, value, width, height, 1, pitch, 0,
                              stream, 0);
}

CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr destination, size_t pitch,
                             unsigned char value, size_t width, size_t height)
{
    return nvkCuMemsetPitched(destination, value, width, height, 1, pitch, 0,
                              CU_STREAM_PER_THREAD, 1);
}

CUresult cuMemsetD2D8_v2(CUdeviceptr destination, size_t pitch,
                        unsigned char value, size_t width, size_t height)
{
    return nvkCuMemsetPitched(destination, value, width, height, 1, pitch, 0,
                              CU_STREAM_LEGACY, 1);
}

static uint32_t repeat_u16(unsigned short value)
{
    return (uint32_t)value | ((uint32_t)value << 16);
}

CUresult cuMemsetD16Async(CUdeviceptr destination, unsigned short value,
                          size_t elements, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, elements,
                              1, 1, 0, 0, stream, false);
}

CUresult cuMemsetD16_v2_ptds(CUdeviceptr destination, unsigned short value,
                             size_t elements)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, elements,
                              1, 1, 0, 0, CU_STREAM_PER_THREAD, true);
}

CUresult cuMemsetD16_v2(CUdeviceptr destination, unsigned short value,
                        size_t elements)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, elements,
                              1, 1, 0, 0, CU_STREAM_LEGACY, true);
}

CUresult cuMemsetD32Async(CUdeviceptr destination, unsigned int value,
                          size_t elements, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, elements,
                              1, 1, 0, 0, stream, false);
}

CUresult cuMemsetD32_v2_ptds(CUdeviceptr destination, unsigned int value,
                             size_t elements)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, elements,
                              1, 1, 0, 0, CU_STREAM_PER_THREAD, true);
}

CUresult cuMemsetD32_v2(CUdeviceptr destination, unsigned int value,
                        size_t elements)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, elements,
                              1, 1, 0, 0, CU_STREAM_LEGACY, true);
}

#undef cuMemsetD16
CUresult cuMemsetD16(unsigned int destination, unsigned short value,
                     unsigned int elements)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, elements,
                              1, 1, 0, 0, CU_STREAM_LEGACY, true);
}

#undef cuMemsetD32
CUresult cuMemsetD32(unsigned int destination, unsigned int value,
                     unsigned int elements)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, elements,
                              1, 1, 0, 0, CU_STREAM_LEGACY, true);
}

CUresult cuMemsetD2D16Async(CUdeviceptr destination, size_t pitch,
                            unsigned short value, size_t width, size_t height,
                            CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, width,
                              height, 1, pitch, 0, stream, false);
}

CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr destination, size_t pitch,
                               unsigned short value, size_t width, size_t height)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, width,
                              height, 1, pitch, 0, CU_STREAM_PER_THREAD, true);
}

CUresult cuMemsetD2D16_v2(CUdeviceptr destination, size_t pitch,
                          unsigned short value, size_t width, size_t height)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, repeat_u16(value), 2, width,
                              height, 1, pitch, 0, CU_STREAM_LEGACY, true);
}

#undef cuMemsetD2D16
CUresult cuMemsetD2D16(unsigned int destination, unsigned int pitch,
                       unsigned short value, unsigned int width,
                       unsigned int height)
{
    return cuMemsetD2D16_v2(destination, pitch, value, width, height);
}

CUresult cuMemsetD2D32Async(CUdeviceptr destination, size_t pitch,
                            unsigned int value, size_t width, size_t height,
                            CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, width,
                              height, 1, pitch, 0, stream, false);
}

CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr destination, size_t pitch,
                               unsigned int value, size_t width, size_t height)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, width,
                              height, 1, pitch, 0, CU_STREAM_PER_THREAD, true);
}

CUresult cuMemsetD2D32_v2(CUdeviceptr destination, size_t pitch,
                          unsigned int value, size_t width, size_t height)
{
    NVK_CUDA_DRIVER_GUARD();
    return fill_device_stream(destination, value, 4, width,
                              height, 1, pitch, 0, CU_STREAM_LEGACY, true);
}

#undef cuMemsetD2D32
CUresult cuMemsetD2D32(unsigned int destination, unsigned int pitch,
                       unsigned int value, unsigned int width,
                       unsigned int height)
{
    return cuMemsetD2D32_v2(destination, pitch, value, width, height);
}

#undef cuMemsetD2D8
CUresult cuMemsetD2D8(unsigned int destination, unsigned int pitch,
                      unsigned char value, unsigned int width, unsigned int height)
{
    return cuMemsetD2D8_v2(destination, pitch, value, width, height);
}

static CUresult memset_device_range(CUdeviceptr destination,
                                   unsigned char value,
                                   size_t bytes)
{
    CUcontext context;
    struct CudaAllocation *allocation;
    size_t offset;
    char error[512] = {0};
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_stream(context->handle, CU_STREAM_LEGACY);
    if (result != CUDA_SUCCESS)
        return result;
    if (!destination)
        return CUDA_ERROR_INVALID_VALUE;
    result = find_buffer_range(context, destination, bytes, &allocation, &offset);
    if (result != CUDA_SUCCESS)
        return result;
    if (cuda_vk_buffer_fill(allocation->vk, offset, value, bytes,
                            error, sizeof(error)) != 0)
        return CUDA_ERROR_UNKNOWN;
    return CUDA_SUCCESS;
}

#undef cuMemsetD8
CUresult cuMemsetD8(CUdeviceptr destination, unsigned char value, unsigned int bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    return memset_device_range(destination, value, bytes);
}

CUresult cuMemsetD8_v2(CUdeviceptr destination, unsigned char value, size_t bytes)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    return memset_device_range(destination, value, bytes);
}

CUresult cuMemGetAddressRange_v2(CUdeviceptr *base, size_t *size, CUdeviceptr pointer)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    struct CudaAllocation *allocation;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;

    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if ((!base && !size) || !pointer)
        return CUDA_ERROR_INVALID_VALUE;
    result = find_buffer_range_scoped(context, pointer, 1, &allocation, NULL, NULL, true);
    if (result != CUDA_SUCCESS)
        return CUDA_ERROR_INVALID_VALUE;
    if (base)
        *base = allocation->address;
    if (size)
        *size = allocation->size;
    return CUDA_SUCCESS;
}

unsigned nvk_cuda_module_sm(void)
{
    if (!atomic_load_explicit(&g_initialized, memory_order_acquire))
        return NVK_CUDA_BUNDLED_SM;
    const unsigned sm =
        nvk_cuda_device_sm(g_device.properties.vendorID, g_device.properties.deviceID);
    return sm ? sm : 86;
}

static CUresult load_module_file(CUmodule *module, const char *path,
                                 unsigned char *digest)
{
    NVK_CUDA_DRIVER_GUARD();
    _Static_assert(NVK_CUDA_MODULE_SHA256_SIZE == CC_SHA256_DIGEST_LENGTH,
                   "CUDA module digest size");
    uint8_t *image = NULL;
    size_t image_size = 0;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!module || !path)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult context_result = current_context(NULL);
    if (context_result != CUDA_SUCCESS)
        return context_result;

    CUresult result = read_module_image_file(path, &image, &image_size);
    bool compiled_ptx = result == CUDA_ERROR_INVALID_IMAGE;
    if (compiled_ptx) {
        char error[512] = {0};
        if (nvk_ptx_compile_file(path, nvk_cuda_module_sm(), &image, &image_size,
                                 error, sizeof(error)) != 0) {
            if (error[0])
                fprintf(stderr, "cuda_subset: PTX compilation failed: %s\n", error);
            return CUDA_ERROR_INVALID_IMAGE;
        }
        result = CUDA_SUCCESS;
    }
    if (result != CUDA_SUCCESS)
        return result;

    unsigned char image_digest[NVK_CUDA_MODULE_SHA256_SIZE];
    if (digest && (image_size > UINT32_MAX ||
                   !CC_SHA256(image, (CC_LONG)image_size, image_digest))) {
        free(image);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    if (!compiled_ptx && read_u32_le(image) == CUDA_FATBIN_MAGIC)
        result = nvk_cu_module_load_fatbin_file_data(module, image, image_size);
    else
        result = nvkCuModuleLoadCubin(module, image, image_size);
    free(image);
    if (result == CUDA_SUCCESS && digest)
        memcpy(digest, image_digest, sizeof(image_digest));
    return result;
}

CUresult cuModuleLoad(CUmodule *module, const char *path)
{
    return load_module_file(module, path, NULL);
}

CUresult nvkCuModuleLoadFileWithDigest(
    CUmodule *module, const char *path, unsigned char digest[NVK_CUDA_MODULE_SHA256_SIZE])
{
    if (!digest)
        return CUDA_ERROR_INVALID_VALUE;
    return load_module_file(module, path, digest);
}

/* The NVK binary importer enumerates STB_GLOBAL functions. NVIDIA emits
 * instantiated kernels as defined STB_WEAK functions, even after device
 * linking. Expose only those CUDA entries in the private final-image copy
 * used by the importer. Device functions and unresolved imports keep their
 * original linkage. The caller (and the linker) retain the original ELF. */
static void expose_weak_kernel_entries(const uint8_t *image, uint8_t *import_image)
{
    enum { SHT_PROGBITS = 1, SHT_SYMTAB = 2, SHT_STRTAB = 3,
           SHF_EXECINSTR = 4, WEAK_FUNC = 0x22, GLOBAL_FUNC = 0x12,
           STO_CUDA_ENTRY = 0x10, STV_MASK = 3 };
    /* valid_cubin_elf has checked section ranges and all section names. */
    const uint8_t *sections = image + read_u64_le(image + 0x28);
    size_t stride = read_u16_le(image + 0x3a);
    unsigned count = read_u16_le(image + 0x3c);
    const uint8_t *shstr = sections + stride * read_u16_le(image + 0x3e);
    const char *section_names = (const char *)image + read_u64_le(shstr + 0x18);
    for (unsigned i = 0; i < count; ++i) {
        const uint8_t *table = sections + stride * i;
        if (read_u32_le(table + 4) != SHT_SYMTAB || read_u64_le(table + 0x38) != 24)
            continue;
        unsigned strings_index = read_u32_le(table + 0x28);
        if (strings_index >= count)
            continue;
        const uint8_t *strings = sections + stride * strings_index;
        if (read_u32_le(strings + 4) != SHT_STRTAB)
            continue;
        const char *names = (const char *)image + read_u64_le(strings + 0x18);
        size_t names_size = read_u64_le(strings + 0x20);
        const uint8_t *symbols = image + read_u64_le(table + 0x18);
        size_t entries = read_u64_le(table + 0x20) / 24;
        for (size_t n = 0; n < entries; ++n) {
            const uint8_t *symbol = symbols + 24 * n;
            if (symbol[4] != WEAK_FUNC || !(symbol[5] & STO_CUDA_ENTRY) ||
                (symbol[5] & STV_MASK) != 0)
                continue;
            unsigned section = read_u16_le(symbol + 6);
            unsigned name = read_u32_le(symbol);
            if (!section || section >= count || name >= names_size ||
                !memchr(names + name, 0, names_size - name))
                continue;
            const uint8_t *text = sections + stride * section;
            const char *text_name = section_names + read_u32_le(text);
            if (read_u32_le(text + 4) == SHT_PROGBITS &&
                (read_u64_le(text + 8) & SHF_EXECINSTR) &&
                !strncmp(text_name, ".text.", 6) && !strcmp(text_name + 6, names + name))
                import_image[(size_t)(symbol - image) + 4] = GLOBAL_FUNC;
        }
    }
}

CUresult nvk_cuda_library_require_initialized(void)
{
    return require_initialized();
}

CUresult nvk_cuda_library_validate_image(const uint8_t *image, size_t size)
{
    if (!image || size == 0 || size > CUDA_CUBIN_MAX_SIZE)
        return CUDA_ERROR_INVALID_VALUE;
    if (!valid_cubin_elf(image, size))
        return CUDA_ERROR_INVALID_IMAGE;
    if (nvk_cubin_elf_physical_sm(image, size) != nvk_cuda_module_sm())
        return CUDA_ERROR_INVALID_IMAGE;
    return CUDA_SUCCESS;
}

static CUresult load_cubin_in_context(CUmodule *module, CUcontext context,
                                      CUlibrary library, const uint8_t *image,
                                      size_t image_size)
{
    char error[512] = {0};
    CUmodule created = calloc(1, sizeof(*created));
    if (!created)
        return CUDA_ERROR_OUT_OF_MEMORY;

    created->handle = nvk_cuda_handle_token();
    if (!created->handle) {
        free(created);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    uint8_t *image_copy = malloc(image_size);
    if (!image_copy) {
        free(created);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    memcpy(image_copy, image, image_size);
    expose_weak_kernel_entries(image, image_copy);

    CUresult result = nvk_cuda_cubin_nvk_import_view(image_copy, image_size,
                                                     &created->import_image);
    if (result != CUDA_SUCCESS) {
        free(image_copy);
        free(created);
        return result;
    }
    const uint8_t *import_image = created->import_image ? created->import_image
                                                        : image_copy;
    if (cuda_vk_module_create(context->vk, import_image, image_size, &created->vk,
                               error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: cubin load failed: %s\n",
                error[0] ? error : "unknown NVK backend error");
        free(created->import_image);
        free(image_copy);
        free(created);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    created->context = context;
    created->library = library;
    created->image = image_copy;
    created->image_size = image_size;
    created->live = true;
    created->next = g_modules;
    g_modules = created;
    *module = created->handle;
    return CUDA_SUCCESS;
}

CUresult nvkCuModuleLoadCubin(CUmodule *module, const void *image, size_t image_size)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!module)
        return CUDA_ERROR_INVALID_VALUE;
    result = nvk_cuda_library_validate_image(image, image_size);
    if (result != CUDA_SUCCESS)
        return result;
    return load_cubin_in_context(module, context, NULL, image, image_size);
}

static CUresult resolve_library_context(CUcontext handle, CUcontext *context)
{
    if (!handle)
        return current_context(context);
    *context = find_context_by_handle(handle);
    return *context ? CUDA_SUCCESS : CUDA_ERROR_CONTEXT_IS_DESTROYED;
}

CUresult nvk_cuda_library_materialize(CUlibrary library, const uint8_t *image, size_t size,
                                      CUcontext context_handle, CUmodule *module)
{
    CUcontext context;
    CUresult result = resolve_library_context(context_handle, &context);
    if (result != CUDA_SUCCESS)
        return result;
    for (CUmodule item = g_modules; item; item = item->next) {
        if (item->live && item->library == library && item->context == context) {
            *module = item->handle;
            return CUDA_SUCCESS;
        }
    }
    return load_cubin_in_context(module, context, library, image, size);
}

CUresult nvk_cuda_library_load_in_context(CUlibrary library, const uint8_t *image, size_t size,
                                          CUcontext storage)
{
    CUmodule module;
    return load_cubin_in_context(&module, storage, library, image, size);
}

CUresult cuModuleGetGlobal_v2(CUdeviceptr *address, size_t *size,
                               CUmodule module, const char *name)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if ((!address && !size) || !name || !*name)
        return CUDA_ERROR_INVALID_VALUE;
    CUmodule live_module = find_live_module(module);
    if (!live_module)
        return CUDA_ERROR_INVALID_HANDLE;
    if (live_module->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;

    CudaVkModuleGlobal global;
    CudaVkModuleGlobalStatus status = cuda_vk_module_global(live_module->vk, name,
                                                            &global);
    if (status == CUDA_VK_MODULE_GLOBAL_NOT_FOUND)
        return CUDA_ERROR_NOT_FOUND;
    if (status == CUDA_VK_MODULE_GLOBAL_UNAVAILABLE)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (status != CUDA_VK_MODULE_GLOBAL_FOUND)
        return CUDA_ERROR_UNKNOWN;

    if (address) {
        struct CudaAllocation *record = g_allocations;
        for (; record; record = record->next) {
            if (record->module_owner == live_module &&
                record->address == global.address && record->size == global.size)
                break;
        }
        if (!record) {
            record = calloc(1, sizeof(*record));
            if (!record)
                return CUDA_ERROR_OUT_OF_MEMORY;
            record->vk = cuda_vk_module_global_buffer(live_module->vk, &global);
            if (!record->vk) {
                free(record);
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
            record->context = context;
            record->address = global.address;
            record->size = global.size;
            record->buffer_offset = global.section_offset;
            record->module_owner = live_module;
            record->live = true;
            register_allocation(record);
        }
        *address = global.address;
    }
    if (size)
        *size = global.size;
    return CUDA_SUCCESS;
}

static CUresult get_module_function(CUfunction *function, CUmodule module, CUcontext context,
                                   const char *name)
{
    CUfunction created;
    CUmodule live_module;
    char error[512] = {0};
    live_module = find_live_module(module);
    if (!function || !name || !*name)
        return CUDA_ERROR_INVALID_VALUE;
    if (!live_module || live_module->context != context)
        return CUDA_ERROR_INVALID_HANDLE;

    /* A setting belongs to a kernel in a loaded module, including when
     * separate callers resolve the same entry through different API paths. */
    for (CUfunction item = g_functions; item; item = item->next) {
        if (item->module == live_module && item->live && strcmp(item->name, name) == 0) {
            *function = item->handle;
            return CUDA_SUCCESS;
        }
    }
    size_t name_size = strlen(name) + 1;
    if (name_size > SIZE_MAX - sizeof(*created))
        return CUDA_ERROR_INVALID_VALUE;
    created = calloc(1, sizeof(*created) + name_size);
    if (!created)
        return CUDA_ERROR_OUT_OF_MEMORY;
    memcpy(created->name, name, name_size);
    CUresult result = read_kernel_parameters(live_module->image, live_module->image_size,
                                    name, created->parameters,
                                    &created->parameter_count);
    if (result != CUDA_SUCCESS) {
        free(created);
        return result;
    }
    created->resource_scan_status = read_kernel_resources(
        live_module->image, live_module->image_size, name, created);
    if (created->resource_scan_status == CUDA_SUCCESS && live_module->library) {
        int kernel_limit;
        if (nvk_cuda_library_get_dynamic_shared_setting(live_module->library, name,
                                                        &kernel_limit)) {
            created->resource_values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] =
                kernel_limit;
            created->resource_status[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] =
                CUDA_SUCCESS;
        }
    }
    if (cuda_vk_function_create(live_module->vk, name, &created->vk,
                                 error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: kernel function '%s' not found: %s\n", name,
                error[0] ? error : "unknown NVK backend error");
        free(created);
        return CUDA_ERROR_NOT_FOUND;
    }
    created->graph_identity = nvk_cuda_handle_token();
    if (!created->graph_identity) {
        cuda_vk_function_destroy(created->vk);
        free(created);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    created->handle = (CUfunction)created->graph_identity;
    created->module = live_module;
    created->live = true;
    created->next = g_functions;
    g_functions = created;
    *function = created->handle;
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    return get_module_function(function, module, context, name);
}

static CUresult module_kernel_names(CUmodule module, CUmodule *live_module,
                                    char ***names, unsigned int *count)
{
    CUmodule live = find_live_module(module);
    if (!live)
        return CUDA_ERROR_INVALID_HANDLE;
    CUresult result = nvk_cuda_cubin_kernel_names(live->image, live->image_size,
                                                   names, count);
    if (result == CUDA_SUCCESS && live_module)
        *live_module = live;
    return result;
}

CUresult cuModuleGetFunctionCount(unsigned int *count, CUmodule module)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    char **names = NULL;
    unsigned int found = 0;
    result = module_kernel_names(module, NULL, &names, &found);
    if (result != CUDA_SUCCESS)
        return result;
    for (unsigned int index = 0; index < found; ++index)
        free(names[index]);
    free(names);
    *count = found;
    return CUDA_SUCCESS;
}

CUresult cuModuleEnumerateFunctions(CUfunction *functions,
                                    unsigned int numFunctions,
                                    CUmodule module)
{
    NVK_CUDA_DRIVER_GUARD();
    if (numFunctions && !functions)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUcontext context;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;

    CUmodule live = NULL;
    char **names = NULL;
    unsigned int found = 0;
    result = module_kernel_names(module, &live, &names, &found);
    if (result != CUDA_SUCCESS)
        return result;
    if (live->context != context) {
        result = CUDA_ERROR_INVALID_CONTEXT;
        goto cleanup_names;
    }

    unsigned int limit = numFunctions < found ? numFunctions : found;
    if (limit == 0)
        goto cleanup_names;
    if ((size_t)limit > SIZE_MAX / sizeof(CUfunction)) {
        result = CUDA_ERROR_OUT_OF_MEMORY;
        goto cleanup_names;
    }
    CUfunction *resolved = calloc(limit, sizeof(*resolved));
    if (!resolved) {
        result = CUDA_ERROR_OUT_OF_MEMORY;
        goto cleanup_names;
    }
    for (unsigned int index = 0; index < limit; ++index) {
        result = get_module_function(&resolved[index], module, context,
                                     names[index]);
        if (result != CUDA_SUCCESS)
            break;
    }
    if (result == CUDA_SUCCESS)
        memcpy(functions, resolved, (size_t)limit * sizeof(*functions));
    free(resolved);

cleanup_names:
    for (unsigned int index = 0; index < found; ++index)
        free(names[index]);
    free(names);
    return result;
}

CUresult nvk_cuda_library_module_function(CUfunction *function, CUmodule module,
                                          CUcontext context_handle, const char *name)
{
    CUcontext context;
    CUresult result = resolve_library_context(context_handle, &context);
    if (result != CUDA_SUCCESS)
        return result;
    return get_module_function(function, module, context, name);
}

void nvk_cuda_library_set_live_dynamic_shared(CUlibrary library, const char *name, int value)
{
    for (CUfunction function = g_functions; function; function = function->next) {
        /* cuFuncSetAttribute has precedence over the device-wide kernel
         * setting regardless of which setter was called most recently. */
        if (!function->live || !function->module || !function->module->live ||
            function->module->library != library || function->max_dynamic_shared_function_override_set ||
            strcmp(function->name, name) != 0)
            continue;
        function->resource_values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = value;
        function->resource_status[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = CUDA_SUCCESS;
    }
}

CUresult cuFuncGetAttribute(int *value,
                            CUfunction_attribute attribute,
                            CUfunction function)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result;

    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;

    CUfunction live_function = find_live_function(function);
    if (!live_function || !live_function->module->live)
        return CUDA_ERROR_INVALID_HANDLE;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (live_function->module->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (attribute < CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ||
        attribute > CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        return CUDA_ERROR_INVALID_VALUE;
    if (live_function->resource_scan_status != CUDA_SUCCESS)
        return live_function->resource_scan_status;
    if (live_function->resource_status[attribute] != CUDA_SUCCESS)
        return live_function->resource_status[attribute];

    *value = live_function->resource_values[attribute];
    return CUDA_SUCCESS;
}

CUresult cuFuncGetModule(CUmodule *module, CUfunction function)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!module || !function)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUcontext context;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUfunction live = find_live_function(function);
    if (!live || !live->module || !live->module->live)
        return CUDA_ERROR_NOT_FOUND;
    if (live->module->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    *module = live->module->handle;
    return CUDA_SUCCESS;
}

CUresult cuFuncGetName(const char **name, CUfunction function)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!name || !function)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUfunction live = find_live_function(function);
    if (!live || !live->module || !live->module->live)
        return CUDA_ERROR_INVALID_VALUE;
    *name = live->name;
    return CUDA_SUCCESS;
}

CUresult cuFuncGetParamInfo(CUfunction function,
                            size_t paramIndex,
                            size_t *paramOffset,
                            size_t *paramSize)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result;

    if (!function || !paramOffset)
        return CUDA_ERROR_INVALID_VALUE;
    result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;

    CUfunction live_function = find_live_function(function);
    if (!live_function || !live_function->module->live)
        return CUDA_ERROR_INVALID_VALUE;
    result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (live_function->module->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (paramIndex >= live_function->parameter_count)
        return CUDA_ERROR_INVALID_VALUE;

    const struct CudaKernelParameter *parameter =
        &live_function->parameters[paramIndex];
    if (paramSize && parameter->size == 0)
        return CUDA_ERROR_NOT_SUPPORTED;

    /* Publish results only after all checks; invalid queries preserve guards. */
    const size_t offset_value = (size_t)parameter->offset;
    const size_t size_value = (size_t)parameter->size;
    *paramOffset = offset_value;
    if (paramSize)
        *paramSize = size_value;
    return CUDA_SUCCESS;
}

CUresult cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value)
{
    NVK_CUDA_DRIVER_GUARD();
    if ((int)attribute >= 9 && (int)attribute <= 15)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (attribute != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES || value < 0)
        return CUDA_ERROR_INVALID_VALUE;
    int static_bytes, device_limit;
    CUresult result = cuFuncGetAttribute(&static_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                         function);
    if (result != CUDA_SUCCESS)
        return result;
    result = cuDeviceGetAttribute(&device_limit, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                  0);
    if (result != CUDA_SUCCESS)
        return result;
    if (static_bytes > device_limit || value > device_limit - static_bytes)
        return CUDA_ERROR_INVALID_VALUE;
    CUfunction live_function = find_live_function(function);
    live_function->resource_values[attribute] = value;
    live_function->resource_status[attribute] = CUDA_SUCCESS;
    live_function->max_dynamic_shared_function_override_set = true;
    return CUDA_SUCCESS;
}

CUresult nvk_cuda_library_kernel_attribute(const uint8_t *image, size_t size,
                                           const char *name, int *value,
                                           CUfunction_attribute attribute, CUdevice device)
{
    if (device != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    if (attribute < CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        return CUDA_ERROR_INVALID_VALUE;
    if (attribute > CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        return CUDA_ERROR_NOT_SUPPORTED;
    struct CUfunc_st resources = {0};
    CUresult result = read_kernel_resources(image, size, name, &resources);
    if (result == CUDA_SUCCESS)
        result = resources.resource_status[attribute];
    if (result == CUDA_SUCCESS)
        *value = resources.resource_values[attribute];
    return result;
}

CUresult nvk_cuda_library_kernel_param(const uint8_t *image, size_t size,
                                       const char *name, size_t index,
                                       size_t *offset, size_t *param_size)
{
    struct CudaKernelParameter parameters[CUDA_KERNEL_MAX_PARAMETERS];
    uint32_t count;
    CUresult result = read_kernel_parameters(image, size, name, parameters, &count);
    if (result != CUDA_SUCCESS)
        return result;
    if (index >= count)
        return CUDA_ERROR_INVALID_VALUE;
    if (param_size && parameters[index].size == 0)
        return CUDA_ERROR_NOT_SUPPORTED;
    *offset = parameters[index].offset;
    if (param_size)
        *param_size = parameters[index].size;
    return CUDA_SUCCESS;
}


CUresult nvkCuFunctionGetParameterCount(CUfunction function, uint32_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    CUfunction live_function = find_live_function(function);
    if (!live_function)
        return CUDA_ERROR_INVALID_HANDLE;
    *count = live_function->parameter_count;
    return CUDA_SUCCESS;
}

CUresult nvkCuFunctionGetParameterInfo(CUfunction function,
                                       uint32_t ordinal,
                                       uint32_t *offset,
                                       uint32_t *size)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!offset || !size)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    CUfunction live_function = find_live_function(function);
    if (!live_function)
        return CUDA_ERROR_INVALID_HANDLE;
    if (ordinal >= live_function->parameter_count)
        return CUDA_ERROR_INVALID_VALUE;
    *offset = live_function->parameters[ordinal].offset;
    *size = live_function->parameters[ordinal].size;
    return CUDA_SUCCESS;
}

bool nvk_graph_kernel_live(CUfunction function, const void *identity)
{
    return nvk_graph_kernel_name(function, identity) != NULL;
}

CUresult nvk_graph_kernel_get_identity(CUcontext context, CUfunction function,
                                       const void **identity)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!identity)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUfunction live_function = find_live_function(function);
    if (!live_function || !live_function->module->live)
        return CUDA_ERROR_INVALID_HANDLE;
    if (live_function->module->context->handle != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    *identity = live_function->graph_identity;
    return CUDA_SUCCESS;
}

const char *nvk_graph_kernel_name(CUfunction function, const void *identity)
{
    const CUfunction current = find_live_function(function);
    return current && current->graph_identity == identity ? current->name : NULL;
}

static CUresult
trace_resolve_context(CUcontext handle, CUcontext *state)
{
    if (!state)
        return CUDA_ERROR_INVALID_VALUE;
    if (handle) {
        *state = find_context_by_handle(handle);
        return context_is_live(*state) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
    }
    return current_context(state);
}

CUresult nvkCudaTraceEnable(CUcontext handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUcontext context = NULL;
    result = trace_resolve_context(handle, &context);
    if (result != CUDA_SUCCESS)
        return result;
    char error[256] = {0};
    if (cuda_vk_kernel_trace_enable(context->vk, 1, error, sizeof(error)) != 0) {
        if (error[0])
            fprintf(stderr, "cuda_subset: trace enable failed: %s\n", error);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}

CUresult nvkCudaTraceDisable(CUcontext handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    CUcontext context = NULL;
    result = trace_resolve_context(handle, &context);
    if (result != CUDA_SUCCESS)
        return result;
    return cuda_vk_kernel_trace_enable(context->vk, 0, NULL, 0) == 0
               ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}

CUresult nvkCudaTracePop(CUcontext handle,
                         struct CudaVkKernelTraceRecord *record,
                         int *available)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!record || !available)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    memset(record, 0, sizeof(*record));
    if (!handle) {
        *available = cuda_vk_kernel_trace_pop(0, record);
        return CUDA_SUCCESS;
    }
    CUcontext context = find_context_by_handle(handle);
    if (!context_is_live(context))
        return CUDA_ERROR_INVALID_CONTEXT;
    *available = cuda_vk_kernel_trace_pop(
        (uint64_t)(uintptr_t)context->handle, record);
    return CUDA_SUCCESS;
}

void nvkCudaTraceRecordRelease(struct CudaVkKernelTraceRecord *record)
{
    cuda_vk_kernel_trace_record_release(record);
}

CUresult nvkCudaTraceDropped(CUcontext handle, uint64_t *dropped)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!dropped)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result != CUDA_SUCCESS)
        return result;
    if (handle) {
        CUcontext context = find_context_by_handle(handle);
        if (!context_is_live(context))
            return CUDA_ERROR_INVALID_CONTEXT;
    }
    *dropped = cuda_vk_kernel_trace_dropped();
    return CUDA_SUCCESS;
}

static CUresult cu_launch_kernel_impl(
    CUfunction function,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int block_y, unsigned int block_z,
    unsigned int shared_memory_bytes, CUstream stream,
    void **kernel_parameters, void **extra)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUfunction live_function;
    void *packed_parameters[CUDA_KERNEL_MAX_PARAMETERS];
    void *resolved_parameters[CUDA_KERNEL_MAX_PARAMETERS];
    uint64_t resolved_values[CUDA_KERNEL_MAX_PARAMETERS];
    char error[512] = {0};
    uint64_t serial = 0;
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    live_function = find_live_function(function);
    bool library_kernel = !live_function && nvk_cuda_library_has_kernel((CUkernel)function);
    CUresult result;
    if (library_kernel && stream && stream != CU_STREAM_LEGACY &&
        stream != CU_STREAM_PER_THREAD) {
        CUstream live_stream = find_live_stream(stream);
        if (!live_stream)
            return CUDA_ERROR_INVALID_HANDLE;
        context = live_stream->context;
        cuda_vk_context_set_wait_mode(context->vk, context_wait_mode(context));
        result = CUDA_SUCCESS;
    } else {
        result = current_context(&context);
    }
    if (result != CUDA_SUCCESS)
        return result;
    if (library_kernel) {
        result = nvk_cuda_library_resolve_kernel(&function, (CUkernel)function,
                                                 context->handle);
        if (result != CUDA_SUCCESS)
            return result;
        live_function = find_live_function(function);
    }
    if (!live_function || !live_function->module->live)
        return CUDA_ERROR_INVALID_HANDLE;
    if (live_function->module->context != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (!grid_x || !grid_y || !grid_z || !block_x || !block_y || !block_z)
        return CUDA_ERROR_INVALID_VALUE;
    result = validate_stream_for_context(stream, context);
    if (result != CUDA_SUCCESS)
        return result;
    if (shared_memory_bytes && live_function->resource_scan_status == CUDA_SUCCESS &&
        live_function->resource_status[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] == CUDA_SUCCESS &&
        shared_memory_bytes > (unsigned int)live_function->resource_values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES])
        return CUDA_ERROR_INVALID_VALUE;
    if (kernel_parameters && extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (extra) {
        result = nvk_cuda_kernel_arguments_from_extra(
            extra, live_function->parameter_count, live_function->parameters,
            packed_parameters, CUDA_KERNEL_MAX_PARAMETERS);
        if (result != CUDA_SUCCESS)
            return result;
        kernel_parameters = packed_parameters;
    }
    if (live_function->parameter_count && !kernel_parameters)
        return CUDA_ERROR_INVALID_VALUE;
    for (uint32_t index = 0; index < live_function->parameter_count; ++index)
        if (!kernel_parameters[index])
            return CUDA_ERROR_INVALID_VALUE;

    CudaCaptureStream *capture;
    result = nvk_graph_capture_target(context->handle, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;
    CudaGraphReplayPhase phase = nvk_graph_replay_phase();
    if (capture) {
        size_t sizes[CUDA_KERNEL_MAX_PARAMETERS];
        for (uint32_t i = 0; i < live_function->parameter_count; ++i)
            sizes[i] = live_function->parameters[i].size;
        const NvkCudaGraphRuntimeFunctionToken runtime_token =
            nvk_graph_runtime_function_token_current();
        const CudaGraphKernel kernel = {
            .function = function, .identity = live_function->graph_identity,
            .runtime_function_token = runtime_token.token,
            .runtime_function_kind = runtime_token.kind,
            .grid = {grid_x, grid_y, grid_z}, .block = {block_x, block_y, block_z},
            .shared = shared_memory_bytes, .parameter_count = live_function->parameter_count
        };
        return nvk_graph_capture_kernel(capture, &kernel, sizes,
                                        kernel_parameters, extra != NULL);
    }
    if (phase == GRAPH_REPLAY_VALIDATE)
        return CUDA_SUCCESS;

    resolve_host_kernel_parameters(context, live_function, kernel_parameters,
                                   resolved_parameters, resolved_values);
    kernel_parameters = resolved_parameters;

    struct CudaVkKernelTraceInfo trace_info = {0};
    const struct CudaVkKernelTraceInfo *trace_info_pointer = NULL;
    if (cuda_vk_kernel_trace_enabled(context->vk)) {
        unsigned long long stream_id = 0;
        if (!stream || stream == CU_STREAM_LEGACY ||
            stream == CU_STREAM_PER_THREAD) {
            result = get_special_stream_id(
                stream == CU_STREAM_PER_THREAD ? CU_STREAM_PER_THREAD
                                               : CU_STREAM_LEGACY,
                context, &stream_id);
        } else {
            CUstream live_stream = find_live_stream(stream);
            if (!live_stream)
                return CUDA_ERROR_INVALID_HANDLE;
            stream_id = live_stream->id;
            result = CUDA_SUCCESS;
        }
        if (result != CUDA_SUCCESS)
            return result;
        uint32_t correlation_id = nvk_cuda_trace_correlation_for_launch(
            true, &g_next_kernel_trace_correlation_id);
        trace_info = (struct CudaVkKernelTraceInfo) {
            .context_id = (uint64_t)(uintptr_t)context->handle,
            .stream_id = (uint64_t)stream_id,
            .correlation_id = correlation_id,
            .api_start_ns = cuda_vk_monotonic_time_ns(),
        };
        trace_info_pointer = &trace_info;
    }
    if (cuda_vk_launch_async(live_function->vk,
                             grid_x, grid_y, grid_z,
                             block_x, block_y, block_z,
                             shared_memory_bytes,
                             live_function->parameter_count,
                             (const void *const *)kernel_parameters,
                             trace_info_pointer,
                             phase == GRAPH_REPLAY_ENQUEUE,
                             &serial, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: kernel launch failed: %s\n",
                error[0] ? error : "unknown NVK backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    if (trace_info_pointer &&
        cuda_vk_kernel_trace_set_api_end(
            context->vk, serial, cuda_vk_monotonic_time_ns()) != 0) {
        fprintf(stderr, "cuda_subset: failed to close traced kernel API interval\n");
    }
    record_stream_operation(context, stream, serial);
    return CUDA_SUCCESS;
}

CUresult nvk_cuda_launch_kernel_with_cbid(
    uint32_t cbid, CUfunction function,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int block_y, unsigned int block_z,
    unsigned int shared_memory_bytes, CUstream stream,
    void **kernel_parameters, void **extra)
{
    struct nvk_cuda_activity_scope scope;
    nvkCudaActivityScopeBegin(&scope, NVK_CUPTI_ACTIVITY_KIND_DRIVER, cbid);
    CUresult result = cu_launch_kernel_impl(
        function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
        shared_memory_bytes, stream, kernel_parameters, extra);
    /* The implementation's Driver guard is cleaned up before this point. */
    nvkCudaActivityScopeEnd(&scope, (uint32_t)result);
    return result;
}

CUresult cuLaunchKernel(CUfunction function,
                        unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
                        unsigned int block_x, unsigned int block_y, unsigned int block_z,
                        unsigned int shared_memory_bytes, CUstream stream,
                        void **kernel_parameters, void **extra)
{
    return nvk_cuda_launch_kernel_with_cbid(
        NVK_CUPTI_DRIVER_CID_CU_LAUNCH_KERNEL, function,
        grid_x, grid_y, grid_z, block_x, block_y, block_z,
        shared_memory_bytes, stream, kernel_parameters, extra);
}

static void unload_module(CUmodule module)
{
    /* The caller retires a synchronized module or discards an eager module
     * before exposing it. The ICD owns storage and its VkBuffer views. */
    struct CudaAllocation **global_link = &g_allocations;
    while (*global_link) {
        struct CudaAllocation *global = *global_link;
        if (global->module_owner != module) {
            global_link = &global->next;
            continue;
        }
        *global_link = global->next;
        cuda_vk_buffer_destroy_completed(global->vk, 0);
        free(global);
    }
    CUfunction *function_link = &g_functions;
    while (*function_link) {
        CUfunction function = *function_link;
        if (function->module != module) {
            function_link = &function->next;
            continue;
        }
        *function_link = function->next;
        cuda_vk_function_destroy(function->vk);
        free(function);
    }
    cuda_vk_module_destroy(module->vk);
    free(module->import_image);
    free(module->image);
    free(module);
}

static void unload_context_modules(CUcontext context)
{
    CUmodule *link = &g_modules;
    while (*link) {
        CUmodule module = *link;
        if (module->context == context) {
            *link = module->next;
            unload_module(module);
        } else {
            link = &module->next;
        }
    }
}

static void unlink_library_modules(CUlibrary library)
{
    CUmodule *link = &g_modules;
    while (*link) {
        CUmodule module = *link;
        if (module->library == library) {
            *link = module->next;
            unload_module(module);
        } else {
            link = &module->next;
        }
    }
}

CUresult nvk_cuda_library_load_in_existing_contexts(CUlibrary library, const uint8_t *image,
                                                     size_t size)
{
    CUresult result = CUDA_SUCCESS;
    if (context_is_live(g_primary_context))
        result = nvk_cuda_library_load_in_context(library, image, size, g_primary_context);
    if (result == CUDA_SUCCESS && context_is_live(g_explicit_context))
        result = nvk_cuda_library_load_in_context(library, image, size, g_explicit_context);
    if (result != CUDA_SUCCESS)
        unlink_library_modules(library);
    return result;
}

CUresult nvk_cuda_library_unload_modules(CUlibrary library)
{
    bool has_modules = false;
    for (CUmodule module = g_modules; module; module = module->next) {
        if (module->library != library)
            continue;
        CUresult result = nvk_graph_check_context(module->context->handle, false);
        if (result != CUDA_SUCCESS)
            return result;
        has_modules = true;
    }
    if (has_modules) {
        char error[512] = {0};
        if (cuda_vk_synchronize(g_vk_context, error, sizeof(error)) != 0) {
            fprintf(stderr, "cuda_subset: library unload could not synchronize the GPU: %s\n",
                    error[0] ? error : "unknown Vulkan backend error");
            return CUDA_ERROR_UNKNOWN;
        }
    }
    unlink_library_modules(library);
    return CUDA_SUCCESS;
}

CUresult nvk_cuda_library_runtime_image(CUmodule module,
                                        const struct nvk_cuda_registered_module *modules,
                                        const uint8_t **image, size_t *size)
{
    CUmodule source = NULL;
    for (const struct nvk_cuda_registered_module *item = modules; item; item = item->next) {
        CUcontext context = find_context_by_handle(item->context);
        if (!context)
            continue;
        CUmodule live = find_live_module(item->module);
        if (!live || live->library || live->context != context)
            return CUDA_ERROR_INVALID_HANDLE;
        if (item->module == module)
            source = live;
    }
    if (!source)
        return CUDA_ERROR_INVALID_HANDLE;
    *image = source->image;
    *size = source->image_size;
    return CUDA_SUCCESS;
}

void nvk_cuda_library_adopt_runtime_modules(CUlibrary library,
                                             const struct nvk_cuda_registered_module *modules)
{
    for (const struct nvk_cuda_registered_module *item = modules; item; item = item->next) {
        CUmodule live = find_live_module(item->module);
        /* A destroyed context's record can remain in the Runtime list. */
        if (live && live->context->handle == item->context)
            live->library = library;
    }
}

CUresult nvk_cuda_library_reset_runtime_context(CUlibrary library, CUcontext token)
{
    for (CUmodule *link = &g_modules; *link; link = &(*link)->next) {
        CUmodule module = *link;
        if (module->library != library || module->context->handle != token)
            continue;
        CUresult result = nvk_graph_check_context(token, false);
        if (result != CUDA_SUCCESS)
            return result;
        char error[512] = {0};
        if (cuda_vk_synchronize(module->context->vk, error, sizeof(error)) != 0) {
            fprintf(stderr, "cuda_subset: Runtime library reset could not synchronize the GPU: %s\n",
                    error[0] ? error : "unknown Vulkan backend error");
            return CUDA_ERROR_UNKNOWN;
        }
        *link = module->next;
        unload_module(module);
        break;
    }
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule module)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUmodule *link;
    char error[512] = {0};
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    CUresult result = current_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    result = nvk_graph_check_context(context->handle, false);
    if (result != CUDA_SUCCESS)
        return result;

    for (link = &g_modules; *link; link = &(*link)->next) {
        if ((*link)->handle != module || !(*link)->live)
            continue;
        if ((*link)->context != context)
            return CUDA_ERROR_INVALID_CONTEXT;
        if ((*link)->library)
            return CUDA_ERROR_NOT_PERMITTED;
        if (cuda_vk_synchronize(context->vk, error, sizeof(error)) != 0) {
            fprintf(stderr, "cuda_subset: module unload could not synchronize the GPU: %s\n",
                    error[0] ? error : "unknown Vulkan backend error");
            return CUDA_ERROR_UNKNOWN;
        }
        CUmodule unloaded = *link;
        *link = unloaded->next;
        unload_module(unloaded);
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_HANDLE;
}

static CUresult destroy_context_resources(CUcontext context,
                                          CUcontext replacement,
                                          bool preserve_async_allocations)
{
    char error[512] = {0};
    if (!context_is_live(context))
        return CUDA_ERROR_INVALID_CONTEXT;
    if (context->primary && context->primary_retain_count != 0)
        return CUDA_ERROR_INVALID_CONTEXT;

    cuda_vk_context_set_wait_mode(context->vk, context_wait_mode(context));
    if (cuda_vk_synchronize(context->vk, error, sizeof(error)) != 0) {
        fprintf(stderr, "cuda_subset: context destroy could not synchronize the GPU: %s\n",
                error[0] ? error : "unknown Vulkan backend error");
        return CUDA_ERROR_UNKNOWN;
    }
    nvk_graph_reap_user_object_leases(context->handle, UINT64_MAX);

    struct CudaHostAllocation **host_link = &g_host_allocations;
    while (*host_link) {
        struct CudaHostAllocation *allocation = *host_link;
        if (allocation->context != context) {
            host_link = &allocation->next;
            continue;
        }
        if (allocation->registered &&
            munlock((const void *)allocation->lock_start,
                    allocation->lock_size) != 0) {
            fprintf(stderr,
                    "cuda_subset: context destroy could not unlock a registered host range: %s\n",
                    strerror(errno));
            return CUDA_ERROR_UNKNOWN;
        }
        *host_link = allocation->next;
        if (!allocation->registered)
            cuda_vk_buffer_destroy(allocation->vk);
        free(allocation);
    }

    nvkCudaContextLocalStorageDestroyContext(context->handle);

    nvk_graph_destroy_context(context->handle);
    nvk_driver_link_context_destroy(context->handle);

    if (context->primary) {
        /* Primary reset/release keeps its existing all-thread invalidation
         * behavior. */
        invalidate_context_in_thread_states(context);
    } else {
        /* A destroyed explicit context remains bound on other host threads.
         * Their TLS stores only the opaque handle token, so later use can
         * return CUDA_ERROR_CONTEXT_IS_DESTROYED without dereferencing freed
         * memory. Destroying a current context pops exactly one caller entry. */
        retire_destroyed_explicit_context_from_thread_states(context);
    }

    CUstream *stream_link = &g_streams;
    while (*stream_link) {
        CUstream stream = *stream_link;
        if (stream->context != context) {
            stream_link = &stream->next;
            continue;
        }
        *stream_link = stream->next;
        free(stream);
    }
    CUevent *event_link = &g_events;
    while (*event_link) {
        CUevent event = *event_link;
        if (event->context != context) {
            event_link = &event->next;
            continue;
        }
        *event_link = event->next;
        cuda_vk_timestamp_release(event->timestamp);
        free(event);
    }

    unload_context_modules(context);

    struct CudaAllocation **allocation_link = &g_allocations;
    while (*allocation_link) {
        struct CudaAllocation *allocation = *allocation_link;
        if (allocation->context != context) {
            allocation_link = &allocation->next;
            continue;
        }
        if (preserve_async_allocations && replacement && allocation->pool &&
            allocation->live && !allocation->graph_owner) {
            allocation->context = replacement;
            allocation_link = &allocation->next;
            continue;
        }
        *allocation_link = allocation->next;
        if (!allocation->live)
            g_pending_frees--;
        if (allocation->pool)
            allocation->pool->reserved -= cuda_vk_buffer_reserved_bytes(allocation->vk);
        if (allocation->graph_owner) {
            g_graph_reserved -= cuda_vk_buffer_reserved_bytes(allocation->vk);
            if (allocation->live)
                g_graph_used -= allocation->size;
        }
        cuda_vk_buffer_destroy(allocation->vk);
        while (allocation->vmm_mappings) {
            struct CudaVmmMapping *mapping = allocation->vmm_mappings;
            allocation->vmm_mappings = mapping->next;
            free(mapping);
        }
        free(allocation);
    }
    while (context->vmm_physical)
        destroy_vmm_physical(context, context->vmm_physical);
    collect_destroyed_pools();

    context->vk = NULL;
    context->live = false;
    if (context->primary)
        g_primary_context = NULL;
    else
        g_explicit_context = NULL;
    free(context);

    if (!g_primary_context && !g_explicit_context && !replacement) {
        if (g_vk_context)
            cuda_vk_context_destroy(g_vk_context);
        g_vk_context = NULL;
    }
    return CUDA_SUCCESS;
}

static CUresult release_inactive_primary_context(void)
{
    if (!g_primary_context || !g_primary_context->live ||
        g_primary_context->primary_retain_count != 0 ||
        context_stack_contains(g_primary_context) ||
        (g_primary_context->preserved_async_allocations &&
         primary_has_live_pool_allocations(g_primary_context)))
        return CUDA_SUCCESS;
    return destroy_context_resources(g_primary_context, NULL, false);
}

CUresult cuCtxDestroy_v2(CUcontext handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult init_result = require_initialized();
    if (init_result != CUDA_SUCCESS)
        return init_result;
    if (!g_initialized)
        return CUDA_ERROR_NOT_INITIALIZED;

    CUcontext context = find_context_by_handle(handle);
    if (!context || context->primary)
        return CUDA_ERROR_INVALID_CONTEXT;
    return destroy_context_resources(context, NULL, false);
}

static const char *error_name(CUresult error)
{
    switch (error) {
    case CUDA_SUCCESS: return "CUDA_SUCCESS";
    case CUDA_ERROR_INVALID_VALUE: return "CUDA_ERROR_INVALID_VALUE";
    case CUDA_ERROR_OUT_OF_MEMORY: return "CUDA_ERROR_OUT_OF_MEMORY";
    case CUDA_ERROR_NOT_INITIALIZED: return "CUDA_ERROR_NOT_INITIALIZED";
    case CUDA_ERROR_DEINITIALIZED: return "CUDA_ERROR_DEINITIALIZED";
    case CUDA_ERROR_NO_DEVICE: return "CUDA_ERROR_NO_DEVICE";
    case CUDA_ERROR_INVALID_DEVICE: return "CUDA_ERROR_INVALID_DEVICE";
    case CUDA_ERROR_INVALID_IMAGE: return "CUDA_ERROR_INVALID_IMAGE";
    case CUDA_ERROR_INVALID_PTX: return "CUDA_ERROR_INVALID_PTX";
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND: return "CUDA_ERROR_JIT_COMPILER_NOT_FOUND";
    case CUDA_ERROR_FILE_NOT_FOUND: return "CUDA_ERROR_FILE_NOT_FOUND";
    case CUDA_ERROR_OPERATING_SYSTEM: return "CUDA_ERROR_OPERATING_SYSTEM";
    case CUDA_ERROR_INVALID_CONTEXT: return "CUDA_ERROR_INVALID_CONTEXT";
    case CUDA_ERROR_CONTEXT_IS_DESTROYED: return "CUDA_ERROR_CONTEXT_IS_DESTROYED";
    case CUDA_ERROR_INVALID_HANDLE: return "CUDA_ERROR_INVALID_HANDLE";
    case CUDA_ERROR_NOT_FOUND: return "CUDA_ERROR_NOT_FOUND";
    case CUDA_ERROR_NOT_READY: return "CUDA_ERROR_NOT_READY";
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: return "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED";
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED: return "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED";
    case CUDA_ERROR_NOT_PERMITTED: return "CUDA_ERROR_NOT_PERMITTED";
    case CUDA_ERROR_NOT_SUPPORTED: return "CUDA_ERROR_NOT_SUPPORTED";
    case CUDA_ERROR_ILLEGAL_STATE: return "CUDA_ERROR_ILLEGAL_STATE";
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: return "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED";
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: return "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED";
    case CUDA_ERROR_STREAM_CAPTURE_MERGE: return "CUDA_ERROR_STREAM_CAPTURE_MERGE";
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED: return "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED";
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED: return "CUDA_ERROR_STREAM_CAPTURE_UNJOINED";
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD: return "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD";
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION: return "CUDA_ERROR_STREAM_CAPTURE_ISOLATION";
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT: return "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT";
    case CUDA_ERROR_CAPTURED_EVENT: return "CUDA_ERROR_CAPTURED_EVENT";
    case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE: return "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE";
    case CUDA_ERROR_UNKNOWN: return "CUDA_ERROR_UNKNOWN";
    default: return NULL;
    }
}

static const char *error_description(CUresult error)
{
    switch (error) {
    case CUDA_SUCCESS: return "no error";
    case CUDA_ERROR_INVALID_VALUE: return "an argument is invalid or a device address is out of bounds";
    case CUDA_ERROR_OUT_OF_MEMORY: return "memory allocation failed";
    case CUDA_ERROR_NOT_INITIALIZED: return "cuInit has not initialized the NVK backend";
    case CUDA_ERROR_DEINITIALIZED: return "the CUDA context has been destroyed";
    case CUDA_ERROR_NO_DEVICE: return "no usable NVIDIA device was found through the NVK Vulkan backend";
    case CUDA_ERROR_INVALID_DEVICE: return "the requested CUDA device index is invalid";
    case CUDA_ERROR_INVALID_IMAGE: return "the module is not a compatible ELF cubin or its kernel metadata is invalid";
    case CUDA_ERROR_INVALID_PTX: return "the PTX module is invalid or could not be compiled";
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND: return "the optional PTX JIT compiler is unavailable";
    case CUDA_ERROR_FILE_NOT_FOUND: return "the cubin file does not exist";
    case CUDA_ERROR_OPERATING_SYSTEM: return "an operating system call failed";
    case CUDA_ERROR_INVALID_CONTEXT: return "there is no current CUDA context or the context is invalid";
    case CUDA_ERROR_CONTEXT_IS_DESTROYED: return "the current CUDA context was destroyed using cuCtxDestroy";
    case CUDA_ERROR_INVALID_HANDLE: return "the module or function handle is invalid";
    case CUDA_ERROR_NOT_FOUND: return "the requested kernel function was not found";
    case CUDA_ERROR_NOT_READY: return "the requested stream or event work has not completed";
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: return "the host memory range overlaps a host allocation or a registered host range";
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED: return "the host pointer is not the base of a registered host range";
    case CUDA_ERROR_NOT_PERMITTED: return "the requested CUDA Driver API operation is not permitted";
    case CUDA_ERROR_NOT_SUPPORTED: return "the requested CUDA Driver API operation is outside the implemented subset";
    case CUDA_ERROR_ILLEGAL_STATE: return "the operation is not valid in the current state";
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: return "the operation is unsupported during stream capture";
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: return "an error invalidated the active stream capture";
    case CUDA_ERROR_STREAM_CAPTURE_MERGE: return "the dependency would merge different stream captures";
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED: return "stream capture must end on the origin stream";
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED: return "at least one captured stream did not rejoin the origin";
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD: return "stream capture must end on the initiating host thread";
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION: return "the operation would connect captured and submitted work";
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT: return "the legacy stream has an implicit dependency on a captured stream";
    case CUDA_ERROR_CAPTURED_EVENT: return "the event represents graph work being captured";
    case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE: return "the executable graph could not be updated";
    case CUDA_ERROR_UNKNOWN: return "the NVK Vulkan backend reported an error";
    default: return "unknown CUDA subset error";
    }
}

CUresult cuIpcOpenMemHandle_v2(CUdeviceptr *pointer, CUipcMemHandle handle,
                               unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    (void)handle;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(NULL);
    if (result != CUDA_SUCCESS)
        return result;
    if (!pointer || flags != CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuIpcGetEventHandle(CUipcEventHandle *handle, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!handle)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(&context);
    if (result == CUDA_SUCCESS)
        result = validate_event_for_context(event, context, NULL);
    return result == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : result;
}

CUresult cuIpcOpenEventHandle(CUevent *event, CUipcEventHandle handle)
{
    NVK_CUDA_DRIVER_GUARD();
    (void)handle;
    if (!event)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = require_initialized();
    if (result == CUDA_SUCCESS)
        result = current_context(NULL);
    return result == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : result;
}

CUresult cuGetErrorName(CUresult error, const char **name)
{
    if (!name)
        return CUDA_ERROR_INVALID_VALUE;
    *name = error_name(error);
    return *name ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuGetErrorString(CUresult error, const char **description)
{
    if (!description)
        return CUDA_ERROR_INVALID_VALUE;
    if (!error_name(error))
        return CUDA_ERROR_INVALID_VALUE;
    *description = error_description(error);
    return CUDA_SUCCESS;
}
