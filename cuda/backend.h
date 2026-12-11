#ifndef CUDA_VK_BACKEND_H
#define CUDA_VK_BACKEND_H

#include <stddef.h>
#include <stdint.h>
#include "kernel_trace_record.h"

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

/* Status-returning operations return zero on success and -1 on error. */
typedef struct CudaVkContext CudaVkContext;
typedef struct CudaVkBuffer CudaVkBuffer;
typedef struct CudaVkSparseMemory CudaVkSparseMemory;
typedef struct CudaVkModule CudaVkModule;
typedef struct CudaVkFunction CudaVkFunction;
typedef struct CudaVkTimestamp CudaVkTimestamp;

typedef struct CudaVkWaitTicket CudaVkWaitTicket;

typedef struct CudaVkModuleGlobal {
    VkBuffer section;
    uint64_t address;
    size_t size;
    size_t section_offset;
    size_t section_size;
} CudaVkModuleGlobal;

typedef enum CudaVkModuleGlobalStatus {
    CUDA_VK_MODULE_GLOBAL_FOUND,
    CUDA_VK_MODULE_GLOBAL_NOT_FOUND,
    CUDA_VK_MODULE_GLOBAL_UNAVAILABLE,
    CUDA_VK_MODULE_GLOBAL_INVALID
} CudaVkModuleGlobalStatus;

/* Host-side wait strategy used while retiring Vulkan fences. Values match the
 * CUDA context scheduling flags so Driver state can be passed through. */
enum {
    CUDA_VK_WAIT_SPIN = 1,
    CUDA_VK_WAIT_YIELD = 2,
    CUDA_VK_WAIT_BLOCKING = 4
};

/* Selects icd_library_path, CUDA_VK_ICD_LIBRARY, the SDK's optional renderer,
 * or the system-installed NVK ICD, in that order. */
int cuda_vk_context_create(CudaVkContext **out,
                           const char *icd_library_path,
                           char *error,
                           size_t error_capacity);
/* Release the caller's context reference. Final teardown waits until child
 * buffers and modules are released. After a failed GPU wait, Vulkan handles
 * remain quarantined and the process should exit. */
void cuda_vk_context_destroy(CudaVkContext *context);
/* Returns 1 when no VA guard is configured or the complete device-address
 * interval is inside the active guard; returns 0 otherwise. */
int cuda_vk_context_device_address_is_guarded(const CudaVkContext *context,
                                             uint64_t address,
                                             size_t size);
const char *cuda_vk_context_device_name(const CudaVkContext *context);
uint32_t cuda_vk_context_vendor_id(const CudaVkContext *context);
uint32_t cuda_vk_context_device_id(const CudaVkContext *context);
int cuda_vk_device_info(const CudaVkContext *context,
                       VkPhysicalDeviceProperties *properties,
                       VkPhysicalDeviceMemoryProperties *memory_properties);
/* Returns nonzero unless both Vulkan per-buffer and per-allocation ceilings
 * are exposed by the selected physical device. */
int cuda_vk_device_allocation_limits(const CudaVkContext *context,
                                     VkDeviceSize *max_buffer_size,
                                     VkDeviceSize *max_memory_allocation_size);
/* Returns the selected NVK physical device's VK_NV_shader_sm_builtins count. */
int cuda_vk_context_sm_count(const CudaVkContext *context,
                             uint32_t *sm_count);
/* Reports current-process free and total bytes across device-local heaps.
 * Returns -1 when VK_EXT_memory_budget is unavailable or unusable. */
int cuda_vk_context_memory_info(const CudaVkContext *context,
                                size_t *free_bytes,
                                size_t *total_bytes);
int cuda_vk_device_identity(
    const CudaVkContext *context,
    VkPhysicalDeviceIDProperties *id_properties,
    VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info,
    int *pci_bus_info_available);
/* Internal device-query bridge for the public CUDA Driver stubs. */
int nvkCuDeviceGetVulkanInfo(VkPhysicalDeviceProperties *properties,
                             VkPhysicalDeviceMemoryProperties *memory_properties);
int nvkCuDeviceGetShaderSMCount(uint32_t *sm_count);
int nvkCuDeviceSupportsSparseVmm(void);
int nvkCuGetDeviceIdentity(
    VkPhysicalDeviceIDProperties *id_properties,
    VkPhysicalDevicePCIBusInfoPropertiesEXT *pci_bus_info,
    int *pci_bus_info_available);
int cuda_vk_synchronize(CudaVkContext *context, char *error, size_t error_capacity);
void cuda_vk_context_set_wait_mode(CudaVkContext *context, int wait_mode);
int cuda_vk_synchronize_with_mode(CudaVkContext *context,
                                 int wait_mode,
                                 char *error,
                                 size_t error_capacity);

/* Kernel submissions share one Vulkan compute queue. serial is a monotonically
 * increasing, context-wide queue position. Waiting or querying a later serial
 * covers all earlier submissions. Calls from a single host thread are
 * serialized by CUDA's current runtime layer. */
int cuda_vk_launch_async(CudaVkFunction *function,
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
                         size_t error_capacity);
int cuda_vk_flush_kernel_batch(CudaVkContext *context, char *error,
                                size_t error_capacity);
int cuda_vk_kernel_trace_supported(const CudaVkContext *context);
int cuda_vk_kernel_trace_enabled(const CudaVkContext *context);
uint64_t cuda_vk_monotonic_time_ns(void);
int cuda_vk_kernel_trace_enable(CudaVkContext *context, int enabled,
                                char *error, size_t error_capacity);
int cuda_vk_kernel_trace_set_api_end(CudaVkContext *context,
                                     uint64_t submission_serial,
                                     uint64_t api_end_ns);
int cuda_vk_kernel_trace_pop(uint64_t context_id,
                             struct CudaVkKernelTraceRecord *record);
void cuda_vk_kernel_trace_record_release(
    struct CudaVkKernelTraceRecord *record);
uint64_t cuda_vk_kernel_trace_dropped(void);
int cuda_vk_completed_serial(CudaVkContext *context,
                             uint64_t *completed_serial,
                             char *error,
                             size_t error_capacity);
int cuda_vk_wait_serial(CudaVkContext *context,
                        uint64_t submission_serial,
                        char *error,
                        size_t error_capacity);
int cuda_vk_wait_serial_with_mode(CudaVkContext *context,
                                  uint64_t submission_serial,
                                  int wait_mode,
                                  char *error,
                                  size_t error_capacity);

/* A wait ticket pins its context and target fence while the Driver API state
 * lock is suspended. Prepare and finish run with that lock held; wait runs
 * without it. Every successful prepare must be paired with finish, even when
 * wait reports an error. The ticket snapshots wait_mode at prepare time. */
int cuda_vk_wait_ticket_prepare(CudaVkContext *context,
                                uint64_t submission_serial,
                                int wait_mode,
                                CudaVkWaitTicket **ticket,
                                char *error,
                                size_t error_capacity);
int cuda_vk_wait_ticket_wait(CudaVkWaitTicket *ticket,
                              char *error,
                              size_t error_capacity);
int cuda_vk_wait_ticket_finish(CudaVkWaitTicket **ticket,
                                char *error,
                                size_t error_capacity);

int cuda_vk_supports_host_functions(const CudaVkContext *context);
int cuda_vk_launch_host(CudaVkContext *context, void (*function)(void *), void *data,
                        uint64_t *serial, char *error, size_t error_capacity);

/* Timed events use timestamp queries on the same queue as CUDA work. The
 * record owns its query until both the event and all submissions release it. */
int cuda_vk_supports_timestamps(const CudaVkContext *context);
int cuda_vk_record_timestamp(CudaVkContext *context, CudaVkTimestamp **timestamp,
                             uint64_t *serial, char *error, size_t error_capacity);
void cuda_vk_timestamp_release(CudaVkTimestamp *timestamp);
VkResult cuda_vk_elapsed_time(const CudaVkTimestamp *start,
                              const CudaVkTimestamp *end, float *milliseconds);

/* Sparse device-address buffers reserve VA independently of their physical pages. */
enum { CUDA_VK_SPARSE_PAGE_SIZE = 65536 };
int cuda_vk_sparse_vmm_supported(const CudaVkContext *context);
int cuda_vk_sparse_alias_supported(const CudaVkContext *context);
VkResult cuda_vk_sparse_buffer_create(CudaVkContext *context, size_t size,
                                      CudaVkBuffer **out);
VkResult cuda_vk_sparse_memory_create(CudaVkContext *context, size_t size,
                                      CudaVkSparseMemory **out);
void cuda_vk_sparse_memory_destroy(CudaVkSparseMemory *memory);

typedef struct CudaVkSparseBinding {
    size_t offset;
    size_t size;
    CudaVkSparseMemory *memory;
} CudaVkSparseBinding;
VkResult cuda_vk_sparse_buffer_bind(CudaVkBuffer *buffer,
                                    const CudaVkSparseBinding *bindings,
                                    uint32_t count);

/* Device-address buffers use host-visible memory so CPU copies are simple and
 * synchronous. Upload and download perform the Vulkan visibility operations. */
int cuda_vk_buffer_create(CudaVkContext *context,
                          size_t size,
                          CudaVkBuffer **out,
                          char *error,
                          size_t error_capacity);
/* Host allocations are persistently mapped Vulkan buffers that require both
 * HOST_VISIBLE and HOST_COHERENT memory. They may be used directly as queued
 * transfer endpoints and remain valid until cuda_vk_buffer_destroy. */
int cuda_vk_buffer_create_pinned(CudaVkContext *context,
                                 size_t size,
                                 int require_non_device_local,
                                 CudaVkBuffer **out,
                                 void **mapped,
                                 char *error,
                                 size_t error_capacity);
/* Cache helpers operate on the requested pinned-buffer range without waiting
 * for queued GPU work. Coherent allocations make both operations no-ops. */
int cuda_vk_buffer_host_flush(CudaVkBuffer *buffer,
                              size_t offset,
                              size_t size,
                              char *error,
                              size_t error_capacity);
int cuda_vk_buffer_host_invalidate(CudaVkBuffer *buffer,
                                   size_t offset,
                                   size_t size,
                                   char *error,
                                   size_t error_capacity);
void cuda_vk_buffer_destroy(CudaVkBuffer *buffer);
/* Releases an unused or retired buffer without waiting for unrelated work. */
int cuda_vk_buffer_destroy_completed(CudaVkBuffer *buffer, uint64_t last_use);
uint64_t cuda_vk_buffer_reserved_bytes(const CudaVkBuffer *buffer);
uint64_t cuda_vk_submitted_serial(const CudaVkContext *context);
uint64_t cuda_vk_buffer_address(const CudaVkBuffer *buffer);
size_t cuda_vk_buffer_size(const CudaVkBuffer *buffer);
int cuda_vk_buffer_is_host_pinned(const CudaVkBuffer *buffer);
/* Pageable uploads copy through bounded mapped staging buffers before returning.
 * Asynchronous downloads require a pinned endpoint so the backend never retains
 * a caller-owned pageable destination pointer. All transfers share the kernel
 * queue and serial space. */
int cuda_vk_buffer_upload_async(CudaVkBuffer *destination,
                                size_t destination_offset,
                                const void *source,
                                size_t size,
                                uint64_t *submission_serial,
                                char *error,
                                size_t error_capacity);
int cuda_vk_buffer_upload_from_host_async(CudaVkBuffer *destination,
                                          size_t destination_offset,
                                          CudaVkBuffer *host_source,
                                          size_t source_offset,
                                          size_t size,
                                          uint64_t *submission_serial,
                                          char *error,
                                          size_t error_capacity);
int cuda_vk_buffer_download_to_host_async(CudaVkBuffer *source,
                                          size_t source_offset,
                                          CudaVkBuffer *host_destination,
                                          size_t destination_offset,
                                          size_t size,
                                          uint64_t *submission_serial,
                                          char *error,
                                          size_t error_capacity);
int cuda_vk_buffer_download_staged(CudaVkBuffer *source,
                                   size_t source_offset,
                                   void *destination,
                                   size_t size,
                                   uint64_t *submission_serial,
                                   char *error,
                                   size_t error_capacity);
int cuda_vk_buffer_copy_async(CudaVkBuffer *destination,
                             size_t destination_offset,
                             CudaVkBuffer *source,
                             size_t source_offset,
                             size_t size,
                             uint64_t *submission_serial,
                             char *error,
                             size_t error_capacity);
int cuda_vk_buffer_fill_async(CudaVkBuffer *buffer,
                              size_t offset,
                              uint8_t value,
                              size_t size,
                              uint64_t *submission_serial,
                              char *error,
                              size_t error_capacity);
int cuda_vk_buffer_fill_pitched_async(CudaVkBuffer *buffer, size_t offset,
                                      uint8_t value, size_t width, size_t height,
                                      size_t depth, size_t pitch, size_t slice_pitch,
                                      size_t span, uint64_t *submission_serial,
                                      char *error, size_t error_capacity);
int cuda_vk_buffer_fill_pitched_pattern_async(
    CudaVkBuffer *buffer, size_t offset, uint32_t pattern, size_t element_size,
    size_t width, size_t height, size_t depth, size_t pitch, size_t slice_pitch,
    size_t span, uint64_t *submission_serial, char *error, size_t error_capacity);
int cuda_vk_buffer_upload(CudaVkBuffer *buffer,
                          size_t offset,
                          const void *source,
                          size_t size,
                          char *error,
                          size_t error_capacity);
int cuda_vk_buffer_download(CudaVkBuffer *buffer,
                            size_t offset,
                            void *destination,
                            size_t size,
                            char *error,
                            size_t error_capacity);
int cuda_vk_buffer_copy(CudaVkBuffer *destination,
                        size_t destination_offset,
                        CudaVkBuffer *source,
                        size_t source_offset,
                        size_t size,
                        char *error,
                        size_t error_capacity);
int cuda_vk_buffer_fill(CudaVkBuffer *buffer,
                        size_t offset,
                        uint8_t value,
                        size_t size,
                        char *error,
                        size_t error_capacity);

int cuda_vk_module_create(CudaVkContext *context,
                          const void *cubin,
                          size_t cubin_size,
                          CudaVkModule **out,
                          char *error,
                          size_t error_capacity);
void cuda_vk_module_destroy(CudaVkModule *module);
/* The section is owned by the ICD's module allocation and may be used with
 * ordinary Vulkan copies until module teardown. Drop any wrapper after
 * synchronizing the queue and before destroying the module. */
CudaVkModuleGlobalStatus cuda_vk_module_global(CudaVkModule *module,
                                                const char *name,
                                                CudaVkModuleGlobal *global);
CudaVkBuffer *cuda_vk_module_global_buffer(CudaVkModule *module,
                                           const CudaVkModuleGlobal *global);
int cuda_vk_function_create(CudaVkModule *module,
                            const char *name,
                            CudaVkFunction **out,
                            char *error,
                            size_t error_capacity);
void cuda_vk_function_destroy(CudaVkFunction *function);

/* Each entry in params points to the bytes for one kernel argument. */
int cuda_vk_launch(CudaVkFunction *function,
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
                   size_t error_capacity);

#endif
