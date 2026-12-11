#ifndef NVK_CUDA_GRAPH_INTERNAL_H
#define NVK_CUDA_GRAPH_INTERNAL_H

#include "cuda_subset.h"
#include "cuda_user_object.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct CudaCaptureStream CudaCaptureStream;
typedef struct CudaAllocation CudaGraphAllocation;

typedef enum {
    GRAPH_EMPTY,
    GRAPH_COPY_H_TO_D,
    GRAPH_COPY_D_TO_H,
    GRAPH_COPY_D_TO_D,
    GRAPH_FILL
} CudaGraphOperation;

typedef enum {
    GRAPH_FILL_DEVICE,
    GRAPH_FILL_PINNED_HOST,
    GRAPH_FILL_VMM,
    GRAPH_FILL_MEMORY_POOL,
    GRAPH_FILL_GRAPH_ALLOCATION,
    GRAPH_FILL_MODULE_GLOBAL
} CudaGraphFillAllocationKind;

typedef struct {
    CudaGraphOperation operation;
    CUdeviceptr destination, source;
    void *host_destination;
    const void *host_source;
    size_t bytes;
    size_t pitch, slice_pitch, height, depth;
    uint32_t fill_pattern;
    size_t element_size;
    CudaGraphFillAllocationKind fill_allocation_kind;
} CudaGraphMemory;

static inline bool nvk_graph_memset_width_bytes(size_t width,
                                                 size_t element_size,
                                                 size_t *bytes_out)
{
    if (!bytes_out || !width ||
        (element_size != 1 && element_size != 2 && element_size != 4) ||
        width > SIZE_MAX / element_size)
        return false;
    *bytes_out = width * element_size;
    return true;
}

static inline uint32_t nvk_graph_memset_pattern(unsigned int value,
                                                unsigned int element_size)
{
    if (element_size == 1) {
        const uint32_t byte = value & UINT32_C(0xff);
        return byte * UINT32_C(0x01010101);
    }
    if (element_size == 2) {
        const uint32_t half = value & UINT32_C(0xffff);
        return half | (half << 16);
    }
    return value;
}

typedef struct {
    CUfunction function;
    const void *identity;
    const void *runtime_function_token;
    NvkCudaGraphRuntimeFunctionKind runtime_function_kind;
    unsigned grid[3], block[3], shared;
    size_t parameter_count;
} CudaGraphKernel;

typedef enum {
    GRAPH_REPLAY_NONE,
    GRAPH_REPLAY_VALIDATE,
    GRAPH_REPLAY_ENQUEUE
} CudaGraphReplayPhase;

/* All graph state is owned by the driver context owner thread. The context,
 * stream, and event values passed here are public tokens, not object pointers. */
void *nvk_cuda_handle_token(void);
bool nvk_graph_kernel_live(CUfunction function, const void *identity);
const char *nvk_graph_kernel_name(CUfunction function, const void *identity);
CUresult nvk_graph_kernel_get_identity(CUcontext context, CUfunction function,
                                       const void **identity);
typedef CUresult (*CudaGraphOwnerRetainFn)(void *owner);
typedef void (*CudaGraphOwnerReleaseFn)(void *owner);
CUresult nvk_cuda_graph_replace(CUgraph target, CUgraph source,
                                bool update_existing, const void *owner_key,
                                void *owner,
                                CudaGraphOwnerRetainFn retain_owner,
                                CudaGraphOwnerReleaseFn release_owner);
CUresult nvk_cuda_graph_validate_replace(CUgraph target,
                                         bool update_existing,
                                         const void *owner_key);
CudaGraphReplayPhase nvk_graph_replay_phase(void);
NvkCudaGraphRuntimeFunctionToken nvk_graph_runtime_function_token_current(void);
CUresult nvk_graph_capture_target(CUcontext context, CUstream stream,
                                  CudaCaptureStream **target);
CUgraph nvk_graph_capture_owner(const CudaCaptureStream *target);
CUresult nvk_graph_capture_alloc(CudaCaptureStream *target, size_t bytes, CUdeviceptr *out);
CUresult nvk_graph_capture_free(CudaCaptureStream *target, CUdeviceptr address);
CUresult nvk_graph_reserve_allocation(CUcontext context, CUgraph owner,
                                      bool capturing, size_t bytes,
                                      CudaGraphAllocation **out, CUdeviceptr *address);
CudaGraphAllocation *nvk_graph_find_allocation(CUcontext context, CUdeviceptr address);
bool nvk_graph_hold_free(CudaGraphAllocation *block, CUgraph graph, bool capturing);
void nvk_graph_release_allocation(CudaGraphAllocation *block, bool free_node);
void nvk_graph_end_allocation_capture(CudaGraphAllocation *block);
void nvk_graph_clear_allocation_validation(CudaGraphAllocation *block);
CUresult nvk_graph_allocate_on_launch(CudaGraphAllocation *block, CUstream stream,
                                      bool auto_free);
CUresult nvk_graph_free_on_launch(CudaGraphAllocation *block, CUstream stream);
CUresult nvk_graph_capture_memory(CudaCaptureStream *target,
                                  const CudaGraphMemory *command);
CUresult nvk_graph_capture_host(CudaCaptureStream *target, CUhostFn function, void *data);
CUresult nvk_graph_validate_memset_destination(
    const CUDA_MEMSET_NODE_PARAMS *params, CUgraph owner, size_t *width_bytes,
    CudaGraphFillAllocationKind *kind);
CUresult nvk_graph_capture_kernel(CudaCaptureStream *target,
                                  const CudaGraphKernel *kernel,
                                  const size_t *sizes, void **arguments,
                                  bool arguments_from_extra);
CUresult nvk_graph_unsupported(CudaCaptureStream *target);
CUresult nvk_graph_validate_event(CUevent event, bool wait);
CUresult nvk_graph_record_event(CUcontext context, CUstream stream, CUevent event,
                                bool external, bool *captured);
CUresult nvk_graph_wait_event(CUcontext context, CUstream stream, CUevent event,
                              bool previously_recorded, bool external, bool *captured);
CUresult nvk_graph_check_event(CUcontext context, CUevent event);
CUresult nvk_graph_check_stream(CUcontext context, CUstream stream);
CUresult nvk_graph_check_context(CUcontext context, bool includes_all_streams);
void nvk_graph_destroy_stream(CUcontext context, CUstream stream);
void nvk_graph_destroy_event(CUcontext context, CUevent event);
void nvk_graph_destroy_context(CUcontext context);
CUresult nvk_graph_stream_last_submission(CUcontext context, CUstream stream,
                                          uint64_t *serial);
CUresult nvk_graph_flush_launches(CUcontext context);
void nvk_graph_reap_user_object_leases(CUcontext context,
                                      uint64_t completed_serial);
void nvk_graph_reap_completed_user_objects(CUcontext context);

#endif
