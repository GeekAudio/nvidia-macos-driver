#ifndef NVK_CUDA_GRAPH_INTERNAL_H
#define NVK_CUDA_GRAPH_INTERNAL_H

#include "cuda_subset.h"

#include <stdbool.h>

typedef struct CudaCaptureStream CudaCaptureStream;

typedef enum {
    GRAPH_EMPTY,
    GRAPH_COPY_H_TO_D,
    GRAPH_COPY_D_TO_H,
    GRAPH_COPY_D_TO_D,
    GRAPH_FILL
} CudaGraphOperation;

typedef struct {
    CudaGraphOperation operation;
    CUdeviceptr destination, source;
    void *host_destination;
    const void *host_source;
    size_t bytes;
    unsigned char value;
} CudaGraphMemory;

typedef struct {
    CUfunction function;
    const void *identity;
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
CudaGraphReplayPhase nvk_graph_replay_phase(void);
CUresult nvk_graph_capture_target(CUcontext context, CUstream stream,
                                  CudaCaptureStream **target);
CUresult nvk_graph_capture_memory(CudaCaptureStream *target,
                                  const CudaGraphMemory *command);
CUresult nvk_graph_capture_kernel(CudaCaptureStream *target,
                                  const CudaGraphKernel *kernel,
                                  const size_t *sizes, void **arguments);
CUresult nvk_graph_unsupported(CudaCaptureStream *target);
CUresult nvk_graph_record_event(CUcontext context, CUstream stream, CUevent event,
                                bool *captured);
CUresult nvk_graph_wait_event(CUcontext context, CUstream stream, CUevent event,
                              bool previously_recorded, bool *captured);
CUresult nvk_graph_check_event(CUcontext context, CUevent event);
CUresult nvk_graph_check_stream(CUcontext context, CUstream stream);
CUresult nvk_graph_check_context(CUcontext context, bool includes_all_streams);
void nvk_graph_destroy_stream(CUcontext context, CUstream stream);
void nvk_graph_destroy_event(CUcontext context, CUevent event);
void nvk_graph_destroy_context(CUcontext context);

#endif
