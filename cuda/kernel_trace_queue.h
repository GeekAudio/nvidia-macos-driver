#ifndef NVK_KERNEL_TRACE_QUEUE_H
#define NVK_KERNEL_TRACE_QUEUE_H

#include "kernel_trace_record.h"

#include <stddef.h>
#include <stdint.h>

/* Bound both retained record count and per-record name storage. The global
 * staging queue owns names after a successful push and never retains a CUDA
 * or Vulkan context pointer. */
#define NVK_KERNEL_TRACE_QUEUE_CAPACITY 1024u
#define NVK_KERNEL_TRACE_NAME_MAX_BYTES 512u

/* context_id == 0 pops the oldest record across all contexts. A nonzero ID
 * filters while preserving FIFO order among records for that context. */
int nvk_kernel_trace_queue_push(struct CudaVkKernelTraceRecord *record);
/* Reserve capacity across queued plus in-flight backend traces. A successful
 * reservation is transferred by push_reserved or returned by release. */
int nvk_kernel_trace_queue_reserve(void);
void nvk_kernel_trace_queue_release_reservation(void);
int nvk_kernel_trace_queue_push_reserved(
    struct CudaVkKernelTraceRecord *record);
int nvk_kernel_trace_queue_pop(
    uint64_t context_id, struct CudaVkKernelTraceRecord *record);
void nvk_kernel_trace_queue_note_drop(void);
uint64_t nvk_kernel_trace_queue_dropped(void);
size_t nvk_kernel_trace_queue_count(void);

#endif
