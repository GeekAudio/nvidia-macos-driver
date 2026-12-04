#ifndef NVK_KERNEL_TRACE_RECORD_H
#define NVK_KERNEL_TRACE_RECORD_H

#include <stdint.h>

struct CudaVkKernelTraceInfo {
    uint64_t context_id;
    uint64_t stream_id;
    uint32_t correlation_id;
    uint64_t api_start_ns;
};

struct CudaVkKernelTraceRecord {
    char *name;
    uint64_t api_start_ns;
    uint64_t api_end_ns;
    uint64_t start_ns;
    uint64_t end_ns;
    uint64_t completed_ns;
    uint64_t timestamp_error_bound_ns;
    uint64_t raw_start_ticks;
    uint64_t raw_end_ticks;
    uint64_t context_id;
    uint64_t stream_id;
    uint32_t correlation_id;
    uint32_t device_id;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t shared_memory_bytes;
};

#endif
