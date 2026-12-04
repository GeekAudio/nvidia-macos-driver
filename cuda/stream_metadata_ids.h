#ifndef NVK_CUDA_STREAM_METADATA_IDS_H
#define NVK_CUDA_STREAM_METADATA_IDS_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

/* Stream IDs are process-wide, monotonic, never-reused values. These small
 * helpers are shared with a CPU-only fixture so uniqueness and PTDS identity
 * can be exercised without constructing a Vulkan device. */
static inline bool nvk_stream_id_allocate(atomic_ullong *next_id,
                                         unsigned long long *stream_id)
{
    unsigned long long next = atomic_load_explicit(next_id, memory_order_relaxed);
    for (;;) {
        if (next == UINT64_MAX)
            return false;
        if (atomic_compare_exchange_weak_explicit(next_id, &next, next + 1,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
            *stream_id = next;
            return true;
        }
    }
}

/* The caller serializes access to the context-owned slot. */
static inline bool nvk_stream_id_get_cached(atomic_ullong *next_id,
                                            unsigned long long *cached_id,
                                            unsigned long long *stream_id)
{
    if (*cached_id == 0) {
        if (!nvk_stream_id_allocate(next_id, cached_id))
            return false;
    }
    *stream_id = *cached_id;
    return true;
}

#endif
