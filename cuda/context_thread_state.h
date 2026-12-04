#ifndef CUDA_CONTEXT_THREAD_STATE_H
#define CUDA_CONTEXT_THREAD_STATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    CUDA_THREAD_STATE_SUCCESS = 0,
    CUDA_THREAD_STATE_OUT_OF_MEMORY = -1,
    CUDA_THREAD_STATE_UNKNOWN = -2
};

/* The CUDA-facing wrapper stores opaque monotonic handle tokens here, never
 * CUcontext object pointers. A reset can therefore invalidate a context in
 * every thread without leaving dangling pointers in thread-local stacks. */
int cuda_thread_context_stack_top(uintptr_t *token);
int cuda_thread_context_stack_depth(size_t *depth);
int cuda_thread_context_stack_push(uintptr_t token);
int cuda_thread_context_stack_replace_top(uintptr_t token,
                                          uintptr_t *previous,
                                          bool *had_previous);
int cuda_thread_context_stack_pop(uintptr_t *token);
/* Pop one matching top entry without disturbing older duplicate bindings. */
int cuda_thread_context_stack_pop_if_top(uintptr_t token, bool *popped);
int cuda_thread_context_stack_remove(uintptr_t token);

/* Count a token by scanning the registered host-thread stacks. Lock failures
 * return UNKNOWN without writing references. */
int cuda_thread_context_stack_references(uintptr_t token, size_t *references);

/* Primary reset invalidation removes the token from every registered thread
 * stack and all per-thread submission slots for that context. */
int cuda_thread_context_invalidate(uintptr_t token);

/* Explicit context destruction keeps other threads' opaque current-context
 * tokens intact, but discards that context's per-thread submission slots. */
int cuda_thread_context_ptds_invalidate(uintptr_t token);

/* Per-thread, per-context stream state used by the CUDA per-thread default
 * stream. Missing slots read as serial zero. */
int cuda_thread_context_ptds_ensure(uintptr_t token);
int cuda_thread_context_ptds_get(uintptr_t token, uint64_t *serial);
/* Each PTDS stream belongs to a host thread and context. A zero returned ID
 * means this thread has not queried that context's PTDS ID yet. */
int cuda_thread_context_ptds_get_stream_id(uintptr_t token, uint64_t *stream_id);
int cuda_thread_context_ptds_set_stream_id(uintptr_t token,
                                           uint64_t candidate_stream_id,
                                           uint64_t *stream_id);
int cuda_thread_context_ptds_record(uintptr_t token,
                                    uint64_t dependency,
                                    uint64_t *serial);

#endif
