#include "context_thread_state.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

struct CudaThreadPtds {
    uintptr_t context_token;
    uint64_t serial;
    uint64_t stream_id;
    struct CudaThreadPtds *next;
};

struct CudaThreadState {
    uintptr_t *stack;
    size_t stack_size;
    size_t stack_capacity;
    struct CudaThreadPtds *ptds;
    struct CudaThreadState *next;
};

static pthread_key_t g_thread_state_key;
static pthread_once_t g_thread_state_key_once = PTHREAD_ONCE_INIT;
static int g_thread_state_key_result;
static pthread_mutex_t g_thread_state_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct CudaThreadState *g_thread_states;

static void thread_state_destructor(void *opaque);

static void
create_thread_state_key(void)
{
    g_thread_state_key_result = pthread_key_create(
        &g_thread_state_key, thread_state_destructor);
}

static int
pthread_error_status(int error)
{
    return error == ENOMEM || error == EAGAIN
               ? CUDA_THREAD_STATE_OUT_OF_MEMORY
               : CUDA_THREAD_STATE_UNKNOWN;
}

/* The caller holds g_thread_state_mutex. A missing per-thread state is
 * distinct from a failed pthread key operation; callers must propagate the
 * latter instead of treating the current context as empty. */
static struct CudaThreadState *
thread_state_locked(bool create, int *status)
{
    if (!status)
        return NULL;
    *status = CUDA_THREAD_STATE_UNKNOWN;

    if (pthread_once(&g_thread_state_key_once, create_thread_state_key) != 0)
        return NULL;
    if (g_thread_state_key_result != 0) {
        *status = pthread_error_status(g_thread_state_key_result);
        return NULL;
    }

    struct CudaThreadState *state = pthread_getspecific(g_thread_state_key);
    if (state || !create) {
        *status = CUDA_THREAD_STATE_SUCCESS;
        return state;
    }

    state = calloc(1, sizeof(*state));
    if (!state) {
        *status = CUDA_THREAD_STATE_OUT_OF_MEMORY;
        return NULL;
    }
    int error = pthread_setspecific(g_thread_state_key, state);
    if (error != 0) {
        free(state);
        *status = pthread_error_status(error);
        return NULL;
    }

    state->next = g_thread_states;
    g_thread_states = state;
    *status = CUDA_THREAD_STATE_SUCCESS;
    return state;
}

static int
unlock_thread_state(int status)
{
    return pthread_mutex_unlock(&g_thread_state_mutex) == 0
               ? status
               : CUDA_THREAD_STATE_UNKNOWN;
}

/* On success, leaves the registry mutex held. */
static int
lock_thread_state(bool create, struct CudaThreadState **state)
{
    if (!state || pthread_mutex_lock(&g_thread_state_mutex) != 0)
        return CUDA_THREAD_STATE_UNKNOWN;
    int status = CUDA_THREAD_STATE_UNKNOWN;
    *state = thread_state_locked(create, &status);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return unlock_thread_state(status);
    return CUDA_THREAD_STATE_SUCCESS;
}

/* The caller holds g_thread_state_mutex. */
static int
reserve_stack_locked(struct CudaThreadState *state, size_t required)
{
    if (required <= state->stack_capacity)
        return CUDA_THREAD_STATE_SUCCESS;
    if (required > SIZE_MAX / sizeof(*state->stack))
        return CUDA_THREAD_STATE_OUT_OF_MEMORY;

    size_t capacity = state->stack_capacity ? state->stack_capacity : 4;
    while (capacity < required) {
        if (capacity > SIZE_MAX / 2) {
            capacity = required;
            break;
        }
        capacity *= 2;
    }
    if (capacity > SIZE_MAX / sizeof(*state->stack))
        return CUDA_THREAD_STATE_OUT_OF_MEMORY;

    uintptr_t *stack = realloc(state->stack, capacity * sizeof(*stack));
    if (!stack)
        return CUDA_THREAD_STATE_OUT_OF_MEMORY;
    state->stack = stack;
    state->stack_capacity = capacity;
    return CUDA_THREAD_STATE_SUCCESS;
}

static struct CudaThreadPtds **
find_ptds_link_locked(struct CudaThreadState *state, uintptr_t token)
{
    struct CudaThreadPtds **link = &state->ptds;
    while (*link && (*link)->context_token != token)
        link = &(*link)->next;
    return link;
}

int
cuda_thread_context_stack_top(uintptr_t *token)
{
    if (!token)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    *token = state && state->stack_size
                 ? state->stack[state->stack_size - 1] : 0;
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_stack_depth(size_t *depth)
{
    if (!depth)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    *depth = state ? state->stack_size : 0;
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_stack_push(uintptr_t token)
{
    if (token == 0)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(true, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;

    if (state->stack_size == SIZE_MAX)
        status = CUDA_THREAD_STATE_OUT_OF_MEMORY;
    else
        status = reserve_stack_locked(state, state->stack_size + 1);
    if (status == CUDA_THREAD_STATE_SUCCESS)
        state->stack[state->stack_size++] = token;
    return unlock_thread_state(status);
}

int
cuda_thread_context_stack_replace_top(uintptr_t token,
                                      uintptr_t *previous,
                                      bool *had_previous)
{
    if (token == 0 || !previous || !had_previous)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(true, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;

    bool had_entry = state->stack_size != 0;
    uintptr_t previous_entry = had_entry
        ? state->stack[state->stack_size - 1] : 0;
    if (!had_entry)
        status = reserve_stack_locked(state, 1);
    if (status == CUDA_THREAD_STATE_SUCCESS) {
        *had_previous = had_entry;
        *previous = previous_entry;
        if (had_entry)
            state->stack[state->stack_size - 1] = token;
        else
            state->stack[state->stack_size++] = token;
    }
    return unlock_thread_state(status);
}

int
cuda_thread_context_stack_pop(uintptr_t *token)
{
    if (!token)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    if (!state || state->stack_size == 0)
        return unlock_thread_state(CUDA_THREAD_STATE_UNKNOWN);
    *token = state->stack[--state->stack_size];
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_stack_pop_if_top(uintptr_t token, bool *popped)
{
    if (token == 0 || !popped)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    *popped = state && state->stack_size != 0 &&
              state->stack[state->stack_size - 1] == token;
    if (*popped)
        state->stack_size--;
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_stack_remove(uintptr_t token)
{
    if (token == 0)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    if (state) {
        size_t write = 0;
        for (size_t read = 0; read < state->stack_size; ++read) {
            uintptr_t entry = state->stack[read];
            if (entry != token)
                state->stack[write++] = entry;
        }
        state->stack_size = write;
        struct CudaThreadPtds **link = find_ptds_link_locked(state, token);
        if (*link) {
            struct CudaThreadPtds *removed = *link;
            *link = removed->next;
            free(removed);
        }
    }
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_stack_references(uintptr_t token, size_t *references)
{
    if (token == 0 || !references ||
        pthread_mutex_lock(&g_thread_state_mutex) != 0)
        return CUDA_THREAD_STATE_UNKNOWN;

    size_t count = 0;
    for (struct CudaThreadState *state = g_thread_states;
         state; state = state->next) {
        for (size_t index = 0; index < state->stack_size; ++index) {
            if (state->stack[index] == token && count != SIZE_MAX)
                count++;
        }
    }
    int status = pthread_mutex_unlock(&g_thread_state_mutex) == 0
                     ? CUDA_THREAD_STATE_SUCCESS
                     : CUDA_THREAD_STATE_UNKNOWN;
    if (status == CUDA_THREAD_STATE_SUCCESS)
        *references = count;
    return status;
}

int
cuda_thread_context_invalidate(uintptr_t token)
{
    if (token == 0 || pthread_mutex_lock(&g_thread_state_mutex) != 0)
        return CUDA_THREAD_STATE_UNKNOWN;
    for (struct CudaThreadState *state = g_thread_states;
         state; state = state->next) {
        size_t write = 0;
        for (size_t read = 0; read < state->stack_size; ++read) {
            uintptr_t entry = state->stack[read];
            if (entry != token)
                state->stack[write++] = entry;
        }
        state->stack_size = write;

        struct CudaThreadPtds **link = find_ptds_link_locked(state, token);
        if (*link) {
            struct CudaThreadPtds *removed = *link;
            *link = removed->next;
            free(removed);
        }
    }
    return pthread_mutex_unlock(&g_thread_state_mutex) == 0
               ? CUDA_THREAD_STATE_SUCCESS
               : CUDA_THREAD_STATE_UNKNOWN;
}

int
cuda_thread_context_ptds_invalidate(uintptr_t token)
{
    if (token == 0 || pthread_mutex_lock(&g_thread_state_mutex) != 0)
        return CUDA_THREAD_STATE_UNKNOWN;
    for (struct CudaThreadState *state = g_thread_states;
         state; state = state->next) {
        struct CudaThreadPtds **link = find_ptds_link_locked(state, token);
        if (*link) {
            struct CudaThreadPtds *removed = *link;
            *link = removed->next;
            free(removed);
        }
    }
    return pthread_mutex_unlock(&g_thread_state_mutex) == 0
               ? CUDA_THREAD_STATE_SUCCESS
               : CUDA_THREAD_STATE_UNKNOWN;
}

int
cuda_thread_context_ptds_ensure(uintptr_t token)
{
    if (token == 0)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(true, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    struct CudaThreadPtds **link = find_ptds_link_locked(state, token);
    if (!*link) {
        *link = calloc(1, sizeof(**link));
        if (!*link)
            status = CUDA_THREAD_STATE_OUT_OF_MEMORY;
        else
            (*link)->context_token = token;
    }
    return unlock_thread_state(status);
}

int
cuda_thread_context_ptds_get(uintptr_t token, uint64_t *serial)
{
    if (token == 0 || !serial)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    struct CudaThreadPtds **link = state
        ? find_ptds_link_locked(state, token) : NULL;
    *serial = link && *link ? (*link)->serial : 0;
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_ptds_get_stream_id(uintptr_t token, uint64_t *stream_id)
{
    if (token == 0 || !stream_id)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(false, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    struct CudaThreadPtds **link = state
        ? find_ptds_link_locked(state, token) : NULL;
    *stream_id = link && *link ? (*link)->stream_id : 0;
    return unlock_thread_state(CUDA_THREAD_STATE_SUCCESS);
}

int
cuda_thread_context_ptds_set_stream_id(uintptr_t token,
                                       uint64_t candidate_stream_id,
                                       uint64_t *stream_id)
{
    if (token == 0 || candidate_stream_id == 0 || !stream_id)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(true, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    struct CudaThreadPtds **link = find_ptds_link_locked(state, token);
    if (!*link) {
        *link = calloc(1, sizeof(**link));
        if (!*link)
            status = CUDA_THREAD_STATE_OUT_OF_MEMORY;
        else
            (*link)->context_token = token;
    }
    if (status == CUDA_THREAD_STATE_SUCCESS) {
        if ((*link)->stream_id == 0)
            (*link)->stream_id = candidate_stream_id;
        *stream_id = (*link)->stream_id;
    }
    return unlock_thread_state(status);
}

int
cuda_thread_context_ptds_record(uintptr_t token,
                                uint64_t dependency,
                                uint64_t *serial)
{
    if (token == 0 || !serial)
        return CUDA_THREAD_STATE_UNKNOWN;
    struct CudaThreadState *state = NULL;
    int status = lock_thread_state(true, &state);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        return status;
    struct CudaThreadPtds **link = find_ptds_link_locked(state, token);
    if (!*link) {
        *link = calloc(1, sizeof(**link));
        if (!*link)
            status = CUDA_THREAD_STATE_OUT_OF_MEMORY;
        else
            (*link)->context_token = token;
    }
    if (status == CUDA_THREAD_STATE_SUCCESS) {
        if ((*link)->serial < dependency)
            (*link)->serial = dependency;
        *serial = (*link)->serial;
    }
    return unlock_thread_state(status);
}

static void
thread_state_destructor(void *opaque)
{
    struct CudaThreadState *state = opaque;
    if (!state)
        return;

    /* If the registry lock cannot be acquired, retain the state in the
     * registry. Leaking this tiny TLS record is safer than freeing it while
     * another thread may scan the registry for live context tokens. */
    if (pthread_mutex_lock(&g_thread_state_mutex) != 0)
        return;
    struct CudaThreadState **link = &g_thread_states;
    while (*link && *link != state)
        link = &(*link)->next;
    if (*link)
        *link = state->next;
    if (pthread_mutex_unlock(&g_thread_state_mutex) != 0)
        fprintf(stderr, "context TLS destructor could not unlock registry mutex\n");

    free(state->stack);
    while (state->ptds) {
        struct CudaThreadPtds *removed = state->ptds;
        state->ptds = removed->next;
        free(removed);
    }
    free(state);
}
