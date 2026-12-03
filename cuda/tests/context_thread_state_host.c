#include "context_thread_state.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define TOKEN_PRIMARY ((uintptr_t)0x10000u)
#define TOKEN_EXPLICIT ((uintptr_t)0x10001u)
#define TOKEN_RETIRED ((uintptr_t)0x10002u)
#define THREAD_COUNT 2

struct Gate {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    int arrived;
    int released;
};

struct Worker {
    struct Gate *gate;
    int index;
    int result;
};

static void
signal_and_wait(struct Gate *gate)
{
    pthread_mutex_lock(&gate->mutex);
    gate->arrived++;
    pthread_cond_broadcast(&gate->condition);
    while (!gate->released)
        pthread_cond_wait(&gate->condition, &gate->mutex);
    pthread_mutex_unlock(&gate->mutex);
}

static void *
worker_main(void *opaque)
{
    struct Worker *worker = opaque;
    uint64_t serial = 0;
    int status = cuda_thread_context_stack_push(TOKEN_PRIMARY);
    if (status == CUDA_THREAD_STATE_SUCCESS)
        status = cuda_thread_context_ptds_record(
            TOKEN_PRIMARY, (uint64_t)(worker->index + 11), &serial);
    if (worker->index == 0 && status == CUDA_THREAD_STATE_SUCCESS)
        status = cuda_thread_context_stack_push(TOKEN_EXPLICIT);
    if (status != CUDA_THREAD_STATE_SUCCESS)
        worker->result = status;

    signal_and_wait(worker->gate);

    uintptr_t top = 0;
    uint64_t ptds_serial = UINT64_MAX;
    if (cuda_thread_context_stack_top(&top) != CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_ptds_get(TOKEN_PRIMARY, &ptds_serial) !=
            CUDA_THREAD_STATE_SUCCESS) {
        worker->result = CUDA_THREAD_STATE_UNKNOWN;
    } else if (worker->index == 0) {
        if (top != TOKEN_EXPLICIT || ptds_serial != 0)
            worker->result = CUDA_THREAD_STATE_UNKNOWN;
        uintptr_t popped = 0;
        if (cuda_thread_context_stack_pop(&popped) !=
                CUDA_THREAD_STATE_SUCCESS ||
            popped != TOKEN_EXPLICIT)
            worker->result = CUDA_THREAD_STATE_UNKNOWN;
    } else if (top != 0 || ptds_serial != 0) {
        worker->result = CUDA_THREAD_STATE_UNKNOWN;
    }
    return NULL;
}

static void *
exit_with_current_context(void *opaque)
{
    (void)opaque;
    return (void *)(intptr_t)cuda_thread_context_stack_push(TOKEN_RETIRED);
}

static int
stack_references(uintptr_t token, size_t expected)
{
    size_t references = SIZE_MAX;
    return cuda_thread_context_stack_references(token, &references) ==
               CUDA_THREAD_STATE_SUCCESS &&
           references == expected;
}

static int
test_thread_local_stacks_and_ptds(void)
{
    struct Gate gate = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .condition = PTHREAD_COND_INITIALIZER,
    };
    pthread_t threads[THREAD_COUNT];
    struct Worker workers[THREAD_COUNT];

    for (int index = 0; index < THREAD_COUNT; ++index) {
        workers[index] = (struct Worker) {.gate = &gate, .index = index};
        if (pthread_create(&threads[index], NULL, worker_main,
                           &workers[index]) != 0)
            return 0;
    }
    pthread_mutex_lock(&gate.mutex);
    while (gate.arrived != THREAD_COUNT)
        pthread_cond_wait(&gate.condition, &gate.mutex);
    pthread_mutex_unlock(&gate.mutex);

    if (!stack_references(TOKEN_PRIMARY, THREAD_COUNT) ||
        !stack_references(TOKEN_EXPLICIT, 1)) {
        fprintf(stderr, "cross-thread stack reference counts are incorrect\n");
        return 0;
    }

    /* Invalidation removes the context token and PTDS state from every
     * thread while preserving unrelated nested entries. */
    if (cuda_thread_context_invalidate(TOKEN_PRIMARY) !=
            CUDA_THREAD_STATE_SUCCESS ||
        !stack_references(TOKEN_PRIMARY, 0)) {
        fprintf(stderr, "invalidated context retained current-stack references\n");
        return 0;
    }

    pthread_mutex_lock(&gate.mutex);
    gate.released = 1;
    pthread_cond_broadcast(&gate.condition);
    pthread_mutex_unlock(&gate.mutex);

    for (int index = 0; index < THREAD_COUNT; ++index) {
        pthread_join(threads[index], NULL);
        if (workers[index].result != CUDA_THREAD_STATE_SUCCESS) {
            fprintf(stderr, "worker %d found cross-thread state corruption\n",
                    index);
            return 0;
        }
    }
    if (!stack_references(TOKEN_EXPLICIT, 0)) {
        fprintf(stderr, "thread exit did not release its nested context token\n");
        return 0;
    }

    uintptr_t token = 0;
    bool had_previous = false;
    uintptr_t previous = 0;
    uint64_t serial = UINT64_MAX;
    if (cuda_thread_context_stack_top(&token) != CUDA_THREAD_STATE_SUCCESS ||
        token != 0 ||
        cuda_thread_context_ptds_get(TOKEN_PRIMARY, &serial) !=
            CUDA_THREAD_STATE_SUCCESS || serial != 0 ||
        cuda_thread_context_stack_push(TOKEN_PRIMARY) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_replace_top(TOKEN_EXPLICIT, &previous,
                                              &had_previous) !=
            CUDA_THREAD_STATE_SUCCESS ||
        !had_previous || previous != TOKEN_PRIMARY ||
        cuda_thread_context_stack_top(&token) != CUDA_THREAD_STATE_SUCCESS ||
        token != TOKEN_EXPLICIT ||
        cuda_thread_context_stack_pop(&token) != CUDA_THREAD_STATE_SUCCESS ||
        token != TOKEN_EXPLICIT ||
        !stack_references(TOKEN_PRIMARY, 0)) {
        fprintf(stderr, "context stack replace/pop behavior is incorrect\n");
        return 0;
    }
    return 1;
}

static int
test_thread_exit_releases_reference(void)
{
    pthread_t thread;
    void *result = NULL;
    if (pthread_create(&thread, NULL, exit_with_current_context, NULL) != 0 ||
        pthread_join(thread, &result) != 0 ||
        (intptr_t)result != CUDA_THREAD_STATE_SUCCESS) {
        fprintf(stderr, "could not run thread-exit stack destructor probe\n");
        return 0;
    }
    if (!stack_references(TOKEN_RETIRED, 0)) {
        fprintf(stderr, "pthread TLS destructor leaked a context reference\n");
        return 0;
    }
    return 1;
}

static void *
explicit_destroy_worker(void *opaque)
{
    struct Gate *gate = opaque;
    uint64_t serial = 0;
    if (cuda_thread_context_stack_push(TOKEN_PRIMARY) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_push(TOKEN_EXPLICIT) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_ptds_record(TOKEN_EXPLICIT, 73, &serial) !=
            CUDA_THREAD_STATE_SUCCESS) {
        signal_and_wait(gate);
        return (void *)(intptr_t)CUDA_THREAD_STATE_UNKNOWN;
    }

    signal_and_wait(gate);

    uintptr_t top = 0;
    uint64_t ptds_serial = UINT64_MAX;
    uintptr_t popped = 0;
    if (cuda_thread_context_stack_top(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_EXPLICIT ||
        cuda_thread_context_ptds_get(TOKEN_EXPLICIT, &ptds_serial) !=
            CUDA_THREAD_STATE_SUCCESS || ptds_serial != 0 ||
        cuda_thread_context_stack_pop(&popped) != CUDA_THREAD_STATE_SUCCESS ||
        popped != TOKEN_EXPLICIT ||
        cuda_thread_context_stack_top(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_PRIMARY) {
        return (void *)(intptr_t)CUDA_THREAD_STATE_UNKNOWN;
    }
    return (void *)(intptr_t)CUDA_THREAD_STATE_SUCCESS;
}

static int
test_explicit_destroy_preserves_remote_binding(void)
{
    struct Gate gate = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .condition = PTHREAD_COND_INITIALIZER,
    };
    pthread_t worker;
    void *worker_result = NULL;
    uint64_t serial = 0;
    if (cuda_thread_context_stack_push(TOKEN_PRIMARY) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_push(TOKEN_EXPLICIT) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_ptds_record(TOKEN_EXPLICIT, 29, &serial) !=
            CUDA_THREAD_STATE_SUCCESS ||
        pthread_create(&worker, NULL, explicit_destroy_worker, &gate) != 0) {
        fprintf(stderr, "could not start explicit-context destroy probe\n");
        return 0;
    }

    pthread_mutex_lock(&gate.mutex);
    while (gate.arrived != 1)
        pthread_cond_wait(&gate.condition, &gate.mutex);
    pthread_mutex_unlock(&gate.mutex);

    bool popped = false;
    uintptr_t top = 0;
    uint64_t ptds_serial = UINT64_MAX;
    if (!stack_references(TOKEN_EXPLICIT, 2) ||
        cuda_thread_context_ptds_invalidate(TOKEN_EXPLICIT) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_pop_if_top(TOKEN_EXPLICIT, &popped) !=
            CUDA_THREAD_STATE_SUCCESS || !popped ||
        cuda_thread_context_stack_top(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_PRIMARY ||
        cuda_thread_context_ptds_get(TOKEN_EXPLICIT, &ptds_serial) !=
            CUDA_THREAD_STATE_SUCCESS || ptds_serial != 0 ||
        !stack_references(TOKEN_EXPLICIT, 1)) {
        fprintf(stderr,
                "explicit destruction did not preserve the remote TLS token\n");
        pthread_mutex_lock(&gate.mutex);
        gate.released = 1;
        pthread_cond_broadcast(&gate.condition);
        pthread_mutex_unlock(&gate.mutex);
        pthread_join(worker, NULL);
        return 0;
    }

    pthread_mutex_lock(&gate.mutex);
    gate.released = 1;
    pthread_cond_broadcast(&gate.condition);
    pthread_mutex_unlock(&gate.mutex);
    if (pthread_join(worker, &worker_result) != 0 ||
        (intptr_t)worker_result != CUDA_THREAD_STATE_SUCCESS ||
        !stack_references(TOKEN_EXPLICIT, 0) ||
        cuda_thread_context_stack_pop(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_PRIMARY) {
        fprintf(stderr,
                "remote stale-token cleanup or caller fallback failed\n");
        return 0;
    }

    /* Destroying a context pops only its current stack entry. If the same
     * context was pushed more than once, the remaining token stays stale. */
    if (cuda_thread_context_stack_push(TOKEN_PRIMARY) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_push(TOKEN_EXPLICIT) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_push(TOKEN_EXPLICIT) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_ptds_invalidate(TOKEN_EXPLICIT) !=
            CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_stack_pop_if_top(TOKEN_EXPLICIT, &popped) !=
            CUDA_THREAD_STATE_SUCCESS || !popped ||
        cuda_thread_context_stack_top(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_EXPLICIT ||
        cuda_thread_context_stack_pop(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_EXPLICIT ||
        cuda_thread_context_stack_top(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_PRIMARY ||
        cuda_thread_context_stack_pop(&top) != CUDA_THREAD_STATE_SUCCESS ||
        top != TOKEN_PRIMARY) {
        fprintf(stderr,
                "context destroy removed more than one caller stack entry\n");
        return 0;
    }
    return 1;
}

int
main(void)
{
    if (!test_thread_local_stacks_and_ptds() ||
        !test_explicit_destroy_preserves_remote_binding() ||
        !test_thread_exit_releases_reference())
        return 1;
    puts("host context TLS passed: isolated stacks/PTDS, reset invalidation, "
         "destroyed-token retention, caller pop/fallback, exit cleanup");
    return 0;
}
