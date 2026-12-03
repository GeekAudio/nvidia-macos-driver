#ifndef CUDA_INIT_COORDINATOR_H
#define CUDA_INIT_COORDINATOR_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Serializes process-wide backend initialization while allowing failed
 * attempts to be retried. Callers that joined one attempt all receive that
 * attempt's result before a later caller can begin a retry. */
typedef struct CudaInitCoordinator {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    bool initialized;
    bool initializing;
    uint64_t generation;
    uint64_t completed_generation;
    int completed_result;
    size_t waiters;
} CudaInitCoordinator;

#define CUDA_INIT_COORDINATOR_INITIALIZER \
    { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, false, false, 0, 0, 0, 0 }

typedef int (*CudaInitCoordinatorCallback)(void *context);

/* The caller holds coordinator->mutex. */
static inline int
cuda_init_coordinator_wait_for_attempt(CudaInitCoordinator *coordinator,
                                       uint64_t generation,
                                       int internal_error)
{
    coordinator->waiters++;
    while (coordinator->completed_generation < generation) {
        if (pthread_cond_wait(&coordinator->condition,
                              &coordinator->mutex) != 0) {
            coordinator->waiters--;
            (void)pthread_cond_broadcast(&coordinator->condition);
            return internal_error;
        }
    }

    int result = coordinator->completed_result;
    coordinator->waiters--;
    if (coordinator->waiters == 0)
        (void)pthread_cond_broadcast(&coordinator->condition);
    return result;
}

static inline int
cuda_init_coordinator_run(CudaInitCoordinator *coordinator,
                          CudaInitCoordinatorCallback initialize,
                          void *context,
                          int internal_error)
{
    if (!coordinator || !initialize)
        return internal_error;
    if (pthread_mutex_lock(&coordinator->mutex) != 0)
        return internal_error;

    for (;;) {
        if (coordinator->initialized) {
            (void)pthread_mutex_unlock(&coordinator->mutex);
            return 0;
        }

        if (coordinator->initializing) {
            uint64_t generation = coordinator->generation;
            int result = cuda_init_coordinator_wait_for_attempt(
                coordinator, generation, internal_error);
            (void)pthread_mutex_unlock(&coordinator->mutex);
            return result;
        }

        /* A failed attempt remains visible to all callers that waited for it.
         * Do not overwrite its result until those waiters have consumed it. */
        if (coordinator->waiters != 0) {
            if (pthread_cond_wait(&coordinator->condition,
                                  &coordinator->mutex) != 0) {
                (void)pthread_mutex_unlock(&coordinator->mutex);
                return internal_error;
            }
            continue;
        }

        coordinator->initializing = true;
        uint64_t generation = ++coordinator->generation;
        if (generation == 0)
            generation = ++coordinator->generation;
        (void)pthread_mutex_unlock(&coordinator->mutex);

        int result = initialize(context);

        if (pthread_mutex_lock(&coordinator->mutex) != 0)
            return internal_error;
        coordinator->completed_result = result;
        coordinator->completed_generation = generation;
        coordinator->initializing = false;
        coordinator->initialized = result == 0;
        (void)pthread_cond_broadcast(&coordinator->condition);
        (void)pthread_mutex_unlock(&coordinator->mutex);
        return result;
    }
}

/* Wait for an in-flight initialization, but never start one. This is used by
 * device enumeration so a query cannot create or mutate Vulkan state. */
static inline int
cuda_init_coordinator_wait_ready(CudaInitCoordinator *coordinator,
                                 int not_initialized,
                                 int internal_error)
{
    if (!coordinator)
        return internal_error;
    if (pthread_mutex_lock(&coordinator->mutex) != 0)
        return internal_error;

    if (coordinator->initialized) {
        (void)pthread_mutex_unlock(&coordinator->mutex);
        return 0;
    }
    if (!coordinator->initializing) {
        (void)pthread_mutex_unlock(&coordinator->mutex);
        return not_initialized;
    }

    uint64_t generation = coordinator->generation;
    int result = cuda_init_coordinator_wait_for_attempt(
        coordinator, generation, internal_error);
    (void)pthread_mutex_unlock(&coordinator->mutex);
    return result;
}

#endif
