#include "cufft.h"
#include "cufftXt.h"
#include "cuda_subset.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

enum { THREAD_COUNT = 6, ITERATIONS = 256 };

typedef struct FakeContext {
    int index;
} FakeContext;

typedef struct ThreadBarrier {
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    unsigned int participants;
    unsigned int arrived;
    unsigned int generation;
} ThreadBarrier;

typedef struct WorkerState {
    int context_index;
    cufftHandle persistent_plan;
    cufftHandle handles[ITERATIONS];
    unsigned int errors;
} WorkerState;

static FakeContext contexts[THREAD_COUNT];
static _Atomic bool context_live[THREAD_COUNT];
static _Thread_local int current_context_index = -1;
static ThreadBarrier start_gate;
static WorkerState states[THREAD_COUNT];
static cufftHandle unique_handles[THREAD_COUNT * ITERATIONS];

static int fail(const char *message)
{
    fprintf(stderr, "FAIL cuFFT host concurrency: %s\n", message);
    return 0;
}

static int check(bool condition, const char *message)
{
    return condition ? 1 : fail(message);
}

static void barrier_init(ThreadBarrier *barrier, unsigned int participants)
{
    pthread_mutex_init(&barrier->mutex, NULL);
    pthread_cond_init(&barrier->changed, NULL);
    barrier->participants = participants;
    barrier->arrived = 0;
    barrier->generation = 0;
}

static void barrier_wait(ThreadBarrier *barrier)
{
    pthread_mutex_lock(&barrier->mutex);
    const unsigned int generation = barrier->generation;
    if (++barrier->arrived == barrier->participants) {
        barrier->arrived = 0;
        ++barrier->generation;
        pthread_cond_broadcast(&barrier->changed);
    } else {
        while (generation == barrier->generation)
            pthread_cond_wait(&barrier->changed, &barrier->mutex);
    }
    pthread_mutex_unlock(&barrier->mutex);
}

static void set_worker_error(WorkerState *state)
{
    ++state->errors;
}

static void *run_worker(void *opaque)
{
    WorkerState *state = opaque;
    current_context_index = state->context_index;

    if (cufftCreate(&state->persistent_plan) != CUFFT_SUCCESS)
        set_worker_error(state);
    barrier_wait(&start_gate);

    const int other_index = (state->context_index + 1) % THREAD_COUNT;
    if (state->persistent_plan == 0 ||
        cufftSetAutoAllocation(state->persistent_plan, 0) != CUFFT_SUCCESS ||
        cufftSetAutoAllocation(states[other_index].persistent_plan, 1) !=
            CUFFT_INVALID_PLAN)
        set_worker_error(state);

    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        cufftHandle handle = 0;
        if (cufftCreate(&handle) != CUFFT_SUCCESS || handle == 0) {
            set_worker_error(state);
            continue;
        }
        state->handles[iteration] = handle;
        if (cufftSetAutoAllocation(handle, iteration & 1) != CUFFT_SUCCESS)
            set_worker_error(state);
        size_t work_size = 0;
        if (cufftGetSize(handle, &work_size) != CUFFT_INVALID_PLAN)
            set_worker_error(state);
        if (cufftDestroy(handle) != CUFFT_SUCCESS)
            set_worker_error(state);
        unique_handles[(size_t)state->context_index * ITERATIONS +
                       (size_t)iteration] = handle;
    }

    barrier_wait(&start_gate);
    if (state->context_index == 0) {
        atomic_store(&context_live[1], false);
        cufftHandle probe = 0;
        if (cufftCreate(&probe) != CUFFT_SUCCESS || probe == 0) {
            set_worker_error(state);
        } else {
            if (cufftSetAutoAllocation(state->persistent_plan, 1) !=
                    CUFFT_SUCCESS ||
                cufftSetAutoAllocation(states[1].persistent_plan, 1) !=
                    CUFFT_INVALID_PLAN)
                set_worker_error(state);
            if (cufftDestroy(probe) != CUFFT_SUCCESS)
                set_worker_error(state);
        }
    }
    return NULL;
}

CUresult cuCtxGetCurrent(CUcontext *context)
{
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    if (current_context_index < 0 || current_context_index >= THREAD_COUNT) {
        *context = NULL;
        return CUDA_SUCCESS;
    }
    if (!atomic_load(&context_live[current_context_index]))
        return CUDA_ERROR_INVALID_CONTEXT;
    *context = (CUcontext)&contexts[current_context_index];
    return CUDA_SUCCESS;
}

CUresult cuCtxGetId(CUcontext context, unsigned long long *context_id)
{
    if (!context || !context_id)
        return CUDA_ERROR_INVALID_VALUE;
    for (int index = 0; index < THREAD_COUNT; ++index) {
        if (context != (CUcontext)&contexts[index])
            continue;
        if (!atomic_load(&context_live[index]))
            return CUDA_ERROR_INVALID_CONTEXT;
        *context_id = 1000u + (unsigned long long)index;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_CONTEXT;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal)
{
    if (!device || ordinal != 0)
        return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *value, CUdevice_attribute attribute,
                              CUdevice device)
{
    if (!value || device != 0 ||
        attribute != CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)
        return CUDA_ERROR_INVALID_VALUE;
    *value = 4096;
    return CUDA_SUCCESS;
}

cudaError_t CUDARTAPI cudaGetDevice(int *device)
{
    if (!device)
        return cudaErrorInvalidValue;
    if (current_context_index < 0 || current_context_index >= THREAD_COUNT ||
        !atomic_load(&context_live[current_context_index]))
        return cudaErrorDeviceUninitialized;
    *device = 0;
    return cudaSuccess;
}

static int test_public_paths(void)
{
    current_context_index = 0;
    int passed = 1;
    int dimension = 1;
    size_t work_size = 0;
    const cufftHandle unknown = 0x7ffffffe;
    long long int xt_dimension = 1;

    passed &= check(cufftPlan1d(NULL, 8, CUFFT_C2C, 1) == CUFFT_INVALID_VALUE,
                    "Plan1d wrapper");
    passed &= check(cufftCreate(NULL) == CUFFT_INVALID_VALUE,
                    "Create wrapper");
    passed &= check(cufftPlan2d(NULL, 4, 4, CUFFT_C2C) == CUFFT_INVALID_VALUE,
                    "Plan2d wrapper");
    passed &= check(cufftPlanMany(NULL, 1, &dimension, NULL, 1, 1, NULL,
                                  1, 1, CUFFT_C2C, 1) == CUFFT_INVALID_VALUE,
                    "PlanMany wrapper");
    passed &= check(cufftMakePlanMany(unknown, 1, &dimension, NULL, 1, 1,
                                      NULL, 1, 1, CUFFT_C2C, 1,
                                      &work_size) == CUFFT_INVALID_PLAN,
                    "MakePlanMany wrapper");
    passed &= check(cufftXtMakePlanMany(
                        unknown, 1, &xt_dimension, NULL, 1, 1, CUDA_C_32F,
                        NULL, 1, 1, CUDA_C_32F, 1, &work_size,
                        CUDA_C_32F) == CUFFT_INVALID_PLAN,
                    "XtMakePlanMany wrapper and nested plan forwarding");
    passed &= check(cufftXtExec(unknown, NULL, NULL, CUFFT_FORWARD) ==
                        CUFFT_INVALID_PLAN,
                    "XtExec wrapper");
    passed &= check(cufftSetAutoAllocation(unknown, 1) == CUFFT_INVALID_PLAN,
                    "SetAutoAllocation wrapper");
    passed &= check(cufftSetWorkArea(unknown, NULL) == CUFFT_INVALID_PLAN,
                    "SetWorkArea wrapper");
    passed &= check(cufftGetSize(unknown, &work_size) == CUFFT_INVALID_PLAN,
                    "GetSize wrapper");
    passed &= check(cufftSetStream(unknown, NULL) == CUFFT_INVALID_PLAN,
                    "SetStream wrapper");
    passed &= check(cufftExecC2C(unknown, NULL, NULL, CUFFT_FORWARD) ==
                        CUFFT_INVALID_PLAN,
                    "ExecC2C wrapper");
    passed &= check(cufftExecZ2Z(unknown, NULL, NULL, CUFFT_FORWARD) ==
                        CUFFT_INVALID_PLAN,
                    "ExecZ2Z wrapper");
    passed &= check(cufftExecR2C(unknown, NULL, NULL) == CUFFT_INVALID_PLAN,
                    "ExecR2C wrapper");
    passed &= check(cufftExecD2Z(unknown, NULL, NULL) == CUFFT_INVALID_PLAN,
                    "ExecD2Z wrapper");
    passed &= check(cufftExecC2R(unknown, NULL, NULL) == CUFFT_INVALID_PLAN,
                    "ExecC2R wrapper");
    passed &= check(cufftExecZ2D(unknown, NULL, NULL) == CUFFT_INVALID_PLAN,
                    "ExecZ2D wrapper");
    passed &= check(cufftDestroy(unknown) == CUFFT_INVALID_PLAN,
                    "Destroy wrapper");
    return passed;
}

static int compare_handles(const void *left, const void *right)
{
    const cufftHandle a = *(const cufftHandle *)left;
    const cufftHandle b = *(const cufftHandle *)right;
    return (a > b) - (a < b);
}

int main(void)
{
    contexts[0].index = 0;
    atomic_store(&context_live[0], true);
    int passed = test_public_paths();
    pthread_t threads[THREAD_COUNT];
    barrier_init(&start_gate, THREAD_COUNT);
    for (int index = 0; index < THREAD_COUNT; ++index) {
        contexts[index].index = index;
        atomic_store(&context_live[index], true);
        states[index].context_index = index;
        if (pthread_create(&threads[index], NULL, run_worker,
                           &states[index]) != 0) {
            fail("could not start host worker");
            return 1;
        }
    }
    for (int index = 0; index < THREAD_COUNT; ++index) {
        if (pthread_join(threads[index], NULL) != 0) {
            fail("could not join host worker");
            return 1;
        }
        passed &= check(states[index].errors == 0,
                        "concurrent create/query/destroy and context checks");
    }

    for (int index = 2; index < THREAD_COUNT; ++index) {
        current_context_index = index;
        passed &= check(cufftSetAutoAllocation(states[index].persistent_plan,
                                               0) == CUFFT_SUCCESS,
                        "live context plan survives other thread context changes");
        passed &= check(cufftDestroy(states[index].persistent_plan) ==
                            CUFFT_SUCCESS,
                        "destroy live context plan on its current context");
    }
    current_context_index = 0;
    passed &= check(cufftSetAutoAllocation(states[1].persistent_plan, 1) ==
                        CUFFT_INVALID_PLAN,
                    "destroyed context plan was removed from the registry");
    passed &= check(cufftSetAutoAllocation(states[0].persistent_plan, 0) ==
                        CUFFT_SUCCESS &&
                    cufftDestroy(states[0].persistent_plan) == CUFFT_SUCCESS,
                    "current context plan survives stale-plan pruning");

    qsort(unique_handles, THREAD_COUNT * ITERATIONS, sizeof(unique_handles[0]),
          compare_handles);
    for (size_t index = 1; index < THREAD_COUNT * ITERATIONS; ++index)
        passed &= check(unique_handles[index - 1] != unique_handles[index],
                        "concurrent plan handle allocation remains unique");

    pthread_cond_destroy(&start_gate.changed);
    pthread_mutex_destroy(&start_gate.mutex);
    if (!passed)
        return 1;
    puts("PASS cuFFT public-entry locks, multithread plan registry and context lifetime (host-only)");
    return 0;
}
