#include "init_coordinator.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define TEST_THREADS 8
#define INTERNAL_ERROR (-99)
#define NOT_INITIALIZED (-1)
#define INIT_FAILURE (-17)

struct InitPlan {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    int calls;
    int results[2];
    int entered;
    int released;
};

struct StartGate {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    int target;
    int arrived;
    int released;
};

struct Caller {
    CudaInitCoordinator *coordinator;
    struct InitPlan *plan;
    struct StartGate *start;
    int wait_only;
    int result;
};

static int
fake_initialize(void *opaque)
{
    struct InitPlan *plan = opaque;
    pthread_mutex_lock(&plan->mutex);
    int call = plan->calls++;
    plan->entered = 1;
    pthread_cond_broadcast(&plan->condition);
    while (!plan->released)
        pthread_cond_wait(&plan->condition, &plan->mutex);
    int result = call < 2 ? plan->results[call] : INTERNAL_ERROR;
    pthread_mutex_unlock(&plan->mutex);
    return result;
}

static void
start_gate_wait(struct StartGate *gate)
{
    pthread_mutex_lock(&gate->mutex);
    gate->arrived++;
    pthread_cond_broadcast(&gate->condition);
    while (!gate->released)
        pthread_cond_wait(&gate->condition, &gate->mutex);
    pthread_mutex_unlock(&gate->mutex);
}

static void *
caller_main(void *opaque)
{
    struct Caller *caller = opaque;
    if (caller->start)
        start_gate_wait(caller->start);
    if (caller->wait_only) {
        caller->result = cuda_init_coordinator_wait_ready(
            caller->coordinator, NOT_INITIALIZED, INTERNAL_ERROR);
    } else {
        caller->result = cuda_init_coordinator_run(
            caller->coordinator, fake_initialize, caller->plan,
            INTERNAL_ERROR);
    }
    return NULL;
}

static int
wait_for_call(struct InitPlan *plan)
{
    pthread_mutex_lock(&plan->mutex);
    while (!plan->entered)
        pthread_cond_wait(&plan->condition, &plan->mutex);
    pthread_mutex_unlock(&plan->mutex);
    return 1;
}

static int
wait_for_waiters(CudaInitCoordinator *coordinator, size_t expected)
{
    const struct timespec pause = {.tv_sec = 0, .tv_nsec = 1000000};
    for (int attempt = 0; attempt < 5000; ++attempt) {
        pthread_mutex_lock(&coordinator->mutex);
        size_t waiters = coordinator->waiters;
        pthread_mutex_unlock(&coordinator->mutex);
        if (waiters == expected)
            return 1;
        nanosleep(&pause, NULL);
    }
    return 0;
}

static void
release_plan(struct InitPlan *plan)
{
    pthread_mutex_lock(&plan->mutex);
    plan->released = 1;
    pthread_cond_broadcast(&plan->condition);
    pthread_mutex_unlock(&plan->mutex);
}

static int
run_success_cohort(void)
{
    CudaInitCoordinator coordinator = CUDA_INIT_COORDINATOR_INITIALIZER;
    struct InitPlan plan = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .condition = PTHREAD_COND_INITIALIZER,
        .results = {0, 0},
    };
    struct StartGate start = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .condition = PTHREAD_COND_INITIALIZER,
        .target = TEST_THREADS,
    };
    pthread_t threads[TEST_THREADS];
    struct Caller callers[TEST_THREADS];

    if (cuda_init_coordinator_wait_ready(&coordinator, NOT_INITIALIZED,
                                         INTERNAL_ERROR) != NOT_INITIALIZED) {
        fprintf(stderr, "query before initialization did not return NOT_INITIALIZED\n");
        return 0;
    }

    for (int index = 0; index < TEST_THREADS; ++index) {
        callers[index] = (struct Caller) {
            .coordinator = &coordinator,
            .plan = &plan,
            .start = &start,
        };
        if (pthread_create(&threads[index], NULL, caller_main,
                           &callers[index]) != 0)
            return 0;
    }

    pthread_mutex_lock(&start.mutex);
    while (start.arrived != TEST_THREADS)
        pthread_cond_wait(&start.condition, &start.mutex);
    start.released = 1;
    pthread_cond_broadcast(&start.condition);
    pthread_mutex_unlock(&start.mutex);

    wait_for_call(&plan);
    if (!wait_for_waiters(&coordinator, TEST_THREADS - 1)) {
        fprintf(stderr, "concurrent cuInit callers did not join one attempt\n");
        release_plan(&plan);
        return 0;
    }
    release_plan(&plan);

    int passed = 1;
    for (int index = 0; index < TEST_THREADS; ++index) {
        pthread_join(threads[index], NULL);
        if (callers[index].result != 0) {
            fprintf(stderr, "successful init caller %d got %d\n", index,
                    callers[index].result);
            passed = 0;
        }
    }
    pthread_mutex_lock(&plan.mutex);
    int calls = plan.calls;
    pthread_mutex_unlock(&plan.mutex);
    if (calls != 1 ||
        cuda_init_coordinator_wait_ready(&coordinator, NOT_INITIALIZED,
                                         INTERNAL_ERROR) != 0) {
        fprintf(stderr, "successful initialization was not published exactly once\n");
        passed = 0;
    }
    return passed;
}

static int
run_failure_and_retry(void)
{
    CudaInitCoordinator coordinator = CUDA_INIT_COORDINATOR_INITIALIZER;
    struct InitPlan plan = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .condition = PTHREAD_COND_INITIALIZER,
        .results = {INIT_FAILURE, 0},
    };
    struct Caller initializer = {
        .coordinator = &coordinator,
        .plan = &plan,
    };
    pthread_t initializer_thread;
    if (pthread_create(&initializer_thread, NULL, caller_main, &initializer) != 0)
        return 0;
    wait_for_call(&plan);

    struct StartGate start = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .condition = PTHREAD_COND_INITIALIZER,
        .target = TEST_THREADS - 1,
    };
    pthread_t wait_threads[TEST_THREADS - 1];
    struct Caller waiters[TEST_THREADS - 1];
    for (int index = 0; index < TEST_THREADS - 1; ++index) {
        waiters[index] = (struct Caller) {
            .coordinator = &coordinator,
            .plan = &plan,
            .start = &start,
            .wait_only = index % 2,
        };
        if (pthread_create(&wait_threads[index], NULL, caller_main,
                           &waiters[index]) != 0)
            return 0;
    }

    pthread_mutex_lock(&start.mutex);
    while (start.arrived != start.target)
        pthread_cond_wait(&start.condition, &start.mutex);
    start.released = 1;
    pthread_cond_broadcast(&start.condition);
    pthread_mutex_unlock(&start.mutex);

    if (!wait_for_waiters(&coordinator, TEST_THREADS - 1)) {
        fprintf(stderr, "initialization waiters did not join the failed attempt\n");
        release_plan(&plan);
        return 0;
    }
    release_plan(&plan);

    pthread_join(initializer_thread, NULL);
    int passed = initializer.result == INIT_FAILURE;
    if (!passed)
        fprintf(stderr, "initializer got %d instead of failure %d\n",
                initializer.result, INIT_FAILURE);
    for (int index = 0; index < TEST_THREADS - 1; ++index) {
        pthread_join(wait_threads[index], NULL);
        if (waiters[index].result != INIT_FAILURE) {
            fprintf(stderr, "failed attempt waiter %d got %d instead of %d\n",
                    index, waiters[index].result, INIT_FAILURE);
            passed = 0;
        }
    }

    if (cuda_init_coordinator_run(&coordinator, fake_initialize, &plan,
                                  INTERNAL_ERROR) != 0 ||
        cuda_init_coordinator_wait_ready(&coordinator, NOT_INITIALIZED,
                                         INTERNAL_ERROR) != 0) {
        fprintf(stderr, "a later cuInit retry did not publish success\n");
        passed = 0;
    }
    pthread_mutex_lock(&plan.mutex);
    int calls = plan.calls;
    pthread_mutex_unlock(&plan.mutex);
    if (calls != 2) {
        fprintf(stderr, "expected one failed attempt and one retry, got %d calls\n",
                calls);
        passed = 0;
    }
    return passed;
}

int
main(void)
{
    if (!run_success_cohort() || !run_failure_and_retry())
        return 1;
    puts("host init coordinator passed: concurrent success, error propagation, retry");
    return 0;
}
