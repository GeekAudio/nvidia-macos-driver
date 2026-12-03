#include <cusolverDn.h>

#include <pthread.h>
#include <stdio.h>

#define THREADS 8
#define ITERATIONS 200

struct worker_state {
    int failed;
};

static void *run_worker(void *opaque)
{
    struct worker_state *state = opaque;
    for (int i = 0; i < ITERATIONS; ++i) {
        cusolverDnParams_t params = NULL;
        syevjInfo_t syevj = NULL;
        gesvdjInfo_t gesvdj = NULL;
        if (cusolverDnCreateParams(&params) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnSetAdvOptions(params, CUSOLVERDN_GETRF,
                                    CUSOLVER_ALG_0) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnDestroyParams(params) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnCreateSyevjInfo(&syevj) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnXsyevjSetTolerance(syevj, 1e-6) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnXsyevjSetMaxSweeps(syevj, 12) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnDestroySyevjInfo(syevj) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnCreateGesvdjInfo(&gesvdj) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnXgesvdjSetTolerance(gesvdj, 1e-6) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnXgesvdjSetMaxSweeps(gesvdj, 12) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnXgesvdjSetSortEig(gesvdj, 1) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnDestroyGesvdjInfo(gesvdj) != CUSOLVER_STATUS_SUCCESS) {
            state->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[THREADS];
    struct worker_state states[THREADS] = {{0}};
    for (int i = 0; i < THREADS; ++i)
        if (pthread_create(&threads[i], NULL, run_worker, &states[i]) != 0)
            return 2;
    for (int i = 0; i < THREADS; ++i)
        if (pthread_join(threads[i], NULL) != 0 || states[i].failed)
            return 3;
    puts("host registry concurrency passed (8 threads, 200 iterations, no CUDA calls)");
    return 0;
}
