#include <cusparse.h>
#include "cusparse_internal.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { THREAD_COUNT = 6, ITERATIONS = 1200 };

typedef struct {
    unsigned int worker;
    int failures;
} WorkerArgs;

static int fail_status(const char *operation, cusparseStatus_t status)
{
    fprintf(stderr, "%s failed with cuSPARSE status %d\n", operation,
            (int)status);
    return 1;
}

static void *run_registry_worker(void *opaque)
{
    WorkerArgs *args = opaque;
    for (unsigned int iteration = 0; iteration < ITERATIONS; ++iteration) {
        int values[2] = {(int)args->worker, (int)iteration};
        cusparseSpMatDescr_t matrix = NULL;
        cusparseStatus_t status = cusparseCreateCsr(
            &matrix, 2, 2, 0, NULL, NULL, values, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        if (status != CUSPARSE_STATUS_SUCCESS || !matrix) {
            args->failures += fail_status("cusparseCreateCsr", status);
            return NULL;
        }

        int64_t rows = 0, columns = 0, nnz = -1;
        status = cusparseSpMatGetSize(matrix, &rows, &columns, &nnz);
        if (status != CUSPARSE_STATUS_SUCCESS || rows != 2 || columns != 2 ||
            nnz != 0) {
            args->failures += fail_status("cusparseSpMatGetSize", status);
            return NULL;
        }

        status = cusparseSpMatSetValues(matrix, values);
        if (status != CUSPARSE_STATUS_SUCCESS) {
            args->failures += fail_status("cusparseSpMatSetValues", status);
            return NULL;
        }
        void *observed = NULL;
        status = cusparseSpMatGetValues(matrix, &observed);
        if (status != CUSPARSE_STATUS_SUCCESS || observed != values) {
            args->failures += fail_status("cusparseSpMatGetValues", status);
            return NULL;
        }

        cusparseMatDescr_t legacy = NULL;
        status = cusparseCreateMatDescr(&legacy);
        if (status != CUSPARSE_STATUS_SUCCESS || !legacy) {
            args->failures += fail_status("cusparseCreateMatDescr", status);
            return NULL;
        }
        status = cusparseSetMatIndexBase(legacy, CUSPARSE_INDEX_BASE_ONE);
        if (status != CUSPARSE_STATUS_SUCCESS ||
            cusparseGetMatIndexBase(legacy) != CUSPARSE_INDEX_BASE_ONE) {
            args->failures += fail_status("legacy descriptor round-trip", status);
            return NULL;
        }
        status = cusparseDestroyMatDescr(legacy);
        if (status != CUSPARSE_STATUS_SUCCESS) {
            args->failures += fail_status("cusparseDestroyMatDescr", status);
            return NULL;
        }

        bsrsv2Info_t bsrsv2_info = NULL;
        status = cusparseCreateBsrsv2Info(&bsrsv2_info);
        if (status != CUSPARSE_STATUS_SUCCESS || !bsrsv2_info) {
            args->failures += fail_status("cusparseCreateBsrsv2Info", status);
            return NULL;
        }
        status = cusparseDestroyBsrsv2Info(bsrsv2_info);
        if (status != CUSPARSE_STATUS_SUCCESS) {
            args->failures += fail_status("cusparseDestroyBsrsv2Info", status);
            return NULL;
        }

        bsrsm2Info_t bsrsm2_info = NULL;
        status = cusparseCreateBsrsm2Info(&bsrsm2_info);
        if (status != CUSPARSE_STATUS_SUCCESS || !bsrsm2_info) {
            args->failures += fail_status("cusparseCreateBsrsm2Info", status);
            return NULL;
        }
        status = cusparseDestroyBsrsm2Info(bsrsm2_info);
        if (status != CUSPARSE_STATUS_SUCCESS) {
            args->failures += fail_status("cusparseDestroyBsrsm2Info", status);
            return NULL;
        }

        status = cusparseDestroySpMat(matrix);
        if (status != CUSPARSE_STATUS_SUCCESS) {
            args->failures += fail_status("cusparseDestroySpMat", status);
            return NULL;
        }
    }
    return NULL;
}

int main(void)
{
    /* An inner public call must safely reacquire the component lock. */
    nvk_cusparse_component_lock();
    cusparseSpMatDescr_t nested = NULL;
    cusparseStatus_t status = cusparseCreateCsr(
        &nested, 1, 1, 0, NULL, NULL, NULL, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    nvk_cusparse_component_unlock();
    if (status != CUSPARSE_STATUS_SUCCESS || !nested)
        return fail_status("recursive component lock", status);
    if (cusparseDestroySpMat(nested) != CUSPARSE_STATUS_SUCCESS)
        return fail_status("nested descriptor cleanup", CUSPARSE_STATUS_INTERNAL_ERROR);

    pthread_t threads[THREAD_COUNT];
    WorkerArgs args[THREAD_COUNT] = {{0}};
    for (unsigned int i = 0; i < THREAD_COUNT; ++i) {
        args[i].worker = i;
        if (pthread_create(&threads[i], NULL, run_registry_worker, &args[i]) != 0) {
            fprintf(stderr, "failed to start cuSPARSE worker %u\n", i);
            return EXIT_FAILURE;
        }
    }
    for (unsigned int i = 0; i < THREAD_COUNT; ++i) {
        if (pthread_join(threads[i], NULL) != 0 || args[i].failures) {
            fprintf(stderr, "cuSPARSE worker %u failed\n", i);
            return EXIT_FAILURE;
        }
    }
    puts("PASS cuSPARSE component lock across API and legacy descriptor registries");
    return EXIT_SUCCESS;
}
