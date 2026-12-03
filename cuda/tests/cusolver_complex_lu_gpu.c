#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include "cusolver_complex_lu_oracle.h"

#include <cuComplex.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(condition, message)                                           \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL %s at line %d: %s\n", label, __LINE__,   \
                    message);                                                  \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define CUDA_CALL(call)                                                        \
    do {                                                                       \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                          \
            fprintf(stderr, "FAIL %s at line %d: %s -> CUDA %d (%s)\n",     \
                    label, __LINE__, #call, (int)status_,                     \
                    cudaGetErrorString(status_));                              \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define SOLVER_CALL(call)                                                      \
    do {                                                                       \
        cusolverStatus_t status_ = (call);                                     \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                              \
            fprintf(stderr, "FAIL %s at line %d: %s -> cuSOLVER %d\n",      \
                    label, __LINE__, #call, (int)status_);                    \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

static size_t complex_width(int fp64)
{
    return fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
}

static cusolverStatus_t query_workspace(int fp64, cusolverDnHandle_t handle,
                                        int n, void *device_a, int lda,
                                        int *lwork)
{
    if (fp64)
        return cusolverDnZgetrf_bufferSize(handle, n, n,
            (cuDoubleComplex *)device_a, lda, lwork);
    return cusolverDnCgetrf_bufferSize(handle, n, n,
        (cuComplex *)device_a, lda, lwork);
}

static cusolverStatus_t call_getrf(int fp64, cusolverDnHandle_t handle,
                                   int n, void *device_a, int lda,
                                   void *device_pivots, int *device_info)
{
    if (fp64)
        return cusolverDnZgetrf(handle, n, n, device_a, lda, NULL,
            (int *)device_pivots, device_info);
    return cusolverDnCgetrf(handle, n, n, device_a, lda, NULL,
        (int *)device_pivots, device_info);
}

static cusolverStatus_t call_getrs(int fp64, cusolverDnHandle_t handle,
                                   cublasOperation_t trans, int n, int nrhs,
                                   const void *device_a, int lda,
                                   const void *device_pivots, void *device_b,
                                   int ldb, int *device_info)
{
    if (fp64)
        return cusolverDnZgetrs(handle, trans, n, nrhs, device_a, lda,
            (const int *)device_pivots, device_b, ldb, device_info);
    return cusolverDnCgetrs(handle, trans, n, nrhs, device_a, lda,
        (const int *)device_pivots, device_b, ldb, device_info);
}

static int run_case(cusolverDnHandle_t handle, int fp64, int trans,
                    int no_pivot, cudaStream_t stream)
{
    const int n = 5, nrhs = 3, lda = 7, ldb = 8;
    const size_t width = complex_width(fp64);
    const size_t a_count = (size_t)lda * n;
    const size_t b_count = (size_t)ldb * nrhs;
    const size_t a_bytes = a_count * width;
    const size_t b_bytes = b_count * width;
    char label[96];
    (void)snprintf(label, sizeof(label), "%sgetrf/getrs trans=%d %s",
                    fp64 ? "Z" : "C", trans,
                    no_pivot ? "no-pivot" : "partial-pivot");

    void *host_a = calloc(a_count, width);
    void *expected_a = calloc(a_count, width);
    void *host_b = calloc(b_count, width);
    void *host_x = calloc(b_count, width);
    void *device_a = NULL;
    void *device_b = NULL;
    int *device_pivots = NULL;
    int *expected_pivots = calloc(n, sizeof(*expected_pivots));
    int *host_pivots = calloc(n, sizeof(*host_pivots));
    int *device_info = NULL;
    int info = 0;
    int lwork = -1;
    int passed = 0;
    if (!host_a || !expected_a || !host_b || !host_x ||
        !expected_pivots || !host_pivots) {
        fprintf(stderr, "FAIL %s host allocation failed\n", label);
        goto cleanup;
    }

    nvk_complex_lu_fill(host_a, fp64, n, n, lda, !no_pivot);
    memcpy(expected_a, host_a, a_bytes);
    if (nvk_complex_lu_factor(expected_a, fp64, n, n, lda,
                              no_pivot ? NULL : expected_pivots,
                              !no_pivot) != 0) {
        fprintf(stderr, "FAIL %s CPU factorization was singular\n", label);
        goto cleanup;
    }
    if (!no_pivot && expected_pivots[0] == 1) {
        fprintf(stderr, "FAIL %s did not exercise partial pivoting\n", label);
        goto cleanup;
    }
    nvk_complex_lu_make_rhs(host_b, fp64, host_a, trans,
                            n, nrhs, lda, ldb);
    nvk_complex_lu_fill_solution(host_x, fp64, n, nrhs, ldb);

    CUDA_CALL(cudaMalloc(&device_a, a_bytes));
    CUDA_CALL(cudaMalloc(&device_b, b_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    if (!no_pivot)
        CUDA_CALL(cudaMalloc((void **)&device_pivots,
                             (size_t)n * sizeof(*device_pivots)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice));
    SOLVER_CALL(query_workspace(fp64, handle, n, device_a, lda, &lwork));
    REQUIRE(lwork == 0, "direct LU kernel must report zero workspace");
    CUDA_CALL(cudaMemset(device_info, 0x7f, sizeof(*device_info)));
    SOLVER_CALL(call_getrf(fp64, handle, n, device_a, lda,
                           device_pivots, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "getrf did not write info=0");
    CUDA_CALL(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    if (!no_pivot)
        CUDA_CALL(cudaMemcpy(host_pivots, device_pivots,
            (size_t)n * sizeof(*host_pivots), cudaMemcpyDeviceToHost));

    const double tolerance = fp64 ? 3e-11 : 9e-5;
    for (size_t i = 0; i < a_count; ++i)
        REQUIRE(nvk_complex_lu_distance(host_a, expected_a, fp64, i) <= tolerance,
                "getrf factors differ from CPU partial-pivot oracle");
    if (!no_pivot)
        REQUIRE(memcmp(host_pivots, expected_pivots,
                       (size_t)n * sizeof(*host_pivots)) == 0,
                "getrf pivot sequence differs from CPU oracle");

    CUDA_CALL(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x7f, sizeof(*device_info)));
    SOLVER_CALL(call_getrs(fp64, handle, (cublasOperation_t)trans,
        n, nrhs, device_a, lda, device_pivots, device_b, ldb, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "getrs did not write info=0");
    CUDA_CALL(cudaMemcpy(host_b, device_b, b_bytes, cudaMemcpyDeviceToHost));
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < n; ++row) {
            const size_t index = (size_t)row + (size_t)rhs * ldb;
            REQUIRE(nvk_complex_lu_distance(host_b, host_x, fp64, index) <= tolerance,
                    "getrs solution differs from known CPU solution");
        }
        for (int row = n; row < ldb; ++row) {
            const size_t index = (size_t)row + (size_t)rhs * ldb;
            REQUIRE(nvk_complex_lu_distance(host_b, host_x, fp64, index) == 0.0,
                    "getrs changed RHS padding");
        }
    }
    printf("PASS %s\n", label);
    passed = 1;

cleanup:
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    free(host_a); free(expected_a); free(host_b); free(host_x);
    free(expected_pivots); free(host_pivots);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cusolverStatus_t status = cusolverDnCreate(&handle);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnCreate -> %d\n", (int)status);
        return 1;
    }
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL stream setup\n");
        if (stream) (void)cudaStreamDestroy(stream);
        (void)cusolverDnDestroy(handle);
        return 1;
    }

    int passed = 1;
    for (int fp64 = 0; fp64 <= 1 && passed; ++fp64) {
        for (int trans = 0; trans <= 2 && passed; ++trans)
            passed = run_case(handle, fp64, trans, 0, stream);
        if (passed)
            passed = run_case(handle, fp64, 0, 1, stream);
    }
    (void)cudaStreamDestroy(stream);
    (void)cusolverDnDestroy(handle);
    return passed ? 0 : 1;
}
