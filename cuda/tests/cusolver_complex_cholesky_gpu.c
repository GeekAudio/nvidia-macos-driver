#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include "cusolver_complex_cholesky_oracle.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CALL(call)                                                       \
    do {                                                                      \
        cudaError_t status_ = (call);                                         \
        if (status_ != cudaSuccess) {                                         \
            fprintf(stderr, "FAIL %s:%d: %s -> CUDA %d (%s)\n",            \
                    __FILE__, __LINE__, #call, (int)status_,                  \
                    cudaGetErrorString(status_));                             \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define SOLVER_CALL(call)                                                     \
    do {                                                                      \
        cusolverStatus_t status_ = (call);                                    \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                             \
            fprintf(stderr, "FAIL %s:%d: %s -> cuSOLVER %d\n",             \
                    __FILE__, __LINE__, #call, (int)status_);                 \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

static cusolverStatus_t call_buffer_size(cusolverDnHandle_t handle, int fp64,
                                         cublasFillMode_t uplo, int n,
                                         void *a, int lda, int *lwork)
{
    return fp64
        ? cusolverDnZpotrf_bufferSize(handle, uplo, n,
              (cuDoubleComplex *)a, lda, lwork)
        : cusolverDnCpotrf_bufferSize(handle, uplo, n,
              (cuComplex *)a, lda, lwork);
}

static cusolverStatus_t call_potrf(cusolverDnHandle_t handle, int fp64,
                                   cublasFillMode_t uplo, int n, void *a,
                                   int lda, void *workspace, int lwork,
                                   int *info)
{
    return fp64
        ? cusolverDnZpotrf(handle, uplo, n, (cuDoubleComplex *)a, lda,
              (cuDoubleComplex *)workspace, lwork, info)
        : cusolverDnCpotrf(handle, uplo, n, (cuComplex *)a, lda,
              (cuComplex *)workspace, lwork, info);
}

static cusolverStatus_t call_potrs(cusolverDnHandle_t handle, int fp64,
                                   cublasFillMode_t uplo, int n, int nrhs,
                                   const void *a, int lda, void *b, int ldb,
                                   int *info)
{
    return fp64
        ? cusolverDnZpotrs(handle, uplo, n, nrhs,
              (const cuDoubleComplex *)a, lda, (cuDoubleComplex *)b, ldb,
              info)
        : cusolverDnCpotrs(handle, uplo, n, nrhs,
              (const cuComplex *)a, lda, (cuComplex *)b, ldb, info);
}

static cusolverStatus_t call_potrf_batched(
    cusolverDnHandle_t handle, int fp64, cublasFillMode_t uplo, int n,
    void *a_array, int lda, int *info_array, int batch_size)
{
    return fp64
        ? cusolverDnZpotrfBatched(handle, uplo, n,
              (cuDoubleComplex **)a_array, lda, info_array, batch_size)
        : cusolverDnCpotrfBatched(handle, uplo, n,
              (cuComplex **)a_array, lda, info_array, batch_size);
}

static cusolverStatus_t call_potrs_batched(
    cusolverDnHandle_t handle, int fp64, cublasFillMode_t uplo, int n,
    int nrhs, void *a_array, int lda, void *b_array, int ldb, int *info,
    int batch_size)
{
    return fp64
        ? cusolverDnZpotrsBatched(handle, uplo, n, nrhs,
              (cuDoubleComplex **)a_array, lda,
              (cuDoubleComplex **)b_array, ldb, info, batch_size)
        : cusolverDnCpotrsBatched(handle, uplo, n, nrhs,
              (cuComplex **)a_array, lda, (cuComplex **)b_array, ldb,
              info, batch_size);
}

static int check_factor(const void *matrix, int fp64, int batch, int upper)
{
    const int n = NVK_COMPLEX_CHOLESKY_N;
    const int lda = NVK_COMPLEX_CHOLESKY_LDA;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            const nvk_complex_oracle_value actual =
                nvk_complex_cholesky_load(
                    matrix, fp64, (size_t)column * lda + row);
            if (row >= n) {
                if (!nvk_complex_cholesky_close(actual,
                        (nvk_complex_oracle_value){-27182.625, 19.5}, fp64))
                    return 0;
            } else if ((!upper && row >= column) ||
                       (upper && row <= column)) {
                const int factor_row = upper ? column : row;
                const int factor_column = upper ? row : column;
                nvk_complex_oracle_value expected =
                    nvk_complex_cholesky_factor_value(
                        batch, factor_row, factor_column);
                if (upper)
                    expected.y = -expected.y;
                if (!nvk_complex_cholesky_close(actual, expected, fp64))
                    return 0;
            } else if (!nvk_complex_cholesky_close(actual,
                    (nvk_complex_oracle_value){31415.125, -7.25}, fp64)) {
                return 0;
            }
        }
    }
    return 1;
}

static int check_solution(const void *rhs, int fp64, int batch, int nrhs)
{
    const int n = NVK_COMPLEX_CHOLESKY_N;
    const int ldb = NVK_COMPLEX_CHOLESKY_LDB;
    for (int column = 0; column < nrhs; ++column) {
        for (int row = 0; row < n; ++row) {
            const nvk_complex_oracle_value actual =
                nvk_complex_cholesky_load(
                    rhs, fp64, (size_t)column * ldb + row);
            const nvk_complex_oracle_value expected =
                nvk_complex_cholesky_solution_value(batch, row, column);
            if (!nvk_complex_cholesky_close(actual, expected, fp64))
                return 0;
        }
        for (int row = n; row < ldb; ++row) {
            const nvk_complex_oracle_value actual =
                nvk_complex_cholesky_load(
                    rhs, fp64, (size_t)column * ldb + row);
            if (!nvk_complex_cholesky_close(actual,
                    (nvk_complex_oracle_value){9182.375, -11.25}, fp64))
                return 0;
        }
    }
    return 1;
}

static int run_scalar_case(int fp64, int upper, int generic)
{
    const char *label = fp64 ? (upper ? "Z/upper" : "Z/lower")
                             : (upper ? "C/upper" : "C/lower");
    const int n = NVK_COMPLEX_CHOLESKY_N;
    const int lda = NVK_COMPLEX_CHOLESKY_LDA;
    const int ldb = NVK_COMPLEX_CHOLESKY_LDB;
    const int nrhs = NVK_COMPLEX_CHOLESKY_NRHS;
    const size_t width = fp64 ? 2 * sizeof(double) : 2 * sizeof(float);
    const size_t a_bytes = (size_t)lda * n * width;
    const size_t b_bytes = (size_t)ldb * nrhs * width;
    void *host_a = calloc(1, a_bytes);
    void *host_b = calloc(1, b_bytes);
    void *device_a = NULL, *device_b = NULL;
    int *device_info = NULL;
    int host_info = INT_MIN;
    int lwork = -1;
    cusolverDnParams_t params = NULL;
    cusolverDnHandle_t handle = NULL;
    int passed = 0;

    if (!host_a || !host_b) {
        fprintf(stderr, "FAIL %s: host allocation failed\n", label);
        goto cleanup;
    }
    nvk_complex_cholesky_fill_matrix(host_a, fp64, 0, n, lda, upper);
    nvk_complex_cholesky_fill_rhs(host_b, fp64, 0, n, ldb, nrhs);
    CUDA_CALL(cudaMalloc(&device_a, a_bytes));
    CUDA_CALL(cudaMalloc(&device_b, b_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice));
    SOLVER_CALL(cusolverDnCreate(&handle));

    const cublasFillMode_t uplo = upper
        ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    const cudaDataType type = fp64 ? CUDA_C_64F : CUDA_C_32F;
    if (generic) {
        size_t device_workspace = SIZE_MAX, host_workspace = SIZE_MAX;
        SOLVER_CALL(cusolverDnCreateParams(&params));
        SOLVER_CALL(cusolverDnXpotrf_bufferSize(
            handle, params, uplo, n, type, device_a, lda, type,
            &device_workspace, &host_workspace));
        if (device_workspace || host_workspace) {
            fprintf(stderr, "FAIL %s: expected zero Xpotrf workspace\n", label);
            goto cleanup;
        }
        SOLVER_CALL(cusolverDnXpotrf(handle, params, uplo, n, type, device_a, lda,
                                     type, NULL, 0, NULL, 0, device_info));
    } else {
        SOLVER_CALL(call_buffer_size(handle, fp64, uplo, n, device_a, lda,
                                     &lwork));
        if (lwork != 0) {
            fprintf(stderr, "FAIL %s: expected zero workspace, got %d\n",
                    label, lwork);
            goto cleanup;
        }
        SOLVER_CALL(call_potrf(handle, fp64, uplo, n, device_a, lda,
                               NULL, lwork, device_info));
    }
    CUDA_CALL(cudaStreamSynchronize(NULL));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    if (host_info != 0 || !check_factor(host_a, fp64, 0, upper)) {
        fprintf(stderr, "FAIL %s: scalar potrf result mismatch (info=%d)\n",
                label, host_info);
        goto cleanup;
    }

    if (generic) {
        SOLVER_CALL(cusolverDnXpotrs(handle, params, uplo, n, nrhs, type,
                                     device_a, lda, type, device_b, ldb, device_info));
    } else {
        SOLVER_CALL(call_potrs(handle, fp64, uplo, n, nrhs, device_a, lda,
                               device_b, ldb, device_info));
    }
    CUDA_CALL(cudaStreamSynchronize(NULL));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_b, device_b, b_bytes, cudaMemcpyDeviceToHost));
    if (host_info != 0 || !check_solution(host_b, fp64, 0, nrhs)) {
        fprintf(stderr, "FAIL %s: scalar potrs result mismatch (info=%d)\n",
                label, host_info);
        goto cleanup;
    }
    printf("PASS %s %s potrf/potrs\n", label, generic ? "X" : "typed");
    passed = 1;

cleanup:
    if (params)
        (void)cusolverDnDestroyParams(params);
    if (handle)
        (void)cusolverDnDestroy(handle);
    if (device_info) (void)cudaFree(device_info);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    free(host_b);
    free(host_a);
    return passed;
}

static int run_batched_case(int fp64, int upper)
{
    const char *label = fp64 ? (upper ? "Z/upper" : "Z/lower")
                             : (upper ? "C/upper" : "C/lower");
    const int n = NVK_COMPLEX_CHOLESKY_N;
    const int lda = NVK_COMPLEX_CHOLESKY_LDA;
    const int ldb = NVK_COMPLEX_CHOLESKY_LDB;
    const int count = NVK_COMPLEX_CHOLESKY_BATCH;
    const int solve_count = NVK_COMPLEX_CHOLESKY_BATCH_SOLVE;
    const size_t width = fp64 ? 2 * sizeof(double) : 2 * sizeof(float);
    const size_t a_bytes = (size_t)lda * n * width;
    const size_t b_bytes = (size_t)ldb * width;
    const size_t all_a_bytes = (size_t)count * a_bytes;
    const size_t all_b_bytes = (size_t)count * b_bytes;
    void *host_a = calloc(1, all_a_bytes);
    void *host_b = calloc(1, all_b_bytes);
    void *device_a = NULL, *device_b = NULL;
    void *device_a_array = NULL, *device_b_array = NULL;
    int *device_info_array = NULL, *device_info = NULL;
    int host_info_array[NVK_COMPLEX_CHOLESKY_BATCH] = {INT_MIN, INT_MIN, INT_MIN};
    int host_info = INT_MIN;
    void *host_a_pointers[NVK_COMPLEX_CHOLESKY_BATCH];
    void *host_b_pointers[NVK_COMPLEX_CHOLESKY_BATCH];
    cusolverDnHandle_t handle = NULL;
    int passed = 0;

    if (!host_a || !host_b) {
        fprintf(stderr, "FAIL %s batched: host allocation failed\n", label);
        goto cleanup;
    }
    for (int batch = 0; batch < count; ++batch) {
        nvk_complex_cholesky_fill_matrix(
            (char *)host_a + (size_t)batch * a_bytes, fp64, batch,
            n, lda, upper);
        nvk_complex_cholesky_fill_rhs(
            (char *)host_b + (size_t)batch * b_bytes, fp64, batch,
            n, ldb, 1);
    }

    CUDA_CALL(cudaMalloc(&device_a, all_a_bytes));
    CUDA_CALL(cudaMalloc(&device_b, all_b_bytes));
    CUDA_CALL(cudaMalloc(&device_a_array, (size_t)count * sizeof(void *)));
    CUDA_CALL(cudaMalloc(&device_b_array, (size_t)count * sizeof(void *)));
    CUDA_CALL(cudaMalloc((void **)&device_info_array,
                         (size_t)count * sizeof(int)));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(int)));
    for (int batch = 0; batch < count; ++batch) {
        host_a_pointers[batch] = (char *)device_a + (size_t)batch * a_bytes;
        host_b_pointers[batch] = (char *)device_b + (size_t)batch * b_bytes;
    }
    CUDA_CALL(cudaMemcpy(device_a, host_a, all_a_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_b, host_b, all_b_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_a_array, host_a_pointers,
                         (size_t)count * sizeof(void *),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_b_array, host_b_pointers,
                         (size_t)count * sizeof(void *),
                         cudaMemcpyHostToDevice));
    SOLVER_CALL(cusolverDnCreate(&handle));

    const cublasFillMode_t uplo = upper
        ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    SOLVER_CALL(call_potrf_batched(handle, fp64, uplo, n, device_a_array,
                                   lda, device_info_array, count));
    CUDA_CALL(cudaStreamSynchronize(NULL));
    CUDA_CALL(cudaMemcpy(host_info_array, device_info_array,
                         (size_t)count * sizeof(int),
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_a, device_a, all_a_bytes,
                         cudaMemcpyDeviceToHost));
    if (host_info_array[0] != 0 || host_info_array[1] != 0 ||
        host_info_array[2] != 2) {
        fprintf(stderr,
                "FAIL %s batched: infoArray=[%d,%d,%d], expected [0,0,2]\n",
                label, host_info_array[0], host_info_array[1],
                host_info_array[2]);
        goto cleanup;
    }
    for (int batch = 0; batch < solve_count; ++batch) {
        if (!check_factor((char *)host_a + (size_t)batch * a_bytes,
                          fp64, batch, upper)) {
            fprintf(stderr,
                    "FAIL %s batched: factor mismatch at batch %d\n",
                    label, batch);
            goto cleanup;
        }
    }

    SOLVER_CALL(call_potrs_batched(handle, fp64, uplo, n, 1,
                                   device_a_array, lda, device_b_array,
                                   ldb, device_info, solve_count));
    CUDA_CALL(cudaStreamSynchronize(NULL));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_b, device_b, all_b_bytes,
                         cudaMemcpyDeviceToHost));
    if (host_info != 0) {
        fprintf(stderr, "FAIL %s batched: potrs info=%d\n", label,
                host_info);
        goto cleanup;
    }
    for (int batch = 0; batch < solve_count; ++batch) {
        if (!check_solution((char *)host_b + (size_t)batch * b_bytes,
                            fp64, batch, 1)) {
            fprintf(stderr,
                    "FAIL %s batched: solution mismatch at batch %d\n",
                    label, batch);
            goto cleanup;
        }
    }

    host_info = INT_MIN;
    CUDA_CALL(cudaMemcpy(device_info, &host_info, sizeof(host_info),
                         cudaMemcpyHostToDevice));
    if (call_potrs_batched(handle, fp64, uplo, n, 2, device_a_array, lda,
                           device_b_array, ldb, device_info, solve_count) !=
        CUSOLVER_STATUS_INVALID_VALUE) {
        fprintf(stderr,
                "FAIL %s batched: nrhs=2 was not rejected\n", label);
        goto cleanup;
    }
    CUDA_CALL(cudaStreamSynchronize(NULL));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    if (host_info != -3) {
        fprintf(stderr,
                "FAIL %s batched: unsupported nrhs wrote info=%d, expected -3\n",
                label, host_info);
        goto cleanup;
    }
    printf("PASS %s batched potrf/potrs\n", label);
    passed = 1;

cleanup:
    if (handle)
        (void)cusolverDnDestroy(handle);
    if (device_info) (void)cudaFree(device_info);
    if (device_info_array) (void)cudaFree(device_info_array);
    if (device_b_array) (void)cudaFree(device_b_array);
    if (device_a_array) (void)cudaFree(device_a_array);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    free(host_b);
    free(host_a);
    return passed;
}

int main(void)
{
    int passed = 1;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        for (int upper = 0; upper <= 1; ++upper) {
            passed &= run_scalar_case(fp64, upper, 0);
            passed &= run_scalar_case(fp64, upper, 1);
            passed &= run_batched_case(fp64, upper);
        }
    }
    return passed ? 0 : 1;
}
