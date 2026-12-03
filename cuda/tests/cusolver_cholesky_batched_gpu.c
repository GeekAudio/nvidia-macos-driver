#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include "cusolver_cholesky_batched_oracle.h"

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

static cusolverStatus_t call_potrf(cusolverDnHandle_t handle, int fp64,
                                   cublasFillMode_t uplo, int n,
                                   void *device_a_array, int lda,
                                   int *device_info_array, int batch_size)
{
    return fp64
        ? cusolverDnDpotrfBatched(handle, uplo, n,
              (double **)device_a_array, lda, device_info_array, batch_size)
        : cusolverDnSpotrfBatched(handle, uplo, n,
              (float **)device_a_array, lda, device_info_array, batch_size);
}

static cusolverStatus_t call_potrs(cusolverDnHandle_t handle, int fp64,
                                   cublasFillMode_t uplo, int n, int nrhs,
                                   void *device_a_array, int lda,
                                   void *device_b_array, int ldb,
                                   int *device_info, int batch_size)
{
    return fp64
        ? cusolverDnDpotrsBatched(handle, uplo, n, nrhs,
              (double **)device_a_array, lda, (double **)device_b_array, ldb,
              device_info, batch_size)
        : cusolverDnSpotrsBatched(handle, uplo, n, nrhs,
              (float **)device_a_array, lda, (float **)device_b_array, ldb,
              device_info, batch_size);
}

static int run_case(int fp64, int upper)
{
    const char *label = fp64 ? (upper ? "D/upper" : "D/lower")
                             : (upper ? "S/upper" : "S/lower");
    const int n = NVK_CUSOLVER_BATCHED_N;
    const int lda = NVK_CUSOLVER_BATCHED_LDA;
    const int ldb = NVK_CUSOLVER_BATCHED_LDB;
    const int count = NVK_CUSOLVER_BATCHED_COUNT;
    const int solve_count = NVK_CUSOLVER_BATCHED_SOLVE_COUNT;
    const size_t width = fp64 ? sizeof(double) : sizeof(float);
    const size_t a_bytes = (size_t)lda * n * width;
    const size_t b_bytes = (size_t)ldb * width;
    const size_t all_a_bytes = (size_t)count * a_bytes;
    const size_t all_b_bytes = (size_t)count * b_bytes;
    void *host_a = calloc(1, all_a_bytes);
    void *host_b = calloc(1, all_b_bytes);
    void *device_a = NULL, *device_b = NULL;
    void *device_a_array = NULL, *device_b_array = NULL;
    int *device_info_array = NULL, *device_info = NULL;
    int host_info_array[NVK_CUSOLVER_BATCHED_COUNT] = {INT_MIN, INT_MIN, INT_MIN};
    int host_info = INT_MIN;
    void *host_a_pointers[NVK_CUSOLVER_BATCHED_COUNT];
    void *host_b_pointers[NVK_CUSOLVER_BATCHED_COUNT];
    cusolverDnHandle_t handle = NULL;
    int passed = 0;

    if (!host_a || !host_b) {
        fprintf(stderr, "FAIL %s: host allocation failed\n", label);
        goto cleanup;
    }
    for (int batch = 0; batch < count; ++batch) {
        nvk_cholesky_batched_fill_matrix(
            (char *)host_a + (size_t)batch * a_bytes, fp64, batch,
            n, lda, upper);
        nvk_cholesky_batched_fill_rhs(
            (char *)host_b + (size_t)batch * b_bytes, fp64, batch,
            n, ldb);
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
                         (size_t)count * sizeof(void *), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_b_array, host_b_pointers,
                         (size_t)count * sizeof(void *), cudaMemcpyHostToDevice));
    SOLVER_CALL(cusolverDnCreate(&handle));

    {
        const cublasFillMode_t uplo = upper
            ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
        SOLVER_CALL(call_potrf(handle, fp64, uplo, n, device_a_array, lda,
                               device_info_array, count));
        CUDA_CALL(cudaStreamSynchronize(NULL));
        CUDA_CALL(cudaMemcpy(host_info_array, device_info_array,
                             (size_t)count * sizeof(int),
                             cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(host_a, device_a, all_a_bytes,
                             cudaMemcpyDeviceToHost));
        if (host_info_array[0] != 0 || host_info_array[1] != 0 ||
            host_info_array[2] != 2) {
            fprintf(stderr, "FAIL %s: infoArray=[%d,%d,%d], expected [0,0,2]\n",
                    label, host_info_array[0], host_info_array[1],
                    host_info_array[2]);
            goto cleanup;
        }
        for (int batch = 0; batch < solve_count; ++batch) {
            const void *matrix = (const char *)host_a + (size_t)batch * a_bytes;
            for (int column = 0; column < n; ++column) {
                for (int row = n; row < lda; ++row) {
                    const double actual = nvk_cholesky_batched_load(
                        matrix, fp64, (size_t)column * lda + row);
                    if (actual != -27182.625) {
                        fprintf(stderr, "FAIL %s: matrix padding changed\n", label);
                        goto cleanup;
                    }
                }
                for (int row = 0; row < n; ++row) {
                    if ((!upper && row < column) || (upper && row > column))
                        continue;
                    const int factor_row = upper ? column : row;
                    const int factor_column = upper ? row : column;
                    const double expected = nvk_cholesky_batched_factor_value(
                        batch, factor_row, factor_column);
                    const double actual = nvk_cholesky_batched_load(
                        matrix, fp64, (size_t)column * lda + row);
                    if (!nvk_cholesky_batched_close(actual, expected, fp64)) {
                        fprintf(stderr, "FAIL %s: factor mismatch batch=%d row=%d col=%d\n",
                                label, batch, row, column);
                        goto cleanup;
                    }
                }
            }
        }

        SOLVER_CALL(call_potrs(handle, fp64, uplo, n, 1, device_a_array, lda,
                               device_b_array, ldb, device_info, solve_count));
        CUDA_CALL(cudaStreamSynchronize(NULL));
        CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                             cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(host_b, device_b, all_b_bytes,
                             cudaMemcpyDeviceToHost));
        if (host_info != 0) {
            fprintf(stderr, "FAIL %s: potrs info=%d, expected 0\n",
                    label, host_info);
            goto cleanup;
        }
        for (int batch = 0; batch < solve_count; ++batch) {
            const void *rhs = (const char *)host_b + (size_t)batch * b_bytes;
            for (int row = 0; row < n; ++row) {
                const double actual = nvk_cholesky_batched_load(
                    rhs, fp64, (size_t)row);
                const double expected = nvk_cholesky_batched_solution_value(
                    batch, row);
                if (!nvk_cholesky_batched_close(actual, expected, fp64)) {
                    fprintf(stderr, "FAIL %s: solution mismatch batch=%d row=%d\n",
                            label, batch, row);
                    goto cleanup;
                }
            }
            for (int row = n; row < ldb; ++row) {
                if (nvk_cholesky_batched_load(rhs, fp64, (size_t)row) !=
                    9182.375) {
                    fprintf(stderr, "FAIL %s: RHS padding changed\n", label);
                    goto cleanup;
                }
            }
        }

        host_info = INT_MIN;
        CUDA_CALL(cudaMemcpy(device_info, &host_info, sizeof(host_info),
                             cudaMemcpyHostToDevice));
        if (call_potrs(handle, fp64, uplo, n, 2, device_a_array, lda,
                       device_b_array, ldb, device_info, solve_count) !=
            CUSOLVER_STATUS_INVALID_VALUE) {
            fprintf(stderr, "FAIL %s: nrhs=2 was not rejected\n", label);
            goto cleanup;
        }
        CUDA_CALL(cudaStreamSynchronize(NULL));
        CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                             cudaMemcpyDeviceToHost));
        if (host_info != -3) {
            fprintf(stderr, "FAIL %s: unsupported nrhs wrote info=%d, expected -3\n",
                    label, host_info);
            goto cleanup;
        }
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
        for (int upper = 0; upper <= 1; ++upper)
            passed &= run_case(fp64, upper);
    }
    return passed ? 0 : 1;
}
