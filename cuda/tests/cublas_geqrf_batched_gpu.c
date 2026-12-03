#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "cusolver_complex_geqrf_oracle.h"
#include "cusolver_xgeqrf_generic_oracle.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define M 6
#define N 4
#define LDA 8
#define BATCH 3

#define CUDA_TRY(expression) do { \
    cudaError_t _status = (expression); \
    if (_status != cudaSuccess) { \
        fprintf(stderr, "%s: CUDA %d (%s)\n", #expression, \
                (int)_status, cudaGetErrorString(_status)); \
        goto cleanup; \
    } \
} while (0)

#define BLAS_TRY(expression) do { \
    cublasStatus_t _status = (expression); \
    if (_status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "%s: cuBLAS %d\n", #expression, (int)_status); \
        goto cleanup; \
    } \
} while (0)

static cublasStatus_t call_real(cublasHandle_t handle, int fp64,
                                void **a_array, int lda, void **tau_array,
                                int *info, int batch_size)
{
    if (fp64)
        return cublasDgeqrfBatched(handle, M, N,
            (double *const *)a_array, lda, (double *const *)tau_array,
            info, batch_size);
    return cublasSgeqrfBatched(handle, M, N,
        (float *const *)a_array, lda, (float *const *)tau_array,
        info, batch_size);
}

static cublasStatus_t call_complex(cublasHandle_t handle, int fp64,
                                   void **a_array, int lda, void **tau_array,
                                   int *info, int batch_size)
{
    if (fp64)
        return cublasZgeqrfBatched(handle, M, N,
            (cuDoubleComplex *const *)a_array, lda,
            (cuDoubleComplex *const *)tau_array, info, batch_size);
    return cublasCgeqrfBatched(handle, M, N,
        (cuComplex *const *)a_array, lda,
        (cuComplex *const *)tau_array, info, batch_size);
}

static void make_rank_deficient_real(void *matrix, int fp64, int lda,
                                     int all_zero)
{
    for (int column = 0; column < N; ++column)
        for (int row = 0; row < M; ++row) {
            const size_t index = (size_t)row + (size_t)column * lda;
            if (fp64)
                ((double *)matrix)[index] = !all_zero && column == 0 && row == 0
                    ? 1.0 : 0.0;
            else
                ((float *)matrix)[index] = !all_zero && column == 0 && row == 0
                    ? 1.0f : 0.0f;
        }
}

static void make_rank_deficient_complex(void *matrix, int fp64, int lda,
                                        int all_zero)
{
    for (int column = 0; column < N; ++column)
        for (int row = 0; row < M; ++row) {
            const size_t index = (size_t)row + (size_t)column * lda;
            if (fp64)
                ((cuDoubleComplex *)matrix)[index] = !all_zero && column == 0 && row == 0
                    ? (cuDoubleComplex){1.0, -0.5}
                    : (cuDoubleComplex){0.0, 0.0};
            else
                ((cuComplex *)matrix)[index] = !all_zero && column == 0 && row == 0
                    ? (cuComplex){1.0f, -0.5f}
                    : (cuComplex){0.0f, 0.0f};
        }
}

static int run_real(cublasHandle_t handle, int fp64)
{
    const char *precision = fp64 ? "D" : "S";
    const size_t width = fp64 ? sizeof(double) : sizeof(float);
    const size_t matrix_elements = (size_t)LDA * N;
    const size_t matrix_bytes = matrix_elements * width;
    const size_t tau_elements = N;
    const size_t tau_bytes = tau_elements * width;
    const size_t all_matrix_bytes = (size_t)BATCH * matrix_bytes;
    const size_t all_tau_bytes = (size_t)BATCH * tau_bytes;
    unsigned char *host_a = calloc(all_matrix_bytes, 1);
    unsigned char *original = calloc(all_matrix_bytes, 1);
    unsigned char *host_tau = calloc(all_tau_bytes, 1);
    void *host_a_ptrs[BATCH] = {NULL, NULL, NULL};
    void *host_tau_ptrs[BATCH] = {NULL, NULL, NULL};
    void *device_a = NULL, *device_tau = NULL;
    void **device_a_ptrs = NULL, **device_tau_ptrs = NULL;
    cublasStatus_t result;
    int info = INT_MIN;
    int passed = 0;

    if (!host_a || !original || !host_tau) {
        fprintf(stderr, "%s geqrfBatched host allocation failed\n", precision);
        goto cleanup;
    }
    for (int batch = 0; batch < BATCH; ++batch) {
        void *matrix = host_a + (size_t)batch * matrix_bytes;
        nvk_xgeqrf_oracle_fill(matrix, fp64, M, N, LDA);
        if (batch == 1 || batch == 2)
            make_rank_deficient_real(matrix, fp64, LDA, batch == 2);
    }
    memcpy(original, host_a, all_matrix_bytes);
    memset(host_tau, 0xa5, all_tau_bytes);

    CUDA_TRY(cudaMalloc(&device_a, all_matrix_bytes));
    CUDA_TRY(cudaMalloc(&device_tau, all_tau_bytes));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_tau_ptrs, sizeof(host_tau_ptrs)));
    for (int batch = 0; batch < BATCH; ++batch) {
        host_a_ptrs[batch] = (unsigned char *)device_a +
                             (size_t)batch * matrix_bytes;
        host_tau_ptrs[batch] = (unsigned char *)device_tau +
                               (size_t)batch * tau_bytes;
    }
    CUDA_TRY(cudaMemcpy(device_a, host_a, all_matrix_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_tau, host_tau, all_tau_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_tau_ptrs, host_tau_ptrs, sizeof(host_tau_ptrs), cudaMemcpyHostToDevice));

    BLAS_TRY(call_real(handle, fp64, device_a_ptrs, LDA,
                       device_tau_ptrs, &info, BATCH));
    if (info != 0) {
        fprintf(stderr, "%s geqrfBatched host info=%d\n", precision, info);
        goto cleanup;
    }
    CUDA_TRY(cudaDeviceSynchronize());
    CUDA_TRY(cudaMemcpy(host_a, device_a, all_matrix_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_tau, device_tau, all_tau_bytes, cudaMemcpyDeviceToHost));
    for (int batch = 0; batch < BATCH; ++batch) {
        char label[64];
        (void)snprintf(label, sizeof(label), "%s geqrfBatched batch %d",
                       precision, batch);
        if (!nvk_xgeqrf_oracle_verify(
                label, host_a + (size_t)batch * matrix_bytes,
                host_tau + (size_t)batch * tau_bytes,
                original + (size_t)batch * matrix_bytes,
                fp64, M, N, LDA))
            goto cleanup;
    }
    result = call_real(handle, fp64, NULL, LDA, NULL, &info, 0);
    if (result != CUBLAS_STATUS_SUCCESS || info != 0) {
        fprintf(stderr, "%s zero-batch result=%d info=%d\n",
                precision, (int)result, info);
        goto cleanup;
    }
    result = call_real(handle, fp64, NULL, LDA, NULL, &info, -1);
    if (result != CUBLAS_STATUS_INVALID_VALUE || info != -8) {
        fprintf(stderr, "%s batchSize info position mismatch: result=%d info=%d\n",
                precision, (int)result, info);
        goto cleanup;
    }
    result = call_real(handle, fp64, device_a_ptrs, M - 1,
                       device_tau_ptrs, &info, 1);
    if (result != CUBLAS_STATUS_INVALID_VALUE || info != -5) {
        fprintf(stderr, "%s lda info position mismatch: result=%d info=%d\n",
                precision, (int)result, info);
        goto cleanup;
    }
    result = call_real(handle, fp64, device_a_ptrs, LDA,
                       (void **)((uintptr_t)device_tau_ptrs + 1), &info, 1);
    if (result != CUBLAS_STATUS_INVALID_VALUE || info != -6) {
        fprintf(stderr, "%s TauArray info position mismatch: result=%d info=%d\n",
                precision, (int)result, info);
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (device_tau_ptrs) (void)cudaFree(device_tau_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_tau) (void)cudaFree(device_tau);
    if (device_a) (void)cudaFree(device_a);
    free(host_tau);
    free(original);
    free(host_a);
    return passed;
}

static int run_complex(cublasHandle_t handle, int fp64)
{
    const char *precision = fp64 ? "Z" : "C";
    const size_t width = nvk_complex_geqrf_element_size(fp64);
    const size_t matrix_elements = (size_t)LDA * N;
    const size_t matrix_bytes = matrix_elements * width;
    const size_t tau_bytes = (size_t)N * width;
    const size_t all_matrix_bytes = (size_t)BATCH * matrix_bytes;
    const size_t all_tau_bytes = (size_t)BATCH * tau_bytes;
    unsigned char *host_a = calloc(all_matrix_bytes, 1);
    unsigned char *original = calloc(all_matrix_bytes, 1);
    unsigned char *host_tau = calloc(all_tau_bytes, 1);
    void *host_a_ptrs[BATCH] = {NULL, NULL, NULL};
    void *host_tau_ptrs[BATCH] = {NULL, NULL, NULL};
    void *device_a = NULL, *device_tau = NULL;
    void **device_a_ptrs = NULL, **device_tau_ptrs = NULL;
    cublasStatus_t result;
    int info = INT_MIN;
    int passed = 0;

    if (!host_a || !original || !host_tau) {
        fprintf(stderr, "%s geqrfBatched host allocation failed\n", precision);
        goto cleanup;
    }
    for (int batch = 0; batch < BATCH; ++batch) {
        void *matrix = host_a + (size_t)batch * matrix_bytes;
        nvk_complex_geqrf_fill(matrix, fp64, M, N, LDA);
        if (batch == 1 || batch == 2)
            make_rank_deficient_complex(matrix, fp64, LDA, batch == 2);
    }
    memcpy(original, host_a, all_matrix_bytes);
    memset(host_tau, 0xa5, all_tau_bytes);

    CUDA_TRY(cudaMalloc(&device_a, all_matrix_bytes));
    CUDA_TRY(cudaMalloc(&device_tau, all_tau_bytes));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_tau_ptrs, sizeof(host_tau_ptrs)));
    for (int batch = 0; batch < BATCH; ++batch) {
        host_a_ptrs[batch] = (unsigned char *)device_a +
                             (size_t)batch * matrix_bytes;
        host_tau_ptrs[batch] = (unsigned char *)device_tau +
                               (size_t)batch * tau_bytes;
    }
    CUDA_TRY(cudaMemcpy(device_a, host_a, all_matrix_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_tau, host_tau, all_tau_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_tau_ptrs, host_tau_ptrs, sizeof(host_tau_ptrs), cudaMemcpyHostToDevice));

    BLAS_TRY(call_complex(handle, fp64, device_a_ptrs, LDA,
                          device_tau_ptrs, &info, BATCH));
    if (info != 0) {
        fprintf(stderr, "%s geqrfBatched host info=%d\n", precision, info);
        goto cleanup;
    }
    CUDA_TRY(cudaDeviceSynchronize());
    CUDA_TRY(cudaMemcpy(host_a, device_a, all_matrix_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_tau, device_tau, all_tau_bytes, cudaMemcpyDeviceToHost));
    for (int batch = 0; batch < BATCH; ++batch) {
        char label[64];
        (void)snprintf(label, sizeof(label), "%s geqrfBatched batch %d",
                       precision, batch);
        if (!nvk_complex_geqrf_verify(
                label, host_a + (size_t)batch * matrix_bytes,
                host_tau + (size_t)batch * tau_bytes,
                original + (size_t)batch * matrix_bytes,
                fp64, M, N, LDA))
            goto cleanup;
    }
    result = call_complex(handle, fp64, NULL, LDA, NULL, &info, 0);
    if (result != CUBLAS_STATUS_SUCCESS || info != 0) {
        fprintf(stderr, "%s zero-batch result=%d info=%d\n",
                precision, (int)result, info);
        goto cleanup;
    }
    result = call_complex(handle, fp64, device_a_ptrs, M - 1,
                          device_tau_ptrs, &info, 1);
    if (result != CUBLAS_STATUS_INVALID_VALUE || info != -5) {
        fprintf(stderr, "%s lda info position mismatch: result=%d info=%d\n",
                precision, (int)result, info);
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (device_tau_ptrs) (void)cudaFree(device_tau_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_tau) (void)cudaFree(device_tau);
    if (device_a) (void)cudaFree(device_a);
    free(host_tau);
    free(original);
    free(host_a);
    return passed;
}

int main(void)
{
    cublasHandle_t handle = NULL;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate: %d\n", (int)status);
        return 1;
    }
    const int passed = run_real(handle, 0) && run_real(handle, 1) &&
                       run_complex(handle, 0) && run_complex(handle, 1);
    status = cublasDestroy(handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasDestroy: %d\n", (int)status);
        return 1;
    }
    if (!passed)
        return 1;
    puts("cuBLAS S/D/C/Z geqrfBatched QR reconstruction, padding, rank-deficiency, zero-batch and info checks passed");
    return 0;
}
