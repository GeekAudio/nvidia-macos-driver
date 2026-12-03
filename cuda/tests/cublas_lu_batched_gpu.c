#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BATCH 3
#define N 2

static int fail_cuda(cudaError_t status, const char *what)
{
    if (status == cudaSuccess) return 0;
    fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    return 1;
}

#define CUDA_TRY(e) do { if (fail_cuda((e), #e)) goto cleanup; } while (0)
#define BLAS_TRY(e) do { \
    cublasStatus_t _s = (e); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "%s: cuBLAS status %d\n", #e, (int)_s); \
        goto cleanup; \
    } \
} while (0)

static int near(double actual, double expected, double tolerance)
{
    return fabs(actual - expected) <= tolerance;
}

static int run_float(void)
{
    float host_a[BATCH * N * N] = {0, 1, 2, 3, 4, 2, 1, 3, 1, 2, 2, 4};
    float host_b[BATCH * N] = {4, 7, 6, 8, 0, 0};
    float *host_a_ptrs[BATCH];
    float *host_b_ptrs[BATCH];
    float *device_a = NULL, *device_b = NULL;
    float **device_a_ptrs = NULL, **device_b_ptrs = NULL;
    int *device_pivots = NULL, *device_info = NULL;
    int host_info[BATCH] = {-1, -1};
    int host_pivots[BATCH * N] = {0};
    cublasHandle_t handle = NULL;
    int getrs_info = -1;
    int passed = 0;

    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CUDA_TRY(cudaMalloc((void **)&device_b, sizeof(host_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_b_ptrs, sizeof(host_b_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_pivots, sizeof(host_pivots)));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(host_info)));
    for (int batch = 0; batch < BATCH; ++batch) {
        host_a_ptrs[batch] = device_a + batch * N * N;
        host_b_ptrs[batch] = device_b + batch * N;
    }
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_ptrs, host_b_ptrs, sizeof(host_b_ptrs), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCreate(&handle));
    BLAS_TRY(cublasSgetrfBatched(handle, N, device_a_ptrs, N,
                                  device_pivots, device_info, BATCH));
    CUDA_TRY(cudaMemcpy(host_a, device_a, sizeof(host_a), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_pivots, device_pivots, sizeof(host_pivots), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    if (host_info[0] != 0 || host_info[1] != 0 || host_info[2] != 2 ||
        host_pivots[0] != 2 || host_pivots[1] != 2 ||
        host_pivots[2] != 1 || host_pivots[3] != 2 ||
        host_pivots[4] != 2 || host_pivots[5] != 2 ||
        !near(host_a[0], 1, 1e-6) || !near(host_a[1], 0, 1e-6) ||
        !near(host_a[2], 3, 1e-6) || !near(host_a[3], 2, 1e-6) ||
        !near(host_a[4], 4, 1e-6) || !near(host_a[5], .5, 1e-6) ||
        !near(host_a[6], 1, 1e-6) || !near(host_a[7], 2.5, 1e-6)) {
        fprintf(stderr, "SgetrfBatched factors/info/pivots mismatch\n");
        goto cleanup;
    }
    BLAS_TRY(cublasSgetrsBatched(handle, CUBLAS_OP_N, N, 1,
                                  (const float *const *)device_a_ptrs, N,
                                  device_pivots, device_b_ptrs, N,
                                  &getrs_info, BATCH));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near(host_b[0], 1, 1e-5) || !near(host_b[1], 2, 1e-5) ||
        !near(host_b[2], 1, 1e-5) || !near(host_b[3], 2, 1e-5)) {
        fprintf(stderr, "SgetrsBatched solution/info mismatch\n");
        goto cleanup;
    }
    host_b[0] = 2; host_b[1] = 8; host_b[2] = 8; host_b[3] = 7;
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSgetrsBatched(handle, CUBLAS_OP_T, N, 1,
                                  (const float *const *)device_a_ptrs, N,
                                  device_pivots, device_b_ptrs, N,
                                  &getrs_info, BATCH - 1));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near(host_b[0], 1, 1e-5) || !near(host_b[1], 2, 1e-5) ||
        !near(host_b[2], 1, 1e-5) || !near(host_b[3], 2, 1e-5)) {
        fprintf(stderr, "SgetrsBatched transpose solution mismatch\n");
        goto cleanup;
    }
    host_a[4] = 4; host_a[5] = 2; host_a[6] = 1; host_a[7] = 3;
    host_b[2] = 6; host_b[3] = 8;
    CUDA_TRY(cudaMemcpy(device_a + N * N, host_a + N * N,
                        N * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b + N, host_b + N, N * sizeof(float), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSgetrfBatched(handle, N, device_a_ptrs + 1, N,
                                  NULL, device_info + 1, 1));
    CUDA_TRY(cudaMemcpy(host_info + 1, device_info + 1, sizeof(int), cudaMemcpyDeviceToHost));
    if (host_info[1] != 0) {
        fprintf(stderr, "SgetrfBatched NULL pivot info mismatch\n");
        goto cleanup;
    }
    BLAS_TRY(cublasSgetrsBatched(handle, CUBLAS_OP_N, N, 1,
                                  (const float *const *)(device_a_ptrs + 1), N,
                                  NULL, device_b_ptrs + 1, N,
                                  &getrs_info, 1));
    CUDA_TRY(cudaMemcpy(host_b + N, device_b + N, N * sizeof(float), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near(host_b[2], 1, 1e-5) || !near(host_b[3], 2, 1e-5)) {
        fprintf(stderr, "SgetrsBatched NULL pivot solution mismatch\n");
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (handle) (void)cublasDestroy(handle);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_b_ptrs) (void)cudaFree(device_b_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int run_double(void)
{
    double host_a[BATCH * N * N] = {0, 1, 2, 3, 4, 2, 1, 3, 1, 2, 2, 4};
    double host_b[BATCH * N] = {4, 7, 6, 8, 0, 0};
    double *host_a_ptrs[BATCH];
    double *host_b_ptrs[BATCH];
    double *device_a = NULL, *device_b = NULL;
    double **device_a_ptrs = NULL, **device_b_ptrs = NULL;
    int *device_pivots = NULL, *device_info = NULL;
    int host_info[BATCH] = {-1, -1};
    int host_pivots[BATCH * N] = {0};
    cublasHandle_t handle = NULL;
    int getrs_info = -1;
    int passed = 0;

    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CUDA_TRY(cudaMalloc((void **)&device_b, sizeof(host_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_b_ptrs, sizeof(host_b_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_pivots, sizeof(host_pivots)));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(host_info)));
    for (int batch = 0; batch < BATCH; ++batch) {
        host_a_ptrs[batch] = device_a + batch * N * N;
        host_b_ptrs[batch] = device_b + batch * N;
    }
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_ptrs, host_b_ptrs, sizeof(host_b_ptrs), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCreate(&handle));
    BLAS_TRY(cublasDgetrfBatched(handle, N, device_a_ptrs, N,
                                  device_pivots, device_info, BATCH));
    CUDA_TRY(cudaMemcpy(host_a, device_a, sizeof(host_a), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_pivots, device_pivots, sizeof(host_pivots), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    if (host_info[0] != 0 || host_info[1] != 0 || host_info[2] != 2 ||
        host_pivots[0] != 2 || host_pivots[1] != 2 ||
        host_pivots[2] != 1 || host_pivots[3] != 2 ||
        host_pivots[4] != 2 || host_pivots[5] != 2 ||
        !near(host_a[0], 1, 1e-12) || !near(host_a[1], 0, 1e-12) ||
        !near(host_a[2], 3, 1e-12) || !near(host_a[3], 2, 1e-12) ||
        !near(host_a[4], 4, 1e-12) || !near(host_a[5], .5, 1e-12) ||
        !near(host_a[6], 1, 1e-12) || !near(host_a[7], 2.5, 1e-12)) {
        fprintf(stderr, "DgetrfBatched factors/info/pivots mismatch\n");
        goto cleanup;
    }
    BLAS_TRY(cublasDgetrsBatched(handle, CUBLAS_OP_N, N, 1,
                                  (const double *const *)device_a_ptrs, N,
                                  device_pivots, device_b_ptrs, N,
                                  &getrs_info, BATCH));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near(host_b[0], 1, 1e-12) || !near(host_b[1], 2, 1e-12) ||
        !near(host_b[2], 1, 1e-12) || !near(host_b[3], 2, 1e-12)) {
        fprintf(stderr, "DgetrsBatched solution/info mismatch\n");
        goto cleanup;
    }
    host_b[0] = 2; host_b[1] = 8; host_b[2] = 8; host_b[3] = 7;
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasDgetrsBatched(handle, CUBLAS_OP_T, N, 1,
                                  (const double *const *)device_a_ptrs, N,
                                  device_pivots, device_b_ptrs, N,
                                  &getrs_info, BATCH - 1));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near(host_b[0], 1, 1e-12) || !near(host_b[1], 2, 1e-12) ||
        !near(host_b[2], 1, 1e-12) || !near(host_b[3], 2, 1e-12)) {
        fprintf(stderr, "DgetrsBatched transpose solution mismatch\n");
        goto cleanup;
    }
    host_a[4] = 4; host_a[5] = 2; host_a[6] = 1; host_a[7] = 3;
    host_b[2] = 6; host_b[3] = 8;
    CUDA_TRY(cudaMemcpy(device_a + N * N, host_a + N * N,
                        N * N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b + N, host_b + N, N * sizeof(double), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasDgetrfBatched(handle, N, device_a_ptrs + 1, N,
                                  NULL, device_info + 1, 1));
    CUDA_TRY(cudaMemcpy(host_info + 1, device_info + 1, sizeof(int), cudaMemcpyDeviceToHost));
    if (host_info[1] != 0) {
        fprintf(stderr, "DgetrfBatched NULL pivot info mismatch\n");
        goto cleanup;
    }
    BLAS_TRY(cublasDgetrsBatched(handle, CUBLAS_OP_N, N, 1,
                                  (const double *const *)(device_a_ptrs + 1), N,
                                  NULL, device_b_ptrs + 1, N,
                                  &getrs_info, 1));
    CUDA_TRY(cudaMemcpy(host_b + N, device_b + N, N * sizeof(double), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near(host_b[2], 1, 1e-12) || !near(host_b[3], 2, 1e-12)) {
        fprintf(stderr, "DgetrsBatched NULL pivot solution mismatch\n");
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (handle) (void)cublasDestroy(handle);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_b_ptrs) (void)cudaFree(device_b_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int near_c32(cuComplex actual, float re, float im, float tolerance)
{
    return near(actual.x, re, tolerance) && near(actual.y, im, tolerance);
}

static int near_c64(cuDoubleComplex actual, double re, double im, double tolerance)
{
    return near(actual.x, re, tolerance) && near(actual.y, im, tolerance);
}

static int run_complex_float(void)
{
    cuComplex host_a[4] = {{0, 0}, {1, 0}, {2, 1}, {3, -1}};
    cuComplex host_b[2] = {{4.5f, 1.0f}, {6.5f, -2.5f}};
    cuComplex *host_a_ptrs[1];
    cuComplex *host_b_ptrs[1];
    cuComplex *device_a = NULL, *device_b = NULL;
    cuComplex **device_a_ptrs = NULL, **device_b_ptrs = NULL;
    int host_pivots[2] = {0, 0};
    int *device_pivots = NULL, *device_info = NULL;
    int host_info = -1, getrs_info = -1, passed = 0;
    cublasHandle_t handle = NULL;

    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CUDA_TRY(cudaMalloc((void **)&device_b, sizeof(host_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_b_ptrs, sizeof(host_b_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_pivots, sizeof(host_pivots)));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(host_info)));
    host_a_ptrs[0] = device_a;
    host_b_ptrs[0] = device_b;
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_ptrs, host_b_ptrs, sizeof(host_b_ptrs), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCreate(&handle));
    BLAS_TRY(cublasCgetrfBatched(handle, 2, device_a_ptrs, 2,
                                  device_pivots, device_info, 1));
    CUDA_TRY(cudaMemcpy(&host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_pivots, device_pivots, sizeof(host_pivots), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_a, device_a, sizeof(host_a), cudaMemcpyDeviceToHost));
    if (host_info != 0 || host_pivots[0] != 2 || host_pivots[1] != 2 ||
        !near_c32(host_a[0], 1, 0, 1e-5f) || !near_c32(host_a[1], 0, 0, 1e-5f) ||
        !near_c32(host_a[2], 3, -1, 1e-5f) || !near_c32(host_a[3], 2, 1, 1e-5f)) {
        fprintf(stderr, "CgetrfBatched factors/info/pivots mismatch\n");
        goto cleanup;
    }
    BLAS_TRY(cublasCgetrsBatched(handle, CUBLAS_OP_N, 2, 1,
                                  (const cuComplex *const *)device_a_ptrs, 2,
                                  device_pivots, device_b_ptrs, 2,
                                  &getrs_info, 1));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near_c32(host_b[0], 1, 1, 2e-5f) ||
        !near_c32(host_b[1], 2, -0.5f, 2e-5f)) {
        fprintf(stderr, "CgetrsBatched complex solution mismatch\n");
        goto cleanup;
    }
    host_b[0] = (cuComplex){2, -0.5f};
    host_b[1] = (cuComplex){9.5f, 1.5f};
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCgetrsBatched(handle, CUBLAS_OP_C, 2, 1,
                                  (const cuComplex *const *)device_a_ptrs, 2,
                                  device_pivots, device_b_ptrs, 2,
                                  &getrs_info, 1));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near_c32(host_b[0], 1, 1, 2e-5f) ||
        !near_c32(host_b[1], 2, -0.5f, 2e-5f)) {
        fprintf(stderr, "CgetrsBatched conjugate-transpose mismatch\n");
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (handle) (void)cublasDestroy(handle);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_b_ptrs) (void)cudaFree(device_b_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int run_complex_double(void)
{
    cuDoubleComplex host_a[4] = {{0, 0}, {1, 0}, {2, 1}, {3, -1}};
    cuDoubleComplex host_b[2] = {{4.5, 1.0}, {6.5, -2.5}};
    cuDoubleComplex *host_a_ptrs[1];
    cuDoubleComplex *host_b_ptrs[1];
    cuDoubleComplex *device_a = NULL, *device_b = NULL;
    cuDoubleComplex **device_a_ptrs = NULL, **device_b_ptrs = NULL;
    int host_pivots[2] = {0, 0};
    int *device_pivots = NULL, *device_info = NULL;
    int host_info = -1, getrs_info = -1, passed = 0;
    cublasHandle_t handle = NULL;

    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CUDA_TRY(cudaMalloc((void **)&device_b, sizeof(host_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_b_ptrs, sizeof(host_b_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_pivots, sizeof(host_pivots)));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(host_info)));
    host_a_ptrs[0] = device_a;
    host_b_ptrs[0] = device_b;
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_ptrs, host_b_ptrs, sizeof(host_b_ptrs), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCreate(&handle));
    BLAS_TRY(cublasZgetrfBatched(handle, 2, device_a_ptrs, 2,
                                  device_pivots, device_info, 1));
    CUDA_TRY(cudaMemcpy(&host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_pivots, device_pivots, sizeof(host_pivots), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_a, device_a, sizeof(host_a), cudaMemcpyDeviceToHost));
    if (host_info != 0 || host_pivots[0] != 2 || host_pivots[1] != 2 ||
        !near_c64(host_a[0], 1, 0, 1e-12) || !near_c64(host_a[1], 0, 0, 1e-12) ||
        !near_c64(host_a[2], 3, -1, 1e-12) || !near_c64(host_a[3], 2, 1, 1e-12)) {
        fprintf(stderr, "ZgetrfBatched factors/info/pivots mismatch\n");
        goto cleanup;
    }
    BLAS_TRY(cublasZgetrsBatched(handle, CUBLAS_OP_N, 2, 1,
                                  (const cuDoubleComplex *const *)device_a_ptrs, 2,
                                  device_pivots, device_b_ptrs, 2,
                                  &getrs_info, 1));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near_c64(host_b[0], 1, 1, 1e-12) ||
        !near_c64(host_b[1], 2, -0.5, 1e-12)) {
        fprintf(stderr, "ZgetrsBatched complex solution mismatch\n");
        goto cleanup;
    }
    host_b[0] = (cuDoubleComplex){2, -0.5};
    host_b[1] = (cuDoubleComplex){9.5, 1.5};
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasZgetrsBatched(handle, CUBLAS_OP_C, 2, 1,
                                  (const cuDoubleComplex *const *)device_a_ptrs, 2,
                                  device_pivots, device_b_ptrs, 2,
                                  &getrs_info, 1));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (getrs_info != 0 || !near_c64(host_b[0], 1, 1, 1e-12) ||
        !near_c64(host_b[1], 2, -0.5, 1e-12)) {
        fprintf(stderr, "ZgetrsBatched conjugate-transpose mismatch\n");
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (handle) (void)cublasDestroy(handle);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_b_ptrs) (void)cudaFree(device_b_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int run_complex_scale_float(void)
{
    cuComplex host_a[2] = {{3.0e20f, 4.0e20f}, {3.0e-30f, 4.0e-30f}};
    cuComplex host_b[2] = {{-5.0e20f, 1.0e21f}, {-5.0e-30f, 1.0e-29f}};
    const cuComplex pivot_matrices[] = {
        {0, 0}, {1e20f, 1e20f}, {1e20f, 0}, {1e20f, 0},
        {0, 0}, {1e-30f, 1e-30f}, {1e-30f, 0}, {1e-30f, 0},
    };
    cuComplex *host_a_ptrs[2];
    cuComplex *host_b_ptrs[2];
    cuComplex *device_a = NULL, *device_b = NULL;
    cuComplex **device_a_ptrs = NULL, **device_b_ptrs = NULL;
    cublasHandle_t handle = NULL;
    int *device_info = NULL, *device_pivots = NULL;
    int info = -1, passed = 0;
    int fact_info[2] = {-1, -1};
    int pivots[4] = {0};

    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(pivot_matrices)));
    CUDA_TRY(cudaMalloc((void **)&device_b, sizeof(host_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_b_ptrs, sizeof(host_b_ptrs)));
    host_a_ptrs[0] = device_a;
    host_a_ptrs[1] = device_a + 1;
    host_b_ptrs[0] = device_b;
    host_b_ptrs[1] = device_b + 1;
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_ptrs, host_b_ptrs, sizeof(host_b_ptrs), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCreate(&handle));
    BLAS_TRY(cublasCgetrsBatched(handle, CUBLAS_OP_N, 1, 1,
                                  (const cuComplex *const *)device_a_ptrs, 1,
                                  NULL, device_b_ptrs, 1, &info, 2));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (info != 0 || !near_c32(host_b[0], 1, 2, 2e-4f) ||
        !near_c32(host_b[1], 1, 2, 2e-4f)) {
        fprintf(stderr, "CgetrsBatched scaled complex division mismatch: (%g,%g), (%g,%g)\n",
                host_b[0].x, host_b[0].y, host_b[1].x, host_b[1].y);
        goto cleanup;
    }
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(fact_info)));
    CUDA_TRY(cudaMalloc((void **)&device_pivots, sizeof(pivots)));
    host_a_ptrs[1] = device_a + 4;
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a, pivot_matrices, sizeof(pivot_matrices), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCgetrfBatched(handle, 2, device_a_ptrs, 2,
                                  device_pivots, device_info, 2));
    CUDA_TRY(cudaMemcpy(fact_info, device_info, sizeof(fact_info), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(pivots, device_pivots, sizeof(pivots), cudaMemcpyDeviceToHost));
    if (fact_info[0] || fact_info[1] || pivots[0] != 2 || pivots[2] != 2) {
        fprintf(stderr, "CgetrfBatched failed complex-scale pivoting\n");
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_info) (void)cudaFree(device_info);
    if (handle) (void)cublasDestroy(handle);
    if (device_b_ptrs) (void)cudaFree(device_b_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int run_complex_scale_double(void)
{
    cuDoubleComplex host_a[2] = {{3.0e200, 4.0e200}, {3.0e-200, 4.0e-200}};
    cuDoubleComplex host_b[2] = {{-5.0e200, 1.0e201}, {-5.0e-200, 1.0e-199}};
    const cuDoubleComplex pivot_matrices[] = {
        {0, 0}, {1e200, 1e200}, {1e200, 0}, {1e200, 0},
        {0, 0}, {1e-200, 1e-200}, {1e-200, 0}, {1e-200, 0},
    };
    cuDoubleComplex *host_a_ptrs[2];
    cuDoubleComplex *host_b_ptrs[2];
    cuDoubleComplex *device_a = NULL, *device_b = NULL;
    cuDoubleComplex **device_a_ptrs = NULL, **device_b_ptrs = NULL;
    cublasHandle_t handle = NULL;
    int *device_info = NULL, *device_pivots = NULL;
    int info = -1, passed = 0;
    int fact_info[2] = {-1, -1};
    int pivots[4] = {0};

    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(pivot_matrices)));
    CUDA_TRY(cudaMalloc((void **)&device_b, sizeof(host_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_ptrs, sizeof(host_a_ptrs)));
    CUDA_TRY(cudaMalloc((void **)&device_b_ptrs, sizeof(host_b_ptrs)));
    host_a_ptrs[0] = device_a;
    host_a_ptrs[1] = device_a + 1;
    host_b_ptrs[0] = device_b;
    host_b_ptrs[1] = device_b + 1;
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_ptrs, host_b_ptrs, sizeof(host_b_ptrs), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasCreate(&handle));
    BLAS_TRY(cublasZgetrsBatched(handle, CUBLAS_OP_N, 1, 1,
                                  (const cuDoubleComplex *const *)device_a_ptrs, 1,
                                  NULL, device_b_ptrs, 1, &info, 2));
    CUDA_TRY(cudaMemcpy(host_b, device_b, sizeof(host_b), cudaMemcpyDeviceToHost));
    if (info != 0 || !near_c64(host_b[0], 1, 2, 1e-12) ||
        !near_c64(host_b[1], 1, 2, 1e-12)) {
        fprintf(stderr, "ZgetrsBatched scaled complex division mismatch: (%.17g,%.17g), (%.17g,%.17g)\n",
                host_b[0].x, host_b[0].y, host_b[1].x, host_b[1].y);
        goto cleanup;
    }
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(fact_info)));
    CUDA_TRY(cudaMalloc((void **)&device_pivots, sizeof(pivots)));
    host_a_ptrs[1] = device_a + 4;
    CUDA_TRY(cudaMemcpy(device_a_ptrs, host_a_ptrs, sizeof(host_a_ptrs), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a, pivot_matrices, sizeof(pivot_matrices), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasZgetrfBatched(handle, 2, device_a_ptrs, 2,
                                  device_pivots, device_info, 2));
    CUDA_TRY(cudaMemcpy(fact_info, device_info, sizeof(fact_info), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(pivots, device_pivots, sizeof(pivots), cudaMemcpyDeviceToHost));
    if (fact_info[0] || fact_info[1] || pivots[0] != 2 || pivots[2] != 2) {
        fprintf(stderr, "ZgetrfBatched failed complex-scale pivoting\n");
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_info) (void)cudaFree(device_info);
    if (handle) (void)cublasDestroy(handle);
    if (device_b_ptrs) (void)cudaFree(device_b_ptrs);
    if (device_a_ptrs) (void)cudaFree(device_a_ptrs);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

int main(void)
{
    if (!run_float() || !run_double() ||
        !run_complex_float() || !run_complex_double() ||
        !run_complex_scale_float() || !run_complex_scale_double())
        return 1;
    puts("cuBLAS S/D/C/Z getrfBatched + getrsBatched and complex-scale checks passed");
    return 0;
}
