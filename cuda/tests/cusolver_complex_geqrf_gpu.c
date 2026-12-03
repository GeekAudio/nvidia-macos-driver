#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include "cusolver_complex_geqrf_oracle.h"

#include <limits.h>
#include <stdint.h>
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

static cusolverStatus_t legacy_buffer_size(cusolverDnHandle_t handle,
                                           int fp64, void *a, int m, int n,
                                           int lda, int *lwork)
{
    return fp64
        ? cusolverDnZgeqrf_bufferSize(handle, m, n, a, lda, lwork)
        : cusolverDnCgeqrf_bufferSize(handle, m, n, a, lda, lwork);
}

static cusolverStatus_t legacy_geqrf(cusolverDnHandle_t handle, int fp64,
                                     void *a, int m, int n, int lda,
                                     void *tau, void *workspace, int lwork,
                                     int *info)
{
    return fp64
        ? cusolverDnZgeqrf(handle, m, n, a, lda, tau, workspace, lwork, info)
        : cusolverDnCgeqrf(handle, m, n, a, lda, tau, workspace, lwork, info);
}

static cudaDataType complex_type(int fp64)
{
    return fp64 ? CUDA_C_64F : CUDA_C_32F;
}

static int run_case(cusolverDnHandle_t handle, cusolverDnParams_t params,
                    int fp64, int generic, int m, int n, int diagonal_mode)
{
    const char *precision = fp64 ? "Z" : "C";
    const char *shape_kind = diagonal_mode == 1 ? "real diagonal"
        : diagonal_mode == 2 ? "complex diagonal" : "matrix";
    char label[80];
    (void)snprintf(label, sizeof(label), "%s %s %s %dx%d", precision,
                   generic ? "Xgeqrf" : "geqrf", shape_kind, m, n);
    const int lda = (m ? m : 1) + 2;
    const int steps = m < n ? m : n;
    const size_t width = nvk_complex_geqrf_element_size(fp64);
    const size_t matrix_bytes = (size_t)lda * (size_t)n * width;
    const size_t tau_bytes = (size_t)steps * width;
    const cudaDataType type = complex_type(fp64);
    void *host_a = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_original = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_tau = calloc(tau_bytes ? tau_bytes : 1, 1);
    void *device_a = NULL;
    void *device_tau = NULL;
    void *device_workspace = NULL;
    void *host_workspace = NULL;
    int *device_info = NULL;
    int host_info = INT_MIN;
    int legacy_lwork = INT_MIN;
    size_t device_workspace_bytes = SIZE_MAX;
    size_t host_workspace_bytes = SIZE_MAX;
    int passed = 0;

    if (!host_a || !host_original || !host_tau) {
        fprintf(stderr, "FAIL %s: host allocation failed\n", label);
        goto cleanup;
    }
    nvk_complex_geqrf_fill(host_a, fp64, m, n, lda);
    if (diagonal_mode)
        nvk_complex_geqrf_fill_diagonal(host_a, fp64, m, n, lda,
                                        diagonal_mode == 1);
    if (matrix_bytes)
        memcpy(host_original, host_a, matrix_bytes);
    if (matrix_bytes)
        CUDA_CALL(cudaMalloc(&device_a, matrix_bytes));
    if (tau_bytes)
        CUDA_CALL(cudaMalloc(&device_tau, tau_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    if (matrix_bytes)
        CUDA_CALL(cudaMemcpy(device_a, host_a, matrix_bytes,
                             cudaMemcpyHostToDevice));

    if (generic) {
        SOLVER_CALL(cusolverDnXgeqrf_bufferSize(
            handle, params, m, n, type, device_a, lda, type, device_tau, type,
            &device_workspace_bytes, &host_workspace_bytes));
        if (device_workspace_bytes != 0 || host_workspace_bytes != 0) {
            fprintf(stderr, "FAIL %s: expected zero external workspaces\n",
                    label);
            goto cleanup;
        }
        SOLVER_CALL(cusolverDnXgeqrf(
            handle, params, m, n, type, device_a, lda, type, device_tau, type,
            device_workspace, device_workspace_bytes, host_workspace,
            host_workspace_bytes, device_info));
    } else {
        SOLVER_CALL(legacy_buffer_size(handle, fp64, device_a, m, n, lda,
                                       &legacy_lwork));
        if (legacy_lwork != 0) {
            fprintf(stderr, "FAIL %s: expected zero legacy workspace\n",
                    label);
            goto cleanup;
        }
        SOLVER_CALL(legacy_geqrf(handle, fp64, device_a, m, n, lda,
                                 device_tau, NULL, legacy_lwork, device_info));
    }

    CUDA_CALL(cudaStreamSynchronize(NULL));
    if (matrix_bytes)
        CUDA_CALL(cudaMemcpy(host_a, device_a, matrix_bytes,
                             cudaMemcpyDeviceToHost));
    if (tau_bytes)
        CUDA_CALL(cudaMemcpy(host_tau, device_tau, tau_bytes,
                             cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    if (host_info != 0 || !nvk_complex_geqrf_verify(
            label, host_a, host_tau, host_original, fp64, m, n, lda)) {
        fprintf(stderr, "FAIL %s: factorization mismatch, info=%d\n",
                label, host_info);
        goto cleanup;
    }
    if (diagonal_mode) {
        for (int k = 0; k < steps; ++k) {
            const double tau_imag = fp64
                ? ((const cuDoubleComplex *)host_tau)[k].y
                : ((const cuComplex *)host_tau)[k].y;
            const double tau_real = fp64
                ? ((const cuDoubleComplex *)host_tau)[k].x
                : ((const cuComplex *)host_tau)[k].x;
            const int tau_is_zero = tau_real == 0.0 && tau_imag == 0.0;
            if ((diagonal_mode == 1 && !tau_is_zero) ||
                (diagonal_mode == 2 && tau_imag == 0.0)) {
                fprintf(stderr, "FAIL %s: reflector tau edge case\n", label);
                goto cleanup;
            }
        }
    }
    printf("PASS cuSOLVER %s, info=0, workspace=0\n", label);
    passed = 1;

cleanup:
    if (device_info) (void)cudaFree(device_info);
    if (device_workspace) (void)cudaFree(device_workspace);
    if (device_tau) (void)cudaFree(device_tau);
    if (device_a) (void)cudaFree(device_a);
    free(host_workspace);
    free(host_tau);
    free(host_original);
    free(host_a);
    return passed;
}

int main(void)
{
    static const int shapes[][2] = {
        {7, 5}, {5, 7}, {5, 5}, {0, 3}, {3, 0}
    };
    cusolverDnHandle_t handle = NULL;
    cusolverDnParams_t params = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnCreateParams(&params) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cuSOLVER create handle/params\n");
        if (handle)
            (void)cusolverDnDestroy(handle);
        return 1;
    }

    int passed = 1;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        for (int generic = 0; generic <= 1; ++generic) {
            for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i)
                passed &= run_case(handle, params, fp64, generic,
                                   shapes[i][0], shapes[i][1], 0);
            for (int diagonal_mode = 1; diagonal_mode <= 2; ++diagonal_mode)
                passed &= run_case(handle, params, fp64, generic,
                                   5, 5, diagonal_mode);
        }
    }

    size_t device_bytes = SIZE_MAX, host_bytes = SIZE_MAX;
    if (cusolverDnXgeqrf_bufferSize(handle, NULL, 7, 5, CUDA_C_32F,
            NULL, 7, CUDA_C_32F, NULL, CUDA_R_32F,
            &device_bytes, &host_bytes) != CUSOLVER_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "FAIL Xgeqrf must reject mismatched complex compute type\n");
        passed = 0;
    }
    if (cusolverDnDestroyParams(params) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroyParams\n");
        passed = 0;
    }
    if (cusolverDnDestroy(handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroy\n");
        passed = 0;
    }
    return passed ? 0 : 1;
}
