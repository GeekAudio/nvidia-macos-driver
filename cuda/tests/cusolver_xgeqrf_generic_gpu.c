#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include "cusolver_xgeqrf_generic_oracle.h"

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

static int run_case(cusolverDnHandle_t handle, int fp64, int m, int n)
{
    const char *precision = fp64 ? "FP64" : "FP32";
    char label[64];
    (void)snprintf(label, sizeof(label), "%s %dx%d", precision, m, n);
    const int lda = (m ? m : 1) + 2;
    const int steps = m < n ? m : n;
    const size_t width = nvk_xgeqrf_oracle_scalar_size(fp64);
    const cudaDataType type = fp64 ? CUDA_R_64F : CUDA_R_32F;
    const size_t matrix_bytes = (size_t)lda * (size_t)n * width;
    const size_t tau_bytes = (size_t)steps * width;
    void *host_a = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_original = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_tau = calloc(tau_bytes ? tau_bytes : 1, 1);
    void *device_a = NULL;
    void *device_tau = NULL;
    void *device_workspace = NULL;
    void *host_workspace = NULL;
    int *device_info = NULL;
    int host_info = INT_MIN;
    size_t device_workspace_bytes = SIZE_MAX;
    size_t host_workspace_bytes = SIZE_MAX;
    int passed = 0;

    if (!host_a || !host_original || !host_tau) {
        fprintf(stderr, "FAIL %s: host allocation failed\n", label);
        goto cleanup;
    }
    nvk_xgeqrf_oracle_fill(host_a, fp64, m, n, lda);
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

    SOLVER_CALL(cusolverDnXgeqrf_bufferSize(
        handle, NULL, m, n, type, device_a, lda, type, device_tau, type,
        &device_workspace_bytes, &host_workspace_bytes));
    if (device_workspace_bytes != 0 || host_workspace_bytes != 0) {
        fprintf(stderr, "FAIL %s: expected zero external workspaces\n", label);
        goto cleanup;
    }
    SOLVER_CALL(cusolverDnXgeqrf(
        handle, NULL, m, n, type, device_a, lda, type, device_tau, type,
        device_workspace, device_workspace_bytes,
        host_workspace, host_workspace_bytes, device_info));
    CUDA_CALL(cudaStreamSynchronize(NULL));
    if (matrix_bytes)
        CUDA_CALL(cudaMemcpy(host_a, device_a, matrix_bytes,
                             cudaMemcpyDeviceToHost));
    if (tau_bytes)
        CUDA_CALL(cudaMemcpy(host_tau, device_tau, tau_bytes,
                             cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    if (host_info != 0 || !nvk_xgeqrf_oracle_verify(
            label, host_a, host_tau, host_original, fp64, m, n, lda)) {
        fprintf(stderr, "FAIL %s: generic geqrf result mismatch, info=%d\n",
                label, host_info);
        goto cleanup;
    }
    printf("PASS cuSOLVER Xgeqrf %s, info=0, workspace=0\n", label);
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
    static const int shapes[][2] = {{7, 5}, {5, 7}, {0, 5}, {5, 0}};
    cusolverDnHandle_t handle = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnCreate\n");
        return 1;
    }

    int passed = 1;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i)
            passed &= run_case(handle, fp64, shapes[i][0], shapes[i][1]);
    }

    size_t device_bytes = SIZE_MAX, host_bytes = SIZE_MAX;
    if (cusolverDnXgeqrf_bufferSize(handle, NULL, 7, 5, CUDA_C_32F,
            NULL, 7, CUDA_C_32F, NULL, CUDA_C_32F,
            &device_bytes, &host_bytes) != CUSOLVER_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "FAIL Xgeqrf must reject unimplemented complex types\n");
        passed = 0;
    }
    if (cusolverDnXgeqrf_bufferSize(handle, NULL,
            (int64_t)UINT32_MAX + 1, 1, CUDA_R_32F, NULL,
            (int64_t)UINT32_MAX + 1, CUDA_R_32F, NULL, CUDA_R_32F,
            &device_bytes, &host_bytes) != CUSOLVER_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "FAIL Xgeqrf must reject dimensions beyond kernel ABI\n");
        passed = 0;
    }
    if (cusolverDnDestroy(handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroy\n");
        passed = 0;
    }
    return passed ? 0 : 1;
}
