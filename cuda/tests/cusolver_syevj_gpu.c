#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include "cusolver_eigen_fixture.h"
#include "cusolver_eigen_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_CUDA(call) do { \
    cuda_status = (call); \
    if (cuda_status != cudaSuccess) { \
        fprintf(stderr, "FAIL %s:%d %s -> CUDA %d\n", \
                __FILE__, __LINE__, #call, (int)cuda_status); \
        goto cleanup; \
    } \
} while (0)

#define CHECK_SOLVER(call) do { \
    solver_status = (call); \
    if (solver_status != CUSOLVER_STATUS_SUCCESS) { \
        fprintf(stderr, "FAIL %s:%d %s -> cuSOLVER %d\n", \
                __FILE__, __LINE__, #call, (int)solver_status); \
        goto cleanup; \
    } \
} while (0)

static size_t scalar_size(int complex_values, int fp64)
{
    return nvk_cusolver_eigen_element_size(complex_values, fp64);
}

static size_t real_size(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
}

static cusolverStatus_t typed_query(int kind, cusolverDnHandle_t handle,
                                    void *a, void *w, int *lwork,
                                    syevjInfo_t params)
{
    const int n = 2;
    const int lda = 3;
    switch (kind) {
    case 0: return cusolverDnSsyevj_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, lwork, params);
    case 1: return cusolverDnDsyevj_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, lwork, params);
    case 2: return cusolverDnCheevj_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, lwork, params);
    default: return cusolverDnZheevj_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, lwork, params);
    }
}

static cusolverStatus_t typed_solve(int kind, cusolverDnHandle_t handle,
                                    void *a, void *w, void *work, int lwork,
                                    int *dev_info, syevjInfo_t params)
{
    const int n = 2;
    const int lda = 3;
    switch (kind) {
    case 0: return cusolverDnSsyevj(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, work, lwork, dev_info, params);
    case 1: return cusolverDnDsyevj(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, work, lwork, dev_info, params);
    case 2: return cusolverDnCheevj(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, work, lwork, dev_info, params);
    default: return cusolverDnZheevj(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, a, lda, w, work, lwork, dev_info, params);
    }
}

static int check_single(cusolverDnHandle_t handle, int kind)
{
    const int complex_values = kind >= 2;
    const int fp64 = kind & 1;
    const int n = 2;
    const int lda = 3;
    const size_t a_width = scalar_size(complex_values, fp64);
    const size_t w_width = real_size(fp64);
    const size_t a_bytes = (size_t)lda * n * a_width;
    const size_t w_bytes = (size_t)n * w_width;
    const double tolerance = fp64 ? 1e-12 : 1e-5;
    void *host_a = calloc(1, a_bytes);
    void *host_w = calloc(1, w_bytes);
    void *device_a = NULL;
    void *device_w = NULL;
    void *device_work = NULL;
    int *device_info = NULL;
    syevjInfo_t params = NULL;
    int lwork = -1;
    int info = -1;
    double residual = 0.0;
    int sweeps = 0;
    const double off_diagonal_imag = complex_values ? 2.0 : 0.0;
    const double complex source[4] = {3.0, 1.0 + off_diagonal_imag * I,
                                     1.0 - off_diagonal_imag * I, 1.0};
    cudaError_t cuda_status = cudaSuccess;
    cusolverStatus_t solver_status = CUSOLVER_STATUS_SUCCESS;
    int passed = 0;
    if (!host_a || !host_w)
        goto cleanup;
    for (int index = 0; index < lda * n; ++index)
        nvk_cusolver_eigen_store(host_a, complex_values, fp64, (size_t)index,
                                 1105.25 - 905.5 * I);
    nvk_cusolver_eigen_store(host_a, complex_values, fp64, 0, 3.0);
    nvk_cusolver_eigen_store(host_a, complex_values, fp64, 1, 1.0 - 2.0 * I);
    nvk_cusolver_eigen_store(host_a, complex_values, fp64, 4, 1.0);

    CHECK_SOLVER(cusolverDnCreateSyevjInfo(&params));
    CHECK_SOLVER(cusolverDnXsyevjSetTolerance(params, tolerance));
    CHECK_SOLVER(cusolverDnXsyevjSetMaxSweeps(params, 100));
    CHECK_SOLVER(cusolverDnXsyevjSetSortEig(params, 0));
    CHECK_CUDA(cudaMalloc(&device_a, a_bytes));
    CHECK_CUDA(cudaMalloc(&device_w, w_bytes));
    CHECK_CUDA(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CHECK_CUDA(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice));
    CHECK_SOLVER(typed_query(kind, handle, device_a, device_w, &lwork, params));
    if (lwork != n * n) {
        fprintf(stderr, "FAIL typed syevj workspace kind=%d got=%d\n", kind, lwork);
        goto cleanup;
    }
    CHECK_CUDA(cudaMalloc(&device_work, (size_t)lwork * a_width));
    CHECK_SOLVER(typed_solve(kind, handle, device_a, device_w, device_work,
                             lwork, device_info, params));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_w, device_w, w_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    CHECK_SOLVER(cusolverDnXsyevjGetResidual(handle, params, &residual));
    CHECK_SOLVER(cusolverDnXsyevjGetSweeps(handle, params, &sweeps));
    if (info || sweeps < 1 || !isfinite(residual) ||
        residual > tolerance * sqrt(20.0)) {
        fprintf(stderr, "FAIL typed syevj status info=%d sweeps=%d residual=%.4e\n",
                info, sweeps, residual);
        goto cleanup;
    }
    const double lower = fp64 ? ((double *)host_w)[0] : ((float *)host_w)[0];
    const double upper = fp64 ? ((double *)host_w)[1] : ((float *)host_w)[1];
    const double radius = sqrt(2.0 + off_diagonal_imag * off_diagonal_imag);
    if (!isfinite(lower) || !isfinite(upper) || lower > upper ||
        fabs(lower - (2.0 - radius)) > tolerance * 8 ||
        fabs(upper - (2.0 + radius)) > tolerance * 8) {
        fprintf(stderr, "FAIL typed syevj eigenvalues kind=%d %.8g %.8g\n",
                kind, lower, upper);
        goto cleanup;
    }
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < n; ++row) {
            double complex product = 0.0;
            for (int inner = 0; inner < n; ++inner) {
                const double complex vector = nvk_cusolver_eigen_load(
                    host_a, complex_values, fp64,
                    (size_t)inner + (size_t)column * lda);
                product += source[(size_t)row * n + inner] * vector;
            }
            const double complex vector = nvk_cusolver_eigen_load(
                host_a, complex_values, fp64,
                (size_t)row + (size_t)column * lda);
            const double value = column ? upper : lower;
            if (cabs(product - value * vector) > tolerance * 12) {
                fprintf(stderr, "FAIL typed syevj eigenvector kind=%d\n", kind);
                goto cleanup;
            }
        }
    }
    for (int column = 0; column < n; ++column) {
        const size_t padding = (size_t)(lda - 1) + (size_t)column * lda;
        const double complex value = nvk_cusolver_eigen_load(
            host_a, complex_values, fp64, padding);
        if (creal(value) != 1105.25 ||
            cimag(value) != (complex_values ? -905.5 : 0.0)) {
            fprintf(stderr, "FAIL typed syevj changed padding kind=%d\n", kind);
            goto cleanup;
        }
    }
    printf("PASS typed syevj kind=%d residual=%.3e sweeps=%d\n",
           kind, residual, sweeps);
    passed = 1;

cleanup:
    if (params)
        (void)cusolverDnDestroySyevjInfo(params);
    if (device_info) (void)cudaFree(device_info);
    if (device_work) (void)cudaFree(device_work);
    if (device_w) (void)cudaFree(device_w);
    if (device_a) (void)cudaFree(device_a);
    free(host_w);
    free(host_a);
    return passed;
}

static int check_typed_batch(cusolverDnHandle_t handle)
{
    const int n = 2;
    const int batch_size = 2;
    float host_a[8] = {3.0f, 1.0f, 1.0f, 1.0f,
                       1.0f, 0.5f, 0.5f, 4.0f};
    float host_w[4] = {0};
    int host_info[2] = {-1, -1};
    float *device_a = NULL;
    float *device_w = NULL;
    float *device_work = NULL;
    int *device_info = NULL;
    syevjInfo_t params = NULL;
    int lwork = -1;
    double residual = 0.0;
    cudaError_t cuda_status = cudaSuccess;
    cusolverStatus_t solver_status = CUSOLVER_STATUS_SUCCESS;
    int passed = 0;

    CHECK_SOLVER(cusolverDnCreateSyevjInfo(&params));
    CHECK_SOLVER(cusolverDnXsyevjSetSortEig(params, 0));
    CHECK_SOLVER(cusolverDnSsyevjBatched_bufferSize(handle,
        CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
        host_a, n, host_w, &lwork, params, batch_size));
    if (lwork != n * n * batch_size) {
        fprintf(stderr, "FAIL typed syevjBatched workspace=%d\n", lwork);
        goto cleanup;
    }
    CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CHECK_CUDA(cudaMalloc((void **)&device_w, sizeof(host_w)));
    CHECK_CUDA(cudaMalloc((void **)&device_work, (size_t)lwork * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void **)&device_info, sizeof(host_info)));
    CHECK_CUDA(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CHECK_SOLVER(cusolverDnSsyevjBatched(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, device_a, n, device_w, device_work,
        lwork, device_info, params, batch_size));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_a, device_a, sizeof(host_a), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_w, device_w, sizeof(host_w), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    if (host_info[0] || host_info[1] || host_w[0] <= host_w[1] ||
        host_w[2] >= host_w[3]) {
        fprintf(stderr, "FAIL typed syevjBatched independent result/order\n");
        goto cleanup;
    }
    if (cusolverDnXsyevjGetResidual(handle, params, &residual) !=
        CUSOLVER_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "FAIL typed syevjBatched getter must be unsupported\n");
        goto cleanup;
    }
    if (cusolverDnSsyevjBatched(handle, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, device_a, n, device_w, device_work,
        lwork - 1, device_info, params, batch_size) != CUSOLVER_STATUS_INVALID_VALUE) {
        fprintf(stderr, "FAIL typed syevjBatched accepted short workspace\n");
        goto cleanup;
    }
    int invalid_index = 0;
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&invalid_index, device_info, sizeof(invalid_index),
                          cudaMemcpyDeviceToHost));
    if (invalid_index != -8) {
        fprintf(stderr, "FAIL typed syevjBatched workspace info=%d\n", invalid_index);
        goto cleanup;
    }
    printf("PASS typed syevjBatched batch=%d sortEig=0 info=[%d,%d]\n",
           batch_size, host_info[0], host_info[1]);
    passed = 1;

cleanup:
    if (params) (void)cusolverDnDestroySyevjInfo(params);
    if (device_info) (void)cudaFree(device_info);
    if (device_work) (void)cudaFree(device_work);
    if (device_w) (void)cudaFree(device_w);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int check_generic_batch(cusolverDnHandle_t handle)
{
    const int n = 2;
    const int batch_size = 2;
    float host_a[8] = {3.0f, 1.0f, 1.0f, 1.0f,
                       1.0f, 0.5f, 0.5f, 4.0f};
    float host_w[4] = {0};
    int host_info[2] = {-1, -1};
    float *device_a = NULL;
    float *device_w = NULL;
    float *device_work = NULL;
    int *device_info = NULL;
    size_t device_bytes = SIZE_MAX;
    size_t host_bytes = SIZE_MAX;
    cudaError_t cuda_status = cudaSuccess;
    cusolverStatus_t solver_status = CUSOLVER_STATUS_SUCCESS;
    int passed = 0;

    CHECK_SOLVER(cusolverDnXsyevBatched_bufferSize(handle, NULL,
        CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
        CUDA_R_32F, host_a, n, CUDA_R_32F, host_w, CUDA_R_32F,
        &device_bytes, &host_bytes, batch_size));
    if (host_bytes || device_bytes != n * n * batch_size * sizeof(float)) {
        fprintf(stderr, "FAIL XsyevBatched workspace contract\n");
        goto cleanup;
    }
    CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CHECK_CUDA(cudaMalloc((void **)&device_w, sizeof(host_w)));
    CHECK_CUDA(cudaMalloc((void **)&device_work, device_bytes));
    CHECK_CUDA(cudaMalloc((void **)&device_info, sizeof(host_info)));
    CHECK_CUDA(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CHECK_SOLVER(cusolverDnXsyevBatched(handle, NULL,
        CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
        CUDA_R_32F, device_a, n, CUDA_R_32F, device_w, CUDA_R_32F,
        device_work, device_bytes, NULL, 0, device_info, batch_size));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_w, device_w, sizeof(host_w), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    if (host_info[0] || host_info[1] || host_w[0] >= host_w[1] ||
        host_w[2] >= host_w[3]) {
        fprintf(stderr, "FAIL XsyevBatched result/order\n");
        goto cleanup;
    }
    if (cusolverDnXsyevBatched(handle, NULL, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, n, CUDA_R_32F, device_a, n, CUDA_R_32F, device_w,
        CUDA_R_32F, device_work, device_bytes - 1, NULL, 0, device_info,
        batch_size) != CUSOLVER_STATUS_INVALID_VALUE) {
        fprintf(stderr, "FAIL XsyevBatched accepted short workspace\n");
        goto cleanup;
    }
    int invalid_index = 0;
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&invalid_index, device_info, sizeof(invalid_index),
                          cudaMemcpyDeviceToHost));
    if (invalid_index != -12) {
        fprintf(stderr, "FAIL XsyevBatched workspace info=%d\n", invalid_index);
        goto cleanup;
    }
    printf("PASS XsyevBatched batch=%d sorted info=[%d,%d]\n",
           batch_size, host_info[0], host_info[1]);
    passed = 1;

cleanup:
    if (device_info) (void)cudaFree(device_info);
    if (device_work) (void)cudaFree(device_work);
    if (device_w) (void)cudaFree(device_w);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    if (cudaSetDevice(0) != cudaSuccess) {
        fprintf(stderr, "FAIL cudaSetDevice(0)\n");
        return 1;
    }
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnCreate\n");
        return 1;
    }
    for (int kind = 0; kind < 4; ++kind) {
        if (!check_single(handle, kind)) {
            (void)cusolverDnDestroy(handle);
            return 1;
        }
    }
    if (!check_typed_batch(handle) || !check_generic_batch(handle)) {
        (void)cusolverDnDestroy(handle);
        return 1;
    }
    if (cusolverDnDestroy(handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroy\n");
        return 1;
    }
    return 0;
}
