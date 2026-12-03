#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include "cusolver_complex_geqrf_oracle.h"
#include "cusolver_complex_unmqr_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct nvk_complex64 {
    double x;
    double y;
} nvk_complex64;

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

static int apply_buffer_size(int fp64, cusolverDnHandle_t handle,
                             cublasSideMode_t side, cublasOperation_t trans,
                             int m, int n, int k, const void *a, int lda,
                             const void *tau, const void *c, int ldc,
                             int *lwork)
{
    if (fp64)
        return (int)cusolverDnZunmqr_bufferSize(handle, side, trans, m, n, k,
            a, lda, tau, c, ldc, lwork);
    return (int)cusolverDnCunmqr_bufferSize(handle, side, trans, m, n, k,
        a, lda, tau, c, ldc, lwork);
}

static int apply_unmqr(int fp64, cusolverDnHandle_t handle,
                       cublasSideMode_t side, cublasOperation_t trans,
                       int m, int n, int k, const void *a, int lda,
                       const void *tau, void *c, int ldc,
                       void *workspace, int lwork, int *info)
{
    if (fp64)
        return (int)cusolverDnZunmqr(handle, side, trans, m, n, k,
            a, lda, tau, c, ldc, workspace, lwork, info);
    return (int)cusolverDnCunmqr(handle, side, trans, m, n, k,
        a, lda, tau, c, ldc, workspace, lwork, info);
}

static void set_sentinel(void *matrix, int fp64, size_t index)
{
    if (fp64)
        ((cuDoubleComplex *)matrix)[index] = (cuDoubleComplex){2345.625, -6789.125};
    else
        ((cuComplex *)matrix)[index] = (cuComplex){2345.625f, -6789.125f};
}

static int sentinel_equal(const void *matrix, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)matrix)[index];
        return value.x == 2345.625 && value.y == -6789.125;
    }
    const cuComplex value = ((const cuComplex *)matrix)[index];
    return value.x == 2345.625f && value.y == -6789.125f;
}

static nvk_complex64 load_complex(const void *matrix, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)matrix)[index];
        return (nvk_complex64){value.x, value.y};
    }
    const cuComplex value = ((const cuComplex *)matrix)[index];
    return (nvk_complex64){value.x, value.y};
}

static double complex_distance(nvk_complex64 a, nvk_complex64 b)
{
    return hypot(a.x - b.x, a.y - b.y);
}

static int check_case(cusolverDnHandle_t handle, cudaStream_t stream,
                      int fp64, cublasSideMode_t side,
                      cublasOperation_t trans)
{
    const int m = side == CUBLAS_SIDE_LEFT ? 5 : 4;
    const int n = side == CUBLAS_SIDE_LEFT ? 3 : 5;
    const int order = side == CUBLAS_SIDE_LEFT ? m : n;
    const int k = order - 1;
    const int lda = order + 2;
    const int ldc = m + 2;
    const size_t width = nvk_complex_unmqr_element_size(fp64);
    const size_t a_count = (size_t)lda * (size_t)order;
    const size_t tau_count = (size_t)order;
    const size_t c_count = (size_t)ldc * (size_t)n;
    char label[96];
    (void)snprintf(label, sizeof(label), "%sunmqr side=%d trans=%d",
                    fp64 ? "Z" : "C", (int)side, (int)trans);

    void *host_a = calloc(a_count, width);
    void *host_a_snapshot = calloc(a_count, width);
    void *host_tau = calloc(tau_count, width);
    void *host_c = calloc(c_count, width);
    void *expected = calloc(c_count, width);
    void *device_a = NULL;
    void *device_tau = NULL;
    void *device_c = NULL;
    int *device_info = NULL;
    int info = 0;
    int lwork = -1;
    int passed = 0;
    if (!host_a || !host_a_snapshot || !host_tau || !host_c || !expected) {
        fprintf(stderr, "FAIL %s host allocation failed\n", label);
        goto cleanup;
    }

    for (size_t i = 0; i < a_count; ++i)
        set_sentinel(host_a, fp64, i);
    for (size_t i = 0; i < c_count; ++i)
        set_sentinel(host_c, fp64, i);
    nvk_complex_geqrf_fill(host_a, fp64, order, order, lda);
    nvk_complex_geqrf_factor(host_a, host_tau, fp64, order, order, lda);
    memcpy(host_a_snapshot, host_a, a_count * width);
    nvk_complex_unmqr_fill(host_c, fp64, m, n, ldc);
    nvk_complex_unmqr_oracle_apply(expected, host_c, fp64, side, trans,
        m, n, k, host_a, lda, host_tau, ldc);

    CUDA_CALL(cudaMalloc(&device_a, a_count * width));
    CUDA_CALL(cudaMalloc(&device_tau, tau_count * width));
    CUDA_CALL(cudaMalloc(&device_c, c_count * width));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_count * width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_tau, host_tau, tau_count * width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_c, host_c, c_count * width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x7f, sizeof(*device_info)));

    SOLVER_CALL(apply_buffer_size(fp64, handle, side, trans,
        m, n, k, device_a, lda, device_tau, device_c, ldc, &lwork));
    REQUIRE(lwork == 0, "direct-reflector implementation must report zero workspace");
    SOLVER_CALL(apply_unmqr(fp64, handle, side, trans,
        m, n, k, device_a, lda, device_tau, device_c, ldc,
        NULL, lwork, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(host_c, device_c, c_count * width,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_a, device_a, a_count * width,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "UNMQR did not write info=0");

    const double tolerance = fp64 ? 3e-11 : 8e-5;
    double max_error = 0.0;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            const size_t index = (size_t)row + (size_t)column * (size_t)ldc;
            const double error = complex_distance(
                load_complex(host_c, fp64, index),
                load_complex(expected, fp64, index));
            if (error > max_error)
                max_error = error;
        }
        for (int row = m; row < ldc; ++row)
            REQUIRE(sentinel_equal(host_c, fp64,
                (size_t)row + (size_t)column * (size_t)ldc),
                "UNMQR changed C row padding");
    }
    REQUIRE(max_error <= tolerance,
            "UNMQR output differs from independent dense-Q CPU oracle");
    REQUIRE(memcmp(host_a, host_a_snapshot, a_count * width) == 0,
            "UNMQR modified QR reflector matrix A");

    REQUIRE(apply_unmqr(fp64, handle, side, trans,
        m, n, order + 1, device_a, lda, device_tau, device_c, ldc,
        NULL, 0, device_info) == CUSOLVER_STATUS_INVALID_VALUE,
        "k greater than Q order should be rejected");
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == -6, "invalid k should write devInfo=-6");

    REQUIRE(apply_unmqr(fp64, handle, side, trans,
        m, n, k, device_a, lda, device_tau, device_c, ldc,
        NULL, -1, device_info) == CUSOLVER_STATUS_INVALID_VALUE,
        "negative lwork should be rejected");
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == -13, "negative lwork should write devInfo=-13");

    printf("PASS %s max-error=%.3e\n", label, max_error);
    passed = 1;

cleanup:
    if (device_info)
        (void)cudaFree(device_info);
    if (device_c)
        (void)cudaFree(device_c);
    if (device_tau)
        (void)cudaFree(device_tau);
    if (device_a)
        (void)cudaFree(device_a);
    free(expected);
    free(host_c);
    free(host_tau);
    free(host_a_snapshot);
    free(host_a);
    return passed;
}

int main(void)
{
    const char *label = "cusolver_complex_unmqr";
    cudaStream_t stream = NULL;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        fprintf(stderr, "FAIL %s stream creation failed\n", label);
        return 1;
    }
    cusolverDnHandle_t handle = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s handle creation failed\n", label);
        (void)cudaStreamDestroy(stream);
        return 1;
    }
    if (cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s stream assignment failed\n", label);
        (void)cusolverDnDestroy(handle);
        (void)cudaStreamDestroy(stream);
        return 1;
    }

    int passed = 1;
    for (int fp64 = 0; fp64 <= 1; ++fp64)
        for (int side = CUBLAS_SIDE_LEFT; side <= CUBLAS_SIDE_RIGHT; ++side)
            for (int trans = CUBLAS_OP_N; trans <= CUBLAS_OP_C; ++trans)
                passed &= check_case(handle, stream, fp64,
                    (cublasSideMode_t)side, (cublasOperation_t)trans);

    if (cusolverDnDestroy(handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s handle destruction failed\n", label);
        passed = 0;
    }
    if (cudaStreamDestroy(stream) != cudaSuccess) {
        fprintf(stderr, "FAIL %s stream destruction failed\n", label);
        passed = 0;
    }
    return passed ? 0 : 1;
}
