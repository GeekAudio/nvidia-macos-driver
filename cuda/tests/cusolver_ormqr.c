#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { kGuard = 2, kInfoSentinel = 0x4f4f4f4f };
static const double kPadding = -713.25;

#define REQUIRE(condition, message)                                           \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL %s at line %d: %s\n", label, __LINE__,    \
                    message);                                                  \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

#define CUDA_CALL(call)                                                        \
    do {                                                                       \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                          \
            fprintf(stderr, "FAIL %s at line %d: %s -> CUDA %d (%s)\n",      \
                    label, __LINE__, #call, (int)status_,                     \
                    cudaGetErrorString(status_));                              \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

#define SOLVER_CALL(call)                                                      \
    do {                                                                       \
        cusolverStatus_t status_ = (call);                                     \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                              \
            fprintf(stderr, "FAIL %s at line %d: %s -> cuSOLVER %d\n",      \
                    label, __LINE__, #call, (int)status_);                    \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

static size_t scalar_size(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
}

static void scalar_store(void *data, int fp64, size_t index, double value)
{
    if (fp64)
        ((double *)data)[index] = value;
    else
        ((float *)data)[index] = (float)value;
}

static double scalar_load(const void *data, int fp64, size_t index)
{
    return fp64 ? ((const double *)data)[index] : ((const float *)data)[index];
}

static double input_value(int row, int column)
{
    const int mixed = (row * 11 + column * 5 + row * column * 3) % 17 - 8;
    return (row == column ? 2.75 + row : 0.0) + (double)mixed / 13.0;
}

static double rhs_value(int row, int column)
{
    const int mixed = (row * 7 + column * 11 + row * column) % 23 - 11;
    return (double)mixed / 9.0 + (row == column ? 1.5 : 0.0);
}

static cusolverStatus_t factor_qr(cusolverDnHandle_t handle, int fp64,
                                  int m, int n, void *a, int lda, void *tau,
                                  int *info)
{
    if (fp64)
        return cusolverDnDgeqrf(handle, m, n, a, lda, tau, NULL, 0, info);
    return cusolverDnSgeqrf(handle, m, n, a, lda, tau, NULL, 0, info);
}

static cusolverStatus_t ormqr_buffer_size(cusolverDnHandle_t handle, int fp64,
                                          cublasSideMode_t side,
                                          cublasOperation_t trans,
                                          int m, int n, int k,
                                          const void *a, int lda,
                                          const void *tau, const void *c,
                                          int ldc, int *lwork)
{
    if (fp64)
        return cusolverDnDormqr_bufferSize(handle, side, trans, m, n, k,
            a, lda, tau, c, ldc, lwork);
    return cusolverDnSormqr_bufferSize(handle, side, trans, m, n, k,
        a, lda, tau, c, ldc, lwork);
}

static cusolverStatus_t apply_ormqr(cusolverDnHandle_t handle, int fp64,
                                    cublasSideMode_t side,
                                    cublasOperation_t trans,
                                    int m, int n, int k,
                                    const void *a, int lda,
                                    const void *tau, void *c, int ldc,
                                    void *workspace, int lwork, int *info)
{
    if (fp64)
        return cusolverDnDormqr(handle, side, trans, m, n, k,
            a, lda, tau, c, ldc, workspace, lwork, info);
    return cusolverDnSormqr(handle, side, trans, m, n, k,
        a, lda, tau, c, ldc, workspace, lwork, info);
}

static void build_q(double *q, const void *factor, int fp64,
                    const void *tau, int nq, int k, int lda)
{
    for (int column = 0; column < nq; ++column)
        for (int row = 0; row < nq; ++row)
            q[(size_t)row + (size_t)column * nq] = row == column ? 1.0 : 0.0;

    /* Explicitly form Q = H(0) H(1) ... H(k-1) in double precision. */
    for (int reflector = 0; reflector < k; ++reflector) {
        const double reflector_tau = scalar_load(tau, fp64, (size_t)reflector);
        for (int row = 0; row < nq; ++row) {
            double dot = q[(size_t)row + (size_t)reflector * nq];
            for (int column = reflector + 1; column < nq; ++column)
                dot += q[(size_t)row + (size_t)column * nq] *
                    scalar_load(factor, fp64,
                                (size_t)column + (size_t)reflector * lda);
            dot *= reflector_tau;
            q[(size_t)row + (size_t)reflector * nq] -= dot;
            for (int column = reflector + 1; column < nq; ++column)
                q[(size_t)row + (size_t)column * nq] -= dot *
                    scalar_load(factor, fp64,
                                (size_t)column + (size_t)reflector * lda);
        }
    }
}

static int check_case(cusolverDnHandle_t handle, cudaStream_t stream, int fp64,
                      cublasSideMode_t side, cublasOperation_t trans)
{
    const int m = 5;
    const int n = 4;
    const int nq = side == CUBLAS_SIDE_LEFT ? m : n;
    const int k = 3;
    const int lda = nq + 2;
    const int ldc = m + 2;
    const size_t width = scalar_size(fp64);
    const size_t a_elements = 2u * kGuard + (size_t)lda * k;
    const size_t tau_elements = 2u * kGuard + (size_t)k;
    const size_t c_elements = 2u * kGuard + (size_t)ldc * n;
    char label[80];
    (void)snprintf(label, sizeof(label), "%sormqr side=%d trans=%d",
                    fp64 ? "D" : "S", (int)side, (int)trans);
    void *host_a = calloc(a_elements, width);
    void *host_tau = calloc(tau_elements, width);
    void *host_factor = calloc(a_elements, width);
    void *host_c = calloc(c_elements, width);
    double *q = calloc((size_t)nq * nq, sizeof(*q));
    double *expected = calloc((size_t)m * n, sizeof(*expected));
    void *device_a = NULL;
    void *device_tau = NULL;
    void *device_c = NULL;
    int *device_info = NULL;
    int info = kInfoSentinel;
    int lwork = -1;
    int passed = 0;

    if (!host_a || !host_tau || !host_factor || !host_c || !q || !expected) {
        fprintf(stderr, "FAIL %s host allocation failed\n", label);
        goto cleanup;
    }

    for (size_t i = 0; i < a_elements; ++i)
        scalar_store(host_a, fp64, i, kPadding);
    for (size_t i = 0; i < tau_elements; ++i)
        scalar_store(host_tau, fp64, i, kPadding);
    for (int column = 0; column < k; ++column) {
        for (int row = 0; row < nq; ++row)
            scalar_store(host_a, fp64, kGuard + (size_t)row +
                (size_t)column * lda, input_value(row, column));
    }
    for (size_t i = 0; i < c_elements; ++i)
        scalar_store(host_c, fp64, i, kPadding);
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row)
            scalar_store(host_c, fp64, kGuard + (size_t)row +
                (size_t)column * ldc, rhs_value(row, column));
    }

    CUDA_CALL(cudaMalloc(&device_a, a_elements * width));
    CUDA_CALL(cudaMalloc(&device_tau, tau_elements * width));
    CUDA_CALL(cudaMalloc(&device_c, c_elements * width));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_elements * width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_tau, host_tau, tau_elements * width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_c, host_c, c_elements * width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x4f, sizeof(*device_info)));

    void *a = (char *)device_a + kGuard * width;
    void *tau = (char *)device_tau + kGuard * width;
    void *c = (char *)device_c + kGuard * width;
    SOLVER_CALL(factor_qr(handle, fp64, nq, k, a, lda, tau, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "geqrf did not write info=0");
    CUDA_CALL(cudaMemcpy(host_factor, device_a, a_elements * width,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_tau, device_tau, tau_elements * width,
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < a_elements; ++i) {
        const size_t relative = i < kGuard ? SIZE_MAX : i - kGuard;
        const size_t column = relative == SIZE_MAX
            ? SIZE_MAX : relative / (size_t)lda;
        const size_t row = relative == SIZE_MAX
            ? SIZE_MAX : relative % (size_t)lda;
        if (column >= (size_t)k || row >= (size_t)nq)
            REQUIRE(scalar_load(host_factor, fp64, i) == kPadding,
                    "geqrf changed A padding or outer guards");
    }
    for (size_t i = 0; i < tau_elements; ++i) {
        if (i < kGuard || i >= kGuard + (size_t)k)
            REQUIRE(scalar_load(host_tau, fp64, i) == kPadding,
                    "geqrf changed tau guards");
    }

    build_q(q, (char *)host_factor + kGuard * width, fp64,
            (char *)host_tau + kGuard * width, nq, k, lda);
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            double value = 0.0;
            for (int inner = 0; inner < nq; ++inner) {
                int q_row;
                int q_column;
                if (side == CUBLAS_SIDE_LEFT) {
                    q_row = trans == CUBLAS_OP_N ? row : inner;
                    q_column = trans == CUBLAS_OP_N ? inner : row;
                } else {
                    q_row = trans == CUBLAS_OP_N ? inner : column;
                    q_column = trans == CUBLAS_OP_N ? column : inner;
                }
                const double q_value = q[(size_t)q_row +
                    (size_t)q_column * nq];
                const double c_value = side == CUBLAS_SIDE_LEFT
                    ? rhs_value(inner, column) : rhs_value(row, inner);
                value += q_value * c_value;
            }
            expected[(size_t)row + (size_t)column * m] = value;
        }
    }

    SOLVER_CALL(ormqr_buffer_size(handle, fp64, side, trans, m, n, k,
        a, lda, tau, c, ldc, &lwork));
    REQUIRE(lwork == 0, "ORMQR workspace query should report zero elements");
    SOLVER_CALL(apply_ormqr(handle, fp64, side, trans, m, n, k,
        a, lda, tau, c, ldc, NULL, lwork, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(host_c, device_c, c_elements * width,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "ORMQR did not write info=0");

    const double tolerance = fp64 ? 3e-11 : 8e-5;
    double max_error = 0.0;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            const double actual = scalar_load(host_c, fp64,
                kGuard + (size_t)row + (size_t)column * ldc);
            const double error = fabs(actual - expected[(size_t)row +
                (size_t)column * m]);
            if (error > max_error)
                max_error = error;
        }
    }
    REQUIRE(max_error <= tolerance,
            "ORMQR output differs from explicit CPU Q multiplication");
    for (size_t i = 0; i < c_elements; ++i) {
        const size_t matrix_index = i < kGuard ? SIZE_MAX : i - kGuard;
        const size_t column = matrix_index == SIZE_MAX
            ? SIZE_MAX : matrix_index / (size_t)ldc;
        const size_t row = matrix_index == SIZE_MAX
            ? SIZE_MAX : matrix_index % (size_t)ldc;
        if (column >= (size_t)n || row >= (size_t)m)
            REQUIRE(scalar_load(host_c, fp64, i) == kPadding,
                    "ORMQR changed C padding or outer guards");
    }

    info = kInfoSentinel;
    const cusolverStatus_t invalid_status = apply_ormqr(handle, fp64,
        side, trans, m, n, k, a, lda, tau, c, ldc, NULL, -1, device_info);
    REQUIRE(invalid_status == CUSOLVER_STATUS_INVALID_VALUE,
            "negative lwork should return INVALID_VALUE");
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != -13)
        fprintf(stderr, "FAIL %s negative lwork wrote devInfo=%d, expected -13\n",
                label, info);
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
    free(q);
    free(host_c);
    free(host_factor);
    free(host_tau);
    free(host_a);
    return passed;
}

int main(void)
{
    const char *label = "cusolver_ormqr";
    cudaStream_t stream = NULL;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        fprintf(stderr, "FAIL %s nonblocking stream creation failed\n", label);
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
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        for (int side = CUBLAS_SIDE_LEFT; side <= CUBLAS_SIDE_RIGHT; ++side) {
            for (int trans = CUBLAS_OP_N; trans <= CUBLAS_OP_C; ++trans)
                passed &= check_case(handle, stream, fp64, (cublasSideMode_t)side,
                                     (cublasOperation_t)trans);
        }
    }
    if (cusolverDnDestroy(handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s handle destruction failed\n", label);
        (void)cudaStreamDestroy(stream);
        return 1;
    }
    if (cudaStreamDestroy(stream) != cudaSuccess) {
        fprintf(stderr, "FAIL %s stream destruction failed\n", label);
        return 1;
    }
    return passed ? 0 : 1;
}
