#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kGuard = 2, kInfoSentinel = 0x5a5a5a5a };
static const double kPadding = 12345.75;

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
    const int mixed = (row * 13 + column * 7 + row * column * 3) % 19 - 9;
    return (row == column ? 2.5 + row : 0.0) + (double)mixed / 11.0;
}

static int reconstruct_and_check(const char *label, const void *factor, int fp64,
                                 const void *tau, const void *original,
                                 int m, int n, int lda)
{
    const int steps = m < n ? m : n;
    const size_t q_elements = (size_t)m * m;
    double *q = calloc(q_elements ? q_elements : 1, sizeof(*q));
    if (!q)
        return 0;
    for (int i = 0; i < m; ++i)
        q[(size_t)i + (size_t)i * m] = 1.0;

    for (int k = 0; k < steps; ++k) {
        const double reflector_tau = scalar_load(tau, fp64, (size_t)k);
        for (int row = 0; row < m; ++row) {
            double dot = q[(size_t)row + (size_t)k * m];
            for (int column = k + 1; column < m; ++column) {
                const double v = scalar_load(factor, fp64,
                                             (size_t)column + (size_t)k * lda);
                dot += q[(size_t)row + (size_t)column * m] * v;
            }
            dot *= reflector_tau;
            q[(size_t)row + (size_t)k * m] -= dot;
            for (int column = k + 1; column < m; ++column) {
                const double v = scalar_load(factor, fp64,
                                             (size_t)column + (size_t)k * lda);
                q[(size_t)row + (size_t)column * m] -= dot * v;
            }
        }
    }

    double max_residual = 0.0;
    double max_input = 0.0;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            double reconstructed = 0.0;
            for (int k = 0; k < steps && k <= column; ++k)
                reconstructed += q[(size_t)row + (size_t)k * m] *
                    scalar_load(factor, fp64, (size_t)k + (size_t)column * lda);
            const double expected = scalar_load(original, fp64,
                                                (size_t)row + (size_t)column * lda);
            const double residual = fabs(reconstructed - expected);
            if (residual > max_residual)
                max_residual = residual;
            if (fabs(expected) > max_input)
                max_input = fabs(expected);
        }
    }
    double max_orthogonality = 0.0;
    for (int column = 0; column < m; ++column) {
        for (int other = 0; other < m; ++other) {
            double dot = 0.0;
            for (int row = 0; row < m; ++row)
                dot += q[(size_t)row + (size_t)column * m] *
                       q[(size_t)row + (size_t)other * m];
            const double error = fabs(dot - (column == other ? 1.0 : 0.0));
            if (error > max_orthogonality)
                max_orthogonality = error;
        }
    }
    const double tolerance = fp64 ? 2e-11 : 8e-5;
    const int okay = max_residual <= tolerance * fmax(1.0, max_input) &&
                     max_orthogonality <= tolerance;
    if (!okay)
        fprintf(stderr, "FAIL %s CPU QR reconstruction residual %.3e, "
                        "orthogonality %.3e\n",
                label, max_residual, max_orthogonality);
    free(q);
    return okay;
}

static int run_case(cusolverDnHandle_t handle, int fp64, int m, int n)
{
    const char *precision = fp64 ? "Dgeqrf" : "Sgeqrf";
    char label[64];
    (void)snprintf(label, sizeof(label), "%s %dx%d", precision, m, n);
    const int lda = (m ? m : 1) + kGuard;
    const int steps = m < n ? m : n;
    const size_t width = scalar_size(fp64);
    const size_t matrix_elements = (size_t)lda * n;
    const size_t matrix_bytes = matrix_elements * width;
    const size_t tau_bytes = (size_t)steps * width;
    void *host_a = calloc(matrix_elements ? matrix_elements : 1, width);
    void *host_original = calloc(matrix_elements ? matrix_elements : 1, width);
    void *host_tau = calloc((size_t)(steps ? steps : 1), width);
    void *device_a = NULL;
    void *device_tau = NULL;
    int *device_info = NULL;
    int host_info = kInfoSentinel;
    int lwork = -1;
    int okay = 0;

    if (!host_a || !host_original || !host_tau) {
        fprintf(stderr, "FAIL %s host allocation failed\n", label);
        goto cleanup;
    }
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            const double value = row < m ? input_value(row, column) : kPadding;
            scalar_store(host_a, fp64, (size_t)row + (size_t)column * lda, value);
            scalar_store(host_original, fp64,
                         (size_t)row + (size_t)column * lda, value);
        }
    }
    if (matrix_bytes)
        CUDA_CALL(cudaMalloc(&device_a, matrix_bytes));
    if (tau_bytes)
        CUDA_CALL(cudaMalloc(&device_tau, tau_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    if (matrix_bytes)
        CUDA_CALL(cudaMemcpy(device_a, host_a, matrix_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x5a, sizeof(*device_info)));

    cusolverStatus_t status = fp64
        ? cusolverDnDgeqrf_bufferSize(handle, m, n, device_a, lda, &lwork)
        : cusolverDnSgeqrf_bufferSize(handle, m, n, device_a, lda, &lwork);
    REQUIRE(status == CUSOLVER_STATUS_SUCCESS, "geqrf buffer-size query failed");
    REQUIRE(lwork == 0, "workspace query must report the no-workspace kernel");
    status = fp64
        ? cusolverDnDgeqrf(handle, m, n, device_a, lda, device_tau, NULL, lwork,
                           device_info)
        : cusolverDnSgeqrf(handle, m, n, device_a, lda, device_tau, NULL, lwork,
                           device_info);
    REQUIRE(status == CUSOLVER_STATUS_SUCCESS, "geqrf launch failed");
    if (matrix_bytes)
        CUDA_CALL(cudaMemcpy(host_a, device_a, matrix_bytes, cudaMemcpyDeviceToHost));
    if (tau_bytes)
        CUDA_CALL(cudaMemcpy(host_tau, device_tau, tau_bytes, cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    REQUIRE(host_info == 0, "geqrf device info must be zero");
    for (int column = 0; column < n; ++column)
        for (int row = m; row < lda; ++row)
            REQUIRE(scalar_load(host_a, fp64, (size_t)row + (size_t)column * lda) ==
                        kPadding,
                    "geqrf changed leading-dimension padding");
    REQUIRE(reconstruct_and_check(label, host_a, fp64, host_tau, host_original,
                                  m, n, lda),
            "CPU Q/R reconstruction failed");
    printf("PASS cuSOLVER %s workspace=0, info=0, CPU reconstruction\n", label);
    okay = 1;

cleanup:
    if (device_info) (void)cudaFree(device_info);
    if (device_tau) (void)cudaFree(device_tau);
    if (device_a) (void)cudaFree(device_a);
    free(host_tau);
    free(host_original);
    free(host_a);
    return okay;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnCreate\n");
        return 1;
    }
    int passed = run_case(handle, 0, 7, 5) && run_case(handle, 0, 5, 7) &&
                 run_case(handle, 0, 0, 5) && run_case(handle, 0, 5, 0) &&
                 run_case(handle, 1, 7, 5) && run_case(handle, 1, 5, 7) &&
                 run_case(handle, 1, 0, 5) && run_case(handle, 1, 5, 0);
    const cusolverStatus_t destroy_status = cusolverDnDestroy(handle);
    if (destroy_status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroy: %d\n", (int)destroy_status);
        return 1;
    }
    return passed ? 0 : 1;
}
