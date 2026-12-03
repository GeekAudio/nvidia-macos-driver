#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include "cusolver_complex_geqrf_oracle.h"
#include "cusolver_complex_ungqr_oracle.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_TRY(call) do { \
    cudaError_t status_ = (call); \
    if (status_ != cudaSuccess) { \
        fprintf(stderr, "line %d: %s: CUDA %d (%s)\n", __LINE__, #call, \
                (int)status_, cudaGetErrorString(status_)); \
        goto cleanup; \
    } \
} while (0)

#define SOLVER_TRY(call) do { \
    cusolverStatus_t status_ = (call); \
    if (status_ != CUSOLVER_STATUS_SUCCESS) { \
        fprintf(stderr, "line %d: %s: cuSOLVER %d\n", __LINE__, #call, \
                (int)status_); \
        goto cleanup; \
    } \
} while (0)

static cusolverStatus_t geqrf_buffer_size(cusolverDnHandle_t handle, int fp64,
    int m, int n, void *a, int lda, int *lwork)
{
    return fp64
        ? cusolverDnZgeqrf_bufferSize(handle, m, n,
              (cuDoubleComplex *)a, lda, lwork)
        : cusolverDnCgeqrf_bufferSize(handle, m, n, (cuComplex *)a, lda, lwork);
}

static cusolverStatus_t geqrf_run(cusolverDnHandle_t handle, int fp64,
    int m, int n, void *a, int lda, void *tau, int *info)
{
    return fp64
        ? cusolverDnZgeqrf(handle, m, n, (cuDoubleComplex *)a, lda,
              (cuDoubleComplex *)tau, NULL, 0, info)
        : cusolverDnCgeqrf(handle, m, n, (cuComplex *)a, lda,
              (cuComplex *)tau, NULL, 0, info);
}

static cusolverStatus_t ungqr_buffer_size(cusolverDnHandle_t handle, int fp64,
    int m, int n, int k, const void *a, int lda, const void *tau, int *lwork)
{
    return fp64
        ? cusolverDnZungqr_bufferSize(handle, m, n, k,
              (const cuDoubleComplex *)a, lda, (const cuDoubleComplex *)tau,
              lwork)
        : cusolverDnCungqr_bufferSize(handle, m, n, k,
              (const cuComplex *)a, lda, (const cuComplex *)tau, lwork);
}

static cusolverStatus_t ungqr_run(cusolverDnHandle_t handle, int fp64,
    int m, int n, int k, void *a, int lda, const void *tau,
    void *workspace, int lwork, int *info)
{
    return fp64
        ? cusolverDnZungqr(handle, m, n, k, (cuDoubleComplex *)a, lda,
              (const cuDoubleComplex *)tau, (cuDoubleComplex *)workspace,
              lwork, info)
        : cusolverDnCungqr(handle, m, n, k, (cuComplex *)a, lda,
              (const cuComplex *)tau, (cuComplex *)workspace, lwork, info);
}

static void store_scalar(void *data, int fp64, size_t index, double real,
                         double imag)
{
    if (fp64)
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){real, imag};
    else
        ((cuComplex *)data)[index] = (cuComplex){(float)real, (float)imag};
}

static void load_scalar(const void *data, int fp64, size_t index,
                        double *real, double *imag)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        *real = value.x;
        *imag = value.y;
    } else {
        const cuComplex value = ((const cuComplex *)data)[index];
        *real = value.x;
        *imag = value.y;
    }
}

static int run_case(cusolverDnHandle_t handle, int fp64, int m,
                    int factor_columns, int output_columns, int k)
{
    const char *precision = fp64 ? "Zungqr" : "Cungqr";
    const int lda = m + 2;
    const int steps = m < factor_columns ? m : factor_columns;
    const int allocated_columns = factor_columns > output_columns
        ? factor_columns : output_columns;
    const size_t width = nvk_complex_ungqr_element_size(fp64);
    const size_t elements = (size_t)lda * (size_t)allocated_columns;
    const size_t matrix_bytes = elements * width;
    const size_t tau_bytes = (size_t)steps * width;
    const double guard_real = 12345.75;
    const double guard_imag = -23456.5;
    const double tolerance = fp64 ? 4e-10 : 8e-4;
    void *host_a = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_original = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_factor = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *host_tau = calloc(tau_bytes ? tau_bytes : 1, 1);
    void *host_q = calloc(matrix_bytes ? matrix_bytes : 1, 1);
    void *device_a = NULL, *device_tau = NULL, *device_workspace = NULL;
    int *device_info = NULL;
    int lwork_qr = -1, lwork = -1, host_info = INT_MIN;
    int passed = 0;

    if (!host_a || !host_original || !host_factor || !host_tau || !host_q) {
        fprintf(stderr, "%s host allocation failed\n", precision);
        goto cleanup;
    }
    nvk_complex_geqrf_fill(host_a, fp64, m, factor_columns, lda);
    if (matrix_bytes)
        memcpy(host_original, host_a, matrix_bytes);
    for (size_t index = 0; index < elements; ++index)
        store_scalar(host_q, fp64, index, guard_real, guard_imag);

    if (matrix_bytes)
        CUDA_TRY(cudaMalloc(&device_a, matrix_bytes));
    if (tau_bytes)
        CUDA_TRY(cudaMalloc(&device_tau, tau_bytes));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    if (matrix_bytes)
        CUDA_TRY(cudaMemcpy(device_a, host_a, matrix_bytes,
                            cudaMemcpyHostToDevice));

    SOLVER_TRY(geqrf_buffer_size(handle, fp64, m, factor_columns,
                                 device_a, lda, &lwork_qr));
    if (lwork_qr != 0) {
        fprintf(stderr, "%s geqrf workspace query was %d, expected zero\n",
                precision, lwork_qr);
        goto cleanup;
    }
    SOLVER_TRY(geqrf_run(handle, fp64, m, factor_columns, device_a, lda,
                         device_tau, device_info));
    CUDA_TRY(cudaStreamSynchronize(NULL));
    if (matrix_bytes)
        CUDA_TRY(cudaMemcpy(host_factor, device_a, matrix_bytes,
                            cudaMemcpyDeviceToHost));
    if (tau_bytes)
        CUDA_TRY(cudaMemcpy(host_tau, device_tau, tau_bytes,
                            cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                        cudaMemcpyDeviceToHost));
    if (host_info != 0) {
        fprintf(stderr, "%s geqrf wrote info=%d\n", precision, host_info);
        goto cleanup;
    }

    SOLVER_TRY(ungqr_buffer_size(handle, fp64, m, output_columns, k,
        device_a, lda, device_tau, &lwork));
    if (lwork != m * k) {
        fprintf(stderr, "%s workspace query was %d, expected %d\n",
                precision, lwork, m * k);
        goto cleanup;
    }
    if (lwork > 0) {
        CUDA_TRY(cudaMalloc(&device_workspace, (size_t)lwork * width));
        const int info_sentinel = 0x45454545;
        CUDA_TRY(cudaMemcpy(device_info, &info_sentinel, sizeof(info_sentinel),
                            cudaMemcpyHostToDevice));
        const cusolverStatus_t short_workspace = ungqr_run(handle, fp64, m,
            output_columns, k, device_a, lda, device_tau, device_workspace,
            lwork - 1, device_info);
        if (short_workspace != CUSOLVER_STATUS_INVALID_VALUE) {
            fprintf(stderr, "%s accepted undersized workspace (%d)\n",
                    precision, lwork - 1);
            goto cleanup;
        }
        CUDA_TRY(cudaStreamSynchronize(NULL));
        CUDA_TRY(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                            cudaMemcpyDeviceToHost));
        if (host_info != -9) {
            fprintf(stderr, "%s undersized workspace wrote info=%d\n",
                    precision, host_info);
            goto cleanup;
        }
        CUDA_TRY(cudaMemcpy(host_a, device_a, matrix_bytes,
                            cudaMemcpyDeviceToHost));
        if (memcmp(host_a, host_factor, matrix_bytes) != 0) {
            fprintf(stderr, "%s modified A for invalid workspace\n", precision);
            goto cleanup;
        }
    }

    if (!nvk_complex_ungqr_cpu_reference(host_q, host_factor, host_tau,
            fp64, m, output_columns, k, lda)) {
        fprintf(stderr, "%s CPU reference rejected valid case\n", precision);
        goto cleanup;
    }
    SOLVER_TRY(ungqr_run(handle, fp64, m, output_columns, k, device_a,
                         lda, device_tau, device_workspace, lwork, device_info));
    CUDA_TRY(cudaStreamSynchronize(NULL));
    if (matrix_bytes)
        CUDA_TRY(cudaMemcpy(host_a, device_a, matrix_bytes,
                            cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                        cudaMemcpyDeviceToHost));
    if (host_info != 0 || !nvk_complex_ungqr_verify(
            precision, host_a, host_factor, host_tau, host_original,
            fp64, m, output_columns, k, lda)) {
        fprintf(stderr, "%s output/info check failed (info=%d)\n",
                precision, host_info);
        goto cleanup;
    }

    for (int column = 0; column < output_columns; ++column) {
        for (int row = 0; row < lda; ++row) {
            const size_t index = (size_t)row + (size_t)column * lda;
            double actual_real, actual_imag, expected_real, expected_imag;
            load_scalar(host_a, fp64, index, &actual_real, &actual_imag);
            load_scalar(host_q, fp64, index, &expected_real, &expected_imag);
            const double error = hypot(actual_real - expected_real,
                                       actual_imag - expected_imag);
            const double scale = hypot(expected_real, expected_imag);
            if (!(error <= tolerance * (1.0 + scale))) {
                fprintf(stderr, "%s mismatch (%d,%d): got %.9g%+.9gi, "
                        "expected %.9g%+.9gi\n", precision, row, column,
                        actual_real, actual_imag, expected_real, expected_imag);
                goto cleanup;
            }
            if (row >= m && (actual_real != guard_real ||
                             actual_imag != guard_imag)) {
                fprintf(stderr, "%s changed lda padding (%d,%d)\n",
                        precision, row, column);
                goto cleanup;
            }
        }
    }
    passed = 1;

cleanup:
    if (device_workspace)
        (void)cudaFree(device_workspace);
    if (device_info)
        (void)cudaFree(device_info);
    if (device_tau)
        (void)cudaFree(device_tau);
    if (device_a)
        (void)cudaFree(device_a);
    free(host_a); free(host_original); free(host_factor); free(host_tau); free(host_q);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cusolverStatus_t status = cusolverDnCreate(&handle);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "cusolverDnCreate failed: %d\n", status);
        return EXIT_FAILURE;
    }
    const int passed = run_case(handle, 0, 5, 3, 3, 3) &&
        run_case(handle, 1, 5, 3, 3, 3) &&
        run_case(handle, 0, 4, 4, 4, 2) &&
        run_case(handle, 1, 4, 4, 4, 2) &&
        run_case(handle, 0, 4, 3, 2, 0) &&
        run_case(handle, 1, 4, 3, 2, 0);
    status = cusolverDnDestroy(handle);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "cusolverDnDestroy failed: %d\n", status);
        return EXIT_FAILURE;
    }
    if (!passed)
        return EXIT_FAILURE;
    puts("cuSOLVER complex UNGQR GPU fixture: PASS");
    return EXIT_SUCCESS;
}
