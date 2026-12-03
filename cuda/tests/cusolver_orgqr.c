#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: CUDA %d (%s)\n", operation, status,
            cudaGetErrorString(status));
    return 0;
}

static int check_solver(cusolverStatus_t status, const char *operation)
{
    if (status == CUSOLVER_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: cuSOLVER %d\n", operation, status);
    return 0;
}

static size_t scalar_size(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
}

static void scalar_store(void *buffer, int fp64, size_t index, double value)
{
    if (fp64)
        ((double *)buffer)[index] = value;
    else
        ((float *)buffer)[index] = (float)value;
}

static double scalar_load(const void *buffer, int fp64, size_t index)
{
    return fp64 ? ((const double *)buffer)[index] : ((const float *)buffer)[index];
}

static double input_value(int row, int column)
{
    const int mixed = (row * 13 + column * 7 + row * column * 3) % 17 - 8;
    return (row == column ? 2.0 + row : 0.0) + (double)mixed / 13.0;
}

static cusolverStatus_t qr_buffer_size(cusolverDnHandle_t handle, int fp64,
                                      int m, int n, void *a, int lda, int *lwork)
{
    if (fp64)
        return cusolverDnDgeqrf_bufferSize(handle, m, n, a, lda, lwork);
    return cusolverDnSgeqrf_bufferSize(handle, m, n, a, lda, lwork);
}

static cusolverStatus_t qr_factor(cusolverDnHandle_t handle, int fp64,
                                 int m, int n, void *a, int lda, void *tau,
                                 int *info)
{
    if (fp64)
        return cusolverDnDgeqrf(handle, m, n, a, lda, tau, NULL, 0, info);
    return cusolverDnSgeqrf(handle, m, n, a, lda, tau, NULL, 0, info);
}

static cusolverStatus_t orgqr_buffer_size(cusolverDnHandle_t handle, int fp64,
                                          int m, int n, int k, void *a, int lda,
                                          void *tau, int *lwork)
{
    if (fp64)
        return cusolverDnDorgqr_bufferSize(handle, m, n, k, a, lda, tau, lwork);
    return cusolverDnSorgqr_bufferSize(handle, m, n, k, a, lda, tau, lwork);
}

static cusolverStatus_t form_q(cusolverDnHandle_t handle, int fp64,
                               int m, int n, int k, void *a, int lda,
                               const void *tau, void *workspace, int lwork,
                               int *info)
{
    if (fp64)
        return cusolverDnDorgqr(handle, m, n, k, a, lda, tau, workspace,
                                lwork, info);
    return cusolverDnSorgqr(handle, m, n, k, a, lda, tau, workspace,
                            lwork, info);
}

static int check_orgqr_case(cusolverDnHandle_t handle, int fp64,
                            int m, int factor_columns, int output_columns)
{
    const int k = m < factor_columns ? m : factor_columns;
    const int lda = m + 2;
    const int allocated_columns = factor_columns > output_columns
        ? factor_columns : output_columns;
    const size_t width = scalar_size(fp64);
    const size_t matrix_elements = (size_t)lda * allocated_columns;
    const size_t guard = 2;
    const double padding = 3456.75;
    const double outer_guard = -789.125;
    const char *precision = fp64 ? "Dorgqr" : "Sorgqr";
    void *host_a = calloc(matrix_elements + 2 * guard, width);
    void *host_factor = calloc(matrix_elements + 2 * guard, width);
    void *host_tau = calloc((size_t)k + 2 * guard, width);
    void *host_q = calloc(matrix_elements + 2 * guard, width);
    void *host_workspace = NULL;
    double *original = calloc((size_t)m * factor_columns, sizeof(*original));
    double *r = calloc((size_t)k * factor_columns, sizeof(*r));
    void *device_a = NULL;
    void *device_tau = NULL;
    void *device_workspace = NULL;
    int *device_info = NULL;
    int lwork = -1;
    int info = 0x45454545;
    int passed = 0;

#define CUDA_TRY(call) do { if (!check_cuda((call), #call)) goto cleanup; } while (0)
#define SOLVER_TRY(call) do { if (!check_solver((call), #call)) goto cleanup; } while (0)

    if (!host_a || !host_factor || !host_tau || !host_q || !original || !r) {
        fprintf(stderr, "host allocation failed for %s %dx%d\n", precision, m,
                factor_columns);
        goto cleanup;
    }
    for (size_t index = 0; index < matrix_elements + 2 * guard; ++index)
        scalar_store(host_a, fp64, index, outer_guard);
    for (size_t index = 0; index < (size_t)k + 2 * guard; ++index)
        scalar_store(host_tau, fp64, index, outer_guard);
    for (int column = 0; column < allocated_columns; ++column) {
        for (int row = 0; row < lda; ++row) {
            const double value = column < factor_columns && row < m
                ? input_value(row, column) : padding;
            scalar_store(host_a, fp64, guard + (size_t)row +
                         (size_t)column * lda, value);
            if (column < factor_columns && row < m)
                original[(size_t)row + (size_t)column * m] = value;
        }
    }

    CUDA_TRY(cudaMalloc(&device_a, (matrix_elements + 2 * guard) * width));
    CUDA_TRY(cudaMalloc(&device_tau, ((size_t)k + 2 * guard) * width));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_TRY(cudaMemcpy(device_a, host_a, (matrix_elements + 2 * guard) * width,
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_tau, host_tau, ((size_t)k + 2 * guard) * width,
                        cudaMemcpyHostToDevice));
    SOLVER_TRY(qr_buffer_size(handle, fp64, m, factor_columns,
                              (char *)device_a + guard * width, lda, &lwork));
    if (lwork != 0) {
        fprintf(stderr, "%s geqrf workspace query returned %d\n", precision, lwork);
        goto cleanup;
    }
    SOLVER_TRY(qr_factor(handle, fp64, m, factor_columns,
                         (char *)device_a + guard * width, lda,
                         (char *)device_tau + guard * width, device_info));
    CUDA_TRY(cudaMemcpy(host_factor, device_a,
                        (matrix_elements + 2 * guard) * width,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_tau, device_tau,
                        ((size_t)k + 2 * guard) * width,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0) {
        fprintf(stderr, "%s geqrf wrote info=%d\n", precision, info);
        goto cleanup;
    }
    for (int column = 0; column < factor_columns; ++column) {
        for (int row = 0; row < k; ++row) {
            const double value = row <= column
                ? scalar_load(host_factor, fp64,
                              guard + (size_t)row + (size_t)column * lda)
                : 0.0;
            r[(size_t)row + (size_t)column * k] = value;
        }
    }

    lwork = -1;
    SOLVER_TRY(orgqr_buffer_size(handle, fp64, m, output_columns, k,
                                 (char *)device_a + guard * width, lda,
                                 (char *)device_tau + guard * width, &lwork));
    if (lwork != m * k) {
        fprintf(stderr, "%s workspace query returned %d, expected %d\n",
                precision, lwork, m * k);
        goto cleanup;
    }
    host_workspace = calloc((size_t)lwork + 2 * guard, width);
    if (!host_workspace) {
        fprintf(stderr, "%s host workspace allocation failed\n", precision);
        goto cleanup;
    }
    for (size_t index = 0; index < (size_t)lwork + 2 * guard; ++index)
        scalar_store(host_workspace, fp64, index, outer_guard);
    CUDA_TRY(cudaMalloc(&device_workspace, ((size_t)lwork + 2 * guard) * width));
    CUDA_TRY(cudaMemcpy(device_workspace, host_workspace,
                        ((size_t)lwork + 2 * guard) * width,
                        cudaMemcpyHostToDevice));
    void *workspace = (char *)device_workspace + guard * width;
    SOLVER_TRY(form_q(handle, fp64, m, output_columns, k,
                      (char *)device_a + guard * width, lda,
                      (char *)device_tau + guard * width, workspace, lwork,
                      device_info));
    CUDA_TRY(cudaMemcpy(host_q, device_a,
                        (matrix_elements + 2 * guard) * width,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_tau, device_tau,
                        ((size_t)k + 2 * guard) * width,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_workspace, device_workspace,
                        ((size_t)lwork + 2 * guard) * width,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0) {
        fprintf(stderr, "%s orgqr wrote info=%d\n", precision, info);
        goto cleanup;
    }

    const double tolerance = fp64 ? 2.0e-11 : 5.0e-5;
    double max_residual = 0.0;
    double max_orthogonality = 0.0;
    for (int column = 0; column < factor_columns; ++column) {
        for (int row = 0; row < m; ++row) {
            double reconstructed = 0.0;
            for (int inner = 0; inner < k; ++inner)
                reconstructed += scalar_load(host_q, fp64,
                    guard + (size_t)row + (size_t)inner * lda) *
                    r[(size_t)inner + (size_t)column * k];
            const double difference = fabs(reconstructed -
                original[(size_t)row + (size_t)column * m]);
            if (difference > max_residual)
                max_residual = difference;
        }
    }
    for (int left = 0; left < output_columns; ++left) {
        for (int right = 0; right < output_columns; ++right) {
            double product = 0.0;
            for (int row = 0; row < m; ++row)
                product += scalar_load(host_q, fp64,
                    guard + (size_t)row + (size_t)left * lda) *
                    scalar_load(host_q, fp64,
                    guard + (size_t)row + (size_t)right * lda);
            const double expected = left == right ? 1.0 : 0.0;
            const double difference = fabs(product - expected);
            if (difference > max_orthogonality)
                max_orthogonality = difference;
        }
    }
    if (max_residual > tolerance || max_orthogonality > tolerance) {
        fprintf(stderr, "%s %dx%d k=%d residual %.3g orthogonality %.3g\n",
                precision, m, factor_columns, k, max_residual, max_orthogonality);
        goto cleanup;
    }
    for (size_t index = 0; index < guard; ++index) {
        if (scalar_load(host_q, fp64, index) != outer_guard ||
            scalar_load(host_q, fp64, matrix_elements + guard + index) != outer_guard ||
            scalar_load(host_tau, fp64, index) != outer_guard ||
            scalar_load(host_tau, fp64, (size_t)k + guard + index) != outer_guard) {
            fprintf(stderr, "%s changed matrix or tau guards\n", precision);
            goto cleanup;
        }
        if (scalar_load(host_workspace, fp64, index) != outer_guard ||
            scalar_load(host_workspace, fp64, (size_t)lwork + guard + index) !=
                outer_guard) {
            fprintf(stderr, "%s changed workspace guards\n", precision);
            goto cleanup;
        }
    }
    for (int column = 0; column < output_columns; ++column) {
        for (int row = m; row < lda; ++row) {
            if (scalar_load(host_q, fp64,
                    guard + (size_t)row + (size_t)column * lda) != padding) {
                fprintf(stderr, "%s changed lda padding at (%d,%d)\n",
                        precision, row, column);
                goto cleanup;
            }
        }
    }
    passed = 1;
    printf("PASS %s m=%d factor-columns=%d output-columns=%d k=%d workspace=%d "
           "residual=%.3g orthogonality=%.3g\n", precision, m,
           factor_columns, output_columns, k, lwork, max_residual,
           max_orthogonality);

cleanup:
    if (device_info)
        cudaFree(device_info);
    if (device_workspace)
        cudaFree(device_workspace);
    if (device_tau)
        cudaFree(device_tau);
    if (device_a)
        cudaFree(device_a);
    free(host_a);
    free(host_factor);
    free(host_tau);
    free(host_q);
    free(host_workspace);
    free(original);
    free(r);
    return passed;
#undef CUDA_TRY
#undef SOLVER_TRY
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    if (!check_cuda(cudaFree(NULL), "initialize CUDA"))
        return 1;
    if (!check_solver(cusolverDnCreate(&handle), "cusolverDnCreate"))
        return 1;
    const int passed =
        check_orgqr_case(handle, 0, 7, 5, 7) &&
        check_orgqr_case(handle, 0, 5, 7, 5) &&
        check_orgqr_case(handle, 1, 7, 5, 7) &&
        check_orgqr_case(handle, 1, 5, 7, 5);
    if (!check_solver(cusolverDnDestroy(handle), "cusolverDnDestroy"))
        return 1;
    return passed ? 0 : 1;
}
