#include "../include/cusolverDn.h"
#include "../include/cuda_runtime_api.h"
#include "../include/cuComplex.h"
#include "../kernels/cusolver/sytrf_host.h"

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CALL(call)                                                       \
    do {                                                                      \
        cudaError_t status_ = (call);                                         \
        if (status_ != cudaSuccess) {                                         \
            fprintf(stderr, "FAIL %s:%d %s -> CUDA %d\n",                  \
                    __FILE__, __LINE__, #call, (int)status_);                 \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define SOLVER_CALL(call)                                                     \
    do {                                                                      \
        cusolverStatus_t status_ = (call);                                    \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                             \
            fprintf(stderr, "FAIL %s:%d %s -> cuSOLVER %d\n",              \
                    __FILE__, __LINE__, #call, (int)status_);                 \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

struct scalar_case {
    cudaDataType type;
    const char *name;
    size_t width;
    double tolerance;
};

static const struct scalar_case scalar_cases[] = {
    {CUDA_R_32F, "S", sizeof(float), 3e-5},
    {CUDA_R_64F, "D", sizeof(double), 3e-12},
    {CUDA_C_32F, "C", sizeof(cuComplex), 4e-5},
    {CUDA_C_64F, "Z", sizeof(cuDoubleComplex), 4e-12},
};

static int is_complex(cudaDataType type)
{
    return type == CUDA_C_32F || type == CUDA_C_64F;
}

static double complex load_value(cudaDataType type, const void *data, size_t index)
{
    switch (type) {
    case CUDA_R_32F: return ((const float *)data)[index];
    case CUDA_R_64F: return ((const double *)data)[index];
    case CUDA_C_32F: {
        const cuComplex value = ((const cuComplex *)data)[index];
        return value.x + value.y * I;
    }
    case CUDA_C_64F: {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return value.x + value.y * I;
    }
    default: return 0.0;
    }
}

static void store_value(cudaDataType type, void *data, size_t index,
                        double complex value)
{
    switch (type) {
    case CUDA_R_32F: ((float *)data)[index] = (float)creal(value); break;
    case CUDA_R_64F: ((double *)data)[index] = creal(value); break;
    case CUDA_C_32F:
        ((cuComplex *)data)[index] = (cuComplex){(float)creal(value), (float)cimag(value)};
        break;
    case CUDA_C_64F:
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){creal(value), cimag(value)};
        break;
    default: break;
    }
}

static cusolverStatus_t sytrf_buffer_size(
    cusolverDnHandle_t handle, cudaDataType type, int n, void *a, int lda,
    int *lwork)
{
    switch (type) {
    case CUDA_R_32F:
        return cusolverDnSsytrf_bufferSize(handle, n, (float *)a, lda, lwork);
    case CUDA_R_64F:
        return cusolverDnDsytrf_bufferSize(handle, n, (double *)a, lda, lwork);
    case CUDA_C_32F:
        return cusolverDnCsytrf_bufferSize(handle, n, (cuComplex *)a, lda, lwork);
    case CUDA_C_64F:
        return cusolverDnZsytrf_bufferSize(handle, n, (cuDoubleComplex *)a, lda, lwork);
    default:
        return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    }
}

static cusolverStatus_t sytrf_factor(
    cusolverDnHandle_t handle, cudaDataType type, cublasFillMode_t uplo,
    int n, void *a, int lda, int *ipiv, void *work, int lwork, int *info)
{
    switch (type) {
    case CUDA_R_32F:
        return cusolverDnSsytrf(handle, uplo, n, (float *)a, lda, ipiv,
                                (float *)work, lwork, info);
    case CUDA_R_64F:
        return cusolverDnDsytrf(handle, uplo, n, (double *)a, lda, ipiv,
                                (double *)work, lwork, info);
    case CUDA_C_32F:
        return cusolverDnCsytrf(handle, uplo, n, (cuComplex *)a, lda, ipiv,
                                (cuComplex *)work, lwork, info);
    case CUDA_C_64F:
        return cusolverDnZsytrf(handle, uplo, n, (cuDoubleComplex *)a, lda,
                                ipiv, (cuDoubleComplex *)work, lwork, info);
    default:
        return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    }
}

static int check_case(cusolverDnHandle_t handle, const struct scalar_case *scalar,
                      cublasFillMode_t uplo)
{
    enum { N = 4, LDA = 6, NRHS = 2, LDB = 6 };
    const size_t a_bytes = (size_t)LDA * N * scalar->width;
    const size_t b_bytes = (size_t)LDB * NRHS * scalar->width;
    const size_t pivot_bytes = (size_t)N * sizeof(int64_t);
    const double sentinel_real = 91.25;
    const double sentinel_imag = -17.5;
    const double complex off_diagonal = is_complex(scalar->type) ? 1.0 + 0.5 * I : 1.0;
    const double complex coupling_first = is_complex(scalar->type) ? 0.3 - 0.2 * I : 0.3;
    const double complex coupling_second = is_complex(scalar->type) ? -0.2 + 0.1 * I : -0.2;
    double complex original[N * N] = {0};
    double complex expected[N * NRHS];
    void *host_a = malloc(a_bytes);
    void *reference_a = malloc(a_bytes);
    void *host_b = malloc(b_bytes);
    int32_t pivots32[N] = {0};
    int32_t native_pivots32[N] = {0};
    int64_t pivots64[N] = {0};
    int host_info = -1;
    int factor_lwork = 0;
    void *device_a = NULL;
    void *device_b = NULL;
    int *device_pivots32 = NULL;
    int64_t *device_pivots = NULL;
    int *device_info = NULL;
    void *device_factor_workspace = NULL;
    void *device_workspace = NULL;
    void *host_workspace = NULL;
    cusolverStatus_t status = CUSOLVER_STATUS_INTERNAL_ERROR;
    char label[80];
    (void)snprintf(label, sizeof(label), "%s %s",
                   scalar->name, uplo == CUBLAS_FILL_MODE_UPPER ? "upper" : "lower");
    if (!host_a || !reference_a || !host_b) {
        fprintf(stderr, "FAIL %s: host allocation failed\n", label);
        goto cleanup;
    }
    for (size_t i = 0; i < a_bytes / scalar->width; ++i)
        store_value(scalar->type, host_a, i, sentinel_real + sentinel_imag * I);
    for (size_t i = 0; i < b_bytes / scalar->width; ++i)
        store_value(scalar->type, host_b, i, sentinel_real + sentinel_imag * I);
    original[0 + 1 * N] = original[1 + 0 * N] = 0.1;
    original[1 + 1 * N] = 3.0;
    original[2 + 2 * N] = 4.0;
    original[0 + 3 * N] = original[3 + 0 * N] = off_diagonal;
    original[1 + 3 * N] = original[3 + 1 * N] = coupling_first;
    original[2 + 3 * N] = original[3 + 2 * N] = coupling_second;
    for (int column = 0; column < N; ++column) {
        for (int row = 0; row < N; ++row)
            store_value(scalar->type, host_a, (size_t)row + (size_t)column * LDA,
                        original[row + column * N]);
    }
    for (int rhs = 0; rhs < NRHS; ++rhs) {
        for (int row = 0; row < N; ++row) {
            const double complex x = (double)(row + 1) +
                (is_complex(scalar->type)
                    ? 0.2 * (rhs + 1) + 0.1 * (row - rhs) * I : 0.0);
            expected[row + rhs * N] = x;
            double complex value = 0.0;
            for (int column = 0; column < N; ++column) {
                const double complex x_column = (double)(column + 1) +
                    (is_complex(scalar->type)
                        ? 0.2 * (rhs + 1) + 0.1 * (column - rhs) * I : 0.0);
                value += original[row + column * N] * x_column;
            }
            store_value(scalar->type, host_b,
                        (size_t)row + (size_t)rhs * LDB, value);
        }
    }
    memcpy(reference_a, host_a, a_bytes);
    if (nvk_cusolver_sytrf_host_factor(
            scalar->type,
            uplo == CUBLAS_FILL_MODE_UPPER ? 'U' : 'L',
            N, reference_a, LDA, pivots32, &host_info) != 0 || host_info != 0) {
        fprintf(stderr, "FAIL %s: CPU reference factorization failed\n", label);
        goto cleanup;
    }
    int has_2x2 = 0;
    int has_permuting_2x2 = 0;
    for (int i = 0; i < N; ++i)
        pivots64[i] = pivots32[i];
    for (int i = 0; i + 1 < N; ++i) {
        if (pivots32[i] < 0 && pivots32[i] == pivots32[i + 1]) {
            has_2x2 = 1;
            if (uplo == CUBLAS_FILL_MODE_LOWER)
                has_permuting_2x2 |= -pivots32[i] > i + 2;
            else
                has_permuting_2x2 |= -pivots32[i] < i;
        }
    }
    if (!has_2x2 || !has_permuting_2x2) {
        fprintf(stderr,
            "FAIL %s: reference did not produce a signed 2x2 pivot with row interchange\n",
            label);
        goto cleanup;
    }
    CUDA_CALL(cudaMalloc(&device_a, a_bytes));
    CUDA_CALL(cudaMalloc(&device_b, b_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_pivots32, (size_t)N * sizeof(*device_pivots32)));
    CUDA_CALL(cudaMalloc((void **)&device_pivots, pivot_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice));

    SOLVER_CALL(sytrf_buffer_size(handle, scalar->type, N, device_a, LDA,
                                  &factor_lwork));
    if (factor_lwork < N) {
        fprintf(stderr, "FAIL %s: SYTRF workspace query returned %d\n",
                label, factor_lwork);
        goto cleanup;
    }
    CUDA_CALL(cudaMalloc(&device_factor_workspace,
                         (size_t)factor_lwork * scalar->width));
    SOLVER_CALL(sytrf_factor(handle, scalar->type, uplo, N, device_a, LDA,
                             device_pivots32, device_factor_workspace,
                             factor_lwork, device_info));
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(native_pivots32, device_pivots32,
                         (size_t)N * sizeof(*native_pivots32), cudaMemcpyDeviceToHost));
    int factor_info = -1;
    CUDA_CALL(cudaMemcpy(&factor_info, device_info, sizeof(factor_info),
                         cudaMemcpyDeviceToHost));
    if (factor_info != host_info) {
        fprintf(stderr, "FAIL %s: SYTRF info=%d, oracle=%d\n",
                label, factor_info, host_info);
        goto cleanup;
    }
    for (int i = 0; i < N; ++i) {
        if (native_pivots32[i] != pivots32[i]) {
            fprintf(stderr, "FAIL %s: SYTRF ipiv[%d]=%d, oracle=%d\n",
                    label, i, native_pivots32[i], pivots32[i]);
            goto cleanup;
        }
        pivots64[i] = native_pivots32[i];
    }
    for (int column = 0; column < N; ++column) {
        for (int row = 0; row < N; ++row) {
            if ((uplo == CUBLAS_FILL_MODE_LOWER && row < column) ||
                (uplo == CUBLAS_FILL_MODE_UPPER && row > column))
                continue;
            const size_t at = (size_t)row + (size_t)column * LDA;
            const double complex actual = load_value(scalar->type, host_a, at);
            const double complex reference = load_value(scalar->type, reference_a, at);
            if (cabs(actual - reference) >
                scalar->tolerance * (1.0 + cabs(reference))) {
                fprintf(stderr,
                    "FAIL %s: SYTRF factor[%d,%d]=(%.9g,%.9g), oracle=(%.9g,%.9g)\n",
                    label, row, column, creal(actual), cimag(actual),
                    creal(reference), cimag(reference));
                goto cleanup;
            }
        }
    }
    CUDA_CALL(cudaMemcpy(device_pivots, pivots64, pivot_bytes,
                         cudaMemcpyHostToDevice));

    size_t device_bytes = SIZE_MAX, host_bytes = SIZE_MAX;
    SOLVER_CALL(cusolverDnXsytrs_bufferSize(
        handle, uplo, N, NRHS, scalar->type, device_a, LDA, device_pivots,
        scalar->type, device_b, LDB, &device_bytes, &host_bytes));
    if (device_bytes) {
        CUDA_CALL(cudaMalloc(&device_workspace, device_bytes));
    }
    if (host_bytes) {
        host_workspace = malloc(host_bytes);
        if (!host_workspace) {
            fprintf(stderr, "FAIL %s: host workspace allocation failed\n", label);
            goto cleanup;
        }
    }
    SOLVER_CALL(cusolverDnXsytrs(
        handle, uplo, N, NRHS, scalar->type, device_a, LDA, device_pivots,
        scalar->type, device_b, LDB, device_workspace, device_bytes,
        host_workspace, host_bytes, device_info));
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(host_b, device_b, b_bytes, cudaMemcpyDeviceToHost));
    int info = -1;
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0) {
        fprintf(stderr, "FAIL %s: device info=%d\n", label, info);
        goto cleanup;
    }
    for (int rhs = 0; rhs < NRHS; ++rhs) {
        for (int row = 0; row < N; ++row) {
            const double complex actual = load_value(
                scalar->type, host_b, (size_t)row + (size_t)rhs * LDB);
            if (cabs(actual - expected[row + rhs * N]) > scalar->tolerance) {
                fprintf(stderr,
                    "FAIL %s: x[%d,%d] got=(%.9g,%.9g) expected=(%.9g,%.9g)\n",
                    label, row, rhs, creal(actual), cimag(actual),
                    creal(expected[row + rhs * N]), cimag(expected[row + rhs * N]));
                goto cleanup;
            }
        }
        const double complex expected_padding = is_complex(scalar->type)
            ? sentinel_real + sentinel_imag * I : sentinel_real;
        for (int row = N; row < LDB; ++row) {
            const double complex padding = load_value(
                scalar->type, host_b, (size_t)row + (size_t)rhs * LDB);
            if (cabs(padding - expected_padding) > scalar->tolerance) {
                fprintf(stderr, "FAIL %s: solve overwrote RHS padding\n", label);
                goto cleanup;
            }
        }
    }
    printf("PASS GPU SYTRF+Xsytrs %s %s: signed 2x2 pivot, factor oracle, transpose residual\n",
           scalar->name, uplo == CUBLAS_FILL_MODE_UPPER ? "upper" : "lower");
    status = CUSOLVER_STATUS_SUCCESS;

cleanup:
    if (device_factor_workspace) (void)cudaFree(device_factor_workspace);
    if (device_workspace) (void)cudaFree(device_workspace);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_pivots32) (void)cudaFree(device_pivots32);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    free(host_workspace);
    free(host_b);
    free(reference_a);
    free(host_a);
    return status == CUSOLVER_STATUS_SUCCESS ? 0 : 1;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cusolverStatus_t status = cusolverDnCreate(&handle);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnCreate -> cuSOLVER %d\n", (int)status);
        return 1;
    }
    int failures = 0;
    for (size_t i = 0; i < sizeof(scalar_cases) / sizeof(scalar_cases[0]); ++i) {
        failures += check_case(handle, &scalar_cases[i], CUBLAS_FILL_MODE_LOWER);
        failures += check_case(handle, &scalar_cases[i], CUBLAS_FILL_MODE_UPPER);
    }
    status = cusolverDnDestroy(handle);
    if (status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroy -> cuSOLVER %d\n", (int)status);
        failures++;
    }
    if (failures)
        return 1;
    puts("PASS GPU native SYTRF+Xsytrs S/D/C/Z, lower/upper, signed 2x2 pivots");
    return 0;
}
