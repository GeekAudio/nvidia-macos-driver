#include "../kernels/cusolver/sytrf_host.h"
#include "../include/cuComplex.h"

#include <complex.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct test_type {
    cudaDataType type;
    const char *name;
    double tolerance;
};

static const struct test_type test_types[] = {
    {CUDA_R_32F, "S", 2e-5},
    {CUDA_R_64F, "D", 2e-12},
    {CUDA_C_32F, "C", 3e-5},
    {CUDA_C_64F, "Z", 3e-12},
};

static size_t type_width(cudaDataType type)
{
    switch (type) {
    case CUDA_R_32F: return sizeof(float);
    case CUDA_R_64F: return sizeof(double);
    case CUDA_C_32F: return sizeof(cuComplex);
    case CUDA_C_64F: return sizeof(cuDoubleComplex);
    default: return 0;
    }
}

static double complex load_value(cudaDataType type, const void *data, size_t index)
{
    switch (type) {
    case CUDA_R_32F: return ((const float *)data)[index];
    case CUDA_R_64F: return ((const double *)data)[index];
    case CUDA_C_32F: {
        const cuComplex value = ((const cuComplex *)data)[index];
        return (double)value.x + (double)value.y * I;
    }
    case CUDA_C_64F: {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return value.x + value.y * I;
    }
    default: return 0.0;
    }
}

static void store_value(cudaDataType type, void *data, size_t index, double complex value)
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

static int fail(const char *name, const char *message)
{
    fprintf(stderr, "FAIL %s: %s\n", name, message);
    return 1;
}

static int run_pivoted(const struct test_type *type, char uplo)
{
    enum { N = 3, LDA = 4, NRHS = 2, LDB = 4 };
    const size_t matrix_count = LDA * N;
    const size_t rhs_count = LDB * NRHS;
    void *a = malloc(matrix_count * type_width(type->type));
    void *b = malloc(rhs_count * type_width(type->type));
    double complex original[N * N] = {0};
    double complex expected[N * NRHS];
    int32_t pivots[N] = {0};
    int64_t generic_pivots[N] = {0};
    int info = -1, lwork = 0;
    if (!a || !b) {
        free(a); free(b);
        return fail(type->name, "allocation failed");
    }
    for (size_t i = 0; i < matrix_count; ++i)
        store_value(type->type, a, i, 77.0 + 13.0 * I);
    for (size_t i = 0; i < rhs_count; ++i)
        store_value(type->type, b, i, -91.0 + 5.0 * I);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i)
            original[i + j * N] = 0.0;
    original[0 + 1 * N] = original[1 + 0 * N] =
        type->type == CUDA_C_32F || type->type == CUDA_C_64F ? 1.0 + 0.5 * I : 1.0;
    original[2 + 2 * N] = type->type == CUDA_C_32F || type->type == CUDA_C_64F
        ? 2.0 - 0.25 * I : 2.0;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i)
            store_value(type->type, a, (size_t)i + (size_t)j * LDA,
                        original[i + j * N]);

    for (int rhs = 0; rhs < NRHS; ++rhs) {
        for (int row = 0; row < N; ++row) {
            const double complex x = (double)(row + 1) +
                (type->type == CUDA_C_32F || type->type == CUDA_C_64F
                    ? (0.2 * (rhs + 1) + 0.1 * (row - rhs) * I) : 0.0);
            expected[row + rhs * N] = x;
            double complex value = 0.0;
            for (int col = 0; col < N; ++col) {
                const double complex x_col = (double)(col + 1) +
                    (type->type == CUDA_C_32F || type->type == CUDA_C_64F
                        ? (0.2 * (rhs + 1) + 0.1 * (col - rhs) * I) : 0.0);
                value += original[row + col * N] * x_col;
            }
            store_value(type->type, b, (size_t)row + (size_t)rhs * LDB, value);
        }
    }
    if (nvk_cusolver_sytrf_host_workspace_size(type->type, N, &lwork) != 0 || lwork < N) {
        free(a); free(b);
        return fail(type->name, "workspace query failed");
    }
    if (nvk_cusolver_sytrf_host_factor(type->type, uplo, N, a, LDA,
                                       pivots, &info) != 0 || info != 0) {
        free(a); free(b);
        return fail(type->name, "pivoted factorization failed");
    }
    int has_two_by_two = 0;
    for (int i = 0; i + 1 < N; ++i) {
        generic_pivots[i] = pivots[i];
        if (pivots[i] < 0 && pivots[i] == pivots[i + 1])
            has_two_by_two = 1;
    }
    generic_pivots[N - 1] = pivots[N - 1];
    if (!has_two_by_two) {
        free(a); free(b);
        return fail(type->name, "factor did not emit a signed 2x2 pivot block");
    }
    if (nvk_cusolver_sytrs_host_solve(type->type, uplo, N, NRHS, a, LDA,
                                      generic_pivots, b, LDB, &info) != 0 || info != 0) {
        free(a); free(b);
        return fail(type->name, "pivoted solve failed");
    }
    for (int rhs = 0; rhs < NRHS; ++rhs) {
        for (int row = 0; row < N; ++row) {
            const double complex actual = load_value(type->type, b,
                (size_t)row + (size_t)rhs * LDB);
            if (cabs(actual - expected[row + rhs * N]) > type->tolerance) {
                free(a); free(b);
                return fail(type->name, "pivoted solve residual exceeded tolerance");
            }
        }
    }
    for (int j = 0; j < N; ++j) {
        const double complex padding = load_value(type->type, a, (size_t)(N) + (size_t)j * LDA);
        const double complex expected_padding =
            type->type == CUDA_C_32F || type->type == CUDA_C_64F
                ? 77.0 + 13.0 * I : 77.0;
        if (cabs(padding - expected_padding) > type->tolerance) {
            free(a); free(b);
            return fail(type->name, "factorization changed matrix padding");
        }
    }
    free(a); free(b);
    return 0;
}

static int run_no_pivot(const struct test_type *type, char uplo)
{
    enum { N = 3, LDA = 4, NRHS = 1, LDB = 4 };
    const size_t matrix_count = LDA * N;
    const size_t rhs_count = LDB * NRHS;
    void *a = malloc(matrix_count * type_width(type->type));
    void *b = malloc(rhs_count * type_width(type->type));
    double complex original[N * N] = {
        4.0, 0.2, -0.1,
        0.2, 3.0, 0.15,
        -0.1, 0.15, 2.0
    };
    const bool is_complex = type->type == CUDA_C_32F || type->type == CUDA_C_64F;
    double complex expected[N] = {
        is_complex ? 1.0 + 0.1 * I : 1.0,
        is_complex ? -2.0 + 0.2 * I : -2.0,
        is_complex ? 0.5 - 0.1 * I : 0.5
    };
    int info = -1;
    if (!a || !b) {
        free(a); free(b);
        return fail(type->name, "allocation failed");
    }
    for (size_t i = 0; i < matrix_count; ++i)
        store_value(type->type, a, i, 66.0 - 3.0 * I);
    for (size_t i = 0; i < rhs_count; ++i)
        store_value(type->type, b, i, -44.0 + 8.0 * I);
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            const double complex value = original[i + j * N] +
                ((type->type == CUDA_C_32F || type->type == CUDA_C_64F) && i == j
                    ? (0.2 * (i + 1) * I) : 0.0);
            original[i + j * N] = value;
            store_value(type->type, a, (size_t)i + (size_t)j * LDA, value);
        }
    }
    double complex rhs[N];
    for (int row = 0; row < N; ++row) {
        rhs[row] = 0.0;
        for (int col = 0; col < N; ++col)
            rhs[row] += original[row + col * N] * expected[col];
        store_value(type->type, b, (size_t)row, rhs[row]);
    }
    if (nvk_cusolver_sytrf_host_factor(type->type, uplo, N, a, LDA,
                                       NULL, &info) != 0 || info != 0) {
        free(a); free(b);
        return fail(type->name, "no-pivot factorization failed");
    }
    if (nvk_cusolver_sytrs_host_solve(type->type, uplo, N, NRHS, a, LDA,
                                      NULL, b, LDB, &info) != 0 || info != 0) {
        free(a); free(b);
        return fail(type->name, "no-pivot solve failed");
    }
    for (int i = 0; i < N; ++i) {
        if (cabs(load_value(type->type, b, (size_t)i) - expected[i]) > type->tolerance) {
            const double complex actual = load_value(type->type, b, (size_t)i);
            fprintf(stderr, "  no-pivot %s uplo=%c row=%d got=(%.9g,%.9g) want=(%.9g,%.9g)\n",
                    type->name, uplo, i, creal(actual), cimag(actual),
                    creal(expected[i]), cimag(expected[i]));
            free(a); free(b);
            return fail(type->name, "no-pivot solve residual exceeded tolerance");
        }
    }
    free(a); free(b);
    return 0;
}

static int run_singular_no_pivot(const struct test_type *type)
{
    enum { N = 2, LDA = 2 };
    void *a = calloc(N * N, type_width(type->type));
    int info = 0;
    if (!a)
        return fail(type->name, "allocation failed");
    store_value(type->type, a, 3, 1.0);
    if (nvk_cusolver_sytrf_host_factor(type->type, 'L', N, a, LDA,
                                       NULL, &info) != 0 || info != 1) {
        free(a);
        return fail(type->name, "no-pivot zero diagonal did not report info=1");
    }
    free(a);
    return 0;
}

int main(void)
{
    int failures = 0;
    for (size_t i = 0; i < sizeof(test_types) / sizeof(test_types[0]); ++i) {
        int lwork = 0;
        if (nvk_cusolver_sytrf_host_workspace_size(test_types[i].type, 0, &lwork) != 0 ||
            lwork != 1)
            failures += fail(test_types[i].name, "empty workspace query is not one element");
        for (int u = 0; u < 2; ++u) {
            const char uplo = u ? 'U' : 'L';
            failures += run_pivoted(&test_types[i], uplo);
            failures += run_no_pivot(&test_types[i], uplo);
        }
        failures += run_singular_no_pivot(&test_types[i]);
    }
    if (failures)
        return 1;
    puts("PASS CPU SYTRF/ Xsytrs oracle: S/D/C/Z, lower/upper, signed 2x2 pivots, no-pivot and complex transpose");
    return 0;
}
