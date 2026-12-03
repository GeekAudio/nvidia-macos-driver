#include "cusolver_complex_geqrf_oracle.h"
#include "cusolver_complex_unmqr_oracle.h"

#include "../include/cuComplex.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct test_complex {
    double x;
    double y;
} test_complex;

static test_complex load_value(const void *data, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return (test_complex){value.x, value.y};
    }
    const cuComplex value = ((const cuComplex *)data)[index];
    return (test_complex){value.x, value.y};
}

static void store_value(void *data, int fp64, size_t index, test_complex value)
{
    if (fp64) {
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){value.x, value.y};
    } else {
        ((cuComplex *)data)[index] = (cuComplex){(float)value.x, (float)value.y};
    }
}

static test_complex add(test_complex a, test_complex b)
{
    return (test_complex){a.x + b.x, a.y + b.y};
}

static test_complex subtract(test_complex a, test_complex b)
{
    return (test_complex){a.x - b.x, a.y - b.y};
}

static test_complex multiply(test_complex a, test_complex b)
{
    return (test_complex){a.x * b.x - a.y * b.y,
                          a.x * b.y + a.y * b.x};
}

static test_complex conjugate(test_complex value)
{
    return (test_complex){value.x, -value.y};
}

static double magnitude(test_complex value)
{
    return __builtin_hypot(value.x, value.y);
}

static test_complex reflector_value(const void *a, int fp64, int reflector,
                                    int position, int lda)
{
    return position == reflector
        ? (test_complex){1.0, 0.0}
        : load_value(a, fp64,
            (size_t)position + (size_t)reflector * (size_t)lda);
}

/* Apply the compact reflector sequence directly, in LAPACK's side-dependent
 * order. This path is intentionally independent of the dense-Q oracle. */
static void sequential_apply(void *output, const void *input, int fp64,
                             int side, int trans, int m, int n, int k,
                             const void *a, int lda, const void *tau, int ldc)
{
    const size_t element_size = nvk_complex_unmqr_element_size(fp64);
    memcpy(output, input, (size_t)ldc * (size_t)n * element_size);
    const int length = side == 0 ? m : n;
    const int vector_count = side == 0 ? n : m;
    const int ascending = side == 0 ? trans != 0 : trans == 0;
    for (int step = 0; step < k; ++step) {
        const int reflector = ascending ? step : k - 1 - step;
        const test_complex raw_tau = load_value(tau, fp64, (size_t)reflector);
        const test_complex scale = trans == 2 ? conjugate(raw_tau) : raw_tau;
        for (int vector = 0; vector < vector_count; ++vector) {
            test_complex dot = {0.0, 0.0};
            for (int position = reflector; position < length; ++position) {
                const test_complex base =
                    reflector_value(a, fp64, reflector, position, lda);
                const test_complex value = side == 0
                    ? load_value(output, fp64,
                        (size_t)position + (size_t)vector * (size_t)ldc)
                    : load_value(output, fp64,
                        (size_t)vector + (size_t)position * (size_t)ldc);
                const test_complex left = side == 0
                    ? (trans == 1 ? base : conjugate(base)) : value;
                const test_complex right = side == 0
                    ? value : (trans == 1 ? conjugate(base) : base);
                dot = add(dot, multiply(left, right));
            }
            const test_complex coefficient = multiply(scale, dot);
            for (int position = reflector; position < length; ++position) {
                const test_complex base =
                    reflector_value(a, fp64, reflector, position, lda);
                const test_complex update = side == 0
                    ? (trans == 1 ? conjugate(base) : base)
                    : (trans == 1 ? base : conjugate(base));
                const size_t index = side == 0
                    ? (size_t)position + (size_t)vector * (size_t)ldc
                    : (size_t)vector + (size_t)position * (size_t)ldc;
                store_value(output, fp64, index,
                    subtract(load_value(output, fp64, index),
                             multiply(update, coefficient)));
            }
        }
    }
}

static int run_case(int fp64, int side, int trans)
{
    const int m = side == 0 ? 5 : 4;
    const int n = side == 0 ? 3 : 5;
    const int order = side == 0 ? m : n;
    const int lda = order + 2;
    const int ldc = m + 2;
    const int k = order - 1;
    const size_t element_size = nvk_complex_unmqr_element_size(fp64);
    const size_t c_count = (size_t)ldc * (size_t)n;
    void *a = calloc((size_t)lda * (size_t)order, element_size);
    void *tau = calloc((size_t)order, element_size);
    void *input = calloc(c_count, element_size);
    void *expected = calloc(c_count, element_size);
    void *sequential = calloc(c_count, element_size);
    void *adjoint_expected = trans == 1
        ? calloc(c_count, element_size) : NULL;
    if (!a || !tau || !input || !expected || !sequential ||
        (trans == 1 && !adjoint_expected))
        goto fail;

    nvk_complex_geqrf_fill(a, fp64, order, order, lda);
    nvk_complex_geqrf_factor(a, tau, fp64, order, order, lda);
    nvk_complex_unmqr_fill(input, fp64, m, n, ldc);
    nvk_complex_unmqr_oracle_apply(expected, input, fp64, side, trans,
        m, n, k, a, lda, tau, ldc);
    sequential_apply(sequential, input, fp64, side, trans,
        m, n, k, a, lda, tau, ldc);
    if (adjoint_expected)
        nvk_complex_unmqr_oracle_apply(adjoint_expected, input, fp64, side, 2,
            m, n, k, a, lda, tau, ldc);

    double max_error = 0.0;
    double transpose_adjoint_difference = 0.0;
    const double tolerance = fp64 ? 2e-12 : 5e-5;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < ldc; ++row) {
            const size_t index = (size_t)row + (size_t)column * (size_t)ldc;
            const test_complex expected_value = load_value(expected, fp64, index);
            const test_complex actual_value = load_value(sequential, fp64, index);
            const double error = magnitude(subtract(expected_value, actual_value));
            if (error > max_error)
                max_error = error;
            if (adjoint_expected && row < m) {
                const test_complex adjoint_value =
                    load_value(adjoint_expected, fp64, index);
                const double difference = magnitude(
                    subtract(expected_value, adjoint_value));
                if (difference > transpose_adjoint_difference)
                    transpose_adjoint_difference = difference;
            }
            if (row >= m && memcmp((const char *)expected + index * element_size,
                                   (const char *)sequential + index * element_size,
                                   element_size) != 0)
                max_error = 1.0;
        }
    }
    if (adjoint_expected && transpose_adjoint_difference <= 1e-4) {
        fprintf(stderr,
                "complex Q^T and Q^H fixtures are not distinct fp64=%d side=%d\n",
                fp64, side);
        goto fail;
    }
    if (max_error > tolerance) {
        fprintf(stderr, "CPU oracle mismatch fp64=%d side=%d trans=%d max=%.3g\n",
                fp64, side, trans, max_error);
        goto fail;
    }
    free(a);
    free(tau);
    free(input);
    free(expected);
    free(sequential);
    free(adjoint_expected);
    return 1;

fail:
    free(a);
    free(tau);
    free(input);
    free(expected);
    free(sequential);
    free(adjoint_expected);
    return 0;
}

int main(void)
{
    for (int fp64 = 0; fp64 <= 1; ++fp64)
        for (int side = 0; side <= 1; ++side)
            for (int trans = 0; trans <= 2; ++trans)
                if (!run_case(fp64, side, trans))
                    return 1;
    puts("complex UNMQR dense-Q CPU oracle matched sequential N/T/C cases; Q^T differs from Q^H");
    return 0;
}
