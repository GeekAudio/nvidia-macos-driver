#ifndef NVK_TEST_CUBLAS_TRSM_TYPED_ORACLE_H
#define NVK_TEST_CUBLAS_TRSM_TYPED_ORACLE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct nvk_trsm_test_value {
    double real;
    double imag;
} nvk_trsm_test_value;

static inline nvk_trsm_test_value
nvk_trsm_test_mul(nvk_trsm_test_value left, nvk_trsm_test_value right)
{
    nvk_trsm_test_value out = {
        left.real * right.real - left.imag * right.imag,
        left.real * right.imag + left.imag * right.real
    };
    return out;
}

static inline nvk_trsm_test_value
nvk_trsm_test_div(nvk_trsm_test_value numerator,
                  nvk_trsm_test_value denominator)
{
    const double scale = denominator.real * denominator.real +
                         denominator.imag * denominator.imag;
    nvk_trsm_test_value out = {
        (numerator.real * denominator.real + numerator.imag * denominator.imag) / scale,
        (numerator.imag * denominator.real - numerator.real * denominator.imag) / scale
    };
    return out;
}

static inline nvk_trsm_test_value
nvk_trsm_test_load(const void *data,
                   size_t index,
                   int is_double,
                   int is_complex)
{
    nvk_trsm_test_value out = { 0.0, 0.0 };
    if (is_double) {
        const double *values = (const double *)data;
        const size_t stride = is_complex ? 2u : 1u;
        out.real = values[index * stride];
        if (is_complex)
            out.imag = values[index * stride + 1u];
    } else {
        const float *values = (const float *)data;
        const size_t stride = is_complex ? 2u : 1u;
        out.real = values[index * stride];
        if (is_complex)
            out.imag = values[index * stride + 1u];
    }
    return out;
}

static inline void
nvk_trsm_test_store(void *data,
                    size_t index,
                    int is_double,
                    int is_complex,
                    nvk_trsm_test_value value)
{
    const size_t stride = is_complex ? 2u : 1u;
    if (is_double) {
        double *values = (double *)data;
        values[index * stride] = value.real;
        if (is_complex)
            values[index * stride + 1u] = value.imag;
    } else {
        float *values = (float *)data;
        values[index * stride] = (float)value.real;
        if (is_complex)
            values[index * stride + 1u] = (float)value.imag;
    }
}

static inline nvk_trsm_test_value
nvk_trsm_test_op_a(const void *a,
                   int order,
                   int lda,
                   int row,
                   int column,
                   int uplo,
                   int trans,
                   int diag,
                   int is_double,
                   int is_complex)
{
    if (row == column && diag == 1) {
        const nvk_trsm_test_value unit = { 1.0, 0.0 };
        return unit;
    }
    const int stored_row = trans == 0 ? row : column;
    const int stored_column = trans == 0 ? column : row;
    if ((uplo == 1 && stored_row > stored_column) ||
        (uplo == 0 && stored_row < stored_column)) {
        const nvk_trsm_test_value zero = { 0.0, 0.0 };
        return zero;
    }
    nvk_trsm_test_value value = nvk_trsm_test_load(
        a, (size_t)stored_row + (size_t)stored_column * (size_t)lda,
        is_double, is_complex);
    if (is_complex && trans == 2)
        value.imag = -value.imag;
    (void)order;
    return value;
}

static inline nvk_trsm_test_value
nvk_trsm_test_solution_value(int batch, int row, int column, int is_complex)
{
    nvk_trsm_test_value value = {
        0.375 * (double)(1 + batch * 2 + row * 3 - column * 2),
        is_complex ? 0.125 * (double)(batch - row + 2 * column + 1) : 0.0
    };
    return value;
}

static inline void
nvk_trsm_test_form_rhs(const void *a,
                       void *b,
                       int batch,
                       int m,
                       int n,
                       int lda,
                       int ldb,
                       int side,
                       int uplo,
                       int trans,
                       int diag,
                       int is_double,
                       int is_complex,
                       nvk_trsm_test_value alpha)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            nvk_trsm_test_value sum = { 0.0, 0.0 };
            if (side == 0) {
                for (int inner = 0; inner < m; ++inner) {
                    const nvk_trsm_test_value av = nvk_trsm_test_op_a(
                        a, m, lda, row, inner, uplo, trans, diag,
                        is_double, is_complex);
                    const nvk_trsm_test_value xv =
                        nvk_trsm_test_solution_value(batch, inner, column, is_complex);
                    const nvk_trsm_test_value product = nvk_trsm_test_mul(av, xv);
                    sum.real += product.real;
                    sum.imag += product.imag;
                }
            } else {
                for (int inner = 0; inner < n; ++inner) {
                    const nvk_trsm_test_value xv =
                        nvk_trsm_test_solution_value(batch, row, inner, is_complex);
                    const nvk_trsm_test_value av = nvk_trsm_test_op_a(
                        a, n, lda, inner, column, uplo, trans, diag,
                        is_double, is_complex);
                    const nvk_trsm_test_value product = nvk_trsm_test_mul(xv, av);
                    sum.real += product.real;
                    sum.imag += product.imag;
                }
            }
            const nvk_trsm_test_value rhs = nvk_trsm_test_div(sum, alpha);
            nvk_trsm_test_store(b, (size_t)row + (size_t)column * (size_t)ldb,
                                is_double, is_complex, rhs);
        }
    }
}

/* Independent CPU reference substitution used by both oracle and GPU fixtures. */
static inline void
nvk_trsm_test_solve(const void *a,
                    void *b,
                    int m,
                    int n,
                    int lda,
                    int ldb,
                    int side,
                    int uplo,
                    int trans,
                    int diag,
                    int is_double,
                    int is_complex,
                    nvk_trsm_test_value alpha)
{
    const int order = side == 0 ? m : n;
    const int rhs_count = side == 0 ? n : m;
    const int transpose_a = (trans != 0) ^ (side == 1);
    const int effective_upper = (uplo == 1) ^ transpose_a;
    for (int rhs = 0; rhs < rhs_count; ++rhs) {
        for (int step = 0; step < order; ++step) {
            const int i = effective_upper ? order - 1 - step : step;
            const size_t b_i = side == 0
                ? (size_t)i + (size_t)rhs * (size_t)ldb
                : (size_t)rhs + (size_t)i * (size_t)ldb;
            nvk_trsm_test_value value = nvk_trsm_test_mul(
                alpha, nvk_trsm_test_load(b, b_i, is_double, is_complex));
            const int begin = effective_upper ? i + 1 : 0;
            const int end = effective_upper ? order : i;
            for (int j = begin; j < end; ++j) {
                const nvk_trsm_test_value av = side == 0
                    ? nvk_trsm_test_op_a(a, order, lda, i, j, uplo, trans,
                                         diag, is_double, is_complex)
                    : nvk_trsm_test_op_a(a, order, lda, j, i, uplo, trans,
                                         diag, is_double, is_complex);
                const size_t b_j = side == 0
                    ? (size_t)j + (size_t)rhs * (size_t)ldb
                    : (size_t)rhs + (size_t)j * (size_t)ldb;
                const nvk_trsm_test_value solved =
                    nvk_trsm_test_load(b, b_j, is_double, is_complex);
                const nvk_trsm_test_value product = nvk_trsm_test_mul(av, solved);
                value.real -= product.real;
                value.imag -= product.imag;
            }
            if (diag != 1) {
                const nvk_trsm_test_value diagonal = nvk_trsm_test_op_a(
                    a, order, lda, i, i, uplo, trans, diag,
                    is_double, is_complex);
                value = nvk_trsm_test_div(value, diagonal);
            }
            nvk_trsm_test_store(b, b_i, is_double, is_complex, value);
        }
    }
}

static inline int
nvk_trsm_test_close(nvk_trsm_test_value actual,
                    nvk_trsm_test_value expected,
                    int is_double)
{
    const double tolerance = is_double ? 2.0e-11 : 3.0e-4;
    return fabs(actual.real - expected.real) <=
               tolerance * (1.0 + fabs(expected.real)) &&
           fabs(actual.imag - expected.imag) <=
               tolerance * (1.0 + fabs(expected.imag));
}

#endif
