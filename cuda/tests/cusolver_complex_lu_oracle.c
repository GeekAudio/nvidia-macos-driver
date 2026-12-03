#include "cusolver_complex_lu_oracle.h"

#include <cuComplex.h>

#include <math.h>

typedef struct oracle_complex {
    double x;
    double y;
} oracle_complex;

static oracle_complex load_value(const void *data, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return (oracle_complex){value.x, value.y};
    }
    const cuComplex value = ((const cuComplex *)data)[index];
    return (oracle_complex){value.x, value.y};
}

static void store_value(void *data, int fp64, size_t index, oracle_complex value)
{
    if (fp64) {
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){value.x, value.y};
    } else {
        ((cuComplex *)data)[index] =
            (cuComplex){(float)value.x, (float)value.y};
    }
}

static oracle_complex add(oracle_complex a, oracle_complex b)
{
    return (oracle_complex){a.x + b.x, a.y + b.y};
}

static oracle_complex subtract(oracle_complex a, oracle_complex b)
{
    return (oracle_complex){a.x - b.x, a.y - b.y};
}

static oracle_complex multiply(oracle_complex a, oracle_complex b)
{
    return (oracle_complex){a.x * b.x - a.y * b.y,
                            a.x * b.y + a.y * b.x};
}

static oracle_complex conjugate(oracle_complex value)
{
    return (oracle_complex){value.x, -value.y};
}

static oracle_complex divide(oracle_complex numerator,
                             oracle_complex denominator)
{
    oracle_complex result;
    if (fabs(denominator.x) >= fabs(denominator.y)) {
        const double ratio = denominator.y / denominator.x;
        const double divisor = denominator.x + denominator.y * ratio;
        result.x = (numerator.x + numerator.y * ratio) / divisor;
        result.y = (numerator.y - numerator.x * ratio) / divisor;
    } else {
        const double ratio = denominator.x / denominator.y;
        const double divisor = denominator.y + denominator.x * ratio;
        result.x = (numerator.x * ratio + numerator.y) / divisor;
        result.y = (numerator.y * ratio - numerator.x) / divisor;
    }
    return result;
}

static double abs1(oracle_complex value)
{
    return fabs(value.x) + fabs(value.y);
}

void nvk_complex_lu_fill(void *matrix, int fp64, int m, int n, int lda,
                         int pivot_stress)
{
    const size_t count = (size_t)lda * (size_t)n;
    for (size_t i = 0; i < count; ++i)
        store_value(matrix, fp64, i, (oracle_complex){-321.25, 654.5});
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            oracle_complex value;
            if (row == column) {
                value = (oracle_complex){4.0 + row * 0.75,
                                         0.25 + row * 0.125};
            } else {
                const int real_term = (row * 7 + column * 3) % 9 - 4;
                const int imag_term = (row * 5 + column * 11) % 7 - 3;
                value = (oracle_complex){real_term * 0.0625,
                                         imag_term * 0.046875};
            }
            if (pivot_stress && column == 0) {
                if (row == 0)
                    value = (oracle_complex){0.125, -0.0625};
                else if (row == 1)
                    value = (oracle_complex){8.0, -3.0};
                else if (row == 2)
                    value = (oracle_complex){-2.5, 1.25};
            }
            store_value(matrix, fp64,
                (size_t)row + (size_t)column * (size_t)lda, value);
        }
    }
}

double nvk_complex_lu_solution_value(int fp64, int row, int rhs)
{
    (void)fp64;
    return ((row * 7 + rhs * 5) % 13 - 6) / 7.0;
}

void nvk_complex_lu_fill_solution(void *solution, int fp64, int n, int nrhs,
                                  int ldb)
{
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < ldb; ++row) {
            const oracle_complex value = row < n
                ? (oracle_complex){nvk_complex_lu_solution_value(fp64, row, rhs),
                    ((row * 3 + rhs * 11) % 9 - 4) / 9.0}
                : (oracle_complex){-999.5, 777.25};
            store_value(solution, fp64,
                (size_t)row + (size_t)rhs * (size_t)ldb, value);
        }
    }
}

int nvk_complex_lu_factor(void *matrix, int fp64, int m, int n, int lda,
                          int *pivots, int pivoting)
{
    const int steps = m < n ? m : n;
    for (int k = 0; k < steps; ++k) {
        int pivot = k;
        if (pivoting) {
            for (int row = k + 1; row < m; ++row) {
                const double current = abs1(load_value(matrix, fp64,
                    (size_t)row + (size_t)k * (size_t)lda));
                const double best = abs1(load_value(matrix, fp64,
                    (size_t)pivot + (size_t)k * (size_t)lda));
                if (current > best)
                    pivot = row;
            }
        }
        if (pivots)
            pivots[k] = pivot + 1;
        if (pivot != k) {
            for (int column = 0; column < n; ++column) {
                const size_t first = (size_t)k + (size_t)column * (size_t)lda;
                const size_t second = (size_t)pivot + (size_t)column * (size_t)lda;
                const oracle_complex temporary = load_value(matrix, fp64, first);
                store_value(matrix, fp64, first, load_value(matrix, fp64, second));
                store_value(matrix, fp64, second, temporary);
            }
        }
        const size_t diagonal_index = (size_t)k + (size_t)k * (size_t)lda;
        const oracle_complex diagonal = load_value(matrix, fp64, diagonal_index);
        if (diagonal.x == 0.0 && diagonal.y == 0.0)
            return k + 1;
        for (int row = k + 1; row < m; ++row) {
            const size_t index = (size_t)row + (size_t)k * (size_t)lda;
            store_value(matrix, fp64, index,
                divide(load_value(matrix, fp64, index), diagonal));
        }
        for (int column = k + 1; column < n; ++column) {
            const oracle_complex upper = load_value(matrix, fp64,
                (size_t)k + (size_t)column * (size_t)lda);
            for (int row = k + 1; row < m; ++row) {
                const size_t index = (size_t)row + (size_t)column * (size_t)lda;
                const oracle_complex product = multiply(
                    load_value(matrix, fp64,
                        (size_t)row + (size_t)k * (size_t)lda), upper);
                store_value(matrix, fp64, index,
                    subtract(load_value(matrix, fp64, index), product));
            }
        }
    }
    return 0;
}

void nvk_complex_lu_make_rhs(void *b, int fp64, const void *a, int trans,
                             int n, int nrhs, int lda, int ldb)
{
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < ldb; ++row) {
            if (row >= n) {
                store_value(b, fp64,
                    (size_t)row + (size_t)rhs * (size_t)ldb,
                    (oracle_complex){-999.5, 777.25});
                continue;
            }
            oracle_complex sum = {0.0, 0.0};
            for (int column = 0; column < n; ++column) {
                oracle_complex coefficient = trans == 0
                    ? load_value(a, fp64,
                        (size_t)row + (size_t)column * (size_t)lda)
                    : load_value(a, fp64,
                        (size_t)column + (size_t)row * (size_t)lda);
                if (trans == 2)
                    coefficient = conjugate(coefficient);
                const oracle_complex value = {
                    nvk_complex_lu_solution_value(fp64, column, rhs),
                    ((column * 3 + rhs * 11) % 9 - 4) / 9.0
                };
                sum = add(sum, multiply(coefficient, value));
            }
            store_value(b, fp64,
                (size_t)row + (size_t)rhs * (size_t)ldb, sum);
        }
    }
}

int nvk_complex_lu_solve(void *b, int fp64, int trans, int n, int nrhs,
                         const void *a, int lda, const int *pivots, int ldb)
{
    for (int k = 0; k < n; ++k) {
        const oracle_complex diagonal = load_value(a, fp64,
            (size_t)k + (size_t)k * (size_t)lda);
        if (diagonal.x == 0.0 && diagonal.y == 0.0)
            return k + 1;
        if (pivots && (pivots[k] < k + 1 || pivots[k] > n))
            return -6;
    }
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        if (trans == 0 && pivots) {
            for (int k = 0; k < n; ++k) {
                const int pivot = pivots[k] - 1;
                const size_t first = (size_t)k + (size_t)rhs * (size_t)ldb;
                const size_t second = (size_t)pivot + (size_t)rhs * (size_t)ldb;
                const oracle_complex temporary = load_value(b, fp64, first);
                store_value(b, fp64, first, load_value(b, fp64, second));
                store_value(b, fp64, second, temporary);
            }
        }
        if (trans == 0) {
            for (int i = 0; i < n; ++i) {
                oracle_complex sum = {0.0, 0.0};
                for (int j = 0; j < i; ++j)
                    sum = add(sum, multiply(
                        load_value(a, fp64, (size_t)i + (size_t)j * (size_t)lda),
                        load_value(b, fp64, (size_t)j + (size_t)rhs * (size_t)ldb)));
                const size_t index = (size_t)i + (size_t)rhs * (size_t)ldb;
                store_value(b, fp64, index,
                    subtract(load_value(b, fp64, index), sum));
            }
            for (int i = n - 1; i >= 0; --i) {
                oracle_complex sum = {0.0, 0.0};
                for (int j = i + 1; j < n; ++j)
                    sum = add(sum, multiply(
                        load_value(a, fp64, (size_t)i + (size_t)j * (size_t)lda),
                        load_value(b, fp64, (size_t)j + (size_t)rhs * (size_t)ldb)));
                const size_t index = (size_t)i + (size_t)rhs * (size_t)ldb;
                const oracle_complex numerator = subtract(
                    load_value(b, fp64, index), sum);
                const oracle_complex diagonal = load_value(a, fp64,
                    (size_t)i + (size_t)i * (size_t)lda);
                store_value(b, fp64, index, divide(numerator, diagonal));
            }
        } else {
            const int conjugate_transpose = trans == 2;
            for (int i = 0; i < n; ++i) {
                oracle_complex sum = {0.0, 0.0};
                for (int j = 0; j < i; ++j) {
                    oracle_complex value = load_value(a, fp64,
                        (size_t)j + (size_t)i * (size_t)lda);
                    if (conjugate_transpose)
                        value = conjugate(value);
                    sum = add(sum, multiply(value,
                        load_value(b, fp64,
                            (size_t)j + (size_t)rhs * (size_t)ldb)));
                }
                oracle_complex diagonal = load_value(a, fp64,
                    (size_t)i + (size_t)i * (size_t)lda);
                if (conjugate_transpose)
                    diagonal = conjugate(diagonal);
                const size_t index = (size_t)i + (size_t)rhs * (size_t)ldb;
                store_value(b, fp64, index, divide(
                    subtract(load_value(b, fp64, index), sum), diagonal));
            }
            for (int i = n - 1; i >= 0; --i) {
                oracle_complex sum = {0.0, 0.0};
                for (int j = i + 1; j < n; ++j) {
                    oracle_complex value = load_value(a, fp64,
                        (size_t)j + (size_t)i * (size_t)lda);
                    if (conjugate_transpose)
                        value = conjugate(value);
                    sum = add(sum, multiply(value,
                        load_value(b, fp64,
                            (size_t)j + (size_t)rhs * (size_t)ldb)));
                }
                const size_t index = (size_t)i + (size_t)rhs * (size_t)ldb;
                store_value(b, fp64, index,
                    subtract(load_value(b, fp64, index), sum));
            }
            if (pivots) {
                for (int k = n - 1; k >= 0; --k) {
                    const int pivot = pivots[k] - 1;
                    const size_t first = (size_t)k + (size_t)rhs * (size_t)ldb;
                    const size_t second = (size_t)pivot + (size_t)rhs * (size_t)ldb;
                    const oracle_complex temporary = load_value(b, fp64, first);
                    store_value(b, fp64, first, load_value(b, fp64, second));
                    store_value(b, fp64, second, temporary);
                }
            }
        }
    }
    return 0;
}

double nvk_complex_lu_distance(const void *left, const void *right,
                               int fp64, size_t index)
{
    const oracle_complex a = load_value(left, fp64, index);
    const oracle_complex b = load_value(right, fp64, index);
    return hypot(a.x - b.x, a.y - b.y);
}
