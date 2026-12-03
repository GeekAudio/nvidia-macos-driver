#include "cusolver_cholesky_batched_oracle.h"

#include <math.h>

static const double kRowGuard = -27182.625;
static const double kMatrixOtherTriangle = 31415.125;
static const double kRhsGuard = 9182.375;

double nvk_cholesky_batched_factor_value(int batch, int row, int column)
{
    if (row < column || row - column > 2)
        return 0.0;
    if (row == column)
        return 1.5 + 0.25 * ((batch + row) % 4);
    return 0.125 * (((row * 5 + column * 3 + batch) % 7) - 3);
}

double nvk_cholesky_batched_matrix_value(int batch, int row, int column)
{
    const int limit = row < column ? row : column;
    double sum = 0.0;
    for (int k = 0; k <= limit; ++k)
        sum += nvk_cholesky_batched_factor_value(batch, row, k) *
               nvk_cholesky_batched_factor_value(batch, column, k);
    if (batch == NVK_CUSOLVER_BATCHED_COUNT - 1 && row == 1 && column == 1)
        return -1.0;
    return sum;
}

double nvk_cholesky_batched_solution_value(int batch, int row)
{
    return (((row * 11 + batch * 7) % 19) - 9) / 8.0;
}

double nvk_cholesky_batched_load(const void *base, int fp64, size_t index)
{
    return fp64 ? ((const double *)base)[index] : ((const float *)base)[index];
}

void nvk_cholesky_batched_store(void *base, int fp64, size_t index,
                                double value)
{
    if (fp64)
        ((double *)base)[index] = value;
    else
        ((float *)base)[index] = (float)value;
}

int nvk_cholesky_batched_close(double actual, double expected, int fp64)
{
    const double tolerance = fp64 ? 8e-12 : 4e-4;
    return isfinite(actual) &&
           fabs(actual - expected) <= tolerance * fmax(1.0, fabs(expected));
}

void nvk_cholesky_batched_fill_matrix(void *matrix, int fp64, int batch,
                                      int n, int lda, int upper)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            const size_t index = (size_t)column * lda + row;
            if (row >= n) {
                nvk_cholesky_batched_store(matrix, fp64, index, kRowGuard);
            } else if ((!upper && row >= column) || (upper && row <= column)) {
                nvk_cholesky_batched_store(matrix, fp64, index,
                    nvk_cholesky_batched_matrix_value(batch, row, column));
            } else {
                nvk_cholesky_batched_store(matrix, fp64, index,
                                            kMatrixOtherTriangle);
            }
        }
    }
}

void nvk_cholesky_batched_fill_rhs(void *rhs, int fp64, int batch,
                                   int n, int ldb)
{
    for (int row = 0; row < ldb; ++row) {
        if (row >= n) {
            nvk_cholesky_batched_store(rhs, fp64, (size_t)row, kRhsGuard);
            continue;
        }
        double value = 0.0;
        for (int column = 0; column < n; ++column)
            value += nvk_cholesky_batched_matrix_value(batch, row, column) *
                     nvk_cholesky_batched_solution_value(batch, column);
        nvk_cholesky_batched_store(rhs, fp64, (size_t)row, value);
    }
}

int nvk_cholesky_batched_cpu_factor(void *matrix, int fp64, int n, int lda,
                                    int upper)
{
    for (int k = 0; k < n; ++k) {
        double schur = nvk_cholesky_batched_load(
            matrix, fp64, (size_t)k * lda + k);
        for (int j = 0; j < k; ++j) {
            const size_t factor_index = upper
                ? (size_t)k * lda + j
                : (size_t)j * lda + k;
            const double value = nvk_cholesky_batched_load(
                matrix, fp64, factor_index);
            schur -= value * value;
        }
        if (!(schur > 0.0) || !isfinite(schur))
            return k + 1;

        const double pivot = sqrt(schur);
        nvk_cholesky_batched_store(matrix, fp64, (size_t)k * lda + k,
                                   pivot);
        for (int i = k + 1; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                const size_t left_index = upper
                    ? (size_t)k * lda + j
                    : (size_t)j * lda + i;
                const size_t right_index = upper
                    ? (size_t)i * lda + j
                    : (size_t)j * lda + k;
                sum += nvk_cholesky_batched_load(matrix, fp64, left_index) *
                       nvk_cholesky_batched_load(matrix, fp64, right_index);
            }
            const size_t target = upper
                ? (size_t)i * lda + k
                : (size_t)k * lda + i;
            const double value = nvk_cholesky_batched_load(
                matrix, fp64, target);
            nvk_cholesky_batched_store(matrix, fp64, target,
                                       (value - sum) / pivot);
        }
    }
    return 0;
}

void nvk_cholesky_batched_cpu_solve(const void *factor, void *rhs, int fp64,
                                    int n, int lda, int ldb, int upper)
{
    if (!upper) {
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j)
                sum += nvk_cholesky_batched_load(
                           factor, fp64, (size_t)j * lda + i) *
                       nvk_cholesky_batched_load(rhs, fp64, (size_t)j);
            const double diagonal = nvk_cholesky_batched_load(
                factor, fp64, (size_t)i * lda + i);
            nvk_cholesky_batched_store(rhs, fp64, (size_t)i,
                (nvk_cholesky_batched_load(rhs, fp64, (size_t)i) - sum) /
                    diagonal);
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = 0.0;
            for (int j = i + 1; j < n; ++j)
                sum += nvk_cholesky_batched_load(
                           factor, fp64, (size_t)i * lda + j) *
                       nvk_cholesky_batched_load(rhs, fp64, (size_t)j);
            const double diagonal = nvk_cholesky_batched_load(
                factor, fp64, (size_t)i * lda + i);
            nvk_cholesky_batched_store(rhs, fp64, (size_t)i,
                (nvk_cholesky_batched_load(rhs, fp64, (size_t)i) - sum) /
                    diagonal);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j)
                sum += nvk_cholesky_batched_load(
                           factor, fp64, (size_t)i * lda + j) *
                       nvk_cholesky_batched_load(rhs, fp64, (size_t)j);
            const double diagonal = nvk_cholesky_batched_load(
                factor, fp64, (size_t)i * lda + i);
            nvk_cholesky_batched_store(rhs, fp64, (size_t)i,
                (nvk_cholesky_batched_load(rhs, fp64, (size_t)i) - sum) /
                    diagonal);
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = 0.0;
            for (int j = i + 1; j < n; ++j)
                sum += nvk_cholesky_batched_load(
                           factor, fp64, (size_t)j * lda + i) *
                       nvk_cholesky_batched_load(rhs, fp64, (size_t)j);
            const double diagonal = nvk_cholesky_batched_load(
                factor, fp64, (size_t)i * lda + i);
            nvk_cholesky_batched_store(rhs, fp64, (size_t)i,
                (nvk_cholesky_batched_load(rhs, fp64, (size_t)i) - sum) /
                    diagonal);
        }
    }
    (void)ldb;
}
