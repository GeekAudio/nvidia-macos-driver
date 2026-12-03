#include "cusolver_complex_cholesky_oracle.h"

#include <math.h>

static const nvk_complex_oracle_value kOtherTriangle = {31415.125, -7.25};
static const nvk_complex_oracle_value kMatrixGuard = {-27182.625, 19.5};
static const nvk_complex_oracle_value kRhsGuard = {9182.375, -11.25};

static nvk_complex_oracle_value add(nvk_complex_oracle_value a,
                                    nvk_complex_oracle_value b)
{
    return (nvk_complex_oracle_value){a.x + b.x, a.y + b.y};
}

static nvk_complex_oracle_value sub(nvk_complex_oracle_value a,
                                    nvk_complex_oracle_value b)
{
    return (nvk_complex_oracle_value){a.x - b.x, a.y - b.y};
}

static nvk_complex_oracle_value mul(nvk_complex_oracle_value a,
                                    nvk_complex_oracle_value b)
{
    return (nvk_complex_oracle_value){a.x * b.x - a.y * b.y,
                                      a.x * b.y + a.y * b.x};
}

static nvk_complex_oracle_value conj(nvk_complex_oracle_value a)
{
    return (nvk_complex_oracle_value){a.x, -a.y};
}

static nvk_complex_oracle_value div_real(nvk_complex_oracle_value a,
                                         double denominator)
{
    return (nvk_complex_oracle_value){a.x / denominator,
                                      a.y / denominator};
}

nvk_complex_oracle_value nvk_complex_cholesky_factor_value(
    int batch, int row, int column)
{
    if (row < column || row - column > 2)
        return (nvk_complex_oracle_value){0.0, 0.0};
    if (row == column)
        return (nvk_complex_oracle_value){1.75 + 0.25 * ((batch + row) % 3),
                                          0.0};
    return (nvk_complex_oracle_value){
        0.125 * (((row * 5 + column * 3 + batch) % 7) - 3),
        0.0625 * (((row * 2 + column + batch) % 5) - 2)};
}

nvk_complex_oracle_value nvk_complex_cholesky_matrix_value(
    int batch, int row, int column)
{
    const int limit = row < column ? row : column;
    nvk_complex_oracle_value sum = {0.0, 0.0};
    for (int k = 0; k <= limit; ++k)
        sum = add(sum, mul(nvk_complex_cholesky_factor_value(batch, row, k),
            conj(nvk_complex_cholesky_factor_value(batch, column, k))));
    if (batch == NVK_COMPLEX_CHOLESKY_BATCH - 1 && row == 1 && column == 1)
        return (nvk_complex_oracle_value){-1.0, 0.0};
    return sum;
}

nvk_complex_oracle_value nvk_complex_cholesky_solution_value(
    int batch, int row, int rhs)
{
    return (nvk_complex_oracle_value){
        (((row * 11 + rhs * 7 + batch * 5) % 19) - 9) / 8.0,
        (((row * 3 + rhs * 5 + batch) % 11) - 5) / 13.0};
}

nvk_complex_oracle_value nvk_complex_cholesky_load(
    const void *base, int fp64, size_t index)
{
    if (fp64) {
        const double *values = (const double *)base + 2 * index;
        return (nvk_complex_oracle_value){values[0], values[1]};
    }
    const float *values = (const float *)base + 2 * index;
    return (nvk_complex_oracle_value){values[0], values[1]};
}

void nvk_complex_cholesky_store(void *base, int fp64, size_t index,
                                nvk_complex_oracle_value value)
{
    if (fp64) {
        double *values = (double *)base + 2 * index;
        values[0] = value.x;
        values[1] = value.y;
        return;
    }
    float *values = (float *)base + 2 * index;
    values[0] = (float)value.x;
    values[1] = (float)value.y;
}

int nvk_complex_cholesky_close(nvk_complex_oracle_value actual,
                               nvk_complex_oracle_value expected, int fp64)
{
    const double tolerance = fp64 ? 8e-12 : 5e-4;
    return isfinite(actual.x) && isfinite(actual.y) &&
           fabs(actual.x - expected.x) <=
               tolerance * fmax(1.0, fabs(expected.x)) &&
           fabs(actual.y - expected.y) <=
               tolerance * fmax(1.0, fabs(expected.y));
}

void nvk_complex_cholesky_fill_matrix(void *matrix, int fp64, int batch,
                                      int n, int lda, int upper)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            const size_t index = (size_t)column * lda + row;
            if (row >= n) {
                nvk_complex_cholesky_store(matrix, fp64, index, kMatrixGuard);
            } else if ((!upper && row >= column) || (upper && row <= column)) {
                nvk_complex_cholesky_store(matrix, fp64, index,
                    nvk_complex_cholesky_matrix_value(batch, row, column));
            } else {
                nvk_complex_cholesky_store(matrix, fp64, index,
                                            kOtherTriangle);
            }
        }
    }
}

void nvk_complex_cholesky_fill_rhs(void *rhs, int fp64, int batch, int n,
                                   int ldb, int nrhs)
{
    for (int column = 0; column < nrhs; ++column) {
        for (int row = 0; row < ldb; ++row) {
            const size_t index = (size_t)column * ldb + row;
            if (row >= n) {
                nvk_complex_cholesky_store(rhs, fp64, index, kRhsGuard);
                continue;
            }
            nvk_complex_oracle_value sum = {0.0, 0.0};
            for (int k = 0; k < n; ++k)
                sum = add(sum,
                    mul(nvk_complex_cholesky_matrix_value(batch, row, k),
                        nvk_complex_cholesky_solution_value(batch, k, column)));
            nvk_complex_cholesky_store(rhs, fp64, index, sum);
        }
    }
}

int nvk_complex_cholesky_cpu_factor(void *matrix, int fp64, int n, int lda,
                                    int upper)
{
    for (int k = 0; k < n; ++k) {
        double schur = nvk_complex_cholesky_load(
            matrix, fp64, (size_t)k * lda + k).x;
        for (int j = 0; j < k; ++j) {
            const size_t index = upper
                ? (size_t)k * lda + j
                : (size_t)j * lda + k;
            const nvk_complex_oracle_value value =
                nvk_complex_cholesky_load(matrix, fp64, index);
            schur -= value.x * value.x + value.y * value.y;
        }
        if (!(schur > 0.0) || !isfinite(schur))
            return k + 1;

        const double pivot = sqrt(schur);
        nvk_complex_cholesky_store(matrix, fp64, (size_t)k * lda + k,
                                   (nvk_complex_oracle_value){pivot, 0.0});
        for (int i = k + 1; i < n; ++i) {
            nvk_complex_oracle_value sum = {0.0, 0.0};
            for (int j = 0; j < k; ++j) {
                const size_t left_index = upper
                    ? (size_t)k * lda + j
                    : (size_t)j * lda + i;
                const size_t right_index = upper
                    ? (size_t)i * lda + j
                    : (size_t)j * lda + k;
                const nvk_complex_oracle_value left =
                    nvk_complex_cholesky_load(matrix, fp64, left_index);
                const nvk_complex_oracle_value right =
                    nvk_complex_cholesky_load(matrix, fp64, right_index);
                sum = add(sum, mul(upper ? conj(left) : left,
                                   upper ? right : conj(right)));
            }
            const size_t target = upper
                ? (size_t)i * lda + k
                : (size_t)k * lda + i;
            const nvk_complex_oracle_value value =
                nvk_complex_cholesky_load(matrix, fp64, target);
            nvk_complex_cholesky_store(matrix, fp64, target,
                                       div_real(sub(value, sum), pivot));
        }
    }
    return 0;
}

void nvk_complex_cholesky_cpu_solve(const void *factor, void *rhs, int fp64,
                                    int n, int lda, int ldb, int nrhs,
                                    int upper)
{
    for (int column = 0; column < nrhs; ++column) {
        const size_t offset = (size_t)column * ldb;
        if (!upper) {
            for (int i = 0; i < n; ++i) {
                nvk_complex_oracle_value sum = {0.0, 0.0};
                for (int j = 0; j < i; ++j)
                    sum = add(sum, mul(nvk_complex_cholesky_load(
                        factor, fp64, (size_t)j * lda + i),
                        nvk_complex_cholesky_load(rhs, fp64, offset + j)));
                const nvk_complex_oracle_value diagonal =
                    nvk_complex_cholesky_load(factor, fp64,
                                               (size_t)i * lda + i);
                const nvk_complex_oracle_value current =
                    nvk_complex_cholesky_load(rhs, fp64, offset + i);
                nvk_complex_cholesky_store(rhs, fp64, offset + i,
                    div_real(sub(current, sum), diagonal.x));
            }
            for (int i = n - 1; i >= 0; --i) {
                nvk_complex_oracle_value sum = {0.0, 0.0};
                for (int j = i + 1; j < n; ++j)
                    sum = add(sum, mul(conj(nvk_complex_cholesky_load(
                        factor, fp64, (size_t)i * lda + j)),
                        nvk_complex_cholesky_load(rhs, fp64, offset + j)));
                const nvk_complex_oracle_value diagonal =
                    nvk_complex_cholesky_load(factor, fp64,
                                               (size_t)i * lda + i);
                const nvk_complex_oracle_value current =
                    nvk_complex_cholesky_load(rhs, fp64, offset + i);
                nvk_complex_cholesky_store(rhs, fp64, offset + i,
                    div_real(sub(current, sum), diagonal.x));
            }
        } else {
            for (int i = 0; i < n; ++i) {
                nvk_complex_oracle_value sum = {0.0, 0.0};
                for (int j = 0; j < i; ++j)
                    sum = add(sum, mul(conj(nvk_complex_cholesky_load(
                        factor, fp64, (size_t)i * lda + j)),
                        nvk_complex_cholesky_load(rhs, fp64, offset + j)));
                const nvk_complex_oracle_value diagonal =
                    nvk_complex_cholesky_load(factor, fp64,
                                               (size_t)i * lda + i);
                const nvk_complex_oracle_value current =
                    nvk_complex_cholesky_load(rhs, fp64, offset + i);
                nvk_complex_cholesky_store(rhs, fp64, offset + i,
                    div_real(sub(current, sum), diagonal.x));
            }
            for (int i = n - 1; i >= 0; --i) {
                nvk_complex_oracle_value sum = {0.0, 0.0};
                for (int j = i + 1; j < n; ++j)
                    sum = add(sum, mul(nvk_complex_cholesky_load(
                        factor, fp64, (size_t)j * lda + i),
                        nvk_complex_cholesky_load(rhs, fp64, offset + j)));
                const nvk_complex_oracle_value diagonal =
                    nvk_complex_cholesky_load(factor, fp64,
                                               (size_t)i * lda + i);
                const nvk_complex_oracle_value current =
                    nvk_complex_cholesky_load(rhs, fp64, offset + i);
                nvk_complex_cholesky_store(rhs, fp64, offset + i,
                    div_real(sub(current, sum), diagonal.x));
            }
        }
    }
}
