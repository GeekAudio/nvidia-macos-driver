#include "cusolver_xgeqrf_generic_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const double kPadding = 12345.75;

size_t nvk_xgeqrf_oracle_scalar_size(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
}

static double load_value(const void *data, int fp64, size_t index)
{
    return fp64 ? ((const double *)data)[index] : ((const float *)data)[index];
}

static void store_value(void *data, int fp64, size_t index, double value)
{
    if (fp64)
        ((double *)data)[index] = value;
    else
        ((float *)data)[index] = (float)value;
}

static double input_value(int row, int column)
{
    const int mixed = (row * 13 + column * 7 + row * column * 3) % 19 - 9;
    return (row == column ? 2.5 + row : 0.0) + (double)mixed / 11.0;
}

void nvk_xgeqrf_oracle_fill(void *matrix, int fp64, int m, int n, int lda)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            const double value = row < m ? input_value(row, column) : kPadding;
            store_value(matrix, fp64, (size_t)row + (size_t)column * lda,
                        value);
        }
    }
}

void nvk_xgeqrf_oracle_factor(void *matrix, void *tau, int fp64,
                              int m, int n, int lda)
{
    const int steps = m < n ? m : n;
    for (int k = 0; k < steps; ++k) {
        double norm_squared = 0.0;
        for (int row = k; row < m; ++row) {
            const double value = load_value(
                matrix, fp64, (size_t)row + (size_t)k * lda);
            norm_squared += value * value;
        }
        const double alpha = load_value(
            matrix, fp64, (size_t)k + (size_t)k * lda);
        const double norm = sqrt(norm_squared);
        const double beta = norm == 0.0 ? alpha
            : (alpha >= 0.0 ? -norm : norm);
        const double reflector_tau = norm == 0.0
            ? 0.0 : (beta - alpha) / beta;
        store_value(tau, fp64, (size_t)k, reflector_tau);
        store_value(matrix, fp64, (size_t)k + (size_t)k * lda, beta);

        const double denominator = alpha - beta;
        if (reflector_tau != 0.0) {
            for (int row = k + 1; row < m; ++row) {
                const size_t index = (size_t)row + (size_t)k * lda;
                store_value(matrix, fp64, index,
                            load_value(matrix, fp64, index) / denominator);
            }
        }
        for (int column = k + 1; column < n; ++column) {
            double dot = load_value(
                matrix, fp64, (size_t)k + (size_t)column * lda);
            for (int row = k + 1; row < m; ++row)
                dot += load_value(matrix, fp64,
                                  (size_t)row + (size_t)k * lda) *
                       load_value(matrix, fp64,
                                  (size_t)row + (size_t)column * lda);
            dot *= reflector_tau;
            const size_t top = (size_t)k + (size_t)column * lda;
            store_value(matrix, fp64, top,
                        load_value(matrix, fp64, top) - dot);
            for (int row = k + 1; row < m; ++row) {
                const size_t index = (size_t)row + (size_t)column * lda;
                store_value(matrix, fp64, index,
                    load_value(matrix, fp64, index) -
                    load_value(matrix, fp64,
                               (size_t)row + (size_t)k * lda) * dot);
            }
        }
    }
}

int nvk_xgeqrf_oracle_verify(const char *label, const void *factor,
                             const void *tau, const void *original,
                             int fp64, int m, int n, int lda)
{
    const int steps = m < n ? m : n;
    const size_t q_count = m ? (size_t)m * (size_t)m : 1;
    double *q = calloc(q_count, sizeof(*q));
    if (!q)
        return 0;
    for (int row = 0; row < m; ++row)
        q[(size_t)row + (size_t)row * m] = 1.0;

    for (int k = 0; k < steps; ++k) {
        const double reflector_tau = load_value(tau, fp64, (size_t)k);
        for (int row = 0; row < m; ++row) {
            double dot = q[(size_t)row + (size_t)k * m];
            for (int column = k + 1; column < m; ++column)
                dot += q[(size_t)row + (size_t)column * m] *
                    load_value(factor, fp64,
                               (size_t)column + (size_t)k * lda);
            dot *= reflector_tau;
            q[(size_t)row + (size_t)k * m] -= dot;
            for (int column = k + 1; column < m; ++column)
                q[(size_t)row + (size_t)column * m] -= dot *
                    load_value(factor, fp64,
                               (size_t)column + (size_t)k * lda);
        }
    }

    double max_residual = 0.0;
    double max_input = 0.0;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            double reconstructed = 0.0;
            for (int k = 0; k < steps && k <= column; ++k)
                reconstructed += q[(size_t)row + (size_t)k * m] *
                    load_value(factor, fp64,
                               (size_t)k + (size_t)column * lda);
            const double expected = load_value(
                original, fp64, (size_t)row + (size_t)column * lda);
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

    int padding_ok = 1;
    for (int column = 0; column < n; ++column) {
        for (int row = m; row < lda; ++row) {
            if (load_value(factor, fp64,
                           (size_t)row + (size_t)column * lda) != kPadding)
                padding_ok = 0;
        }
    }
    const double tolerance = fp64 ? 2e-11 : 8e-5;
    const int passed = padding_ok &&
        max_residual <= tolerance * fmax(1.0, max_input) &&
        max_orthogonality <= tolerance;
    if (!passed)
        fprintf(stderr,
                "FAIL %s: reconstruction %.3e, orthogonality %.3e, padding %s\n",
                label, max_residual, max_orthogonality,
                padding_ok ? "ok" : "changed");
    free(q);
    return passed;
}
