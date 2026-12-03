#include "cusolver_complex_geqrf_oracle.h"

#include "../include/cuComplex.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct nvk_complex64 {
    double x;
    double y;
} nvk_complex64;

static const nvk_complex64 kPadding = {12345.75, -23456.5};

size_t nvk_complex_geqrf_element_size(int fp64)
{
    return fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
}

static nvk_complex64 load_value(const void *data, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return (nvk_complex64){value.x, value.y};
    }
    const cuComplex value = ((const cuComplex *)data)[index];
    return (nvk_complex64){value.x, value.y};
}

static void store_value(void *data, int fp64, size_t index,
                        nvk_complex64 value)
{
    if (fp64) {
        ((cuDoubleComplex *)data)[index] =
            (cuDoubleComplex){value.x, value.y};
    } else {
        ((cuComplex *)data)[index] =
            (cuComplex){(float)value.x, (float)value.y};
    }
}

static nvk_complex64 add(nvk_complex64 left, nvk_complex64 right)
{
    return (nvk_complex64){left.x + right.x, left.y + right.y};
}

static nvk_complex64 subtract(nvk_complex64 left, nvk_complex64 right)
{
    return (nvk_complex64){left.x - right.x, left.y - right.y};
}

static nvk_complex64 conjugate(nvk_complex64 value)
{
    return (nvk_complex64){value.x, -value.y};
}

static nvk_complex64 multiply(nvk_complex64 left, nvk_complex64 right)
{
    return (nvk_complex64){left.x * right.x - left.y * right.y,
                           left.x * right.y + left.y * right.x};
}

static nvk_complex64 divide(nvk_complex64 numerator,
                            nvk_complex64 denominator)
{
    nvk_complex64 result;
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

static double magnitude(nvk_complex64 value)
{
    return hypot(value.x, value.y);
}

static nvk_complex64 input_value(int row, int column)
{
    const int real_mixed = (row * 13 + column * 7 + row * column * 3) % 19 - 9;
    const int imag_mixed = (row * 5 + column * 11 + row * column * 2) % 17 - 8;
    const double diagonal = row == column ? 3.5 + row : 0.0;
    return (nvk_complex64){diagonal + (double)real_mixed / 13.0,
                           (row == column ? 0.75 + row / 9.0 : 0.0) +
                               (double)imag_mixed / 15.0};
}

void nvk_complex_geqrf_fill(void *matrix, int fp64, int m, int n, int lda)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            const nvk_complex64 value = row < m
                ? input_value(row, column) : kPadding;
            store_value(matrix, fp64, (size_t)row + (size_t)column * lda,
                        value);
        }
    }
}

void nvk_complex_geqrf_fill_diagonal(void *matrix, int fp64, int m, int n,
                                     int lda, int real_diagonal)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            nvk_complex64 value = {0.0, 0.0};
            if (row >= m)
                value = kPadding;
            else if (row == column)
                value = (nvk_complex64){2.0 + row,
                    real_diagonal ? 0.0 : 0.5 + row / 7.0};
            store_value(matrix, fp64, (size_t)row + (size_t)column * lda,
                        value);
        }
    }
}

void nvk_complex_geqrf_factor(void *matrix, void *tau, int fp64,
                              int m, int n, int lda)
{
    const int steps = m < n ? m : n;
    for (int k = 0; k < steps; ++k) {
        const size_t diagonal_index = (size_t)k + (size_t)k * lda;
        const nvk_complex64 alpha =
            load_value(matrix, fp64, diagonal_index);
        double tail_norm = 0.0;
        for (int row = k + 1; row < m; ++row) {
            const nvk_complex64 value = load_value(
                matrix, fp64, (size_t)row + (size_t)k * lda);
            tail_norm = hypot(tail_norm, magnitude(value));
        }

        double beta;
        nvk_complex64 reflector_tau;
        if (tail_norm == 0.0 && alpha.y == 0.0) {
            beta = alpha.x;
            reflector_tau = (nvk_complex64){0.0, 0.0};
        } else {
            const double norm = hypot(magnitude(alpha), tail_norm);
            beta = -copysign(norm, alpha.x);
            reflector_tau = (nvk_complex64){
                (beta - alpha.x) / beta, -alpha.y / beta};
            const nvk_complex64 denominator = {alpha.x - beta, alpha.y};
            for (int row = k + 1; row < m; ++row) {
                const size_t index = (size_t)row + (size_t)k * lda;
                store_value(matrix, fp64, index,
                            divide(load_value(matrix, fp64, index),
                                   denominator));
            }
        }
        store_value(matrix, fp64, diagonal_index,
                    (nvk_complex64){beta, 0.0});
        store_value(tau, fp64, (size_t)k, reflector_tau);

        const nvk_complex64 conjugated_tau = conjugate(reflector_tau);
        for (int column = k + 1; column < n; ++column) {
            nvk_complex64 dot = load_value(
                matrix, fp64, (size_t)k + (size_t)column * lda);
            for (int row = k + 1; row < m; ++row) {
                const nvk_complex64 vector_value = load_value(
                    matrix, fp64, (size_t)row + (size_t)k * lda);
                const nvk_complex64 matrix_value = load_value(
                    matrix, fp64, (size_t)row + (size_t)column * lda);
                dot = add(dot, multiply(conjugate(vector_value), matrix_value));
            }
            dot = multiply(conjugated_tau, dot);
            const size_t top = (size_t)k + (size_t)column * lda;
            store_value(matrix, fp64, top,
                        subtract(load_value(matrix, fp64, top), dot));
            for (int row = k + 1; row < m; ++row) {
                const size_t index = (size_t)row + (size_t)column * lda;
                const nvk_complex64 vector_value = load_value(
                    matrix, fp64, (size_t)row + (size_t)k * lda);
                store_value(matrix, fp64, index,
                    subtract(load_value(matrix, fp64, index),
                             multiply(vector_value, dot)));
            }
        }
    }
}

int nvk_complex_geqrf_verify(const char *label, const void *factor,
                             const void *tau, const void *original,
                             int fp64, int m, int n, int lda)
{
    const int steps = m < n ? m : n;
    const size_t q_count = m ? (size_t)m * (size_t)m : 1;
    nvk_complex64 *q = calloc(q_count, sizeof(*q));
    if (!q)
        return 0;
    for (int row = 0; row < m; ++row)
        q[(size_t)row + (size_t)row * m].x = 1.0;

    for (int k = 0; k < steps; ++k) {
        const nvk_complex64 reflector_tau = load_value(tau, fp64, (size_t)k);
        for (int row = 0; row < m; ++row) {
            nvk_complex64 dot = q[(size_t)row + (size_t)k * m];
            for (int column = k + 1; column < m; ++column) {
                const nvk_complex64 vector_value = load_value(
                    factor, fp64, (size_t)column + (size_t)k * lda);
                dot = add(dot, multiply(q[(size_t)row +
                                           (size_t)column * m],
                                        vector_value));
            }
            dot = multiply(dot, reflector_tau);
            q[(size_t)row + (size_t)k * m] = subtract(
                q[(size_t)row + (size_t)k * m], dot);
            for (int column = k + 1; column < m; ++column) {
                const nvk_complex64 vector_value = load_value(
                    factor, fp64, (size_t)column + (size_t)k * lda);
                const size_t index = (size_t)row + (size_t)column * m;
                q[index] = subtract(q[index],
                    multiply(dot, conjugate(vector_value)));
            }
        }
    }

    double max_residual = 0.0;
    double max_input = 0.0;
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row) {
            nvk_complex64 reconstructed = {0.0, 0.0};
            for (int k = 0; k < steps && k <= column; ++k) {
                const nvk_complex64 q_value =
                    q[(size_t)row + (size_t)k * m];
                const nvk_complex64 r_value = load_value(
                    factor, fp64, (size_t)k + (size_t)column * lda);
                reconstructed = add(reconstructed,
                                    multiply(q_value, r_value));
            }
            const nvk_complex64 expected = load_value(
                original, fp64, (size_t)row + (size_t)column * lda);
            const double residual = magnitude(subtract(reconstructed, expected));
            if (residual > max_residual)
                max_residual = residual;
            if (magnitude(expected) > max_input)
                max_input = magnitude(expected);
        }
    }

    double max_unitarity = 0.0;
    for (int column = 0; column < m; ++column) {
        for (int other = 0; other < m; ++other) {
            nvk_complex64 dot = {0.0, 0.0};
            for (int row = 0; row < m; ++row) {
                dot = add(dot, multiply(
                    conjugate(q[(size_t)row + (size_t)column * m]),
                    q[(size_t)row + (size_t)other * m]));
            }
            const nvk_complex64 expected = {
                column == other ? 1.0 : 0.0, 0.0};
            const double error = magnitude(subtract(dot, expected));
            if (error > max_unitarity)
                max_unitarity = error;
        }
    }

    int padding_ok = 1;
    for (int column = 0; column < n; ++column) {
        for (int row = m; row < lda; ++row) {
            const nvk_complex64 value = load_value(
                factor, fp64, (size_t)row + (size_t)column * lda);
            if (value.x != kPadding.x || value.y != kPadding.y)
                padding_ok = 0;
        }
    }
    const double tolerance = fp64 ? 2e-10 : 3e-4;
    const int passed = padding_ok &&
        max_residual <= tolerance * fmax(1.0, max_input) &&
        max_unitarity <= tolerance;
    if (!passed)
        fprintf(stderr,
                "FAIL %s: reconstruction %.3e, unitarity %.3e, padding %s\n",
                label, max_residual, max_unitarity,
                padding_ok ? "ok" : "changed");
    free(q);
    return passed;
}
