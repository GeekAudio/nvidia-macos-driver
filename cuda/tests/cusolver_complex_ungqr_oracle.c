#include "cusolver_complex_ungqr_oracle.h"

#include "cusolver_complex_geqrf_oracle.h"
#include "../include/cuComplex.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    double real;
    double imag;
} complex64;

static complex64 load_complex(const void *data, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return (complex64){value.x, value.y};
    }
    const cuComplex value = ((const cuComplex *)data)[index];
    return (complex64){value.x, value.y};
}

static void store_complex(void *data, int fp64, size_t index, complex64 value)
{
    if (fp64) {
        ((cuDoubleComplex *)data)[index] =
            (cuDoubleComplex){value.real, value.imag};
    } else {
        ((cuComplex *)data)[index] =
            (cuComplex){(float)value.real, (float)value.imag};
    }
}

static complex64 add(complex64 left, complex64 right)
{
    return (complex64){left.real + right.real, left.imag + right.imag};
}

static complex64 subtract(complex64 left, complex64 right)
{
    return (complex64){left.real - right.real, left.imag - right.imag};
}

static complex64 conjugate(complex64 value)
{
    return (complex64){value.real, -value.imag};
}

static complex64 multiply(complex64 left, complex64 right)
{
    return (complex64){left.real * right.real - left.imag * right.imag,
                       left.real * right.imag + left.imag * right.real};
}

static double magnitude(complex64 value)
{
    return hypot(value.real, value.imag);
}

size_t nvk_complex_ungqr_element_size(int fp64)
{
    return fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
}

static int valid_shape(int m, int n, int k, int lda)
{
    return m >= 0 && n >= 0 && n <= m && k >= 0 && k <= n &&
           lda >= (m ? m : 1);
}

int nvk_complex_ungqr_cpu_reference(void *q, const void *factor,
                                    const void *tau, int fp64, int m, int n,
                                    int k, int lda)
{
    if (!valid_shape(m, n, k, lda) ||
        (m && n && (!q || !factor)) || (k && !tau) ||
        (k && (size_t)m > SIZE_MAX / (size_t)k) ||
        (m && (size_t)n > SIZE_MAX / (size_t)lda))
        return 0;

    complex64 *reflectors = NULL;
    complex64 *vector = NULL;
    if (m && k) {
        reflectors = calloc((size_t)m * (size_t)k, sizeof(*reflectors));
        if (!reflectors)
            return 0;
        for (int column = 0; column < k; ++column) {
            for (int row = column + 1; row < m; ++row) {
                reflectors[(size_t)row + (size_t)column * m] =
                    load_complex(factor, fp64,
                                 (size_t)row + (size_t)column * lda);
            }
        }
    }
    if (m) {
        vector = calloc((size_t)m, sizeof(*vector));
        if (!vector) {
            free(reflectors);
            return 0;
        }
    }

    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < m; ++row)
            vector[row] = (complex64){row == column ? 1.0 : 0.0, 0.0};

        for (int reflector = k; reflector > 0; --reflector) {
            const int index = reflector - 1;
            complex64 dot = {0.0, 0.0};
            for (int row = index; row < m; ++row) {
                const complex64 v = row == index
                    ? (complex64){1.0, 0.0}
                    : reflectors[(size_t)row + (size_t)index * m];
                dot = add(dot, multiply(conjugate(v), vector[row]));
            }
            const complex64 coefficient = multiply(
                load_complex(tau, fp64, (size_t)index), dot);
            for (int row = index; row < m; ++row) {
                const complex64 v = row == index
                    ? (complex64){1.0, 0.0}
                    : reflectors[(size_t)row + (size_t)index * m];
                vector[row] = subtract(vector[row], multiply(v, coefficient));
            }
        }

        for (int row = 0; row < m; ++row)
            store_complex(q, fp64, (size_t)row + (size_t)column * lda,
                          vector[row]);
    }
    free(vector);
    free(reflectors);
    return 1;
}

int nvk_complex_ungqr_verify(const char *label, const void *q,
                             const void *factor, const void *tau,
                             const void *original, int fp64, int m, int n,
                             int k, int lda)
{
    if (!valid_shape(m, n, k, lda) ||
        (m && n && (!q || !factor || !original)) || (k && !tau))
        return 0;

    double max_unitarity = 0.0;
    for (int left = 0; left < n; ++left) {
        for (int right = 0; right < n; ++right) {
            complex64 dot = {0.0, 0.0};
            for (int row = 0; row < m; ++row) {
                dot = add(dot, multiply(
                    conjugate(load_complex(q, fp64,
                        (size_t)row + (size_t)left * lda)),
                    load_complex(q, fp64,
                        (size_t)row + (size_t)right * lda)));
            }
            const complex64 expected = {left == right ? 1.0 : 0.0, 0.0};
            const double error = magnitude(subtract(dot, expected));
            if (error > max_unitarity)
                max_unitarity = error;
        }
    }

    double max_residual = 0.0;
    double max_input = 0.0;
    if (k == n) {
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                complex64 reconstructed = {0.0, 0.0};
                for (int reflector = 0; reflector < k && reflector <= column;
                     ++reflector) {
                    reconstructed = add(reconstructed, multiply(
                        load_complex(q, fp64,
                            (size_t)row + (size_t)reflector * lda),
                        load_complex(factor, fp64,
                            (size_t)reflector + (size_t)column * lda)));
                }
                const complex64 expected = load_complex(original, fp64,
                    (size_t)row + (size_t)column * lda);
                const double residual = magnitude(subtract(reconstructed, expected));
                if (residual > max_residual)
                    max_residual = residual;
                const double input_magnitude = magnitude(expected);
                if (input_magnitude > max_input)
                    max_input = input_magnitude;
            }
        }
    }

    const double tolerance = fp64 ? 3e-10 : 5e-4;
    const int passed = max_unitarity <= tolerance &&
        max_residual <= tolerance * fmax(1.0, max_input);
    if (!passed)
        fprintf(stderr, "FAIL %s: residual %.3e, unitarity %.3e\n",
                label ? label : "complex UNGQR oracle", max_residual,
                max_unitarity);
    return passed;
}
