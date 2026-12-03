#include "cusolver_complex_unmqr_oracle.h"

#include "../include/cuComplex.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct nvk_unmqr_complex64 {
    double x;
    double y;
} nvk_unmqr_complex64;

size_t nvk_complex_unmqr_element_size(int fp64)
{
    return fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
}

static nvk_unmqr_complex64 load_value(const void *data, int fp64,
                                      size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return (nvk_unmqr_complex64){value.x, value.y};
    }
    const cuComplex value = ((const cuComplex *)data)[index];
    return (nvk_unmqr_complex64){value.x, value.y};
}

static void store_value(void *data, int fp64, size_t index,
                        nvk_unmqr_complex64 value)
{
    if (fp64) {
        ((cuDoubleComplex *)data)[index] =
            (cuDoubleComplex){value.x, value.y};
    } else {
        ((cuComplex *)data)[index] =
            (cuComplex){(float)value.x, (float)value.y};
    }
}

static nvk_unmqr_complex64 add(nvk_unmqr_complex64 a,
                               nvk_unmqr_complex64 b)
{
    return (nvk_unmqr_complex64){a.x + b.x, a.y + b.y};
}

static nvk_unmqr_complex64 subtract(nvk_unmqr_complex64 a,
                                    nvk_unmqr_complex64 b)
{
    return (nvk_unmqr_complex64){a.x - b.x, a.y - b.y};
}

static nvk_unmqr_complex64 multiply(nvk_unmqr_complex64 a,
                                    nvk_unmqr_complex64 b)
{
    return (nvk_unmqr_complex64){a.x * b.x - a.y * b.y,
                                 a.x * b.y + a.y * b.x};
}

static nvk_unmqr_complex64 conjugate(nvk_unmqr_complex64 value)
{
    return (nvk_unmqr_complex64){value.x, -value.y};
}

void nvk_complex_unmqr_fill(void *matrix, int fp64, int m, int n, int ldc)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < ldc; ++row) {
            nvk_unmqr_complex64 value;
            if (row >= m) {
                value = (nvk_unmqr_complex64){2345.625, -6789.125};
            } else {
                const int real_mix = (row * 17 + column * 9 + row * column * 5) % 29 - 14;
                const int imag_mix = (row * 7 + column * 13 + row * column * 3) % 23 - 11;
                value = (nvk_unmqr_complex64){
                    (double)real_mix / 11.0 + (row == column ? 1.75 : 0.0),
                    (double)imag_mix / 13.0 + (row == column ? 0.625 : 0.0)};
            }
            store_value(matrix, fp64, (size_t)row + (size_t)column * ldc,
                        value);
        }
    }
}

static nvk_unmqr_complex64 reflector_value(const void *a, int fp64,
                                            int reflector, int position,
                                            int lda)
{
    return position == reflector
        ? (nvk_unmqr_complex64){1.0, 0.0}
        : load_value(a, fp64,
                     (size_t)position + (size_t)reflector * (size_t)lda);
}

static nvk_unmqr_complex64 q_value(const nvk_unmqr_complex64 *q,
                                    int order, int trans, int row, int column)
{
    if (trans == 0)
        return q[(size_t)row + (size_t)column * (size_t)order];
    const nvk_unmqr_complex64 value =
        q[(size_t)column + (size_t)row * (size_t)order];
    return trans == 1 ? value : conjugate(value);
}

void nvk_complex_unmqr_oracle_apply(
    void *output, const void *input, int fp64, int side, int trans,
    int m, int n, int k, const void *a, int lda, const void *tau, int ldc)
{
    const size_t element_size = nvk_complex_unmqr_element_size(fp64);
    const int order = side == 0 ? m : n;
    const size_t matrix_elements = (size_t)order * (size_t)order;
    nvk_unmqr_complex64 *q = calloc(matrix_elements ? matrix_elements : 1,
                                    sizeof(*q));
    if (!q)
        return;
    memcpy(output, input, (size_t)ldc * (size_t)n * element_size);
    for (int diagonal = 0; diagonal < order; ++diagonal)
        q[(size_t)diagonal + (size_t)diagonal * (size_t)order].x = 1.0;

    /* Form Q by multiplying each reflector into the right side of Q. */
    for (int reflector = 0; reflector < k; ++reflector) {
        const nvk_unmqr_complex64 scale =
            load_value(tau, fp64, (size_t)reflector);
        for (int row = 0; row < order; ++row) {
            nvk_unmqr_complex64 dot = {0.0, 0.0};
            for (int position = reflector; position < order; ++position)
                dot = add(dot, multiply(
                    q[(size_t)row + (size_t)position * (size_t)order],
                    reflector_value(a, fp64, reflector, position, lda)));
            dot = multiply(dot, scale);
            for (int position = reflector; position < order; ++position) {
                const nvk_unmqr_complex64 vector =
                    reflector_value(a, fp64, reflector, position, lda);
                const size_t index = (size_t)row +
                                     (size_t)position * (size_t)order;
                q[index] = subtract(q[index], multiply(dot, conjugate(vector)));
            }
        }
    }

    if (side == 0) {
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                nvk_unmqr_complex64 result = {0.0, 0.0};
                for (int inner = 0; inner < m; ++inner)
                    result = add(result, multiply(
                        q_value(q, order, trans, row, inner),
                        load_value(input, fp64,
                            (size_t)inner + (size_t)column * (size_t)ldc)));
                store_value(output, fp64,
                    (size_t)row + (size_t)column * (size_t)ldc, result);
            }
        }
    } else {
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                nvk_unmqr_complex64 result = {0.0, 0.0};
                for (int inner = 0; inner < n; ++inner)
                    result = add(result, multiply(
                        load_value(input, fp64,
                            (size_t)row + (size_t)inner * (size_t)ldc),
                        q_value(q, order, trans, inner, column)));
                store_value(output, fp64,
                    (size_t)row + (size_t)column * (size_t)ldc, result);
            }
        }
    }
    free(q);
}
