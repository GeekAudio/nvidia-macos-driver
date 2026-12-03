#ifndef NVK_CUSOLVER_EIGEN_FIXTURE_H
#define NVK_CUSOLVER_EIGEN_FIXTURE_H

#include <complex.h>
#include <stddef.h>

#include "../include/cuComplex.h"

static inline void nvk_cusolver_eigen_fill_matrix(double complex *matrix, int n,
                                                 double scale)
{
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            if (n == 2 && row == column) {
                const double diagonal = scale >= 1e30
                    ? (row == 0 ? -3.0 : 3.0) : 2.0;
                matrix[(size_t)row * n + column] = diagonal * scale;
            } else if (n == 2 && row < column) {
                matrix[(size_t)row * n + column] = scale + I * (0.5 * scale);
            } else if (n == 2) {
                matrix[(size_t)row * n + column] =
                    conj(matrix[(size_t)column * n + row]);
            } else if (row == column) {
                matrix[(size_t)row * n + column] =
                    scale * (-1.25 + 0.72 * (double)row);
            } else if (row < column) {
                const int real_code = ((row + 1) * 3 + (column + 2) * 5) % 13;
                const int imag_code = ((row + 2) * 7 + (column + 3) * 3) % 9;
                const double real = (real_code - 6) * 0.09;
                const double imag = (imag_code - 4) * 0.08;
                matrix[(size_t)row * n + column] = scale * (real + I * imag);
            } else {
                matrix[(size_t)row * n + column] =
                    conj(matrix[(size_t)column * n + row]);
            }
        }
    }
}

static inline size_t nvk_cusolver_eigen_element_size(int complex_values, int fp64)
{
    return complex_values ? (fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex))
                          : (fp64 ? sizeof(double) : sizeof(float));
}

#endif
