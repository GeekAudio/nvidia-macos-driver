#include "cusolver_gesvda_oracle.h"

#include "cusolver_eigen_oracle.h"
#include "../include/cuComplex.h"

#include <math.h>
#include <stdlib.h>

int nvk_cusolver_gesvda_oracle(const double complex *a, int m, int n, int lda,
                              int rank, double *s, double complex *u, int ldu,
                              double complex *v, int ldv, double *residual)
{
    if (!a || !s || !u || !v || !residual || m < n || n < 1 || rank < 1 ||
        rank > n || lda < m || ldu < m || ldv < n)
        return 0;
    cuDoubleComplex *gram = calloc((size_t)n * n, sizeof(*gram));
    double *eigenvalues = calloc((size_t)n, sizeof(*eigenvalues));
    double complex *eigenvectors = calloc((size_t)n * n, sizeof(*eigenvectors));
    double complex *dense = calloc((size_t)n * n, sizeof(*dense));
    if (!gram || !eigenvalues || !eigenvectors || !dense) {
        free(gram);
        free(eigenvalues);
        free(eigenvectors);
        free(dense);
        return 0;
    }

    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            double complex value = 0.0;
            for (int k = 0; k < m; ++k)
                value += conj(a[k + (size_t)row * lda]) *
                         a[k + (size_t)column * lda];
            gram[row + (size_t)column * n] = (cuDoubleComplex){
                creal(value), cimag(value)};
        }
    }
    const int diagonalized = nvk_cusolver_eigen_oracle(
        gram, 1, 1, n, n, 1, eigenvalues, eigenvectors, dense);
    if (!diagonalized) {
        free(gram);
        free(eigenvalues);
        free(eigenvectors);
        free(dense);
        return 0;
    }

    int valid = 1;
    for (int column = 0; column < rank; ++column) {
        const int eigen_column = n - 1 - column;
        const double eigenvalue = eigenvalues[eigen_column];
        if (!(eigenvalue > 0.0)) {
            valid = 0;
            break;
        }
        s[column] = sqrt(eigenvalue);
        for (int row = 0; row < n; ++row)
            v[row + (size_t)column * ldv] =
                eigenvectors[(size_t)row * n + eigen_column];
        for (int row = 0; row < m; ++row) {
            double complex value = 0.0;
            for (int k = 0; k < n; ++k)
                value += a[row + (size_t)k * lda] *
                         v[k + (size_t)column * ldv];
            u[row + (size_t)column * ldu] = value / s[column];
        }
    }

    if (valid && rank == n) {
        double sum = 0.0;
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                double complex reconstructed = 0.0;
                for (int k = 0; k < rank; ++k)
                    reconstructed += u[row + (size_t)k * ldu] * s[k] *
                        conj(v[column + (size_t)k * ldv]);
                const double complex difference = reconstructed -
                    a[row + (size_t)column * lda];
                sum += creal(difference * conj(difference));
            }
        }
        *residual = sqrt(sum);
    } else if (valid) {
        double reconstruction_norm_squared = 0.0;
        double singular_norm_squared = 0.0;
        for (int column = 0; column < rank; ++column) {
            double left_norm_squared = 0.0;
            for (int row = 0; row < m; ++row) {
                const double complex value = u[row + (size_t)column * ldu];
                left_norm_squared += creal(value * conj(value));
            }
            const double sigma_squared = s[column] * s[column];
            reconstruction_norm_squared += sigma_squared * left_norm_squared;
            singular_norm_squared += sigma_squared;
        }
        *residual = sqrt(reconstruction_norm_squared) -
                    sqrt(singular_norm_squared);
    }

    free(gram);
    free(eigenvalues);
    free(eigenvectors);
    free(dense);
    return valid;
}
