#ifndef NVK_CUSOLVER_EIGEN_ORACLE_H
#define NVK_CUSOLVER_EIGEN_ORACLE_H

#include <complex.h>
#include <stddef.h>

/* The oracle expands the selected triangle to a dense Hermitian matrix, then
 * computes independently generated double-precision eigenpairs on the CPU.
 * matrix is row-major n-by-n; vectors is row-major with eigenvectors in cols. */
int nvk_cusolver_eigen_oracle(const void *a, int complex_values, int fp64,
                              int n, int lda, int upper, double *values,
                              double complex *vectors, double complex *matrix);

double complex nvk_cusolver_eigen_load(const void *data, int complex_values,
                                       int fp64, size_t index);
void nvk_cusolver_eigen_store(void *data, int complex_values, int fp64,
                              size_t index, double complex value);

#endif
