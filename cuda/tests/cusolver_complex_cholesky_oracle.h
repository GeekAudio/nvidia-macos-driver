#ifndef NVK_CUSOLVER_COMPLEX_CHOLESKY_ORACLE_H
#define NVK_CUSOLVER_COMPLEX_CHOLESKY_ORACLE_H

#include <stddef.h>

typedef struct nvk_complex_oracle_value {
    double x;
    double y;
} nvk_complex_oracle_value;

enum {
    NVK_COMPLEX_CHOLESKY_N = 4,
    NVK_COMPLEX_CHOLESKY_LDA = 6,
    NVK_COMPLEX_CHOLESKY_LDB = 6,
    NVK_COMPLEX_CHOLESKY_NRHS = 3,
    NVK_COMPLEX_CHOLESKY_BATCH = 3,
    NVK_COMPLEX_CHOLESKY_BATCH_SOLVE = 2
};

nvk_complex_oracle_value nvk_complex_cholesky_factor_value(
    int batch, int row, int column);
nvk_complex_oracle_value nvk_complex_cholesky_matrix_value(
    int batch, int row, int column);
nvk_complex_oracle_value nvk_complex_cholesky_solution_value(
    int batch, int row, int rhs);
nvk_complex_oracle_value nvk_complex_cholesky_load(
    const void *base, int fp64, size_t index);
void nvk_complex_cholesky_store(void *base, int fp64, size_t index,
                                nvk_complex_oracle_value value);
void nvk_complex_cholesky_fill_matrix(void *matrix, int fp64, int batch,
                                      int n, int lda, int upper);
void nvk_complex_cholesky_fill_rhs(void *rhs, int fp64, int batch, int n,
                                   int ldb, int nrhs);
int nvk_complex_cholesky_cpu_factor(void *matrix, int fp64, int n, int lda,
                                    int upper);
void nvk_complex_cholesky_cpu_solve(const void *factor, void *rhs, int fp64,
                                    int n, int lda, int ldb, int nrhs,
                                    int upper);
int nvk_complex_cholesky_close(nvk_complex_oracle_value actual,
                               nvk_complex_oracle_value expected, int fp64);

#endif
