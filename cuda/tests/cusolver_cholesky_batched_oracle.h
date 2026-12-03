#ifndef NVK_CUSOLVER_CHOLESKY_BATCHED_ORACLE_H
#define NVK_CUSOLVER_CHOLESKY_BATCHED_ORACLE_H

#include <stddef.h>

enum {
    NVK_CUSOLVER_BATCHED_N = 4,
    NVK_CUSOLVER_BATCHED_LDA = 6,
    NVK_CUSOLVER_BATCHED_LDB = 6,
    NVK_CUSOLVER_BATCHED_COUNT = 3,
    NVK_CUSOLVER_BATCHED_SOLVE_COUNT = 2
};

double nvk_cholesky_batched_factor_value(int batch, int row, int column);
double nvk_cholesky_batched_matrix_value(int batch, int row, int column);
double nvk_cholesky_batched_solution_value(int batch, int row);
void nvk_cholesky_batched_fill_matrix(void *matrix, int fp64, int batch,
                                      int n, int lda, int upper);
void nvk_cholesky_batched_fill_rhs(void *rhs, int fp64, int batch,
                                   int n, int ldb);
int nvk_cholesky_batched_cpu_factor(void *matrix, int fp64, int n, int lda,
                                    int upper);
void nvk_cholesky_batched_cpu_solve(const void *factor, void *rhs, int fp64,
                                    int n, int lda, int ldb, int upper);
double nvk_cholesky_batched_load(const void *base, int fp64, size_t index);
void nvk_cholesky_batched_store(void *base, int fp64, size_t index,
                                double value);
int nvk_cholesky_batched_close(double actual, double expected, int fp64);

#endif
