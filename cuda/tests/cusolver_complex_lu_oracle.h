#ifndef NVK_CUSOLVER_COMPLEX_LU_ORACLE_H
#define NVK_CUSOLVER_COMPLEX_LU_ORACLE_H

#include <stddef.h>

void nvk_complex_lu_fill(void *matrix, int fp64, int m, int n, int lda,
                         int pivot_stress);
void nvk_complex_lu_fill_solution(void *solution, int fp64, int n, int nrhs,
                                  int ldb);
double nvk_complex_lu_solution_value(int fp64, int row, int rhs);
int nvk_complex_lu_factor(void *matrix, int fp64, int m, int n, int lda,
                          int *pivots, int pivoting);
int nvk_complex_lu_solve(void *b, int fp64, int trans, int n, int nrhs,
                         const void *a, int lda, const int *pivots, int ldb);
void nvk_complex_lu_make_rhs(void *b, int fp64, const void *a, int trans,
                             int n, int nrhs, int lda, int ldb);
double nvk_complex_lu_distance(const void *left, const void *right,
                               int fp64, size_t index);

#endif
