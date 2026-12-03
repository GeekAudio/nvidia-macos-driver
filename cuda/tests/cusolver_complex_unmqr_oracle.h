#ifndef NVK_CUSOLVER_COMPLEX_UNMQR_ORACLE_H
#define NVK_CUSOLVER_COMPLEX_UNMQR_ORACLE_H

#include <stddef.h>

size_t nvk_complex_unmqr_element_size(int fp64);
void nvk_complex_unmqr_fill(void *matrix, int fp64, int m, int n, int ldc);
void nvk_complex_unmqr_oracle_apply(
    void *output, const void *input, int fp64, int side, int trans,
    int m, int n, int k, const void *a, int lda, const void *tau, int ldc);

#endif
