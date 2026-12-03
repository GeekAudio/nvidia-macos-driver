#ifndef NVK_CUSOLVER_XGEQRF_GENERIC_ORACLE_H
#define NVK_CUSOLVER_XGEQRF_GENERIC_ORACLE_H

#include <stddef.h>

size_t nvk_xgeqrf_oracle_scalar_size(int fp64);
void nvk_xgeqrf_oracle_fill(void *matrix, int fp64, int m, int n, int lda);
void nvk_xgeqrf_oracle_factor(void *matrix, void *tau, int fp64,
                              int m, int n, int lda);
int nvk_xgeqrf_oracle_verify(const char *label, const void *factor,
                             const void *tau, const void *original,
                             int fp64, int m, int n, int lda);

#endif
