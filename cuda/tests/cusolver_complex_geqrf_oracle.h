#ifndef NVK_CUSOLVER_COMPLEX_GEQRF_ORACLE_H
#define NVK_CUSOLVER_COMPLEX_GEQRF_ORACLE_H

#include <stddef.h>

size_t nvk_complex_geqrf_element_size(int fp64);
void nvk_complex_geqrf_fill(void *matrix, int fp64, int m, int n, int lda);
void nvk_complex_geqrf_fill_diagonal(void *matrix, int fp64, int m, int n,
                                     int lda, int real_diagonal);
void nvk_complex_geqrf_factor(void *matrix, void *tau, int fp64,
                              int m, int n, int lda);
int nvk_complex_geqrf_verify(const char *label, const void *factor,
                             const void *tau, const void *original,
                             int fp64, int m, int n, int lda);

#endif
