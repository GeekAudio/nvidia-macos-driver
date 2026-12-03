#ifndef NVK_CUSOLVER_COMPLEX_UNGQR_ORACLE_H
#define NVK_CUSOLVER_COMPLEX_UNGQR_ORACLE_H

#include <stddef.h>

size_t nvk_complex_ungqr_element_size(int fp64);
int nvk_complex_ungqr_cpu_reference(void *q, const void *factor,
                                    const void *tau, int fp64, int m, int n,
                                    int k, int lda);
int nvk_complex_ungqr_verify(const char *label, const void *q,
                             const void *factor, const void *tau,
                             const void *original, int fp64, int m, int n,
                             int k, int lda);

#endif
