#ifndef NVK_CUSOLVER_GESVDA_ORACLE_H
#define NVK_CUSOLVER_GESVDA_ORACLE_H

#include <complex.h>

int nvk_cusolver_gesvda_oracle(const double complex *a, int m, int n, int lda,
                              int rank, double *s, double complex *u, int ldu,
                              double complex *v, int ldv, double *residual);

#endif
