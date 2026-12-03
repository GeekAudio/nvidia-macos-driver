#ifndef NVK_CUSOLVER_SYTRF_HOST_H
#define NVK_CUSOLVER_SYTRF_HOST_H

#include <stdint.h>

#include "../../include/library_types.h"

/* Host-side LAPACK implementation used by the CUDA ABI staging path. */
int nvk_cusolver_sytrf_host_workspace_size(cudaDataType type, int n, int *lwork);
int nvk_cusolver_sytrf_host_factor(cudaDataType type, char uplo, int n, void *a,
                                   int lda, int32_t *ipiv, int *info);
int nvk_cusolver_sytrf_host_validate_pivots(char uplo, int n, const int64_t *ipiv);
int nvk_cusolver_sytrs_host_solve(cudaDataType type, char uplo, int n, int nrhs,
                                  const void *a, int lda, const int64_t *ipiv,
                                  void *b, int ldb, int *info);

#endif
