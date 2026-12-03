#ifndef NVK_CUSOLVER_EIGEN_ABI_H
#define NVK_CUSOLVER_EIGEN_ABI_H

#include <stddef.h>
#include <stdint.h>

/* By-value launch packet shared by the S/D syevd and C/Z heevd kernels. */
typedef struct nvk_cusolver_eigen_params {
    uint64_t a;
    uint64_t w;
    uint64_t work;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t uplo;
    uint32_t jobz;
} nvk_cusolver_eigen_params;

#define NVK_CUSOLVER_EIGEN_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_eigen_params) == 48,
              "cuSOLVER eigen parameter ABI size");
static_assert(alignof(nvk_cusolver_eigen_params) == 8,
              "cuSOLVER eigen parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_eigen_params, n) == 32,
              "cuSOLVER eigen parameter ABI offset: n");
static_assert(offsetof(nvk_cusolver_eigen_params, jobz) == 44,
              "cuSOLVER eigen parameter ABI offset: jobz");
#else
_Static_assert(sizeof(nvk_cusolver_eigen_params) == 48,
               "cuSOLVER eigen parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_eigen_params) == 8,
               "cuSOLVER eigen parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_eigen_params, n) == 32,
               "cuSOLVER eigen parameter ABI offset: n");
_Static_assert(offsetof(nvk_cusolver_eigen_params, jobz) == 44,
               "cuSOLVER eigen parameter ABI offset: jobz");
#endif

#endif
