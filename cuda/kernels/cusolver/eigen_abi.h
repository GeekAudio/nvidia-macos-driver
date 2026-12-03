#ifndef NVK_CUSOLVER_EIGEN_ABI_H
#define NVK_CUSOLVER_EIGEN_ABI_H

#include <stddef.h>
#include <stdint.h>

/* By-value launch packet shared by S/D/C/Z eigen kernels. */
typedef struct nvk_cusolver_eigen_params {
    uint64_t a;
    uint64_t w;
    uint64_t work;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t uplo;
    uint32_t jobz;
    uint64_t residual;
    uint64_t sweeps;
    double tolerance;
    uint32_t max_sweeps;
    uint32_t batch_size;
    uint32_t flags;
    uint32_t sort_eig;
} nvk_cusolver_eigen_params;

#define NVK_CUSOLVER_EIGEN_THREADS 128u
#define NVK_CUSOLVER_EIGEN_FLAG_SYEVJ 1u
#define NVK_CUSOLVER_EIGEN_FLAG_BATCHED 2u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_eigen_params) == 88,
              "cuSOLVER eigen parameter ABI size");
static_assert(alignof(nvk_cusolver_eigen_params) == 8,
              "cuSOLVER eigen parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_eigen_params, n) == 32,
              "cuSOLVER eigen parameter ABI offset: n");
static_assert(offsetof(nvk_cusolver_eigen_params, jobz) == 44,
              "cuSOLVER eigen parameter ABI offset: jobz");
static_assert(offsetof(nvk_cusolver_eigen_params, residual) == 48,
              "cuSOLVER eigen parameter ABI offset: residual");
static_assert(offsetof(nvk_cusolver_eigen_params, tolerance) == 64,
              "cuSOLVER eigen parameter ABI offset: tolerance");
static_assert(offsetof(nvk_cusolver_eigen_params, flags) == 80,
              "cuSOLVER eigen parameter ABI offset: flags");
#else
_Static_assert(sizeof(nvk_cusolver_eigen_params) == 88,
               "cuSOLVER eigen parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_eigen_params) == 8,
               "cuSOLVER eigen parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_eigen_params, n) == 32,
               "cuSOLVER eigen parameter ABI offset: n");
_Static_assert(offsetof(nvk_cusolver_eigen_params, jobz) == 44,
               "cuSOLVER eigen parameter ABI offset: jobz");
_Static_assert(offsetof(nvk_cusolver_eigen_params, residual) == 48,
               "cuSOLVER eigen parameter ABI offset: residual");
_Static_assert(offsetof(nvk_cusolver_eigen_params, tolerance) == 64,
               "cuSOLVER eigen parameter ABI offset: tolerance");
_Static_assert(offsetof(nvk_cusolver_eigen_params, flags) == 80,
               "cuSOLVER eigen parameter ABI offset: flags");
#endif

#endif
