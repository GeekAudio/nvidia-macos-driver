#ifndef NVK_CUSOLVER_CHOLESKY_ABI_H
#define NVK_CUSOLVER_CHOLESKY_ABI_H

#include <stddef.h>
#include <stdint.h>

/*
 * Device launch ABI for column-major cuSOLVER Cholesky kernels.
 *
 * `upper == 0` selects the lower triangle; nonzero selects the upper
 * triangle. `info` points to a device int32 status value. Addresses are
 * passed as 64-bit integers so these structs are stable in CUDA launch
 * parameter blocks.
 */
typedef struct nvk_cusolver_potrf_params {
    uint64_t a;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t upper;
    uint32_t reserved;
} nvk_cusolver_potrf_params;

typedef struct nvk_cusolver_potrs_params {
    uint64_t a;
    uint64_t b;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t ldb;
    uint32_t nrhs;
    uint32_t upper;
    uint32_t reserved;
} nvk_cusolver_potrs_params;

/* Device-resident pointer-array launch ABI for batched real Cholesky. */
typedef struct nvk_cusolver_potrf_batched_params {
    uint64_t a_array;
    uint64_t info_array;
    uint32_t n;
    uint32_t lda;
    uint32_t batch_size;
    uint32_t upper;
} nvk_cusolver_potrf_batched_params;

typedef struct nvk_cusolver_potrs_batched_params {
    uint64_t a_array;
    uint64_t b_array;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t ldb;
    uint32_t nrhs;
    uint32_t batch_size;
    uint32_t upper;
} nvk_cusolver_potrs_batched_params;

#define NVK_CUSOLVER_CHOLESKY_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_potrf_params) == 32,
              "cuSOLVER potrf parameter ABI size");
static_assert(alignof(nvk_cusolver_potrf_params) == 8,
              "cuSOLVER potrf parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_potrf_params, a) == 0,
              "cuSOLVER potrf ABI offset: a");
static_assert(offsetof(nvk_cusolver_potrf_params, info) == 8,
              "cuSOLVER potrf ABI offset: info");
static_assert(offsetof(nvk_cusolver_potrf_params, n) == 16,
              "cuSOLVER potrf ABI offset: n");
static_assert(offsetof(nvk_cusolver_potrf_params, lda) == 20,
              "cuSOLVER potrf ABI offset: lda");
static_assert(offsetof(nvk_cusolver_potrf_params, upper) == 24,
              "cuSOLVER potrf ABI offset: upper");
static_assert(offsetof(nvk_cusolver_potrf_params, reserved) == 28,
              "cuSOLVER potrf ABI offset: reserved");

static_assert(sizeof(nvk_cusolver_potrs_params) == 48,
              "cuSOLVER potrs parameter ABI size");
static_assert(alignof(nvk_cusolver_potrs_params) == 8,
              "cuSOLVER potrs parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_potrs_params, a) == 0,
              "cuSOLVER potrs ABI offset: a");
static_assert(offsetof(nvk_cusolver_potrs_params, b) == 8,
              "cuSOLVER potrs ABI offset: b");
static_assert(offsetof(nvk_cusolver_potrs_params, info) == 16,
              "cuSOLVER potrs ABI offset: info");
static_assert(offsetof(nvk_cusolver_potrs_params, n) == 24,
              "cuSOLVER potrs ABI offset: n");
static_assert(offsetof(nvk_cusolver_potrs_params, lda) == 28,
              "cuSOLVER potrs ABI offset: lda");
static_assert(offsetof(nvk_cusolver_potrs_params, ldb) == 32,
              "cuSOLVER potrs ABI offset: ldb");
static_assert(offsetof(nvk_cusolver_potrs_params, nrhs) == 36,
              "cuSOLVER potrs ABI offset: nrhs");
static_assert(offsetof(nvk_cusolver_potrs_params, upper) == 40,
              "cuSOLVER potrs ABI offset: upper");
static_assert(offsetof(nvk_cusolver_potrs_params, reserved) == 44,
              "cuSOLVER potrs ABI offset: reserved");

static_assert(sizeof(nvk_cusolver_potrf_batched_params) == 32,
              "cuSOLVER batched potrf parameter ABI size");
static_assert(alignof(nvk_cusolver_potrf_batched_params) == 8,
              "cuSOLVER batched potrf parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_potrf_batched_params, n) == 16,
              "cuSOLVER batched potrf ABI offset: n");
static_assert(offsetof(nvk_cusolver_potrf_batched_params, batch_size) == 24,
              "cuSOLVER batched potrf ABI offset: batch_size");

static_assert(sizeof(nvk_cusolver_potrs_batched_params) == 48,
              "cuSOLVER batched potrs parameter ABI size");
static_assert(alignof(nvk_cusolver_potrs_batched_params) == 8,
              "cuSOLVER batched potrs parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_potrs_batched_params, n) == 24,
              "cuSOLVER batched potrs ABI offset: n");
static_assert(offsetof(nvk_cusolver_potrs_batched_params, batch_size) == 40,
              "cuSOLVER batched potrs ABI offset: batch_size");
#else
_Static_assert(sizeof(nvk_cusolver_potrf_params) == 32,
               "cuSOLVER potrf parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_potrf_params) == 8,
               "cuSOLVER potrf parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_potrf_params, reserved) == 28,
               "cuSOLVER potrf ABI offset: reserved");
_Static_assert(sizeof(nvk_cusolver_potrs_params) == 48,
               "cuSOLVER potrs parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_potrs_params) == 8,
               "cuSOLVER potrs parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_potrs_params, reserved) == 44,
               "cuSOLVER potrs ABI offset: reserved");
_Static_assert(sizeof(nvk_cusolver_potrf_batched_params) == 32,
               "cuSOLVER batched potrf parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_potrf_batched_params) == 8,
               "cuSOLVER batched potrf parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_potrf_batched_params, batch_size) == 24,
               "cuSOLVER batched potrf ABI offset: batch_size");
_Static_assert(sizeof(nvk_cusolver_potrs_batched_params) == 48,
               "cuSOLVER batched potrs parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_potrs_batched_params) == 8,
               "cuSOLVER batched potrs parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_potrs_batched_params, batch_size) == 40,
               "cuSOLVER batched potrs ABI offset: batch_size");
#endif

#endif
