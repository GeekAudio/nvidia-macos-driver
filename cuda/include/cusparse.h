#ifndef NVK_CUSPARSE_H
#define NVK_CUSPARSE_H

#include <stddef.h>
#include <stdint.h>

#include "cuda_runtime_api.h"
#include "cuComplex.h"
#include "library_types.h"

#ifndef CUSPARSEAPI
#define CUSPARSEAPI
#endif

#define CUSPARSE_VER_MAJOR 12
#define CUSPARSE_VER_MINOR 5
#define CUSPARSE_VER_PATCH 10
#define CUSPARSE_VER_BUILD 65
#define CUSPARSE_VERSION (CUSPARSE_VER_MAJOR * 1000 + CUSPARSE_VER_MINOR * 100 + CUSPARSE_VER_PATCH)

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CUSPARSE_STATUS_SUCCESS = 0,
    CUSPARSE_STATUS_NOT_INITIALIZED = 1,
    CUSPARSE_STATUS_ALLOC_FAILED = 2,
    CUSPARSE_STATUS_INVALID_VALUE = 3,
    CUSPARSE_STATUS_ARCH_MISMATCH = 4,
    CUSPARSE_STATUS_MAPPING_ERROR = 5,
    CUSPARSE_STATUS_EXECUTION_FAILED = 6,
    CUSPARSE_STATUS_INTERNAL_ERROR = 7,
    CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
    CUSPARSE_STATUS_ZERO_PIVOT = 9,
    CUSPARSE_STATUS_NOT_SUPPORTED = 10,
    CUSPARSE_STATUS_INSUFFICIENT_RESOURCES = 11
} cusparseStatus_t;

typedef enum {
    CUSPARSE_POINTER_MODE_HOST = 0,
    CUSPARSE_POINTER_MODE_DEVICE = 1
} cusparsePointerMode_t;

typedef enum {
    CUSPARSE_INDEX_BASE_ZERO = 0,
    CUSPARSE_INDEX_BASE_ONE = 1
} cusparseIndexBase_t;

typedef enum {
    CUSPARSE_MATRIX_TYPE_GENERAL = 0,
    CUSPARSE_MATRIX_TYPE_SYMMETRIC = 1,
    CUSPARSE_MATRIX_TYPE_HERMITIAN = 2,
    CUSPARSE_MATRIX_TYPE_TRIANGULAR = 3
} cusparseMatrixType_t;

typedef enum {
    CUSPARSE_OPERATION_NON_TRANSPOSE = 0,
    CUSPARSE_OPERATION_TRANSPOSE = 1,
    CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2
} cusparseOperation_t;

typedef enum {
    CUSPARSE_DIRECTION_ROW = 0,
    CUSPARSE_DIRECTION_COLUMN = 1
} cusparseDirection_t;

typedef enum {
    CUSPARSE_FORMAT_CSR = 1,
    CUSPARSE_FORMAT_CSC = 2,
    CUSPARSE_FORMAT_COO = 3,
    CUSPARSE_FORMAT_BLOCKED_ELL = 5,
    CUSPARSE_FORMAT_BSR = 6,
    CUSPARSE_FORMAT_SLICED_ELLPACK = 7
} cusparseFormat_t;

typedef enum {
    CUSPARSE_INDEX_16U = 1,
    CUSPARSE_INDEX_32I = 2,
    CUSPARSE_INDEX_64I = 3
} cusparseIndexType_t;

typedef enum {
    CUSPARSE_SPMV_ALG_DEFAULT = 0,
    CUSPARSE_SPMV_COO_ALG1 = 1,
    CUSPARSE_SPMV_CSR_ALG1 = 2,
    CUSPARSE_SPMV_CSR_ALG2 = 3,
    CUSPARSE_SPMV_COO_ALG2 = 4,
    CUSPARSE_SPMV_SELL_ALG1 = 5
} cusparseSpMVAlg_t;

typedef enum {
    CUSPARSE_ORDER_COL = 1,
    CUSPARSE_ORDER_ROW = 2
} cusparseOrder_t;

typedef enum {
    CUSPARSE_SPMM_ALG_DEFAULT = 0,
    CUSPARSE_SPMM_COO_ALG1 = 1,
    CUSPARSE_SPMM_COO_ALG2 = 2,
    CUSPARSE_SPMM_COO_ALG3 = 3,
    CUSPARSE_SPMM_COO_ALG4 = 5,
    CUSPARSE_SPMM_CSR_ALG1 = 4,
    CUSPARSE_SPMM_CSR_ALG2 = 6,
    CUSPARSE_SPMM_CSR_ALG3 = 12,
    CUSPARSE_SPMM_BLOCKED_ELL_ALG1 = 13,
    CUSPARSE_SPMM_BSR_ALG1 = 14
} cusparseSpMMAlg_t;

typedef enum {
    CUSPARSE_SPGEMM_DEFAULT = 0,
    CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC = 1,
    CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC = 2,
    CUSPARSE_SPGEMM_ALG1 = 3,
    CUSPARSE_SPGEMM_ALG2 = 4,
    CUSPARSE_SPGEMM_ALG3 = 5
} cusparseSpGEMMAlg_t;

typedef enum {
    CUSPARSE_SDDMM_ALG_DEFAULT = 0
} cusparseSDDMMAlg_t;

typedef enum {
    CUSPARSE_FILL_MODE_LOWER = 0,
    CUSPARSE_FILL_MODE_UPPER = 1
} cusparseFillMode_t;

typedef enum {
    CUSPARSE_DIAG_TYPE_NON_UNIT = 0,
    CUSPARSE_DIAG_TYPE_UNIT = 1
} cusparseDiagType_t;

typedef enum {
    CUSPARSE_SPMAT_FILL_MODE = 0,
    CUSPARSE_SPMAT_DIAG_TYPE = 1
} cusparseSpMatAttribute_t;

typedef enum {
    CUSPARSE_SPSV_ALG_DEFAULT = 0
} cusparseSpSVAlg_t;

typedef enum {
    CUSPARSE_SOLVE_POLICY_NO_LEVEL = 0,
    CUSPARSE_SOLVE_POLICY_USE_LEVEL = 1
} cusparseSolvePolicy_t;

typedef enum {
    CUSPARSE_SPSV_UPDATE_GENERAL = 0,
    CUSPARSE_SPSV_UPDATE_DIAGONAL = 1
} cusparseSpSVUpdate_t;

typedef struct cusparseContext *cusparseHandle_t;
typedef struct cusparseMatDescr *cusparseMatDescr_t;
typedef struct bsrsv2Info *bsrsv2Info_t;
typedef struct bsrsm2Info *bsrsm2Info_t;
typedef struct cusparseSpMatDescr *cusparseSpMatDescr_t;
typedef const struct cusparseSpMatDescr *cusparseConstSpMatDescr_t;
typedef struct cusparseDnVecDescr *cusparseDnVecDescr_t;
typedef const struct cusparseDnVecDescr *cusparseConstDnVecDescr_t;
typedef struct cusparseDnMatDescr *cusparseDnMatDescr_t;
typedef const struct cusparseDnMatDescr *cusparseConstDnMatDescr_t;
typedef struct cusparseSpSVDescr *cusparseSpSVDescr_t;

typedef enum {
    CUSPARSE_SPSM_ALG_DEFAULT = 0
} cusparseSpSMAlg_t;

typedef struct cusparseSpSMDescr *cusparseSpSMDescr_t;
typedef struct cusparseSpGEMMDescr *cusparseSpGEMMDescr_t;

cusparseStatus_t CUSPARSEAPI cusparseCreate(cusparseHandle_t *handle);
cusparseStatus_t CUSPARSEAPI cusparseDestroy(cusparseHandle_t handle);
cusparseStatus_t CUSPARSEAPI cusparseGetVersion(cusparseHandle_t handle, int *version);
cusparseStatus_t CUSPARSEAPI cusparseGetProperty(libraryPropertyType type, int *value);
const char *CUSPARSEAPI cusparseGetErrorName(cusparseStatus_t status);
const char *CUSPARSEAPI cusparseGetErrorString(cusparseStatus_t status);
cusparseStatus_t CUSPARSEAPI cusparseSetStream(cusparseHandle_t handle, cudaStream_t stream);
cusparseStatus_t CUSPARSEAPI cusparseGetStream(cusparseHandle_t handle, cudaStream_t *stream);
cusparseStatus_t CUSPARSEAPI cusparseSetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t mode);
cusparseStatus_t CUSPARSEAPI cusparseGetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t *mode);

/* Legacy BSR matrix multiplication on the handle stream. */
cusparseStatus_t CUSPARSEAPI cusparseSbsrmm(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_b,
    int mb, int n, int kb, int nnzb, const float *alpha,
    const cusparseMatDescr_t matrix_a, const float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    const float *matrix_b, int leading_dimension_b,
    const float *beta, float *matrix_c, int leading_dimension_c);

cusparseStatus_t CUSPARSEAPI cusparseDbsrmm(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_b,
    int mb, int n, int kb, int nnzb, const double *alpha,
    const cusparseMatDescr_t matrix_a, const double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    const double *matrix_b, int leading_dimension_b,
    const double *beta, double *matrix_c, int leading_dimension_c);

cusparseStatus_t CUSPARSEAPI cusparseCbsrmm(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_b,
    int mb, int n, int kb, int nnzb, const cuComplex *alpha,
    const cusparseMatDescr_t matrix_a, const cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    const cuComplex *matrix_b, int leading_dimension_b,
    const cuComplex *beta, cuComplex *matrix_c, int leading_dimension_c);

cusparseStatus_t CUSPARSEAPI cusparseZbsrmm(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_b,
    int mb, int n, int kb, int nnzb, const cuDoubleComplex *alpha,
    const cusparseMatDescr_t matrix_a, const cuDoubleComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    const cuDoubleComplex *matrix_b, int leading_dimension_b,
    const cuDoubleComplex *beta, cuDoubleComplex *matrix_c, int leading_dimension_c);

cusparseStatus_t CUSPARSEAPI cusparseSbsrmv(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int kb, int nnzb,
    const float *alpha, const cusparseMatDescr_t matrix_a,
    const float *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const float *x,
    const float *beta, float *y);

cusparseStatus_t CUSPARSEAPI cusparseDbsrmv(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int kb, int nnzb,
    const double *alpha, const cusparseMatDescr_t matrix_a,
    const double *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const double *x,
    const double *beta, double *y);

cusparseStatus_t CUSPARSEAPI cusparseCbsrmv(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int kb, int nnzb,
    const cuComplex *alpha, const cusparseMatDescr_t matrix_a,
    const cuComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const cuComplex *x,
    const cuComplex *beta, cuComplex *y);

cusparseStatus_t CUSPARSEAPI cusparseZbsrmv(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int kb, int nnzb,
    const cuDoubleComplex *alpha, const cusparseMatDescr_t matrix_a,
    const cuDoubleComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, const cuDoubleComplex *x,
    const cuDoubleComplex *beta, cuDoubleComplex *y);

/* Deprecated BSR triangular solve. */
cusparseStatus_t CUSPARSEAPI cusparseCreateBsrsv2Info(bsrsv2Info_t *info);
cusparseStatus_t CUSPARSEAPI cusparseDestroyBsrsv2Info(bsrsv2Info_t info);
cusparseStatus_t CUSPARSEAPI cusparseSbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes);
cusparseStatus_t CUSPARSEAPI cusparseDbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes);
cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes);
cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuDoubleComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes);
cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_bufferSizeExt(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, size_t *buffer_size_in_bytes);
cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_bufferSizeExt(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuDoubleComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, size_t *buffer_size_in_bytes);
cusparseStatus_t CUSPARSEAPI cusparseSbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseDbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const cuDoubleComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseSbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const float *alpha,
    const cusparseMatDescr_t matrix_a, const float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, const float *rhs, float *solution,
    cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseDbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const double *alpha,
    const cusparseMatDescr_t matrix_a, const double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, const double *rhs, double *solution,
    cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cuComplex *alpha, const cusparseMatDescr_t matrix_a,
    const cuComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsv2Info_t info,
    const cuComplex *rhs, cuComplex *solution,
    cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cuDoubleComplex *alpha, const cusparseMatDescr_t matrix_a,
    const cuDoubleComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsv2Info_t info,
    const cuDoubleComplex *rhs, cuDoubleComplex *solution,
    cusparseSolvePolicy_t policy, void *buffer);
cusparseStatus_t CUSPARSEAPI cusparseXbsrsv2_zeroPivot(
    cusparseHandle_t handle, bsrsv2Info_t info, int *position);

/* Legacy sparse triangular solve with a dense, possibly transposed RHS. */
cusparseStatus_t CUSPARSEAPI cusparseCreateBsrsm2Info(bsrsm2Info_t *info);
cusparseStatus_t CUSPARSEAPI cusparseDestroyBsrsm2Info(bsrsm2Info_t info);

#define CUSPARSE_DECLARE_BSRSM2_BUFFER_SIZE(PREFIX, TYPE) \
cusparseStatus_t CUSPARSEAPI cusparse##PREFIX##bsrsm2_bufferSize( \
    cusparseHandle_t handle, cusparseDirection_t direction, \
    cusparseOperation_t operation_a, cusparseOperation_t operation_x, \
    int mb, int n, int nnzb, const cusparseMatDescr_t matrix_a, \
    TYPE *block_values, const int *row_offsets, const int *column_indices, \
    int block_dim, bsrsm2Info_t info, int *buffer_size_in_bytes)

#define CUSPARSE_DECLARE_BSRSM2_ANALYSIS(PREFIX, TYPE) \
cusparseStatus_t CUSPARSEAPI cusparse##PREFIX##bsrsm2_analysis( \
    cusparseHandle_t handle, cusparseDirection_t direction, \
    cusparseOperation_t operation_a, cusparseOperation_t operation_x, \
    int mb, int n, int nnzb, const cusparseMatDescr_t matrix_a, \
    const TYPE *block_values, const int *row_offsets, \
    const int *column_indices, int block_dim, bsrsm2Info_t info, \
    cusparseSolvePolicy_t policy, void *buffer)

#define CUSPARSE_DECLARE_BSRSM2_SOLVE(PREFIX, TYPE) \
cusparseStatus_t CUSPARSEAPI cusparse##PREFIX##bsrsm2_solve( \
    cusparseHandle_t handle, cusparseDirection_t direction, \
    cusparseOperation_t operation_a, cusparseOperation_t operation_x, \
    int mb, int n, int nnzb, const TYPE *alpha, \
    const cusparseMatDescr_t matrix_a, const TYPE *block_values, \
    const int *row_offsets, const int *column_indices, int block_dim, \
    bsrsm2Info_t info, const TYPE *rhs, int leading_dimension_rhs, \
    TYPE *solution, int leading_dimension_solution, \
    cusparseSolvePolicy_t policy, void *buffer)

CUSPARSE_DECLARE_BSRSM2_BUFFER_SIZE(S, float);
CUSPARSE_DECLARE_BSRSM2_BUFFER_SIZE(D, double);
CUSPARSE_DECLARE_BSRSM2_BUFFER_SIZE(C, cuComplex);
CUSPARSE_DECLARE_BSRSM2_BUFFER_SIZE(Z, cuDoubleComplex);
CUSPARSE_DECLARE_BSRSM2_ANALYSIS(S, float);
CUSPARSE_DECLARE_BSRSM2_ANALYSIS(D, double);
CUSPARSE_DECLARE_BSRSM2_ANALYSIS(C, cuComplex);
CUSPARSE_DECLARE_BSRSM2_ANALYSIS(Z, cuDoubleComplex);
CUSPARSE_DECLARE_BSRSM2_SOLVE(S, float);
CUSPARSE_DECLARE_BSRSM2_SOLVE(D, double);
CUSPARSE_DECLARE_BSRSM2_SOLVE(C, cuComplex);
CUSPARSE_DECLARE_BSRSM2_SOLVE(Z, cuDoubleComplex);

#undef CUSPARSE_DECLARE_BSRSM2_BUFFER_SIZE
#undef CUSPARSE_DECLARE_BSRSM2_ANALYSIS
#undef CUSPARSE_DECLARE_BSRSM2_SOLVE

cusparseStatus_t CUSPARSEAPI cusparseXbsrsm2_zeroPivot(
    cusparseHandle_t handle, bsrsm2Info_t info, int *position);

/* Legacy matrix-descriptor metadata used by the deprecated sparse routines. */
cusparseStatus_t CUSPARSEAPI cusparseCreateMatDescr(cusparseMatDescr_t *descrA);
cusparseStatus_t CUSPARSEAPI cusparseDestroyMatDescr(cusparseMatDescr_t descrA);
cusparseStatus_t CUSPARSEAPI cusparseSetMatType(cusparseMatDescr_t descrA,
                                                  cusparseMatrixType_t type);
cusparseMatrixType_t CUSPARSEAPI cusparseGetMatType(const cusparseMatDescr_t descrA);
cusparseStatus_t CUSPARSEAPI cusparseSetMatFillMode(cusparseMatDescr_t descrA,
                                                      cusparseFillMode_t fillMode);
cusparseFillMode_t CUSPARSEAPI cusparseGetMatFillMode(const cusparseMatDescr_t descrA);
cusparseStatus_t CUSPARSEAPI cusparseSetMatDiagType(cusparseMatDescr_t descrA,
                                                     cusparseDiagType_t diagType);
cusparseDiagType_t CUSPARSEAPI cusparseGetMatDiagType(const cusparseMatDescr_t descrA);
cusparseStatus_t CUSPARSEAPI cusparseSetMatIndexBase(cusparseMatDescr_t descrA,
                                                       cusparseIndexBase_t base);
cusparseIndexBase_t CUSPARSEAPI cusparseGetMatIndexBase(const cusparseMatDescr_t descrA);

/* Legacy asynchronous sparse-format utilities. */
cusparseStatus_t CUSPARSEAPI cusparseCreateIdentityPermutation(
    cusparseHandle_t handle, int n, int *p);
cusparseStatus_t CUSPARSEAPI cusparseXcoo2csr(
    cusparseHandle_t handle, const int *cooRowInd, int nnz, int m,
    int *csrSortedRowPtr, cusparseIndexBase_t idxBase);
cusparseStatus_t CUSPARSEAPI cusparseXcoosort_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, int nnz, const int *cooRows,
    const int *cooCols, size_t *pBufferSizeInBytes);
cusparseStatus_t CUSPARSEAPI cusparseXcoosortByRow(
    cusparseHandle_t handle, int m, int n, int nnz, int *cooRows,
    int *cooCols, int *P, void *pBuffer);
cusparseStatus_t CUSPARSEAPI cusparseXcoosortByColumn(
    cusparseHandle_t handle, int m, int n, int nnz, int *cooRows,
    int *cooCols, int *P, void *pBuffer);
cusparseStatus_t CUSPARSEAPI cusparseXcsrsort_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, int nnz, const int *csrRowPtr,
    const int *csrColInd, size_t *pBufferSizeInBytes);
cusparseStatus_t CUSPARSEAPI cusparseXcsrsort(
    cusparseHandle_t handle, int m, int n, int nnz,
    const cusparseMatDescr_t descrA, const int *csrRowPtr,
    int *csrColInd, int *P, void *pBuffer);

/* Legacy CSR matrix addition. The first call computes the CSR structure; the
 * typed call fills the values and sorted column indices for that structure. */
cusparseStatus_t CUSPARSEAPI cusparseScsrgeam2_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, const float *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const float *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const float *beta, const cusparseMatDescr_t descrB, int nnzB,
    const float *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    const float *csrSortedValC, const int *csrSortedRowPtrC,
    const int *csrSortedColIndC, size_t *pBufferSizeInBytes);
cusparseStatus_t CUSPARSEAPI cusparseDcsrgeam2_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, const double *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const double *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const double *beta, const cusparseMatDescr_t descrB, int nnzB,
    const double *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    const double *csrSortedValC, const int *csrSortedRowPtrC,
    const int *csrSortedColIndC, size_t *pBufferSizeInBytes);
cusparseStatus_t CUSPARSEAPI cusparseCcsrgeam2_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, const cuComplex *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const cuComplex *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const cuComplex *beta, const cusparseMatDescr_t descrB, int nnzB,
    const cuComplex *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    const cuComplex *csrSortedValC, const int *csrSortedRowPtrC,
    const int *csrSortedColIndC, size_t *pBufferSizeInBytes);
cusparseStatus_t CUSPARSEAPI cusparseZcsrgeam2_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, const cuDoubleComplex *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const cuDoubleComplex *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const cuDoubleComplex *beta, const cusparseMatDescr_t descrB, int nnzB,
    const cuDoubleComplex *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    const cuDoubleComplex *csrSortedValC, const int *csrSortedRowPtrC,
    const int *csrSortedColIndC, size_t *pBufferSizeInBytes);
cusparseStatus_t CUSPARSEAPI cusparseXcsrgeam2Nnz(
    cusparseHandle_t handle, int m, int n,
    const cusparseMatDescr_t descrA, int nnzA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const cusparseMatDescr_t descrB, int nnzB,
    const int *csrSortedRowPtrB, const int *csrSortedColIndB,
    const cusparseMatDescr_t descrC, int *csrSortedRowPtrC,
    int *nnzTotalDevHostPtr, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseScsrgeam2(
    cusparseHandle_t handle, int m, int n, const float *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const float *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const float *beta, const cusparseMatDescr_t descrB, int nnzB,
    const float *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    float *csrSortedValC, int *csrSortedRowPtrC, int *csrSortedColIndC,
    void *pBuffer);
cusparseStatus_t CUSPARSEAPI cusparseDcsrgeam2(
    cusparseHandle_t handle, int m, int n, const double *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const double *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const double *beta, const cusparseMatDescr_t descrB, int nnzB,
    const double *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    double *csrSortedValC, int *csrSortedRowPtrC, int *csrSortedColIndC,
    void *pBuffer);
cusparseStatus_t CUSPARSEAPI cusparseCcsrgeam2(
    cusparseHandle_t handle, int m, int n, const cuComplex *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const cuComplex *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const cuComplex *beta, const cusparseMatDescr_t descrB, int nnzB,
    const cuComplex *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    cuComplex *csrSortedValC, int *csrSortedRowPtrC, int *csrSortedColIndC,
    void *pBuffer);
cusparseStatus_t CUSPARSEAPI cusparseZcsrgeam2(
    cusparseHandle_t handle, int m, int n, const cuDoubleComplex *alpha,
    const cusparseMatDescr_t descrA, int nnzA, const cuDoubleComplex *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const cuDoubleComplex *beta, const cusparseMatDescr_t descrB, int nnzB,
    const cuDoubleComplex *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
    cuDoubleComplex *csrSortedValC, int *csrSortedRowPtrC,
    int *csrSortedColIndC, void *pBuffer);

cusparseStatus_t CUSPARSEAPI cusparseCreateCsr(
    cusparseSpMatDescr_t *matrix, int64_t rows, int64_t cols, int64_t nnz,
    void *offsets, void *indices, void *values, cusparseIndexType_t offset_type,
    cusparseIndexType_t index_type, cusparseIndexBase_t base, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseCreateConstCsr(
    cusparseConstSpMatDescr_t *matrix, int64_t rows, int64_t cols, int64_t nnz,
    const void *offsets, const void *indices, const void *values,
    cusparseIndexType_t offset_type, cusparseIndexType_t index_type,
    cusparseIndexBase_t base, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseCreateCsc(
    cusparseSpMatDescr_t *matrix, int64_t rows, int64_t cols, int64_t nnz,
    void *offsets, void *indices, void *values, cusparseIndexType_t offset_type,
    cusparseIndexType_t index_type, cusparseIndexBase_t base, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseCreateConstCsc(
    cusparseConstSpMatDescr_t *matrix, int64_t rows, int64_t cols, int64_t nnz,
    const void *offsets, const void *indices, const void *values,
    cusparseIndexType_t offset_type, cusparseIndexType_t index_type,
    cusparseIndexBase_t base, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseCreateCoo(
    cusparseSpMatDescr_t *matrix, int64_t rows, int64_t cols, int64_t nnz,
    void *row_indices, void *column_indices, void *values,
    cusparseIndexType_t index_type, cusparseIndexBase_t base, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseCreateConstCoo(
    cusparseConstSpMatDescr_t *matrix, int64_t rows, int64_t cols, int64_t nnz,
    const void *row_indices, const void *column_indices, const void *values,
    cusparseIndexType_t index_type, cusparseIndexBase_t base, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseDestroySpMat(cusparseConstSpMatDescr_t matrix);
cusparseStatus_t CUSPARSEAPI cusparseSpMatGetSize(cusparseConstSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz);
cusparseStatus_t CUSPARSEAPI cusparseSpMatGetFormat(cusparseConstSpMatDescr_t matrix,
    cusparseFormat_t *format);
cusparseStatus_t CUSPARSEAPI cusparseSpMatGetIndexBase(cusparseConstSpMatDescr_t matrix,
    cusparseIndexBase_t *base);
cusparseStatus_t CUSPARSEAPI cusparseSpMatGetValues(cusparseSpMatDescr_t matrix, void **values);
cusparseStatus_t CUSPARSEAPI cusparseConstSpMatGetValues(cusparseConstSpMatDescr_t matrix,
    const void **values);
cusparseStatus_t CUSPARSEAPI cusparseSpMatSetValues(cusparseSpMatDescr_t matrix, void *values);
cusparseStatus_t CUSPARSEAPI cusparseSpMatGetAttribute(cusparseConstSpMatDescr_t matrix,
    cusparseSpMatAttribute_t attribute, void *data, size_t data_size);
cusparseStatus_t CUSPARSEAPI cusparseSpMatSetAttribute(cusparseSpMatDescr_t matrix,
    cusparseSpMatAttribute_t attribute, void *data, size_t data_size);
cusparseStatus_t CUSPARSEAPI cusparseCsrGet(cusparseSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz, void **offsets, void **indices,
    void **values, cusparseIndexType_t *offset_type, cusparseIndexType_t *index_type,
    cusparseIndexBase_t *base, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseConstCsrGet(cusparseConstSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz, const void **offsets, const void **indices,
    const void **values, cusparseIndexType_t *offset_type, cusparseIndexType_t *index_type,
    cusparseIndexBase_t *base, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseCscGet(cusparseSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz, void **offsets, void **indices,
    void **values, cusparseIndexType_t *offset_type, cusparseIndexType_t *index_type,
    cusparseIndexBase_t *base, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseConstCscGet(cusparseConstSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz, const void **offsets, const void **indices,
    const void **values, cusparseIndexType_t *offset_type, cusparseIndexType_t *index_type,
    cusparseIndexBase_t *base, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseCooGet(cusparseSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz, void **row_indices,
    void **column_indices, void **values, cusparseIndexType_t *index_type,
    cusparseIndexBase_t *base, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseConstCooGet(cusparseConstSpMatDescr_t matrix,
    int64_t *rows, int64_t *cols, int64_t *nnz, const void **row_indices,
    const void **column_indices, const void **values, cusparseIndexType_t *index_type,
    cusparseIndexBase_t *base, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseCsrSetPointers(cusparseSpMatDescr_t matrix,
    void *offsets, void *indices, void *values);
cusparseStatus_t CUSPARSEAPI cusparseCscSetPointers(cusparseSpMatDescr_t matrix,
    void *offsets, void *indices, void *values);
cusparseStatus_t CUSPARSEAPI cusparseCooSetPointers(cusparseSpMatDescr_t matrix,
    void *row_indices, void *column_indices, void *values);

cusparseStatus_t CUSPARSEAPI cusparseCreateDnVec(cusparseDnVecDescr_t *vector,
    int64_t size, void *values, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseCreateConstDnVec(cusparseConstDnVecDescr_t *vector,
    int64_t size, const void *values, cudaDataType type);
cusparseStatus_t CUSPARSEAPI cusparseDestroyDnVec(cusparseConstDnVecDescr_t vector);
cusparseStatus_t CUSPARSEAPI cusparseDnVecGet(cusparseDnVecDescr_t vector,
    int64_t *size, void **values, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseConstDnVecGet(cusparseConstDnVecDescr_t vector,
    int64_t *size, const void **values, cudaDataType *type);
cusparseStatus_t CUSPARSEAPI cusparseDnVecGetValues(cusparseDnVecDescr_t vector, void **values);
cusparseStatus_t CUSPARSEAPI cusparseConstDnVecGetValues(cusparseConstDnVecDescr_t vector,
    const void **values);
cusparseStatus_t CUSPARSEAPI cusparseDnVecSetValues(cusparseDnVecDescr_t vector, void *values);

cusparseStatus_t CUSPARSEAPI cusparseSpMatGetStridedBatch(cusparseConstSpMatDescr_t matrix,
    int *batch_count);
cusparseStatus_t CUSPARSEAPI cusparseCsrSetStridedBatch(cusparseSpMatDescr_t matrix,
    int batch_count, int64_t offset_stride, int64_t data_stride);
cusparseStatus_t CUSPARSEAPI cusparseCreateDnMat(cusparseDnMatDescr_t *matrix,
    int64_t rows, int64_t columns, int64_t ld, void *values, cudaDataType type, cusparseOrder_t order);
cusparseStatus_t CUSPARSEAPI cusparseCreateConstDnMat(cusparseConstDnMatDescr_t *matrix,
    int64_t rows, int64_t columns, int64_t ld, const void *values, cudaDataType type, cusparseOrder_t order);
cusparseStatus_t CUSPARSEAPI cusparseDestroyDnMat(cusparseConstDnMatDescr_t matrix);
cusparseStatus_t CUSPARSEAPI cusparseDnMatGet(cusparseDnMatDescr_t matrix, int64_t *rows,
    int64_t *columns, int64_t *ld, void **values, cudaDataType *type, cusparseOrder_t *order);
cusparseStatus_t CUSPARSEAPI cusparseConstDnMatGet(cusparseConstDnMatDescr_t matrix,
    int64_t *rows, int64_t *columns, int64_t *ld, const void **values,
    cudaDataType *type, cusparseOrder_t *order);
cusparseStatus_t CUSPARSEAPI cusparseDnMatGetValues(cusparseDnMatDescr_t matrix, void **values);
cusparseStatus_t CUSPARSEAPI cusparseConstDnMatGetValues(cusparseConstDnMatDescr_t matrix,
    const void **values);
cusparseStatus_t CUSPARSEAPI cusparseDnMatSetValues(cusparseDnMatDescr_t matrix, void *values);
cusparseStatus_t CUSPARSEAPI cusparseDnMatSetStridedBatch(cusparseDnMatDescr_t matrix,
    int batch_count, int64_t batch_stride);
cusparseStatus_t CUSPARSEAPI cusparseDnMatGetStridedBatch(cusparseConstDnMatDescr_t matrix,
    int *batch_count, int64_t *batch_stride);

cusparseStatus_t CUSPARSEAPI cusparseSpMV_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x, const void *beta,
    cusparseDnVecDescr_t y, cudaDataType compute, cusparseSpMVAlg_t algorithm, size_t *bytes);
cusparseStatus_t CUSPARSEAPI cusparseSpMV_preprocess(
    cusparseHandle_t handle, cusparseOperation_t op, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x, const void *beta,
    cusparseDnVecDescr_t y, cudaDataType compute, cusparseSpMVAlg_t algorithm, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseSpMV(
    cusparseHandle_t handle, cusparseOperation_t op, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x, const void *beta,
    cusparseDnVecDescr_t y, cudaDataType compute, cusparseSpMVAlg_t algorithm, void *workspace);

cusparseStatus_t CUSPARSEAPI cusparseSpMM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseDnMatDescr_t c, cudaDataType compute,
    cusparseSpMMAlg_t algorithm, size_t *bytes);
cusparseStatus_t CUSPARSEAPI cusparseSpMM_preprocess(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseDnMatDescr_t c, cudaDataType compute,
    cusparseSpMMAlg_t algorithm, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseSpMM(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseDnMatDescr_t c, cudaDataType compute,
    cusparseSpMMAlg_t algorithm, void *workspace);

/* Implemented SDDMM subset: real FP32/FP64 CSR or COO values, 32/64-bit
 * indices, zero/one index bases, row/column-major dense operands, real
 * N/T/C operations, host/device alpha and beta, and ALG_DEFAULT. No external
 * workspace or preprocess state is required. */
cusparseStatus_t CUSPARSEAPI cusparseSDDMM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseSpMatDescr_t c, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, size_t *bytes);
cusparseStatus_t CUSPARSEAPI cusparseSDDMM_preprocess(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseSpMatDescr_t c, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseSDDMM(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstDnMatDescr_t a, cusparseConstDnMatDescr_t b,
    const void *beta, cusparseSpMatDescr_t c, cudaDataType compute,
    cusparseSDDMMAlg_t algorithm, void *workspace);

/* Supported SpGEMM path: non-transposed CSR x CSR, FP32/FP64, 32/64-bit
 * row offsets and column indices, and the DEFAULT or deterministic CSR
 * algorithm. The current GPU implementation is serial and intended for
 * small matrices; it uses internal device scratch and reports zero external
 * workspace for each phase. */
cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_createDescr(
    cusparseSpGEMMDescr_t *descriptor);
cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_destroyDescr(
    cusparseSpGEMMDescr_t descriptor);
cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_getNumProducts(
    cusparseSpGEMMDescr_t descriptor, int64_t *num_products);
cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_workEstimation(
    cusparseHandle_t handle, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a, cusparseConstSpMatDescr_t matrix_b,
    const void *beta, cusparseSpMatDescr_t matrix_c, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor,
    size_t *buffer_size, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_compute(
    cusparseHandle_t handle, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a, cusparseConstSpMatDescr_t matrix_b,
    const void *beta, cusparseSpMatDescr_t matrix_c, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor,
    size_t *buffer_size, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseSpGEMM_copy(
    cusparseHandle_t handle, cusparseOperation_t operation_a,
    cusparseOperation_t operation_b, const void *alpha,
    cusparseConstSpMatDescr_t matrix_a, cusparseConstSpMatDescr_t matrix_b,
    const void *beta, cusparseSpMatDescr_t matrix_c, cudaDataType compute_type,
    cusparseSpGEMMAlg_t algorithm, cusparseSpGEMMDescr_t descriptor);

/* Implemented SpSV subset: square CSR with FP32/FP64 values, 32/64-bit indices,
 * zero/one index bases, lower/upper and unit/non-unit diagonal attributes, and
 * real N/T/C operations. Only ALG_DEFAULT is accepted. The current kernel is
 * a single-work-item serial solve intended for small matrices. It uses no
 * workspace, does not report zero pivots, supports UPDATE_GENERAL as a values
 * pointer replacement, and returns NOT_SUPPORTED for UPDATE_DIAGONAL. */
cusparseStatus_t CUSPARSEAPI cusparseSpSV_createDescr(cusparseSpSVDescr_t *descriptor);
cusparseStatus_t CUSPARSEAPI cusparseSpSV_destroyDescr(cusparseSpSVDescr_t descriptor);
cusparseStatus_t CUSPARSEAPI cusparseSpSV_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op_a, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    cusparseDnVecDescr_t y, cudaDataType compute_type, cusparseSpSVAlg_t algorithm,
    cusparseSpSVDescr_t descriptor, size_t *bytes);
cusparseStatus_t CUSPARSEAPI cusparseSpSV_analysis(
    cusparseHandle_t handle, cusparseOperation_t op_a, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    cusparseDnVecDescr_t y, cudaDataType compute_type, cusparseSpSVAlg_t algorithm,
    cusparseSpSVDescr_t descriptor, void *workspace);
cusparseStatus_t CUSPARSEAPI cusparseSpSV_solve(
    cusparseHandle_t handle, cusparseOperation_t op_a, const void *alpha,
    cusparseConstSpMatDescr_t matrix, cusparseConstDnVecDescr_t x,
    cusparseDnVecDescr_t y, cudaDataType compute_type, cusparseSpSVAlg_t algorithm,
    cusparseSpSVDescr_t descriptor);
cusparseStatus_t CUSPARSEAPI cusparseSpSV_updateMatrix(
    cusparseHandle_t handle, cusparseSpSVDescr_t descriptor, void *new_values,
    cusparseSpSVUpdate_t update_part);

cusparseStatus_t CUSPARSEAPI cusparseSpSM_createDescr(cusparseSpSMDescr_t *descr);
cusparseStatus_t CUSPARSEAPI cusparseSpSM_destroyDescr(cusparseSpSMDescr_t descr);
cusparseStatus_t CUSPARSEAPI cusparseSpSM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t matrix_a,
    cusparseConstDnMatDescr_t matrix_b, cusparseDnMatDescr_t matrix_c,
    cudaDataType compute_type, cusparseSpSMAlg_t algorithm,
    cusparseSpSMDescr_t descriptor, size_t *buffer_size);
cusparseStatus_t CUSPARSEAPI cusparseSpSM_analysis(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t matrix_a,
    cusparseConstDnMatDescr_t matrix_b, cusparseDnMatDescr_t matrix_c,
    cudaDataType compute_type, cusparseSpSMAlg_t algorithm,
    cusparseSpSMDescr_t descriptor, void *external_buffer);
cusparseStatus_t CUSPARSEAPI cusparseSpSM_solve(
    cusparseHandle_t handle, cusparseOperation_t op_a, cusparseOperation_t op_b,
    const void *alpha, cusparseConstSpMatDescr_t matrix_a,
    cusparseConstDnMatDescr_t matrix_b, cusparseDnMatDescr_t matrix_c,
    cudaDataType compute_type, cusparseSpSMAlg_t algorithm,
    cusparseSpSMDescr_t descriptor);

#ifdef __cplusplus
}
#endif
#endif
