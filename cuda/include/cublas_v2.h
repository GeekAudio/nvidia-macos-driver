#ifndef CUBLAS_V2_H
#define CUBLAS_V2_H

#include "library_types.h"
#include "cuComplex.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cublasContext *cublasHandle_t;
typedef enum cublasStatus_t {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15,
    CUBLAS_STATUS_LICENSE_ERROR = 16
} cublasStatus_t;
typedef struct CUstream_st *cudaStream_t;

typedef enum cublasOperation_t {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
} cublasOperation_t;

typedef enum cublasPointerMode_t {
    CUBLAS_POINTER_MODE_HOST = 0,
    CUBLAS_POINTER_MODE_DEVICE = 1
} cublasPointerMode_t;

/* Values match NVIDIA cuBLAS 12.9 cublasMath_t. */
typedef enum cublasMath_t {
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_TENSOR_OP_MATH = 1,
    CUBLAS_PEDANTIC_MATH = 2,
    CUBLAS_TF32_TENSOR_OP_MATH = 3,
    CUBLAS_FP32_EMULATED_BF16X9_MATH = 4,
    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
} cublasMath_t;

typedef enum cublasFillMode_t {
    CUBLAS_FILL_MODE_LOWER = 0,
    CUBLAS_FILL_MODE_UPPER = 1,
    CUBLAS_FILL_MODE_FULL = 2
} cublasFillMode_t;

/* Values match NVIDIA cuBLAS 12.9 cublasSideMode_t and cublasDiagType_t. */
typedef enum cublasSideMode_t {
    CUBLAS_SIDE_LEFT = 0,
    CUBLAS_SIDE_RIGHT = 1
} cublasSideMode_t;

typedef enum cublasDiagType_t {
    CUBLAS_DIAG_NON_UNIT = 0,
    CUBLAS_DIAG_UNIT = 1
} cublasDiagType_t;

#ifndef CUBLAS_VER_MAJOR
#define CUBLAS_VER_MAJOR 12
#define CUBLAS_VER_MINOR 9
#define CUBLAS_VER_PATCH 1
#define CUBLAS_VER_BUILD 4
#define CUBLAS_VERSION (CUBLAS_VER_MAJOR * 10000 + CUBLAS_VER_MINOR * 100 + CUBLAS_VER_PATCH)
#endif

typedef enum cublasComputeType_t {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_16F_PEDANTIC = 65,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC = 69,
    CUBLAS_COMPUTE_64F = 70,
    CUBLAS_COMPUTE_64F_PEDANTIC = 71,
    CUBLAS_COMPUTE_32I = 72,
    CUBLAS_COMPUTE_32I_PEDANTIC = 73,
    CUBLAS_COMPUTE_32F_FAST_16F = 74,
    CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77,
    CUBLAS_COMPUTE_32F_EMULATED_16BFX9 = 78
} cublasComputeType_t;

typedef enum cublasGemmAlgo_t {
    CUBLAS_GEMM_DEFAULT = -1,
    CUBLAS_GEMM_DFALT = CUBLAS_GEMM_DEFAULT,
    CUBLAS_GEMM_ALGO0 = 0,
    CUBLAS_GEMM_ALGO1 = 1,
    CUBLAS_GEMM_ALGO2 = 2,
    CUBLAS_GEMM_ALGO3 = 3,
    CUBLAS_GEMM_ALGO4 = 4,
    CUBLAS_GEMM_ALGO5 = 5,
    CUBLAS_GEMM_ALGO6 = 6,
    CUBLAS_GEMM_ALGO7 = 7,
    CUBLAS_GEMM_ALGO8 = 8,
    CUBLAS_GEMM_ALGO9 = 9,
    CUBLAS_GEMM_ALGO10 = 10,
    CUBLAS_GEMM_ALGO11 = 11,
    CUBLAS_GEMM_ALGO12 = 12,
    CUBLAS_GEMM_ALGO13 = 13,
    CUBLAS_GEMM_ALGO14 = 14,
    CUBLAS_GEMM_ALGO15 = 15,
    CUBLAS_GEMM_ALGO16 = 16,
    CUBLAS_GEMM_ALGO17 = 17,
    CUBLAS_GEMM_ALGO18 = 18,
    CUBLAS_GEMM_ALGO19 = 19,
    CUBLAS_GEMM_ALGO20 = 20,
    CUBLAS_GEMM_ALGO21 = 21,
    CUBLAS_GEMM_ALGO22 = 22,
    CUBLAS_GEMM_ALGO23 = 23,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99,
    CUBLAS_GEMM_DFALT_TENSOR_OP = CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    CUBLAS_GEMM_ALGO0_TENSOR_OP = 100,
    CUBLAS_GEMM_ALGO1_TENSOR_OP = 101,
    CUBLAS_GEMM_ALGO2_TENSOR_OP = 102,
    CUBLAS_GEMM_ALGO3_TENSOR_OP = 103,
    CUBLAS_GEMM_ALGO4_TENSOR_OP = 104,
    CUBLAS_GEMM_ALGO5_TENSOR_OP = 105,
    CUBLAS_GEMM_ALGO6_TENSOR_OP = 106,
    CUBLAS_GEMM_ALGO7_TENSOR_OP = 107,
    CUBLAS_GEMM_ALGO8_TENSOR_OP = 108,
    CUBLAS_GEMM_ALGO9_TENSOR_OP = 109,
    CUBLAS_GEMM_ALGO10_TENSOR_OP = 110,
    CUBLAS_GEMM_ALGO11_TENSOR_OP = 111,
    CUBLAS_GEMM_ALGO12_TENSOR_OP = 112,
    CUBLAS_GEMM_ALGO13_TENSOR_OP = 113,
    CUBLAS_GEMM_ALGO14_TENSOR_OP = 114,
    CUBLAS_GEMM_ALGO15_TENSOR_OP = 115
} cublasGemmAlgo_t;

typedef cudaDataType cublasDataType_t;

#if defined(_WIN32)
#define CUBLASAPI __declspec(dllexport)
#define CUBLASWINAPI __stdcall
#else
#define CUBLASAPI __attribute__((visibility("default")))
#define CUBLASWINAPI
#endif

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t *handle);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemm_v2(cublasHandle_t handle,
                                                     cublasOperation_t transa,
                                                     cublasOperation_t transb,
                                                     int m,
                                                     int n,
                                                     int k,
                                                     const float *alpha,
                                                     const float *a,
                                                     int lda,
                                                     const float *b,
                                                     int ldb,
                                                     const float *beta,
                                                     float *c,
                                                     int ldc);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDgemm_v2(cublasHandle_t handle,
                                                     cublasOperation_t transa,
                                                     cublasOperation_t transb,
                                                     int m,
                                                     int n,
                                                     int k,
                                                     const double *alpha,
                                                     const double *a,
                                                     int lda,
                                                     const double *b,
                                                     int ldb,
                                                     const double *beta,
                                                     double *c,
                                                     int ldc);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCgemm_v2(cublasHandle_t handle,
                                                     cublasOperation_t transa,
                                                     cublasOperation_t transb,
                                                     int m,
                                                     int n,
                                                     int k,
                                                     const cuComplex *alpha,
                                                     const cuComplex *a,
                                                     int lda,
                                                     const cuComplex *b,
                                                     int ldb,
                                                     const cuComplex *beta,
                                                     cuComplex *c,
                                                     int ldc);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZgemm_v2(cublasHandle_t handle,
                                                     cublasOperation_t transa,
                                                     cublasOperation_t transb,
                                                     int m,
                                                     int n,
                                                     int k,
                                                     const cuDoubleComplex *alpha,
                                                     const cuDoubleComplex *a,
                                                     int lda,
                                                     const cuDoubleComplex *b,
                                                     int ldb,
                                                     const cuDoubleComplex *beta,
                                                     cuDoubleComplex *c,
                                                     int ldc);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSaxpy_v2(cublasHandle_t handle,
                                                     int n,
                                                     const float *alpha,
                                                     const float *x,
                                                     int incx,
                                                     float *y,
                                                     int incy);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSscal_v2(cublasHandle_t handle,
                                                     int n,
                                                     const float *alpha,
                                                     float *x,
                                                     int incx);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemv_v2(cublasHandle_t handle,
                                                     cublasOperation_t trans,
                                                     int m,
                                                     int n,
                                                     const float *alpha,
                                                     const float *a,
                                                     int lda,
                                                     const float *x,
                                                     int incx,
                                                     const float *beta,
                                                     float *y,
                                                     int incy);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDaxpy_v2(cublasHandle_t handle,
                                                     int n,
                                                     const double *alpha,
                                                     const double *x,
                                                     int incx,
                                                     double *y,
                                                     int incy);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDscal_v2(cublasHandle_t handle,
                                                     int n,
                                                     const double *alpha,
                                                     double *x,
                                                     int incx);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDgemv_v2(cublasHandle_t handle,
                                                     cublasOperation_t trans,
                                                     int m,
                                                     int n,
                                                     const double *alpha,
                                                     const double *a,
                                                     int lda,
                                                     const double *x,
                                                     int incx,
                                                     const double *beta,
                                                     double *y,
                                                     int incy);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCgemv_v2(cublasHandle_t handle,
                                                     cublasOperation_t trans,
                                                     int m,
                                                     int n,
                                                     const cuComplex *alpha,
                                                     const cuComplex *a,
                                                     int lda,
                                                     const cuComplex *x,
                                                     int incx,
                                                     const cuComplex *beta,
                                                     cuComplex *y,
                                                     int incy);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZgemv_v2(cublasHandle_t handle,
                                                     cublasOperation_t trans,
                                                     int m,
                                                     int n,
                                                     const cuDoubleComplex *alpha,
                                                     const cuDoubleComplex *a,
                                                     int lda,
                                                     const cuDoubleComplex *x,
                                                     int incx,
                                                     const cuDoubleComplex *beta,
                                                     cuDoubleComplex *y,
                                                     int incy);
/* Strides are signed element offsets; CUDA 12.9 requires nonzero strides. */
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemvStridedBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n,
    const float *alpha, const float *a, int lda, long long int stride_a,
    const float *x, int incx, long long int stride_x,
    const float *beta, float *y, int incy, long long int stride_y,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDgemvStridedBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n,
    const double *alpha, const double *a, int lda, long long int stride_a,
    const double *x, int incx, long long int stride_x,
    const double *beta, double *y, int incy, long long int stride_y,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCgemvStridedBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n,
    const cuComplex *alpha, const cuComplex *a, int lda, long long int stride_a,
    const cuComplex *x, int incx, long long int stride_x,
    const cuComplex *beta, cuComplex *y, int incy, long long int stride_y,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZgemvStridedBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n,
    const cuDoubleComplex *alpha, const cuDoubleComplex *a, int lda,
    long long int stride_a, const cuDoubleComplex *x, int incx,
    long long int stride_x, const cuDoubleComplex *beta,
    cuDoubleComplex *y, int incy, long long int stride_y, int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSdot_v2(cublasHandle_t handle,
                                                    int n,
                                                    const float *x,
                                                    int incx,
                                                    const float *y,
                                                    int incy,
                                                    float *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSnrm2_v2(cublasHandle_t handle,
                                                     int n,
                                                     const float *x,
                                                     int incx,
                                                     float *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSasum_v2(cublasHandle_t handle,
                                                     int n,
                                                     const float *x,
                                                     int incx,
                                                     float *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDdot_v2(cublasHandle_t handle,
                                                    int n,
                                                    const double *x,
                                                    int incx,
                                                    const double *y,
                                                    int incy,
                                                    double *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDnrm2_v2(cublasHandle_t handle,
                                                     int n,
                                                     const double *x,
                                                     int incx,
                                                     double *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDasum_v2(cublasHandle_t handle,
                                                     int n,
                                                     const double *x,
                                                     int incx,
                                                     double *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCdotu_v2(cublasHandle_t handle,
                                                     int n,
                                                     const cuComplex *x,
                                                     int incx,
                                                     const cuComplex *y,
                                                     int incy,
                                                     cuComplex *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCdotc_v2(cublasHandle_t handle,
                                                     int n,
                                                     const cuComplex *x,
                                                     int incx,
                                                     const cuComplex *y,
                                                     int incy,
                                                     cuComplex *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZdotu_v2(cublasHandle_t handle,
                                                     int n,
                                                     const cuDoubleComplex *x,
                                                     int incx,
                                                     const cuDoubleComplex *y,
                                                     int incy,
                                                     cuDoubleComplex *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZdotc_v2(cublasHandle_t handle,
                                                     int n,
                                                     const cuDoubleComplex *x,
                                                     int incx,
                                                     const cuDoubleComplex *y,
                                                     int incy,
                                                     cuDoubleComplex *result);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDotEx(
    cublasHandle_t handle, int n, const void *x, cudaDataType x_type, int incx,
    const void *y, cudaDataType y_type, int incy, void *result,
    cudaDataType result_type, cudaDataType execution_type);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const float *const Aarray[],
    int lda,
    const float *const Barray[],
    int ldb,
    const float *beta,
    float *const Carray[],
    int ldc,
    int batchCount);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasGemmEx(cublasHandle_t handle,
                                                    cublasOperation_t transa,
                                                    cublasOperation_t transb,
                                                    int m,
                                                    int n,
                                                    int k,
                                                    const void *alpha,
                                                    const void *a,
                                                    cudaDataType a_type,
                                                    int lda,
                                                    const void *b,
                                                    cudaDataType b_type,
                                                    int ldb,
                                                    const void *beta,
                                                    void *c,
                                                    cudaDataType c_type,
                                                    int ldc,
                                                    cublasComputeType_t compute_type,
                                                    cublasGemmAlgo_t algorithm);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float *alpha, const void *a, cudaDataType a_type,
    int lda, const void *b, cudaDataType b_type, int ldb, const float *beta,
    void *c, cudaDataType c_type, int ldc);
/* Pointer arrays and the matrices they reference are in device memory. */
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasGemmBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void *alpha,
    const void *const a_array[], cudaDataType a_type, int lda,
    const void *const b_array[], cudaDataType b_type, int ldb,
    const void *beta, void *const c_array[], cudaDataType c_type, int ldc,
    int batch_count, cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm);
/* Strided-batched offsets are measured in elements; zero strides are invalid. */
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const float *a,
    int lda,
    long long int stride_a,
    const float *b,
    int ldb,
    long long int stride_b,
    const float *beta,
    float *c,
    int ldc,
    long long int stride_c,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const double *alpha,
    const double *a,
    int lda,
    long long int stride_a,
    const double *b,
    int ldb,
    long long int stride_b,
    const double *beta,
    double *c,
    int ldc,
    long long int stride_c,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const cuComplex *alpha,
    const cuComplex *a,
    int lda,
    long long int stride_a,
    const cuComplex *b,
    int ldb,
    long long int stride_b,
    const cuComplex *beta,
    cuComplex *c,
    int ldc,
    long long int stride_c,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const cuDoubleComplex *alpha,
    const cuDoubleComplex *a,
    int lda,
    long long int stride_a,
    const cuDoubleComplex *b,
    int ldb,
    long long int stride_b,
    const cuDoubleComplex *beta,
    cuDoubleComplex *c,
    int ldc,
    long long int stride_c,
    int batch_count);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasStrsm_v2(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const float *alpha, const float *A, int lda, float *B, int ldb);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDtrsm_v2(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const double *alpha, const double *A, int lda, double *B, int ldb);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCtrsm_v2(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const cuComplex *alpha, const cuComplex *A, int lda,
    cuComplex *B, int ldb);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZtrsm_v2(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const cuDoubleComplex *alpha, const cuDoubleComplex *A, int lda,
    cuDoubleComplex *B, int ldb);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasStrsmBatched(
    cublasHandle_t handle,
    cublasSideMode_t side,
    cublasFillMode_t uplo,
    cublasOperation_t trans,
    cublasDiagType_t diag,
    int m,
    int n,
    const float *alpha,
    const float *const Aarray[],
    int lda,
    float *const Barray[],
    int ldb,
    int batchCount);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDtrsmBatched(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const double *alpha, const double *const Aarray[], int lda,
    double *const Barray[], int ldb, int batchCount);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCtrsmBatched(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const cuComplex *alpha, const cuComplex *const Aarray[], int lda,
    cuComplex *const Barray[], int ldb, int batchCount);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZtrsmBatched(
    cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
    cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
    const cuDoubleComplex *alpha, const cuDoubleComplex *const Aarray[],
    int lda, cuDoubleComplex *const Barray[], int ldb, int batchCount);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgeqrfBatched(
    cublasHandle_t handle, int m, int n, float *const Aarray[], int lda,
    float *const TauArray[], int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDgeqrfBatched(
    cublasHandle_t handle, int m, int n, double *const Aarray[], int lda,
    double *const TauArray[], int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCgeqrfBatched(
    cublasHandle_t handle, int m, int n, cuComplex *const Aarray[], int lda,
    cuComplex *const TauArray[], int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZgeqrfBatched(
    cublasHandle_t handle, int m, int n, cuDoubleComplex *const Aarray[], int lda,
    cuDoubleComplex *const TauArray[], int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgelsBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs,
    float *const Aarray[], int lda, float *const Carray[], int ldc,
    int *info, int *devInfoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDgelsBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs,
    double *const Aarray[], int lda, double *const Carray[], int ldc,
    int *info, int *devInfoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCgelsBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs,
    cuComplex *const Aarray[], int lda, cuComplex *const Carray[], int ldc,
    int *info, int *devInfoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasZgelsBatched(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs,
    cuDoubleComplex *const Aarray[], int lda,
    cuDoubleComplex *const Carray[], int ldc, int *info, int *devInfoArray,
    int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasGemmStridedBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *a,
    cudaDataType a_type,
    int lda,
    long long int stride_a,
    const void *b,
    cudaDataType b_type,
    int ldb,
    long long int stride_b,
    const void *beta,
    void *c,
    cudaDataType c_type,
    int ldc,
    long long int stride_c,
    int batch_count,
    cublasComputeType_t compute_type,
    cublasGemmAlgo_t algorithm);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetPointerMode_v2(cublasHandle_t handle,
                                                              cublasPointerMode_t mode);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasGetPointerMode_v2(cublasHandle_t handle,
                                                              cublasPointerMode_t *mode);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t handle,
                                                         cudaStream_t stream);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasGetStream_v2(cublasHandle_t handle,
                                                         cudaStream_t *stream);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetWorkspace_v2(cublasHandle_t handle,
                                                             void *workspace,
                                                             size_t workspace_size_in_bytes);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetMathMode(cublasHandle_t handle,
                                                         cublasMath_t mode);
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasGetMathMode(cublasHandle_t handle,
                                                         cublasMath_t *mode);
CUBLASAPI const char *CUBLASWINAPI cublasGetStatusName(cublasStatus_t status);
CUBLASAPI const char *CUBLASWINAPI cublasGetStatusString(cublasStatus_t status);

#ifndef CUBLAS_NO_SOURCE_ALIASES
#define cublasCreate cublasCreate_v2
#define cublasDestroy cublasDestroy_v2
#define cublasSgemm cublasSgemm_v2
#define cublasDgemm cublasDgemm_v2
#define cublasCgemm cublasCgemm_v2
#define cublasZgemm cublasZgemm_v2
#define cublasSaxpy cublasSaxpy_v2
#define cublasSscal cublasSscal_v2
#define cublasSgemv cublasSgemv_v2
#define cublasDaxpy cublasDaxpy_v2
#define cublasDscal cublasDscal_v2
#define cublasDgemv cublasDgemv_v2
#define cublasStrsm cublasStrsm_v2
#define cublasDtrsm cublasDtrsm_v2
#define cublasCtrsm cublasCtrsm_v2
#define cublasZtrsm cublasZtrsm_v2
#define cublasCgemv cublasCgemv_v2
#define cublasZgemv cublasZgemv_v2
#define cublasSdot cublasSdot_v2
#define cublasSnrm2 cublasSnrm2_v2
#define cublasSasum cublasSasum_v2
#define cublasDdot cublasDdot_v2
#define cublasDnrm2 cublasDnrm2_v2
#define cublasDasum cublasDasum_v2
#define cublasCdotu cublasCdotu_v2
#define cublasCdotc cublasCdotc_v2
#define cublasZdotu cublasZdotu_v2
#define cublasZdotc cublasZdotc_v2
#define cublasSetPointerMode cublasSetPointerMode_v2
#define cublasGetPointerMode cublasGetPointerMode_v2
#define cublasSetStream cublasSetStream_v2
#define cublasGetStream cublasGetStream_v2
#define cublasSetWorkspace cublasSetWorkspace_v2
#endif

/* NVIDIA-compatible batched LU entry points. */
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgetrfBatched(cublasHandle_t handle, int n, float *const Aarray[],
                    int lda, int *PivotArray, int *infoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgetrfBatched(cublasHandle_t handle, int n, double *const Aarray[],
                    int lda, int *PivotArray, int *infoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgetrfBatched(cublasHandle_t handle, int n, cuComplex *const Aarray[],
                    int lda, int *PivotArray, int *infoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgetrfBatched(cublasHandle_t handle, int n, cuDoubleComplex *const Aarray[],
                    int lda, int *PivotArray, int *infoArray, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const float *const Aarray[], int lda,
                    const int *devIpiv, float *const Barray[], int ldb,
                    int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const double *const Aarray[], int lda,
                    const int *devIpiv, double *const Barray[], int ldb,
                    int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const cuComplex *const Aarray[], int lda,
                    const int *devIpiv, cuComplex *const Barray[], int ldb,
                    int *info, int batchSize);
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const cuDoubleComplex *const Aarray[], int lda,
                    const int *devIpiv, cuDoubleComplex *const Barray[], int ldb,
                    int *info, int batchSize);

#ifdef __cplusplus
}
#endif

#endif
