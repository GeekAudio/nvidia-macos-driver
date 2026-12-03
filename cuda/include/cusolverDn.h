#ifndef NVK_CUSOLVER_DN_H
#define NVK_CUSOLVER_DN_H

#include <stddef.h>
#include <stdint.h>

#include "cublas_v2.h"
#include "cusolver_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cusolverDnContext *cusolverDnHandle_t;
typedef struct cusolverDnParams *cusolverDnParams_t;
typedef struct syevjInfo *syevjInfo_t;
typedef struct gesvdjInfo *gesvdjInfo_t;

typedef enum {
    CUSOLVERDN_GETRF = 0,
    CUSOLVERDN_POTRF = 1
} cusolverDnFunction_t;

cusolverStatus_t CUSOLVERAPI cusolverDnCreate(cusolverDnHandle_t *handle);
cusolverStatus_t CUSOLVERAPI cusolverDnDestroy(cusolverDnHandle_t handle);
cusolverStatus_t CUSOLVERAPI cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t stream);
cusolverStatus_t CUSOLVERAPI cusolverDnGetStream(cusolverDnHandle_t handle, cudaStream_t *stream);
cusolverStatus_t CUSOLVERAPI cusolverDnCreateParams(cusolverDnParams_t *params);
cusolverStatus_t CUSOLVERAPI cusolverDnDestroyParams(cusolverDnParams_t params);
cusolverStatus_t CUSOLVERAPI cusolverDnSetAdvOptions(
    cusolverDnParams_t params, cusolverDnFunction_t function, cusolverAlgMode_t algorithm);

cusolverStatus_t CUSOLVERAPI cusolverDnSpotrf_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, float *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotrf_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, double *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSpotrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, float *a, int lda,
    float *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, double *a, int lda,
    double *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnSpotrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    const float *a, int lda, float *b, int ldb, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    const double *a, int lda, double *b, int ldb, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnSpotrfBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    float *a_array[], int lda, int *info_array, int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotrfBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    double *a_array[], int lda, int *info_array, int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnSpotrsBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    float *a_array[], int lda, float *b_array[], int ldb, int *info,
    int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotrsBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    double *a_array[], int lda, double *b_array[], int ldb, int *info,
    int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnCpotrf_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    cuComplex *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZpotrf_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    cuDoubleComplex *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCpotrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    cuComplex *a, int lda, cuComplex *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZpotrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    cuDoubleComplex *a, int lda, cuDoubleComplex *workspace,
    int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnCpotrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    const cuComplex *a, int lda, cuComplex *b, int ldb, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZpotrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    const cuDoubleComplex *a, int lda, cuDoubleComplex *b, int ldb,
    int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnCpotrfBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    cuComplex *a_array[], int lda, int *info_array, int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnZpotrfBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    cuDoubleComplex *a_array[], int lda, int *info_array, int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnCpotrsBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    cuComplex *a_array[], int lda, cuComplex *b_array[], int ldb,
    int *info, int batch_size);
cusolverStatus_t CUSOLVERAPI cusolverDnZpotrsBatched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    cuDoubleComplex *a_array[], int lda, cuDoubleComplex *b_array[],
    int ldb, int *info, int batch_size);

cusolverStatus_t CUSOLVERAPI cusolverDnSpotri_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    float *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotri_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    double *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSpotri(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    float *a, int lda, float *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDpotri(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    double *a, int lda, double *workspace, int lwork, int *info);

/* CUDA 12.9 symmetric-indefinite Bunch-Kaufman factorization. */
cusolverStatus_t CUSOLVERAPI cusolverDnSsytrf_bufferSize(
    cusolverDnHandle_t handle, int n, float *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDsytrf_bufferSize(
    cusolverDnHandle_t handle, int n, double *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCsytrf_bufferSize(
    cusolverDnHandle_t handle, int n, cuComplex *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZsytrf_bufferSize(
    cusolverDnHandle_t handle, int n, cuDoubleComplex *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSsytrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, float *a, int lda,
    int *devIpiv, float *work, int lwork, int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnDsytrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, double *a, int lda,
    int *devIpiv, double *work, int lwork, int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnCsytrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, cuComplex *a, int lda,
    int *devIpiv, cuComplex *work, int lwork, int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnZsytrf(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, cuDoubleComplex *a,
    int lda, int *devIpiv, cuDoubleComplex *work, int lwork, int *devInfo);

cusolverStatus_t CUSOLVERAPI cusolverDnXsytrs_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
    cudaDataType dataTypeA, const void *a, int64_t lda, const int64_t *devIpiv,
    cudaDataType dataTypeB, void *b, int64_t ldb,
    size_t *workspaceInBytesOnDevice, size_t *workspaceInBytesOnHost);
cusolverStatus_t CUSOLVERAPI cusolverDnXsytrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
    cudaDataType dataTypeA, const void *a, int64_t lda, const int64_t *devIpiv,
    cudaDataType dataTypeB, void *b, int64_t ldb,
    void *bufferOnDevice, size_t workspaceInBytesOnDevice,
    void *bufferOnHost, size_t workspaceInBytesOnHost, int *devInfo);

cusolverStatus_t CUSOLVERAPI cusolverDnSsyevd_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, const float *a, int lda, const float *w, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDsyevd_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, const double *a, int lda, const double *w, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCheevd_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, const cuComplex *a, int lda, const float *w, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZheevd_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, const cuDoubleComplex *a, int lda, const double *w, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSsyevd(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, float *a, int lda, float *w, float *work, int lwork, int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnDsyevd(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, double *a, int lda, double *w, double *work, int lwork, int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnCheevd(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, cuComplex *a, int lda, float *w, cuComplex *work, int lwork,
    int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnZheevd(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int n, cuDoubleComplex *a, int lda, double *w, cuDoubleComplex *work,
    int lwork, int *devInfo);

cusolverStatus_t CUSOLVERAPI cusolverDnCreateSyevjInfo(syevjInfo_t *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDestroySyevjInfo(syevjInfo_t info);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjSetTolerance(syevjInfo_t info,
                                                           double tolerance);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjSetMaxSweeps(syevjInfo_t info,
                                                           int max_sweeps);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjSetSortEig(syevjInfo_t info,
                                                        int sort_eig);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjGetResidual(
    cusolverDnHandle_t handle, syevjInfo_t info, double *residual);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjGetSweeps(
    cusolverDnHandle_t handle, syevjInfo_t info, int *executed_sweeps);

#define NVK_CUSOLVER_DECLARE_SYEVJ(prefix, scalar, real_scalar) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, const scalar *a, int lda, const real_scalar *w, int *lwork, \
    syevjInfo_t params); \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, scalar *a, int lda, real_scalar *w, scalar *work, int lwork, \
    int *info, syevjInfo_t params)

NVK_CUSOLVER_DECLARE_SYEVJ(Ssyevj, float, float);
NVK_CUSOLVER_DECLARE_SYEVJ(Dsyevj, double, double);
NVK_CUSOLVER_DECLARE_SYEVJ(Cheevj, cuComplex, float);
NVK_CUSOLVER_DECLARE_SYEVJ(Zheevj, cuDoubleComplex, double);
#undef NVK_CUSOLVER_DECLARE_SYEVJ

#define NVK_CUSOLVER_DECLARE_SYEVJ_BATCHED(prefix, scalar, real_scalar) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, const scalar *a, int lda, const real_scalar *w, int *lwork, \
    syevjInfo_t params, int batchSize); \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, scalar *a, int lda, real_scalar *w, scalar *work, int lwork, \
    int *info, syevjInfo_t params, int batchSize)

NVK_CUSOLVER_DECLARE_SYEVJ_BATCHED(SsyevjBatched, float, float);
NVK_CUSOLVER_DECLARE_SYEVJ_BATCHED(DsyevjBatched, double, double);
NVK_CUSOLVER_DECLARE_SYEVJ_BATCHED(CheevjBatched, cuComplex, float);
NVK_CUSOLVER_DECLARE_SYEVJ_BATCHED(ZheevjBatched, cuDoubleComplex, double);
#undef NVK_CUSOLVER_DECLARE_SYEVJ_BATCHED

cusolverStatus_t CUSOLVERAPI cusolverDnCreateGesvdjInfo(gesvdjInfo_t *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDestroyGesvdjInfo(gesvdjInfo_t info);
cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjSetTolerance(gesvdjInfo_t info,
                                                             double tolerance);
cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo_t info,
                                                            int max_sweeps);
cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjSetSortEig(gesvdjInfo_t info,
                                                          int sort_svd);
cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjGetResidual(
    cusolverDnHandle_t handle, gesvdjInfo_t info, double *residual);
cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjGetSweeps(
    cusolverDnHandle_t handle, gesvdjInfo_t info, int *executed_sweeps);

#define NVK_CUSOLVER_DECLARE_GESVDJ(prefix, scalar, real_scalar) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, \
    const scalar *a, int lda, const real_scalar *s, const scalar *u, int ldu, \
    const scalar *v, int ldv, int *lwork, gesvdjInfo_t params); \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, \
    scalar *a, int lda, real_scalar *s, scalar *u, int ldu, scalar *v, int ldv, \
    scalar *work, int lwork, int *info, gesvdjInfo_t params)

NVK_CUSOLVER_DECLARE_GESVDJ(Sgesvdj, float, float);
NVK_CUSOLVER_DECLARE_GESVDJ(Dgesvdj, double, double);
NVK_CUSOLVER_DECLARE_GESVDJ(Cgesvdj, cuComplex, float);
NVK_CUSOLVER_DECLARE_GESVDJ(Zgesvdj, cuDoubleComplex, double);
#undef NVK_CUSOLVER_DECLARE_GESVDJ

#define NVK_CUSOLVER_DECLARE_GESVDJ_BATCHED(prefix, scalar, real_scalar) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, \
    const scalar *a, int lda, const real_scalar *s, const scalar *u, int ldu, \
    const scalar *v, int ldv, int *lwork, gesvdjInfo_t params, int batchSize); \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, \
    scalar *a, int lda, real_scalar *s, scalar *u, int ldu, scalar *v, int ldv, \
    scalar *work, int lwork, int *info, gesvdjInfo_t params, int batchSize)

NVK_CUSOLVER_DECLARE_GESVDJ_BATCHED(SgesvdjBatched, float, float);
NVK_CUSOLVER_DECLARE_GESVDJ_BATCHED(DgesvdjBatched, double, double);
NVK_CUSOLVER_DECLARE_GESVDJ_BATCHED(CgesvdjBatched, cuComplex, float);
NVK_CUSOLVER_DECLARE_GESVDJ_BATCHED(ZgesvdjBatched, cuDoubleComplex, double);
#undef NVK_CUSOLVER_DECLARE_GESVDJ_BATCHED

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params,
    cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n,
    cudaDataType dataTypeA, const void *a, int64_t lda,
    cudaDataType dataTypeW, const void *w, cudaDataType computeType,
    size_t *workspaceInBytesOnDevice, size_t *workspaceInBytesOnHost,
    int64_t batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevBatched(
    cusolverDnHandle_t handle, cusolverDnParams_t params,
    cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n,
    cudaDataType dataTypeA, void *a, int64_t lda, cudaDataType dataTypeW,
    void *w, cudaDataType computeType, void *bufferOnDevice,
    size_t workspaceInBytesOnDevice, void *bufferOnHost,
    size_t workspaceInBytesOnHost, int *info, int64_t batchSize);

cusolverStatus_t CUSOLVERAPI cusolverDnSgesvdaStridedBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const float *a, int lda, long long strideA, const float *s,
    long long strideS, const float *u, int ldu, long long strideU,
    const float *v, int ldv, long long strideV, int *lwork, int batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnDgesvdaStridedBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const double *a, int lda, long long strideA, const double *s,
    long long strideS, const double *u, int ldu, long long strideU,
    const double *v, int ldv, long long strideV, int *lwork, int batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnCgesvdaStridedBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const cuComplex *a, int lda, long long strideA, const float *s,
    long long strideS, const cuComplex *u, int ldu, long long strideU,
    const cuComplex *v, int ldv, long long strideV, int *lwork, int batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnZgesvdaStridedBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const cuDoubleComplex *a, int lda, long long strideA, const double *s,
    long long strideS, const cuDoubleComplex *u, int ldu, long long strideU,
    const cuDoubleComplex *v, int ldv, long long strideV, int *lwork,
    int batchSize);

cusolverStatus_t CUSOLVERAPI cusolverDnSgesvdaStridedBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const float *a, int lda, long long strideA, float *s, long long strideS,
    float *u, int ldu, long long strideU, float *v, int ldv,
    long long strideV, float *work, int lwork, int *info, double *h_R_nrmF,
    int batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnDgesvdaStridedBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const double *a, int lda, long long strideA, double *s, long long strideS,
    double *u, int ldu, long long strideU, double *v, int ldv,
    long long strideV, double *work, int lwork, int *info, double *h_R_nrmF,
    int batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnCgesvdaStridedBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const cuComplex *a, int lda, long long strideA, float *s, long long strideS,
    cuComplex *u, int ldu, long long strideU, cuComplex *v, int ldv,
    long long strideV, cuComplex *work, int lwork, int *info,
    double *h_R_nrmF, int batchSize);
cusolverStatus_t CUSOLVERAPI cusolverDnZgesvdaStridedBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const cuDoubleComplex *a, int lda, long long strideA, double *s,
    long long strideS, cuDoubleComplex *u, int ldu, long long strideU,
    cuDoubleComplex *v, int ldv, long long strideV, cuDoubleComplex *work,
    int lwork, int *info, double *h_R_nrmF, int batchSize);


cusolverStatus_t CUSOLVERAPI cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType matrix_type, const void *a,
    int64_t lda, cudaDataType eigenvalue_type, const void *w,
    cudaDataType compute_type, size_t *device_workspace_bytes,
    size_t *host_workspace_bytes);
cusolverStatus_t CUSOLVERAPI cusolverDnXsyevd(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType matrix_type, void *a,
    int64_t lda, cudaDataType eigenvalue_type, void *w, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes);
cusolverStatus_t CUSOLVERAPI cusolverDnXpotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnXpotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda, cudaDataType type_b,
    void *b, int64_t ldb, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnPotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *workspace_bytes);
cusolverStatus_t CUSOLVERAPI cusolverDnPotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, cudaDataType compute_type,
    void *workspace, size_t workspace_bytes, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnPotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda, cudaDataType type_b,
    void *b, int64_t ldb, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnSgetrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, float *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDgetrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, double *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSgetrf(
    cusolverDnHandle_t handle, int m, int n, float *a, int lda,
    float *workspace, int *pivots, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDgetrf(
    cusolverDnHandle_t handle, int m, int n, double *a, int lda,
    double *workspace, int *pivots, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnSgetrs(
    cusolverDnHandle_t handle, cublasOperation_t trans, int n, int nrhs,
    const float *a, int lda, const int *pivots, float *b, int ldb, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDgetrs(
    cusolverDnHandle_t handle, cublasOperation_t trans, int n, int nrhs,
    const double *a, int lda, const int *pivots, double *b, int ldb, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnSgesvd_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDgesvd_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, float *a, int lda, float *s, float *u, int ldu,
    float *vt, int ldvt, float *work, int lwork, float *rwork, int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnDgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, double *a, int lda, double *s, double *u, int ldu,
    double *vt, int ldvt, double *work, int lwork, double *rwork, int *devInfo);

cusolverStatus_t CUSOLVERAPI cusolverDnCgetrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, cuComplex *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZgetrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, cuDoubleComplex *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCgetrf(
    cusolverDnHandle_t handle, int m, int n, cuComplex *a, int lda,
    cuComplex *workspace, int *pivots, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZgetrf(
    cusolverDnHandle_t handle, int m, int n, cuDoubleComplex *a, int lda,
    cuDoubleComplex *workspace, int *pivots, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnCgetrs(
    cusolverDnHandle_t handle, cublasOperation_t trans, int n, int nrhs,
    const cuComplex *a, int lda, const int *pivots, cuComplex *b, int ldb, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZgetrs(
    cusolverDnHandle_t handle, cublasOperation_t trans, int n, int nrhs,
    const cuDoubleComplex *a, int lda, const int *pivots, cuDoubleComplex *b, int ldb,
    int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnCgesvd_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZgesvd_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, cuComplex *a, int lda, float *s, cuComplex *u, int ldu,
    cuComplex *vt, int ldvt, cuComplex *work, int lwork, float *rwork,
    int *devInfo);
cusolverStatus_t CUSOLVERAPI cusolverDnZgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, cuDoubleComplex *a, int lda, double *s,
    cuDoubleComplex *u, int ldu, cuDoubleComplex *vt, int ldvt,
    cuDoubleComplex *work, int lwork, double *rwork, int *devInfo);

cusolverStatus_t CUSOLVERAPI cusolverDnSgeqrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, float *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDgeqrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, double *a, int lda, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSgeqrf(
    cusolverDnHandle_t handle, int m, int n, float *a, int lda, float *tau,
    float *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDgeqrf(
    cusolverDnHandle_t handle, int m, int n, double *a, int lda, double *tau,
    double *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnCgeqrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, cuComplex *a, int lda,
    int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZgeqrf_bufferSize(
    cusolverDnHandle_t handle, int m, int n, cuDoubleComplex *a, int lda,
    int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCgeqrf(
    cusolverDnHandle_t handle, int m, int n, cuComplex *a, int lda,
    cuComplex *tau, cuComplex *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZgeqrf(
    cusolverDnHandle_t handle, int m, int n, cuDoubleComplex *a, int lda,
    cuDoubleComplex *tau, cuDoubleComplex *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnXgeqrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType data_type_a, const void *a, int64_t lda,
    cudaDataType data_type_tau, const void *tau, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes);
cusolverStatus_t CUSOLVERAPI cusolverDnXgeqrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType data_type_a, void *a, int64_t lda,
    cudaDataType data_type_tau, void *tau, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnSorgqr_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int k, float *a, int lda,
    float *tau, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDorgqr_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int k, double *a, int lda,
    double *tau, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSorgqr(
    cusolverDnHandle_t handle, int m, int n, int k, float *a, int lda,
    const float *tau, float *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDorgqr(
    cusolverDnHandle_t handle, int m, int n, int k, double *a, int lda,
    const double *tau, double *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnCungqr_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int k, const cuComplex *a,
    int lda, const cuComplex *tau, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZungqr_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int k,
    const cuDoubleComplex *a, int lda, const cuDoubleComplex *tau,
    int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCungqr(
    cusolverDnHandle_t handle, int m, int n, int k, cuComplex *a, int lda,
    const cuComplex *tau, cuComplex *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZungqr(
    cusolverDnHandle_t handle, int m, int n, int k, cuDoubleComplex *a,
    int lda, const cuDoubleComplex *tau, cuDoubleComplex *workspace,
    int lwork, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnSormqr_bufferSize(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const float *a, int lda, const float *tau,
    const float *c, int ldc, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnDormqr_bufferSize(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const double *a, int lda, const double *tau,
    const double *c, int ldc, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnSormqr(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const float *a, int lda, const float *tau,
    float *c, int ldc, float *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnDormqr(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const double *a, int lda, const double *tau,
    double *c, int ldc, double *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnCunmqr_bufferSize(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const cuComplex *a, int lda, const cuComplex *tau,
    const cuComplex *c, int ldc, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnZunmqr_bufferSize(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const cuDoubleComplex *a, int lda,
    const cuDoubleComplex *tau, const cuDoubleComplex *c, int ldc, int *lwork);
cusolverStatus_t CUSOLVERAPI cusolverDnCunmqr(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const cuComplex *a, int lda, const cuComplex *tau,
    cuComplex *c, int ldc, cuComplex *workspace, int lwork, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnZunmqr(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const cuDoubleComplex *a, int lda,
    const cuDoubleComplex *tau, cuDoubleComplex *c, int ldc,
    cuDoubleComplex *workspace, int lwork, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnXgetrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes);
cusolverStatus_t CUSOLVERAPI cusolverDnXgetrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, int64_t *pivots, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnXgetrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans,
    int64_t n, int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda,
    const int64_t *pivots, cudaDataType type_b, void *b, int64_t ldb, int *info);

cusolverStatus_t CUSOLVERAPI cusolverDnGetrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *workspace_bytes);
cusolverStatus_t CUSOLVERAPI cusolverDnGetrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, int64_t *pivots, cudaDataType compute_type,
    void *workspace, size_t workspace_bytes, int *info);
cusolverStatus_t CUSOLVERAPI cusolverDnGetrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans,
    int64_t n, int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda,
    const int64_t *pivots, cudaDataType type_b, void *b, int64_t ldb, int *info);

#ifdef __cplusplus
}
#endif

#endif
