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
