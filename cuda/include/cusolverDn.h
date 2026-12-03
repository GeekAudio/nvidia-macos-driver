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

cusolverStatus_t CUSOLVERAPI cusolverDnCreate(cusolverDnHandle_t *handle);
cusolverStatus_t CUSOLVERAPI cusolverDnDestroy(cusolverDnHandle_t handle);
cusolverStatus_t CUSOLVERAPI cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t stream);
cusolverStatus_t CUSOLVERAPI cusolverDnGetStream(cusolverDnHandle_t handle, cudaStream_t *stream);
cusolverStatus_t CUSOLVERAPI cusolverDnCreateParams(cusolverDnParams_t *params);
cusolverStatus_t CUSOLVERAPI cusolverDnDestroyParams(cusolverDnParams_t params);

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

#ifdef __cplusplus
}
#endif

#endif
