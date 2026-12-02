#ifndef NVK_CUDNN_MATMUL_INTERNAL_H
#define NVK_CUDNN_MATMUL_INTERNAL_H

#include "include/cublas_v2.h"
#include "include/cudnn.h"

cudnnStatus_t nvk_cudnn_from_blas_status(cublasStatus_t status);
/* The returned handle belongs to this cuDNN handle and uses its stream. */
cudnnStatus_t nvk_cudnn_prepare_matmul(cudnnHandle_t handle,
                                       cublasHandle_t *blas);

#endif
