#ifndef NVK_CUDNN_POINTWISE_INTERNAL_H
#define NVK_CUDNN_POINTWISE_INTERNAL_H

#include "cuda_subset.h"
#include "include/cudnn.h"

#include <stdint.h>

typedef enum nvk_cudnn_pointwise_kind {
  NVK_CUDNN_POINTWISE_ADD = 0,
  NVK_CUDNN_POINTWISE_MUL = 1,
  NVK_CUDNN_POINTWISE_RELU_FWD = 2
} nvk_cudnn_pointwise_kind;

cudnnStatus_t nvk_cudnn_pointwise_prepare(void);

/* z is a dense NCHW result. The four-dimensional element strides describe x
 * and b. A zero stride broadcasts that dimension. The operation is enqueued
 * on stream and retains no caller-owned memory after it completes. */
cudnnStatus_t nvk_cudnn_pointwise_execute(
    CUdeviceptr x,
    CUdeviceptr b,
    CUdeviceptr z,
    const int32_t z_dims[4],
    const int32_t x_strides[4],
    const int32_t b_strides[4],
    nvk_cudnn_pointwise_kind kind,
    float alpha1,
    float alpha2,
    float relu_lower_clip,
    float relu_upper_clip,
    float relu_lower_slope,
    int32_t nan_propagation,
    cudaStream_t stream);

#endif
