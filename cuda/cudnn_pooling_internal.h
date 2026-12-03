#ifndef NVK_CUDNN_POOLING_INTERNAL_H
#define NVK_CUDNN_POOLING_INTERNAL_H

#include "include/cudnn.h"
#include "kernels/cudnn/pooling_f32_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_pooling_tensor_view {
  /* Canonical NCDHW. A 2D view has depth 1 and depth stride 0. */
  int rank;
  int dimensions[5];
  int strides[5];
  cudnnDataType_t data_type;
  cudnnTensorFormat_t format;
} nvk_cudnn_pooling_tensor_view;

static inline size_t nvk_cudnn_float_storage_bytes(cudnnDataType_t type) {
  switch (type) {
  case CUDNN_DATA_FLOAT: return sizeof(float);
  case CUDNN_DATA_HALF:
  case CUDNN_DATA_BFLOAT16: return sizeof(uint16_t);
  default: return 0;
  }
}

cudnnStatus_t nvk_cudnn_pooling_internal_require_owner(void);
cudnnStatus_t nvk_cudnn_pooling_internal_validate_handle(cudnnHandle_t handle);
cudnnStatus_t nvk_cudnn_pooling_internal_tensor_view(
    cudnnTensorDescriptor_t descriptor, nvk_cudnn_pooling_tensor_view *view);
cudnnStatus_t nvk_cudnn_pooling_internal_tensor_span(
    cudnnTensorDescriptor_t descriptor, bool require_nonoverlapping,
    size_t *span_bytes);
cudnnStatus_t nvk_cudnn_pooling_internal_validate_device_span(
    const void *pointer, size_t bytes);
bool nvk_cudnn_pooling_internal_ranges_overlap(const void *left,
                                               size_t left_size,
                                               const void *right,
                                               size_t right_size);
cudnnStatus_t nvk_cudnn_pooling_internal_launch(
    cudnnHandle_t handle, const nvk_cudnn_pooling_params *params,
    cudnnDataType_t storage_type, uint64_t work_items, const nvk_cudnn_pooling_depth *depth);

#endif
