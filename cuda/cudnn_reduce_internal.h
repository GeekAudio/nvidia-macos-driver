#ifndef NVK_CUDNN_REDUCE_INTERNAL_H
#define NVK_CUDNN_REDUCE_INTERNAL_H

#include "include/cudnn.h"

#include <stddef.h>
#include <stdint.h>

cudnnStatus_t nvk_cudnn_reduce_graph_prepare(cudnnHandle_t handle);
cudnnStatus_t nvk_cudnn_reduce_graph_launch(
    cudnnHandle_t handle, cudnnReduceTensorOp_t operation,
    cudnnDataType_t x_type, int rank,
    const int64_t *x_dimensions, const int64_t *x_strides,
    const int64_t *y_dimensions, const int64_t *y_strides,
    size_t x_span_bytes, size_t y_span_bytes, const void *x, void *y);

#endif
