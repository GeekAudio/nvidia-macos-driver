#ifndef NVK_CUDNN_BATCHNORM_GRAPH_F32_ABI_H
#define NVK_CUDNN_BATCHNORM_GRAPH_F32_ABI_H

#include <stdint.h>

#define NVK_CUDNN_BN_GRAPH_THREADS 128u

typedef struct {
  uint64_t x, y, scale, bias, mean, inverse_stddev;
  uint32_t dimensions[5];
  uint32_t x_stride[5], y_stride[5];
  uint32_t scale_stride, bias_stride, mean_stride, inverse_stride;
  uint32_t element_count;
} nvk_cudnn_bn_graph_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_bn_graph_params) == 128, "graph batchnorm launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_bn_graph_params) == 128, "graph batchnorm launch ABI");
#endif

#endif
