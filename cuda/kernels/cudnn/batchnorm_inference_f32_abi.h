#ifndef NVK_CUDNN_BATCHNORM_INFERENCE_F32_ABI_H
#define NVK_CUDNN_BATCHNORM_INFERENCE_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint64_t x, y;
  uint64_t scale, bias, mean, variance;
  uint32_t dimensions[4];
  uint32_t x_stride[4], y_stride[4], parameter_stride[4];
  float alpha, beta, epsilon;
  /* Narrow entries use NVK_GEMM_TYPE_F16/BF16. The legacy FP32 entry ignores
   * this final word and preserves the original 128-byte launch ABI. */
  uint32_t storage_type;
} nvk_cudnn_bn_inference_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_bn_inference_params) == 128, "batchnorm launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_bn_inference_params) == 128, "batchnorm launch ABI");
#endif
#if defined(__cplusplus)
static_assert(offsetof(nvk_cudnn_bn_inference_params, storage_type) == 124,
              "batchnorm storage type ABI offset");
#else
_Static_assert(offsetof(nvk_cudnn_bn_inference_params, storage_type) == 124,
               "batchnorm storage type ABI offset");
#endif
#endif
