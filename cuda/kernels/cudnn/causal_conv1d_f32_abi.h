#ifndef NVK_CUDNN_CAUSAL_CONV1D_F32_ABI_H
#define NVK_CUDNN_CAUSAL_CONV1D_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_CAUSAL_CONV1D_BLOCK_SIZE 128u

typedef struct nvk_cudnn_causal_conv1d_params {
  uint64_t x;
  uint64_t weight;
  uint64_t bias;
  uint64_t y;
  uint64_t dy;
  uint64_t dx;
  uint64_t dweight;
  uint64_t dbias;
  uint32_t batch;
  uint32_t dim;
  uint32_t seq_len;
  uint32_t kernel_size;
  uint32_t activation;
  uint32_t reserved;
} nvk_cudnn_causal_conv1d_params;

#if defined(__cplusplus)
#define NVK_CUDNN_CAUSAL_ASSERT(condition, message) \
  static_assert(condition, message)
#define NVK_CUDNN_CAUSAL_ALIGNOF(type) alignof(type)
#else
#define NVK_CUDNN_CAUSAL_ASSERT(condition, message) \
  _Static_assert(condition, message)
#define NVK_CUDNN_CAUSAL_ALIGNOF(type) _Alignof(type)
#endif

NVK_CUDNN_CAUSAL_ASSERT(sizeof(nvk_cudnn_causal_conv1d_params) == 88,
                        "causal convolution ABI size");
NVK_CUDNN_CAUSAL_ASSERT(NVK_CUDNN_CAUSAL_ALIGNOF(
                            nvk_cudnn_causal_conv1d_params) == 8,
                        "causal convolution ABI alignment");
NVK_CUDNN_CAUSAL_ASSERT(
    offsetof(nvk_cudnn_causal_conv1d_params, batch) == 64,
    "causal convolution ABI pointer offsets");
NVK_CUDNN_CAUSAL_ASSERT(
    offsetof(nvk_cudnn_causal_conv1d_params, activation) == 80,
    "causal convolution ABI scalar offsets");

#undef NVK_CUDNN_CAUSAL_ASSERT
#undef NVK_CUDNN_CAUSAL_ALIGNOF

#endif
