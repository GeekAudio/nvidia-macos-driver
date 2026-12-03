#ifndef NVK_CUDNN_B2B_CAUSAL_CONV1D_F32_ABI_H
#define NVK_CUDNN_B2B_CAUSAL_CONV1D_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE 128u

typedef struct nvk_cudnn_b2b_causal_conv1d_params {
  uint64_t x;
  uint64_t weights_proj;
  uint64_t weights_mixer;
  uint64_t skip_bias;
  uint64_t y;
  uint64_t y_gated;
  uint32_t batch;
  uint32_t dim;
  uint32_t seq_len;
  uint32_t kernel_size_proj;
  uint32_t kernel_size_mixer;
  uint32_t reserved;
} nvk_cudnn_b2b_causal_conv1d_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_b2b_causal_conv1d_params) == 72,
              "B2B causal convolution ABI size");
static_assert(alignof(nvk_cudnn_b2b_causal_conv1d_params) == 8,
              "B2B causal convolution ABI alignment");
#else
_Static_assert(sizeof(nvk_cudnn_b2b_causal_conv1d_params) == 72,
               "B2B causal convolution ABI size");
_Static_assert(_Alignof(nvk_cudnn_b2b_causal_conv1d_params) == 8,
               "B2B causal convolution ABI alignment");
#endif
_Static_assert(offsetof(nvk_cudnn_b2b_causal_conv1d_params, batch) == 48,
               "B2B causal convolution pointer offsets");
_Static_assert(offsetof(nvk_cudnn_b2b_causal_conv1d_params, reserved) == 68,
               "B2B causal convolution scalar offsets");

#endif
