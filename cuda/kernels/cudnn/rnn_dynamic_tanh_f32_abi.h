#ifndef NVK_CUDNN_RNN_DYNAMIC_TANH_F32_ABI_H
#define NVK_CUDNN_RNN_DYNAMIC_TANH_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_RNN_DYNAMIC_TANH_F32_KERNEL \
  "nvk_cudnn_rnn_dynamic_tanh_f32_v1"

typedef struct nvk_cudnn_rnn_dynamic_tanh_f32_params {
  uint64_t x;
  uint64_t y;
  uint64_t weight_space;
  uint64_t hx;
  uint64_t hy;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
} nvk_cudnn_rnn_dynamic_tanh_f32_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_rnn_dynamic_tanh_f32_params) == 64,
              "dynamic TANH RNN parameter ABI size");
static_assert(offsetof(nvk_cudnn_rnn_dynamic_tanh_f32_params,
                       max_sequence_length) == 40,
              "dynamic TANH RNN parameter ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_rnn_dynamic_tanh_f32_params) == 64,
               "dynamic TANH RNN parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_rnn_dynamic_tanh_f32_params,
                        max_sequence_length) == 40,
               "dynamic TANH RNN parameter ABI offset");
#endif

#endif
