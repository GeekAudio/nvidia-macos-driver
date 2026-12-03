#ifndef NVK_CUDNN_RNN_TANH_F32_ABI_H
#define NVK_CUDNN_RNN_TANH_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_RNN_TANH_F32_BLOCK_SIZE 128u
#define NVK_CUDNN_RNN_TANH_F32_KERNEL_INIT "nvk_cudnn_rnn_tanh_init_f32_v1"
#define NVK_CUDNN_RNN_TANH_F32_KERNEL_STEP "nvk_cudnn_rnn_tanh_step_f32_v1"

/* Copies hx (or zero) into the contiguous first-step state and initializes hy.
 * The state tensor occupies batch_size * hidden_size FP32 values in workspace. */
typedef struct nvk_cudnn_rnn_tanh_init_f32_params {
  uint64_t hx;
  uint64_t hy;
  uint64_t initial_hidden;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
} nvk_cudnn_rnn_tanh_init_f32_params;

/* One sequence-major, unpacked time step. Weight space follows the cuDNN
 * single-gate TANH linear IDs: W_input, W_recurrent, b_input, b_recurrent.
 * Both matrices are row-major [hidden, input-or-hidden]. */
typedef struct nvk_cudnn_rnn_tanh_step_f32_params {
  uint64_t x;
  uint64_t y;
  uint64_t weight_space;
  uint64_t device_sequence_lengths;
  uint64_t initial_hidden;
  uint64_t hy;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
  float padding_fill;
} nvk_cudnn_rnn_tanh_step_f32_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_rnn_tanh_init_f32_params) == 48,
              "cuDNN vanilla TANH init parameter ABI size");
static_assert(offsetof(nvk_cudnn_rnn_tanh_init_f32_params, batch_size) == 24,
              "cuDNN vanilla TANH init parameter ABI offset");
static_assert(sizeof(nvk_cudnn_rnn_tanh_step_f32_params) == 80,
              "cuDNN vanilla TANH step parameter ABI size");
static_assert(offsetof(nvk_cudnn_rnn_tanh_step_f32_params, time) == 48,
              "cuDNN vanilla TANH step parameter ABI offset");
static_assert(offsetof(nvk_cudnn_rnn_tanh_step_f32_params, padding_fill) == 76,
              "cuDNN vanilla TANH padding ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_init_f32_params) == 48,
               "cuDNN vanilla TANH init parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_rnn_tanh_init_f32_params, batch_size) == 24,
               "cuDNN vanilla TANH init parameter ABI offset");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_step_f32_params) == 80,
               "cuDNN vanilla TANH step parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_rnn_tanh_step_f32_params, time) == 48,
               "cuDNN vanilla TANH step parameter ABI offset");
_Static_assert(offsetof(nvk_cudnn_rnn_tanh_step_f32_params, padding_fill) == 76,
               "cuDNN vanilla TANH padding ABI offset");
#endif

#endif
