#ifndef NVK_CUDNN_RNN_LSTM_F32_ABI_H
#define NVK_CUDNN_RNN_LSTM_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#include "rnn_lstm_training_f32_abi.h"

#define NVK_CUDNN_RNN_LSTM_F32_BLOCK_SIZE 128u
#define NVK_CUDNN_RNN_LSTM_F32_KERNEL_INIT \
  "nvk_cudnn_rnn_lstm_init_f32_v1"
#define NVK_CUDNN_RNN_LSTM_F32_KERNEL_STEP \
  "nvk_cudnn_rnn_lstm_step_f32_v2"
#define NVK_CUDNN_RNN_LSTM_F32_KERNEL_RESERVE \
  "nvk_cudnn_rnn_lstm_init_reserve_f32_v1"

typedef struct nvk_cudnn_rnn_lstm_init_reserve_f32_params {
  uint64_t reserve_space;
  nvk_cudnn_rnn_lstm_training_reserve_v1 layout;
} nvk_cudnn_rnn_lstm_init_reserve_f32_params;

/* Single-layer LSTM scratch setup. The scratch buffer starts with one
 * contiguous FP32 cell-state vector of batch_size * hidden_size elements. */
typedef struct nvk_cudnn_rnn_lstm_init_f32_params {
  uint64_t hx;
  uint64_t cx;
  uint64_t hy;
  uint64_t cy;
  uint64_t cell_state;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t cx_batch_stride;
  uint32_t cx_hidden_stride;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
  uint32_t cy_batch_stride;
  uint32_t cy_hidden_stride;
} nvk_cudnn_rnn_lstm_init_f32_params;

/* One time step. Weight space follows cudnnGetRNNWeightParams' LSTM order:
 * four input matrices, four recurrent matrices, four input biases, four
 * recurrent biases. Matrices are row-major [hidden,input-or-hidden]. */
typedef struct nvk_cudnn_rnn_lstm_step_f32_params {
  uint64_t x;
  uint64_t y;
  uint64_t weight_space;
  uint64_t device_sequence_lengths;
  uint64_t hx;
  uint64_t cell_state;
  uint64_t hy;
  uint64_t cy;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t layout;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
  uint32_t cy_batch_stride;
  uint32_t cy_hidden_stride;
  float padding_fill;
  uint64_t training_reserve;
} nvk_cudnn_rnn_lstm_step_f32_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_rnn_lstm_init_reserve_f32_params) == 72,
              "cuDNN RNN reserve init parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_lstm_init_f32_params) == 80,
              "cuDNN RNN init parameter ABI size");
static_assert(offsetof(nvk_cudnn_rnn_lstm_init_f32_params, batch_size) == 40,
              "cuDNN RNN init parameter ABI offset");
static_assert(sizeof(nvk_cudnn_rnn_lstm_step_f32_params) == 128,
              "cuDNN RNN step parameter ABI size");
static_assert(offsetof(nvk_cudnn_rnn_lstm_step_f32_params, time) == 64,
              "cuDNN RNN step parameter ABI offset");
static_assert(offsetof(nvk_cudnn_rnn_lstm_step_f32_params, padding_fill) == 112,
              "cuDNN RNN step padding ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_rnn_lstm_init_reserve_f32_params) == 72,
               "cuDNN RNN reserve init parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_lstm_init_f32_params) == 80,
               "cuDNN RNN init parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_rnn_lstm_init_f32_params, batch_size) == 40,
               "cuDNN RNN init parameter ABI offset");
_Static_assert(sizeof(nvk_cudnn_rnn_lstm_step_f32_params) == 128,
               "cuDNN RNN step parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_rnn_lstm_step_f32_params, time) == 64,
               "cuDNN RNN step parameter ABI offset");
_Static_assert(offsetof(nvk_cudnn_rnn_lstm_step_f32_params, padding_fill) == 112,
               "cuDNN RNN step padding ABI offset");
#endif

#endif
