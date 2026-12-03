#ifndef NVK_CUDNN_RNN_LSTM_BACKWARD_F32_ABI_H
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_ABI_H

#include "rnn_lstm_training_f32_abi.h"
#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE 128u
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_INIT \
  "nvk_cudnn_rnn_lstm_backward_init_f32_v1"
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_GATE \
  "nvk_cudnn_rnn_lstm_backward_gate_f32_v1"
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_RECURRENT \
  "nvk_cudnn_rnn_lstm_backward_recurrent_f32_v1"
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_INPUT \
  "nvk_cudnn_rnn_lstm_backward_input_f32_v1"
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_FINISH \
  "nvk_cudnn_rnn_lstm_backward_finish_f32_v1"
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_WGRAD \
  "nvk_cudnn_rnn_lstm_backward_wgrad_f32_v1"

typedef struct nvk_cudnn_rnn_lstm_backward_init_f32_params {
  uint64_t dhy;
  uint64_t dcy;
  uint64_t dh_initial;
  uint64_t dc_initial;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t dhy_batch_stride;
  uint32_t dhy_hidden_stride;
  uint32_t dcy_batch_stride;
  uint32_t dcy_hidden_stride;
} nvk_cudnn_rnn_lstm_backward_init_f32_params;

typedef struct nvk_cudnn_rnn_lstm_backward_gate_f32_params {
  uint64_t reserve_space;
  uint64_t dy;
  uint64_t dh_carry;
  uint64_t dc_carry;
  uint64_t dc_previous;
  uint64_t cx;
  uint64_t device_sequence_lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t reserved;
  uint32_t cx_batch_stride;
  uint32_t cx_hidden_stride;
} nvk_cudnn_rnn_lstm_backward_gate_f32_params;

typedef struct nvk_cudnn_rnn_lstm_backward_recurrent_f32_params {
  uint64_t reserve_space;
  uint64_t weight_space;
  uint64_t dh_carry;
  uint64_t dh_previous;
  uint64_t device_sequence_lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
} nvk_cudnn_rnn_lstm_backward_recurrent_f32_params;

typedef struct nvk_cudnn_rnn_lstm_backward_input_f32_params {
  uint64_t reserve_space;
  uint64_t weight_space;
  uint64_t dx;
  uint64_t device_sequence_lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
} nvk_cudnn_rnn_lstm_backward_input_f32_params;

typedef struct nvk_cudnn_rnn_lstm_backward_finish_f32_params {
  uint64_t reserve_space;
  uint64_t dh_final;
  uint64_t dc_final;
  uint64_t dhx;
  uint64_t dcx;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t dhx_batch_stride;
  uint32_t dhx_hidden_stride;
  uint32_t dcx_batch_stride;
  uint32_t dcx_hidden_stride;
  uint32_t reserved;
} nvk_cudnn_rnn_lstm_backward_finish_f32_params;

typedef struct nvk_cudnn_rnn_lstm_backward_wgrad_f32_params {
  uint64_t reserve_space;
  uint64_t x;
  uint64_t y;
  uint64_t hx;
  uint64_t device_sequence_lengths;
  uint64_t dweight_space;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint64_t weight_element_count;
  uint32_t mode;
  uint32_t reserved;
} nvk_cudnn_rnn_lstm_backward_wgrad_f32_params;

#define NVK_CUDNN_RNN_LSTM_WGRAD_ADD 0u
#define NVK_CUDNN_RNN_LSTM_WGRAD_SET 1u

#if defined(__cplusplus)
#define NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(type, expected) \
  static_assert(sizeof(type) == (expected), #type " ABI size")
#define NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(type, field, expected) \
  static_assert(offsetof(type, field) == (expected), #type "." #field " ABI")
#else
#define NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(type, expected) \
  _Static_assert(sizeof(type) == (expected), #type " ABI size")
#define NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(type, field, expected) \
  _Static_assert(offsetof(type, field) == (expected), #type "." #field " ABI")
#endif

NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(
    nvk_cudnn_rnn_lstm_backward_init_f32_params, 56);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(
    nvk_cudnn_rnn_lstm_backward_init_f32_params, batch_size, 32);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(
    nvk_cudnn_rnn_lstm_backward_gate_f32_params, 88);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(
    nvk_cudnn_rnn_lstm_backward_gate_f32_params, time, 56);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(
    nvk_cudnn_rnn_lstm_backward_recurrent_f32_params, 64);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(
    nvk_cudnn_rnn_lstm_backward_recurrent_f32_params, time, 40);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(
    nvk_cudnn_rnn_lstm_backward_input_f32_params, 56);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(
    nvk_cudnn_rnn_lstm_backward_input_f32_params, time, 32);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(
    nvk_cudnn_rnn_lstm_backward_finish_f32_params, 72);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(
    nvk_cudnn_rnn_lstm_backward_finish_f32_params, batch_size, 40);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE(
    nvk_cudnn_rnn_lstm_backward_wgrad_f32_params, 88);
NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET(
    nvk_cudnn_rnn_lstm_backward_wgrad_f32_params, max_sequence_length, 48);

#undef NVK_CUDNN_RNN_LSTM_BWD_ASSERT_SIZE
#undef NVK_CUDNN_RNN_LSTM_BWD_ASSERT_OFFSET

#endif
