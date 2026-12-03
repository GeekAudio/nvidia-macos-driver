#ifndef NVK_CUDNN_RNN_LSTM_BACKWARD_F32_ORACLE_H
#define NVK_CUDNN_RNN_LSTM_BACKWARD_F32_ORACLE_H

#include "../kernels/cudnn/rnn_lstm_backward_f32_abi.h"

int nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx, const float *cx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy, float *cy, void *reserve_space, size_t reserve_space_size);

int nvk_cudnn_rnn_lstm_backward_data_f32_cpu_oracle(
    const float *dy, const float *dhy, const float *dcy, const float *cx,
    const float *weight_space, const int32_t *sequence_lengths,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, void *reserve_space,
    size_t reserve_space_size, float *dx, float *dhx, float *dcx);

int nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
    const float *x, const float *y, const float *hx,
    const int32_t *sequence_lengths, uint32_t max_sequence_length,
    uint32_t batch_size, uint32_t input_size, uint32_t hidden_size,
    uint32_t hx_batch_stride, uint32_t hx_hidden_stride, uint32_t layout,
    const void *reserve_space, size_t reserve_space_size, uint32_t mode,
    float *dweight_space);

int nvk_cudnn_rnn_lstm_training_f32_reserve_size(
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, size_t *reserve_space_size);

#endif
