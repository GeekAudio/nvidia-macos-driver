#ifndef NVK_CUDNN_RNN_LSTM_F32_ORACLE_H
#define NVK_CUDNN_RNN_LSTM_F32_ORACLE_H

#include <stdint.h>

/* CPU reference for sequence-major unpacked FP32 inference. Weight space is
 * laid out like cudnnGetRNNWeightParams for one LSTM layer: W_ih, W_hh, b_ih,
 * b_hh, with gate order i/f/g/o. */
int nvk_cudnn_rnn_lstm_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx, const float *cx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy, float *cy);

#endif
