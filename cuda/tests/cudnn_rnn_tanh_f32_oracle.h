#ifndef NVK_CUDNN_RNN_TANH_F32_ORACLE_H
#define NVK_CUDNN_RNN_TANH_F32_ORACLE_H

#include <stdint.h>

int nvk_cudnn_rnn_tanh_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy);

#endif
