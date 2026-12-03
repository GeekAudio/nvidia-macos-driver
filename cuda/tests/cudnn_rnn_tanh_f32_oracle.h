#ifndef NVK_CUDNN_RNN_TANH_F32_ORACLE_H
#define NVK_CUDNN_RNN_TANH_F32_ORACLE_H

#include <stdint.h>

int nvk_cudnn_rnn_tanh_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy);

/* FP32 training oracle for one-layer, unidirectional vanilla TANH. Outputs
 * gradients for X, HX, and the cuDNN linear-ID 0/1 weight space. */
int nvk_cudnn_rnn_tanh_f32_training_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx, const float *dy,
    const float *dhy, uint32_t max_sequence_length, uint32_t batch_size,
    uint32_t input_size, uint32_t hidden_size, uint32_t layout,
    float padding_fill, float *dx, float *dhx, float *dweight_space);

#endif
