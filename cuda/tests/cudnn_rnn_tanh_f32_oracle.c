#include "cudnn_rnn_tanh_f32_oracle.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

int nvk_cudnn_rnn_tanh_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy) {
  if (!x || !weight_space || !y || !hy || max_sequence_length == 0 ||
      batch_size == 0 || input_size == 0 || hidden_size == 0 || layout != 0)
    return -1;
  for (uint32_t batch = 0; batch < batch_size; ++batch) {
    const int32_t length = sequence_lengths
                              ? sequence_lengths[batch]
                              : (int32_t)max_sequence_length;
    if (length < 0 || (uint32_t)length > max_sequence_length)
      return -2;
  }

  const size_t state_count = (size_t)batch_size * hidden_size;
  const size_t input_matrix_count = (size_t)hidden_size * input_size;
  const size_t recurrent_matrix_count = (size_t)hidden_size * hidden_size;
  const float *weight_ih = weight_space;
  const float *weight_hh = weight_ih + input_matrix_count;
  const float *bias_ih = weight_hh + recurrent_matrix_count;
  const float *bias_hh = bias_ih + hidden_size;
  float *state_h = (float *)malloc(state_count * sizeof(float));
  float *next_h = (float *)malloc(state_count * sizeof(float));
  if (!state_h || !next_h) {
    free(state_h);
    free(next_h);
    return -1;
  }
  for (size_t index = 0; index < state_count; ++index) {
    state_h[index] = hx ? hx[index] : 0.0f;
    hy[index] = state_h[index];
  }

  for (uint32_t time = 0; time < max_sequence_length; ++time) {
    for (uint32_t batch = 0; batch < batch_size; ++batch) {
      const int32_t length = sequence_lengths
                                 ? sequence_lengths[batch]
                                 : (int32_t)max_sequence_length;
      const size_t output_base =
          ((size_t)time * batch_size + batch) * hidden_size;
      const size_t state_base = (size_t)batch * hidden_size;
      if ((int32_t)time >= length) {
        for (uint32_t hidden = 0; hidden < hidden_size; ++hidden)
          y[output_base + hidden] = padding_fill;
        for (uint32_t hidden = 0; hidden < hidden_size; ++hidden)
          next_h[state_base + hidden] = state_h[state_base + hidden];
        continue;
      }

      const size_t input_base =
          ((size_t)time * batch_size + batch) * input_size;
      for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
        float value = bias_ih[hidden] + bias_hh[hidden];
        const size_t input_row = (size_t)hidden * input_size;
        const size_t recurrent_row = (size_t)hidden * hidden_size;
        for (uint32_t input_feature = 0; input_feature < input_size;
             ++input_feature)
          value += x[input_base + input_feature] *
                   weight_ih[input_row + input_feature];
        for (uint32_t state_feature = 0; state_feature < hidden_size;
             ++state_feature)
          value += state_h[state_base + state_feature] *
                   weight_hh[recurrent_row + state_feature];
        const float hidden_value = tanhf(value);
        y[output_base + hidden] = hidden_value;
        next_h[state_base + hidden] = hidden_value;
        if ((int32_t)time + 1 == length)
          hy[state_base + hidden] = hidden_value;
      }
    }
    memcpy(state_h, next_h, state_count * sizeof(float));
  }
  free(state_h);
  free(next_h);
  return 0;
}
