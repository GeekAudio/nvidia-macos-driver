#include "cudnn_rnn_lstm_f32_oracle.h"

#include <stdbool.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static float sigmoid_f32(float value) {
  if (value >= 0.0f) {
    const float e = expf(-value);
    return 1.0f / (1.0f + e);
  }
  const float e = expf(value);
  return e / (1.0f + e);
}

static size_t sequence_offset(uint32_t time, uint32_t batch,
                              uint32_t feature, uint32_t batch_size,
                              uint32_t vector_size) {
  return ((size_t)time * batch_size + batch) * vector_size + feature;
}

int nvk_cudnn_rnn_lstm_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx, const float *cx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy, float *cy) {
  if (!x || !weight_space || !y || !hy || !cy || max_sequence_length == 0 ||
      batch_size == 0 || input_size == 0 || hidden_size == 0 ||
      layout != 0)
    return -1;

  const size_t state_count = (size_t)batch_size * hidden_size;
  const size_t input_matrix_count =
      (size_t)4u * hidden_size * input_size;
  const size_t recurrent_matrix_count =
      (size_t)4u * hidden_size * hidden_size;
  const float *weight_ih = weight_space;
  const float *weight_hh = weight_space + input_matrix_count;
  const float *bias_ih = weight_hh + recurrent_matrix_count;
  const float *bias_hh = bias_ih + (size_t)4u * hidden_size;
  float *state_h = (float *)calloc(state_count, sizeof(float));
  float *state_c = (float *)calloc(state_count, sizeof(float));
  float *next_h = (float *)calloc(state_count, sizeof(float));
  float *next_c = (float *)calloc(state_count, sizeof(float));
  if (!state_h || !state_c || !next_h || !next_c) {
    free(state_h);
    free(state_c);
    free(next_h);
    free(next_c);
    return -1;
  }
  for (size_t index = 0; index < state_count; ++index) {
    state_h[index] = hx ? hx[index] : 0.0f;
    state_c[index] = cx ? cx[index] : 0.0f;
    hy[index] = state_h[index];
    cy[index] = state_c[index];
  }

  for (uint32_t time = 0; time < max_sequence_length; ++time) {
    for (uint32_t batch = 0; batch < batch_size; ++batch) {
      const int32_t length = sequence_lengths
                                 ? sequence_lengths[batch]
                                 : (int32_t)max_sequence_length;
      const bool active = (int32_t)time < length;
      for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
        const size_t state_index = (size_t)batch * hidden_size + hidden;
        const size_t output_index = sequence_offset(
            time, batch, hidden, batch_size, hidden_size);
        if (!active) {
          y[output_index] = padding_fill;
          next_h[state_index] = state_h[state_index];
          next_c[state_index] = state_c[state_index];
          continue;
        }

        float gates[4];
        for (uint32_t gate = 0; gate < 4u; ++gate) {
          float value = bias_ih[(size_t)gate * hidden_size + hidden] +
                        bias_hh[(size_t)gate * hidden_size + hidden];
          const size_t input_row =
              ((size_t)gate * hidden_size + hidden) * input_size;
          const size_t recurrent_row =
              ((size_t)gate * hidden_size + hidden) * hidden_size;
          const size_t input_base = sequence_offset(
              time, batch, 0, batch_size, input_size);
          for (uint32_t feature = 0; feature < input_size; ++feature)
            value += x[input_base + feature] *
                     weight_ih[input_row + feature];
          for (uint32_t feature = 0; feature < hidden_size; ++feature)
            value += state_h[(size_t)batch * hidden_size + feature] *
                     weight_hh[recurrent_row + feature];
          gates[gate] = value;
        }

        const float input_gate = sigmoid_f32(gates[0]);
        const float forget_gate = sigmoid_f32(gates[1]);
        const float candidate = tanhf(gates[2]);
        const float output_gate = sigmoid_f32(gates[3]);
        const float cell = forget_gate * state_c[state_index] +
                           input_gate * candidate;
        const float hidden_value = output_gate * tanhf(cell);
        next_c[state_index] = cell;
        next_h[state_index] = hidden_value;
        y[output_index] = hidden_value;
        if ((int32_t)time + 1 == length) {
          hy[state_index] = hidden_value;
          cy[state_index] = cell;
        }
      }
    }
    memcpy(state_h, next_h, state_count * sizeof(float));
    memcpy(state_c, next_c, state_count * sizeof(float));
  }

  free(state_h);
  free(state_c);
  free(next_h);
  free(next_c);
  return 0;
}
