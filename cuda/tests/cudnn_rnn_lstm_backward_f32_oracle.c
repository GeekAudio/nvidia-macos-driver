#include "cudnn_rnn_lstm_backward_f32_oracle.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static float sigmoid_f32(float value) {
  if (value >= 0.0f) {
    const float exp_value = expf(-value);
    return 1.0f / (1.0f + exp_value);
  }
  const float exp_value = expf(value);
  return exp_value / (1.0f + exp_value);
}

static bool lengths_valid(const int32_t *lengths, uint32_t count,
                          uint32_t maximum) {
  if (!lengths)
    return true;
  for (uint32_t batch = 0; batch < count; ++batch) {
    if (lengths[batch] < 0 || (uint32_t)lengths[batch] > maximum)
      return false;
  }
  return true;
}

static int reserve_matches(
    const nvk_cudnn_rnn_lstm_training_reserve_v1 *header,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, size_t reserve_space_size, uint32_t phase) {
  nvk_cudnn_rnn_lstm_training_reserve_v1 expected;
  if (nvk_cudnn_rnn_lstm_training_reserve_layout(
          max_sequence_length, batch_size, input_size, hidden_size,
          &expected) != 0 ||
      reserve_space_size < expected.total_bytes)
    return 0;
  const uint32_t format = header->format_flags;
  return header->magic == expected.magic && header->version == expected.version &&
         header->max_sequence_length == max_sequence_length &&
         header->batch_size == batch_size && header->input_size == input_size &&
         header->hidden_size == hidden_size && header->reserved0 == 0 &&
         (format & NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_LAYOUT_MASK) ==
             NVK_CUDNN_RNN_LSTM_TRAINING_LAYOUT_SEQ_MAJOR_UNPACKED &&
         ((format & NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_MASK) >>
          NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_SHIFT) ==
             NVK_CUDNN_RNN_LSTM_TRAINING_GATE_ORDER_IFGO &&
         nvk_cudnn_rnn_lstm_training_phase(format) == phase &&
         header->gate_values_offset == expected.gate_values_offset &&
         header->cell_values_offset == expected.cell_values_offset &&
         header->gate_deltas_offset == expected.gate_deltas_offset &&
         header->total_bytes == expected.total_bytes;
}

int nvk_cudnn_rnn_lstm_training_f32_reserve_size(
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, size_t *reserve_space_size) {
  nvk_cudnn_rnn_lstm_training_reserve_v1 layout;
  if (!reserve_space_size ||
      nvk_cudnn_rnn_lstm_training_reserve_layout(
          max_sequence_length, batch_size, input_size, hidden_size,
          &layout) != 0)
    return -1;
  *reserve_space_size = (size_t)layout.total_bytes;
  return 0;
}

int nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
    const float *x, const float *weight_space,
    const int32_t *sequence_lengths, const float *hx, const float *cx,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, float padding_fill, float *y,
    float *hy, float *cy, void *reserve_space, size_t reserve_space_size) {
  if (!x || !weight_space || !y || !reserve_space || !max_sequence_length ||
      !batch_size || !input_size || !hidden_size || layout != 0 ||
      !lengths_valid(sequence_lengths, batch_size, max_sequence_length))
    return -1;

  nvk_cudnn_rnn_lstm_training_reserve_v1 reserve_layout;
  if (nvk_cudnn_rnn_lstm_training_reserve_layout(
          max_sequence_length, batch_size, input_size, hidden_size,
          &reserve_layout) != 0 ||
      reserve_space_size < reserve_layout.total_bytes)
    return -1;
  memcpy(reserve_space, &reserve_layout, sizeof(reserve_layout));
  float *const gate_values = (float *)((unsigned char *)reserve_space +
                                       reserve_layout.gate_values_offset);
  float *const cell_values = (float *)((unsigned char *)reserve_space +
                                       reserve_layout.cell_values_offset);
  float *const gate_deltas = (float *)((unsigned char *)reserve_space +
                                       reserve_layout.gate_deltas_offset);

  const size_t state_count = (size_t)batch_size * hidden_size;
  const size_t gate_count = state_count * 4u;
  const size_t input_matrix_count = (size_t)4u * hidden_size * input_size;
  const size_t recurrent_matrix_count = (size_t)4u * hidden_size * hidden_size;
  const float *const weight_ih = weight_space;
  const float *const weight_hh = weight_space + input_matrix_count;
  const float *const bias_ih = weight_hh + recurrent_matrix_count;
  const float *const bias_hh = bias_ih + (size_t)4u * hidden_size;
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
  if (hy)
    memset(hy, 0, state_count * sizeof(float));
  if (cy)
    memset(cy, 0, state_count * sizeof(float));

  for (size_t index = 0; index < state_count; ++index) {
    state_h[index] = hx ? hx[index] : 0.0f;
    state_c[index] = cx ? cx[index] : 0.0f;
    if (hy)
      hy[index] = state_h[index];
    if (cy)
      cy[index] = state_c[index];
  }
  memset(gate_values, 0, gate_count * max_sequence_length * sizeof(float));
  memset(gate_deltas, 0, gate_count * max_sequence_length * sizeof(float));

  for (uint32_t time = 0; time < max_sequence_length; ++time) {
    for (uint32_t batch = 0; batch < batch_size; ++batch) {
      const int32_t length = sequence_lengths
                                 ? sequence_lengths[batch]
                                 : (int32_t)max_sequence_length;
      const size_t state_base = (size_t)batch * hidden_size;
      const size_t output_base =
          ((size_t)time * batch_size + batch) * hidden_size;
      const size_t input_base =
          ((size_t)time * batch_size + batch) * input_size;
      if ((int32_t)time >= length) {
        for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
          const size_t state_index = state_base + hidden;
          const size_t cell_index =
              (size_t)time * state_count + state_index;
          cell_values[cell_index] = state_c[state_index];
          next_h[state_index] = state_h[state_index];
          next_c[state_index] = state_c[state_index];
          y[output_base + hidden] = padding_fill;
        }
        continue;
      }
      for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
        float gate_i = bias_ih[hidden] + bias_hh[hidden];
        float gate_f = bias_ih[hidden_size + hidden] +
                       bias_hh[hidden_size + hidden];
        float gate_g = bias_ih[2u * hidden_size + hidden] +
                       bias_hh[2u * hidden_size + hidden];
        float gate_o = bias_ih[3u * hidden_size + hidden] +
                       bias_hh[3u * hidden_size + hidden];
        for (uint32_t feature = 0; feature < input_size; ++feature) {
          const float value = x[input_base + feature];
          gate_i += value * weight_ih[(size_t)hidden * input_size + feature];
          gate_f += value * weight_ih[(size_t)(hidden_size + hidden) *
                                      input_size + feature];
          gate_g += value * weight_ih[(size_t)(2u * hidden_size + hidden) *
                                      input_size + feature];
          gate_o += value * weight_ih[(size_t)(3u * hidden_size + hidden) *
                                      input_size + feature];
        }
        for (uint32_t feature = 0; feature < hidden_size; ++feature) {
          const float value = state_h[state_base + feature];
          gate_i += value * weight_hh[(size_t)hidden * hidden_size + feature];
          gate_f += value * weight_hh[(size_t)(hidden_size + hidden) *
                                      hidden_size + feature];
          gate_g += value * weight_hh[(size_t)(2u * hidden_size + hidden) *
                                      hidden_size + feature];
          gate_o += value * weight_hh[(size_t)(3u * hidden_size + hidden) *
                                      hidden_size + feature];
        }

        const float input_gate = sigmoid_f32(gate_i);
        const float forget_gate = sigmoid_f32(gate_f);
        const float candidate = tanhf(gate_g);
        const float output_gate = sigmoid_f32(gate_o);
        const float cell = forget_gate * state_c[state_base + hidden] +
                           input_gate * candidate;
        const float hidden_value = output_gate * tanhf(cell);
        const size_t gate_base =
            ((size_t)time * batch_size + batch) * 4u * hidden_size + hidden;
        gate_values[gate_base] = input_gate;
        gate_values[gate_base + hidden_size] = forget_gate;
        gate_values[gate_base + (size_t)hidden_size * 2u] = candidate;
        gate_values[gate_base + (size_t)hidden_size * 3u] = output_gate;
        cell_values[(size_t)time * state_count + state_base + hidden] = cell;
        next_h[state_base + hidden] = hidden_value;
        next_c[state_base + hidden] = cell;
        y[output_base + hidden] = hidden_value;
        if ((int32_t)time + 1 == length) {
          if (hy)
            hy[state_base + hidden] = hidden_value;
          if (cy)
            cy[state_base + hidden] = cell;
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

int nvk_cudnn_rnn_lstm_backward_data_f32_cpu_oracle(
    const float *dy, const float *dhy, const float *dcy, const float *cx,
    const float *weight_space, const int32_t *sequence_lengths,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t layout, void *reserve_space,
    size_t reserve_space_size, float *dx, float *dhx, float *dcx) {
  if (!weight_space || !reserve_space || !dx || !max_sequence_length ||
      !batch_size || !input_size || !hidden_size || layout != 0 ||
      !lengths_valid(sequence_lengths, batch_size, max_sequence_length))
    return -1;
  nvk_cudnn_rnn_lstm_training_reserve_v1 *const header =
      (nvk_cudnn_rnn_lstm_training_reserve_v1 *)reserve_space;
  if (!reserve_matches(
          header, max_sequence_length, batch_size, input_size, hidden_size,
          reserve_space_size, NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_FORWARD_READY))
    return -2;

  const size_t state_count = (size_t)batch_size * hidden_size;
  const size_t input_count =
      (size_t)max_sequence_length * batch_size * input_size;
  const size_t gate_time_count = state_count * 4u;
  const size_t input_matrix_count = (size_t)4u * hidden_size * input_size;
  const float *const weight_hh = weight_space + input_matrix_count;
  const float *const gate_values = (const float *)(
      (const unsigned char *)reserve_space + header->gate_values_offset);
  const float *const cell_values = (const float *)(
      (const unsigned char *)reserve_space + header->cell_values_offset);
  float *const gate_deltas = (float *)((unsigned char *)reserve_space +
                                       header->gate_deltas_offset);
  memset(dx, 0, input_count * sizeof(float));
  memset(gate_deltas, 0,
         gate_time_count * max_sequence_length * sizeof(float));

  float *dh_current = (float *)calloc(state_count, sizeof(float));
  float *dc_current = (float *)calloc(state_count, sizeof(float));
  float *dh_previous = (float *)calloc(state_count, sizeof(float));
  float *dc_previous = (float *)calloc(state_count, sizeof(float));
  if (!dh_current || !dc_current || !dh_previous || !dc_previous) {
    free(dh_current);
    free(dc_current);
    free(dh_previous);
    free(dc_previous);
    return -1;
  }
  for (size_t index = 0; index < state_count; ++index) {
    dh_current[index] = dhy ? dhy[index] : 0.0f;
    dc_current[index] = dcy ? dcy[index] : 0.0f;
  }

  for (uint32_t reverse = max_sequence_length; reverse > 0; --reverse) {
    const uint32_t time = reverse - 1u;
    for (uint32_t batch = 0; batch < batch_size; ++batch) {
      const int32_t length = sequence_lengths
                                 ? sequence_lengths[batch]
                                 : (int32_t)max_sequence_length;
      const size_t batch_base = (size_t)batch * hidden_size;
      const size_t time_state_base = (size_t)time * state_count + batch_base;
      const size_t time_gate_base = (size_t)time * gate_time_count +
                                    (size_t)batch * hidden_size * 4u;
      for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
        const size_t state_index = batch_base + hidden;
        if ((int32_t)time >= length) {
          dc_previous[state_index] = dc_current[state_index];
          continue;
        }
        const float input_gate = gate_values[time_gate_base + hidden];
        const float forget_gate =
            gate_values[time_gate_base + hidden_size + hidden];
        const float candidate =
            gate_values[time_gate_base + (size_t)hidden_size * 2u + hidden];
        const float output_gate =
            gate_values[time_gate_base + (size_t)hidden_size * 3u + hidden];
        const float cell = cell_values[time_state_base + hidden];
        const float previous_cell =
            time ? cell_values[time_state_base - state_count + hidden]
                 : (cx ? cx[state_index] : 0.0f);
        const size_t output_index = (size_t)time * state_count + state_index;
        const float dh = dh_current[state_index] + (dy ? dy[output_index] : 0.0f);
        const float tanh_cell = tanhf(cell);
        const float dc = dc_current[state_index] +
                         dh * output_gate * (1.0f - tanh_cell * tanh_cell);
        const float delta_i =
            dc * candidate * input_gate * (1.0f - input_gate);
        const float delta_f =
            dc * previous_cell * forget_gate * (1.0f - forget_gate);
        const float delta_g = dc * input_gate * (1.0f - candidate * candidate);
        const float delta_o =
            dh * tanh_cell * output_gate * (1.0f - output_gate);
        gate_deltas[time_gate_base + hidden] = delta_i;
        gate_deltas[time_gate_base + hidden_size + hidden] = delta_f;
        gate_deltas[time_gate_base + (size_t)hidden_size * 2u + hidden] = delta_g;
        gate_deltas[time_gate_base + (size_t)hidden_size * 3u + hidden] = delta_o;
        dc_previous[state_index] = dc * forget_gate;
      }
    }

    for (uint32_t batch = 0; batch < batch_size; ++batch) {
      const int32_t length = sequence_lengths
                                 ? sequence_lengths[batch]
                                 : (int32_t)max_sequence_length;
      const size_t batch_base = (size_t)batch * hidden_size;
      const size_t time_gate_base = (size_t)time * gate_time_count +
                                    (size_t)batch * hidden_size * 4u;
      if ((int32_t)time >= length) {
        for (uint32_t previous_hidden = 0; previous_hidden < hidden_size;
             ++previous_hidden)
          dh_previous[batch_base + previous_hidden] =
              dh_current[batch_base + previous_hidden];
        continue;
      }
      for (uint32_t previous_hidden = 0; previous_hidden < hidden_size;
           ++previous_hidden) {
        float gradient = 0.0f;
        for (uint32_t gate = 0; gate < 4u; ++gate) {
          for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
            const float delta =
                gate_deltas[time_gate_base + (size_t)gate * hidden_size +
                            hidden];
            const float weight =
                weight_hh[(size_t)gate * hidden_size * hidden_size +
                          (size_t)hidden * hidden_size + previous_hidden];
            gradient += delta * weight;
          }
        }
        dh_previous[batch_base + previous_hidden] = gradient;
      }
    }

    float *swap = dh_current;
    dh_current = dh_previous;
    dh_previous = swap;
    swap = dc_current;
    dc_current = dc_previous;
    dc_previous = swap;
  }

  const float *const weight_ih = weight_space;
  for (uint32_t time = 0; time < max_sequence_length; ++time) {
    for (uint32_t batch = 0; batch < batch_size; ++batch) {
      const int32_t length = sequence_lengths
                                 ? sequence_lengths[batch]
                                 : (int32_t)max_sequence_length;
      if ((int32_t)time >= length)
        continue;
      const size_t time_gate_base = (size_t)time * gate_time_count +
                                    (size_t)batch * hidden_size * 4u;
      for (uint32_t feature = 0; feature < input_size; ++feature) {
        float gradient = 0.0f;
        for (uint32_t gate = 0; gate < 4u; ++gate) {
          for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
            const float delta =
                gate_deltas[time_gate_base + (size_t)gate * hidden_size +
                            hidden];
            gradient += delta *
                        weight_ih[((size_t)gate * hidden_size + hidden) *
                                      input_size +
                                  feature];
          }
        }
        dx[((size_t)time * batch_size + batch) * input_size + feature] =
            gradient;
      }
    }
  }
  if (dhx)
    memcpy(dhx, dh_current, state_count * sizeof(float));
  if (dcx)
    memcpy(dcx, dc_current, state_count * sizeof(float));

  const uint32_t format = header->format_flags;
  header->format_flags =
      (format & ~NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_MASK) |
      (NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_BACKWARD_DATA_READY
       << NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_SHIFT);
  free(dh_current);
  free(dc_current);
  free(dh_previous);
  free(dc_previous);
  return 0;
}

int nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
    const float *x, const float *y, const float *hx,
    const int32_t *sequence_lengths, uint32_t max_sequence_length,
    uint32_t batch_size, uint32_t input_size, uint32_t hidden_size,
    uint32_t hx_batch_stride, uint32_t hx_hidden_stride, uint32_t layout,
    const void *reserve_space, size_t reserve_space_size, uint32_t mode,
    float *dweight_space) {
  if (!x || !y || !reserve_space || !dweight_space || !max_sequence_length ||
      !batch_size || !input_size || !hidden_size || layout != 0 ||
      (mode != NVK_CUDNN_RNN_LSTM_WGRAD_ADD &&
       mode != NVK_CUDNN_RNN_LSTM_WGRAD_SET) ||
      (hx && (!hx_batch_stride || !hx_hidden_stride)) ||
      !lengths_valid(sequence_lengths, batch_size, max_sequence_length))
    return -1;
  const nvk_cudnn_rnn_lstm_training_reserve_v1 *const header =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)reserve_space;
  if (!reserve_matches(header, max_sequence_length, batch_size, input_size,
                       hidden_size, reserve_space_size,
                       NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_BACKWARD_DATA_READY))
    return -2;

  const size_t state_count = (size_t)batch_size * hidden_size;
  const size_t gate_time_count = state_count * 4u;
  const size_t input_matrix_count = (size_t)4u * hidden_size * input_size;
  const size_t recurrent_matrix_count = (size_t)4u * hidden_size * hidden_size;
  const size_t bias_count = (size_t)8u * hidden_size;
  const size_t weight_count = input_matrix_count + recurrent_matrix_count +
                              bias_count;
  const float *const gate_deltas = (const float *)(
      (const unsigned char *)reserve_space + header->gate_deltas_offset);
  const size_t bias_offset = input_matrix_count + recurrent_matrix_count;

  for (uint32_t gate = 0; gate < 4u; ++gate) {
    for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
      for (uint32_t feature = 0; feature < input_size; ++feature) {
        float gradient = 0.0f;
        for (uint32_t time = 0; time < max_sequence_length; ++time) {
          for (uint32_t batch = 0; batch < batch_size; ++batch) {
            const int32_t length = sequence_lengths
                                       ? sequence_lengths[batch]
                                       : (int32_t)max_sequence_length;
            if ((int32_t)time >= length)
              continue;
            const size_t delta_index =
                (size_t)time * gate_time_count +
                (size_t)batch * hidden_size * 4u +
                (size_t)gate * hidden_size + hidden;
            const size_t x_index =
                ((size_t)time * batch_size + batch) * input_size + feature;
            gradient += gate_deltas[delta_index] * x[x_index];
          }
        }
        const size_t index =
            ((size_t)gate * hidden_size + hidden) * input_size + feature;
        if (mode == NVK_CUDNN_RNN_LSTM_WGRAD_ADD)
          gradient += dweight_space[index];
        dweight_space[index] = gradient;
      }

      for (uint32_t feature = 0; feature < hidden_size; ++feature) {
        float gradient = 0.0f;
        for (uint32_t time = 0; time < max_sequence_length; ++time) {
          for (uint32_t batch = 0; batch < batch_size; ++batch) {
            const int32_t length = sequence_lengths
                                       ? sequence_lengths[batch]
                                       : (int32_t)max_sequence_length;
            if ((int32_t)time >= length)
              continue;
            const size_t delta_index =
                (size_t)time * gate_time_count +
                (size_t)batch * hidden_size * 4u +
                (size_t)gate * hidden_size + hidden;
            float previous_hidden = 0.0f;
            if (time == 0u) {
              if (hx)
                previous_hidden =
                    hx[(size_t)batch * hx_batch_stride +
                       (size_t)feature * hx_hidden_stride];
            } else {
              previous_hidden =
                  y[((size_t)(time - 1u) * batch_size + batch) * hidden_size +
                    feature];
            }
            gradient += gate_deltas[delta_index] * previous_hidden;
          }
        }
        const size_t index = input_matrix_count +
                             (size_t)gate * hidden_size * hidden_size +
                             (size_t)hidden * hidden_size + feature;
        if (mode == NVK_CUDNN_RNN_LSTM_WGRAD_ADD)
          gradient += dweight_space[index];
        dweight_space[index] = gradient;
      }

      float bias_gradient = 0.0f;
      for (uint32_t time = 0; time < max_sequence_length; ++time) {
        for (uint32_t batch = 0; batch < batch_size; ++batch) {
          const int32_t length = sequence_lengths
                                     ? sequence_lengths[batch]
                                     : (int32_t)max_sequence_length;
          if ((int32_t)time >= length)
            continue;
          const size_t delta_index =
              (size_t)time * gate_time_count +
              (size_t)batch * hidden_size * 4u +
              (size_t)gate * hidden_size + hidden;
          bias_gradient += gate_deltas[delta_index];
        }
      }
      const size_t bias_ih_index = bias_offset +
                                   (size_t)gate * hidden_size + hidden;
      const size_t bias_hh_index = bias_offset + (size_t)4u * hidden_size +
                                   (size_t)gate * hidden_size + hidden;
      if (mode == NVK_CUDNN_RNN_LSTM_WGRAD_ADD) {
        dweight_space[bias_ih_index] += bias_gradient;
        dweight_space[bias_hh_index] += bias_gradient;
      } else {
        dweight_space[bias_ih_index] = bias_gradient;
        dweight_space[bias_hh_index] = bias_gradient;
      }
    }
  }
  (void)weight_count;
  return 0;
}
