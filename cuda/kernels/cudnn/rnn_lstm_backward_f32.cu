#include "rnn_lstm_backward_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE float rnn_lstm_bwd_tanh_f32(float x) {
  if (x > 10.0f)
    return 1.0f;
  if (x < -10.0f)
    return -1.0f;
  const float absolute_x = x < 0.0f ? -x : x;
  const float e = nvk_gemm_exp(-2.0f * absolute_x);
  const float magnitude = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -magnitude : magnitude;
}

NVK_DEVICE_INLINE int rnn_lstm_bwd_header_matches(
    const nvk_cudnn_rnn_lstm_training_reserve_v1 *header,
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, uint32_t phase) {
  const uint32_t layout =
      header->format_flags & NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_LAYOUT_MASK;
  const uint32_t gate_order =
      (header->format_flags & NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_MASK) >>
      NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_SHIFT;
  return header->magic == NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_MAGIC &&
         header->version == NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_VERSION &&
         header->max_sequence_length == max_sequence_length &&
         header->batch_size == batch_size && header->input_size == input_size &&
         header->hidden_size == hidden_size &&
         layout == NVK_CUDNN_RNN_LSTM_TRAINING_LAYOUT_SEQ_MAJOR_UNPACKED &&
         gate_order == NVK_CUDNN_RNN_LSTM_TRAINING_GATE_ORDER_IFGO &&
         ((header->format_flags &
           NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_MASK) >>
          NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_SHIFT) == phase;
}

NVK_DEVICE_INLINE int32_t rnn_lstm_bwd_sequence_length(uint64_t lengths,
                                                       uint32_t batch,
                                                       uint32_t max_length) {
  return lengths ? ((const int32_t *)(uintptr_t)lengths)[batch]
                 : (int32_t)max_length;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_backward_init_f32_v1(
    const nvk_cudnn_rnn_lstm_backward_init_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t count = (uint64_t)p.batch_size * p.hidden_size;
  if (index >= count)
    return;

  const uint32_t batch = (uint32_t)(index / p.hidden_size);
  const uint32_t hidden = (uint32_t)(index % p.hidden_size);
  const uint64_t source_index =
      (uint64_t)batch * p.dhy_batch_stride +
      (uint64_t)hidden * p.dhy_hidden_stride;
  ((float *)(uintptr_t)p.dh_initial)[index] =
      p.dhy ? ((const float *)(uintptr_t)p.dhy)[source_index] : 0.0f;
  ((float *)(uintptr_t)p.dc_initial)[index] =
      p.dcy ? ((const float *)(uintptr_t)p.dcy)[
                 (uint64_t)batch * p.dcy_batch_stride +
                 (uint64_t)hidden * p.dcy_hidden_stride]
            : 0.0f;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_backward_gate_f32_v1(
    const nvk_cudnn_rnn_lstm_backward_gate_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t state_count = (uint64_t)p.batch_size * p.hidden_size;
  if (index >= state_count)
    return;

  const nvk_cudnn_rnn_lstm_training_reserve_v1 *header =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  if (!rnn_lstm_bwd_header_matches(
          header, p.max_sequence_length, p.batch_size, p.input_size,
          p.hidden_size, NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_FORWARD_READY))
    return;

  const uint32_t batch = (uint32_t)(index / p.hidden_size);
  const uint32_t hidden = (uint32_t)(index % p.hidden_size);
  const int32_t sequence_length = rnn_lstm_bwd_sequence_length(
      p.device_sequence_lengths, batch, p.max_sequence_length);
  float *const gate_values = (float *)(uintptr_t)(
      (uintptr_t)p.reserve_space + (uintptr_t)header->gate_values_offset);
  const float *const cell_values = (const float *)(uintptr_t)(
      (uintptr_t)p.reserve_space + (uintptr_t)header->cell_values_offset);
  float *const gate_deltas = (float *)(uintptr_t)(
      (uintptr_t)p.reserve_space + (uintptr_t)header->gate_deltas_offset);
  const uint64_t state_stride = (uint64_t)p.batch_size * p.hidden_size;
  const uint64_t gate_time_stride = state_stride * 4u;
  const uint64_t state_time_base = (uint64_t)p.time * state_stride;
  const uint64_t gate_time_base = (uint64_t)p.time * gate_time_stride;
  const uint64_t cell_index = state_time_base + index;
  const uint64_t previous_cell_index =
      p.time ? cell_index - state_stride
             : (p.cx ? (uint64_t)batch * p.cx_batch_stride +
                           (uint64_t)hidden * p.cx_hidden_stride
                     : 0u);
  const uint64_t gate_index =
      gate_time_base + (uint64_t)batch * p.hidden_size * 4u + hidden;
  float *const dc_previous = (float *)(uintptr_t)p.dc_previous;
  const float *const dc_carry = (const float *)(uintptr_t)p.dc_carry;
  const float *const dh_carry = (const float *)(uintptr_t)p.dh_carry;

  if ((int32_t)p.time >= sequence_length) {
    gate_deltas[gate_index] = 0.0f;
    gate_deltas[gate_index + p.hidden_size] = 0.0f;
    gate_deltas[gate_index + (uint64_t)p.hidden_size * 2u] = 0.0f;
    gate_deltas[gate_index + (uint64_t)p.hidden_size * 3u] = 0.0f;
    dc_previous[index] = dc_carry[index];
    return;
  }

  const float input_gate = gate_values[gate_index];
  const float forget_gate = gate_values[gate_index + p.hidden_size];
  const float candidate = gate_values[gate_index + (uint64_t)p.hidden_size * 2u];
  const float output_gate = gate_values[gate_index + (uint64_t)p.hidden_size * 3u];
  const float cell = cell_values[cell_index];
  const float previous_cell = p.time
                                  ? cell_values[previous_cell_index]
                                  : (p.cx ? ((const float *)(uintptr_t)p.cx)
                                                    [previous_cell_index]
                                          : 0.0f);
  const uint64_t output_index =
      ((uint64_t)p.time * p.batch_size + batch) * p.hidden_size + hidden;
  const float dh = dh_carry[index] +
                   (p.dy ? ((const float *)(uintptr_t)p.dy)[output_index]
                         : 0.0f);
  const float tanh_cell = rnn_lstm_bwd_tanh_f32(cell);
  const float dc = dc_carry[index] +
                   dh * output_gate * (1.0f - tanh_cell * tanh_cell);
  const float di = dc * candidate * input_gate * (1.0f - input_gate);
  const float df = dc * previous_cell * forget_gate * (1.0f - forget_gate);
  const float dg = dc * input_gate * (1.0f - candidate * candidate);
  const float dout = dh * tanh_cell * output_gate * (1.0f - output_gate);
  gate_deltas[gate_index] = di;
  gate_deltas[gate_index + p.hidden_size] = df;
  gate_deltas[gate_index + (uint64_t)p.hidden_size * 2u] = dg;
  gate_deltas[gate_index + (uint64_t)p.hidden_size * 3u] = dout;
  dc_previous[index] = dc * forget_gate;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_backward_recurrent_f32_v1(
    const nvk_cudnn_rnn_lstm_backward_recurrent_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t state_count = (uint64_t)p.batch_size * p.hidden_size;
  if (index >= state_count)
    return;

  const nvk_cudnn_rnn_lstm_training_reserve_v1 *header =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  if (!rnn_lstm_bwd_header_matches(
          header, p.max_sequence_length, p.batch_size, p.input_size,
          p.hidden_size, NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_FORWARD_READY))
    return;

  const uint32_t batch = (uint32_t)(index / p.hidden_size);
  const uint32_t previous_hidden = (uint32_t)(index % p.hidden_size);
  const int32_t sequence_length = rnn_lstm_bwd_sequence_length(
      p.device_sequence_lengths, batch, p.max_sequence_length);
  float *const dh_previous = (float *)(uintptr_t)p.dh_previous;
  const float *const dh_carry = (const float *)(uintptr_t)p.dh_carry;
  if ((int32_t)p.time >= sequence_length) {
    dh_previous[index] = dh_carry[index];
    return;
  }

  const float *const gate_deltas = (const float *)(uintptr_t)(
      (uintptr_t)p.reserve_space + (uintptr_t)header->gate_deltas_offset);
  const float *const weight_space = (const float *)(uintptr_t)p.weight_space;
  const uint64_t sequence_state_stride =
      (uint64_t)p.batch_size * p.hidden_size;
  const uint64_t delta_time_base = (uint64_t)p.time * sequence_state_stride * 4u;
  const uint64_t input_matrix_elements =
      (uint64_t)4u * p.hidden_size * p.input_size;
  const float *const weight_hh = weight_space + input_matrix_elements;
  float gradient = 0.0f;
  for (uint32_t gate = 0; gate < 4u; ++gate) {
    for (uint32_t hidden = 0; hidden < p.hidden_size; ++hidden) {
      const uint64_t delta_index =
          delta_time_base + (uint64_t)batch * p.hidden_size * 4u +
          (uint64_t)gate * p.hidden_size + hidden;
      const uint64_t weight_index =
          (uint64_t)gate * p.hidden_size * p.hidden_size +
          (uint64_t)hidden * p.hidden_size + previous_hidden;
      gradient += gate_deltas[delta_index] *
                  weight_hh[weight_index];
    }
  }
  dh_previous[index] = gradient;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_backward_input_f32_v1(
    const nvk_cudnn_rnn_lstm_backward_input_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t feature_count = (uint64_t)p.batch_size * p.input_size;
  if (index >= feature_count)
    return;

  const uint32_t batch = (uint32_t)(index / p.input_size);
  const uint32_t feature = (uint32_t)(index % p.input_size);
  const int32_t sequence_length = rnn_lstm_bwd_sequence_length(
      p.device_sequence_lengths, batch, p.max_sequence_length);
  const nvk_cudnn_rnn_lstm_training_reserve_v1 *header =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  if (!rnn_lstm_bwd_header_matches(
          header, p.max_sequence_length, p.batch_size, p.input_size,
          p.hidden_size, NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_FORWARD_READY))
    return;
  float *const dx = (float *)(uintptr_t)p.dx;
  const uint64_t dx_index =
      ((uint64_t)p.time * p.batch_size + batch) * p.input_size + feature;
  if ((int32_t)p.time >= sequence_length) {
    dx[dx_index] = 0.0f;
    return;
  }

  const float *const gate_deltas = (const float *)(uintptr_t)(
      (uintptr_t)p.reserve_space + (uintptr_t)header->gate_deltas_offset);
  const float *const weight_space = (const float *)(uintptr_t)p.weight_space;
  const uint64_t sequence_state_stride =
      (uint64_t)p.batch_size * p.hidden_size;
  const uint64_t delta_time_base = (uint64_t)p.time * sequence_state_stride * 4u;
  const uint64_t input_matrix_elements =
      (uint64_t)4u * p.hidden_size * p.input_size;
  float gradient = 0.0f;
  for (uint32_t gate = 0; gate < 4u; ++gate) {
    for (uint32_t hidden = 0; hidden < p.hidden_size; ++hidden) {
      const uint64_t delta_index =
          delta_time_base + (uint64_t)batch * p.hidden_size * 4u +
          (uint64_t)gate * p.hidden_size + hidden;
      const uint64_t weight_index =
          ((uint64_t)gate * p.hidden_size + hidden) * p.input_size + feature;
      gradient += gate_deltas[delta_index] * weight_space[weight_index];
    }
  }
  dx[dx_index] = gradient;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_backward_finish_f32_v1(
    const nvk_cudnn_rnn_lstm_backward_finish_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t state_count = (uint64_t)p.batch_size * p.hidden_size;
  if (index >= state_count)
    return;

  const uint32_t batch = (uint32_t)(index / p.hidden_size);
  const uint32_t hidden = (uint32_t)(index % p.hidden_size);
  if (p.dhx)
    ((float *)(uintptr_t)p.dhx)[(uint64_t)batch * p.dhx_batch_stride +
                                (uint64_t)hidden * p.dhx_hidden_stride] =
        ((const float *)(uintptr_t)p.dh_final)[index];
  if (p.dcx)
    ((float *)(uintptr_t)p.dcx)[(uint64_t)batch * p.dcx_batch_stride +
                                (uint64_t)hidden * p.dcx_hidden_stride] =
        ((const float *)(uintptr_t)p.dc_final)[index];

  if (index == 0u) {
    nvk_cudnn_rnn_lstm_training_reserve_v1 *header =
        (nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)p.reserve_space;
    const uint32_t format = header->format_flags;
    header->format_flags =
        (format & ~NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_MASK) |
        (NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_BACKWARD_DATA_READY
         << NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_SHIFT);
  }
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_backward_wgrad_f32_v1(
    const nvk_cudnn_rnn_lstm_backward_wgrad_f32_params p) {
  const uint64_t weight_index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                                (uint64_t)threadIdx.x;
  if (weight_index >= p.weight_element_count ||
      (p.mode != NVK_CUDNN_RNN_LSTM_WGRAD_ADD &&
       p.mode != NVK_CUDNN_RNN_LSTM_WGRAD_SET))
    return;

  const nvk_cudnn_rnn_lstm_training_reserve_v1 *header =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  if (!rnn_lstm_bwd_header_matches(
          header, p.max_sequence_length, p.batch_size, p.input_size,
          p.hidden_size,
          NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_BACKWARD_DATA_READY))
    return;

  const uint64_t input_matrix_elements =
      (uint64_t)4u * p.hidden_size * p.input_size;
  const uint64_t recurrent_matrix_elements =
      (uint64_t)4u * p.hidden_size * p.hidden_size;
  const uint64_t bias_element_count = (uint64_t)8u * p.hidden_size;
  const uint64_t bias_offset = input_matrix_elements + recurrent_matrix_elements;
  const uint64_t total_elements = bias_offset + bias_element_count;
  if (weight_index >= total_elements)
    return;

  const float *const gate_deltas = (const float *)(uintptr_t)(
      (uintptr_t)p.reserve_space + (uintptr_t)header->gate_deltas_offset);
  const float *const x = (const float *)(uintptr_t)p.x;
  const float *const y = (const float *)(uintptr_t)p.y;
  const float *const hx = (const float *)(uintptr_t)p.hx;
  float *const dweight = (float *)(uintptr_t)p.dweight_space;
  const uint64_t state_stride = (uint64_t)p.batch_size * p.hidden_size;
  const uint64_t gate_stride = state_stride * 4u;
  const uint64_t input_gate_elements =
      (uint64_t)p.hidden_size * p.input_size;
  const uint64_t recurrent_gate_elements =
      (uint64_t)p.hidden_size * p.hidden_size;
  float gradient = 0.0f;

  if (weight_index < input_matrix_elements) {
    const uint32_t gate = (uint32_t)(weight_index / input_gate_elements);
    const uint64_t within_gate = weight_index % input_gate_elements;
    const uint32_t hidden = (uint32_t)(within_gate / p.input_size);
    const uint32_t feature = (uint32_t)(within_gate % p.input_size);
    for (uint32_t time = 0; time < p.max_sequence_length; ++time) {
      for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
        if ((int32_t)time >= rnn_lstm_bwd_sequence_length(
                                 p.device_sequence_lengths, batch,
                                 p.max_sequence_length))
          continue;
        const uint64_t delta_index =
            (uint64_t)time * gate_stride +
            (uint64_t)batch * p.hidden_size * 4u +
            (uint64_t)gate * p.hidden_size + hidden;
        const uint64_t x_index =
            ((uint64_t)time * p.batch_size + batch) * p.input_size + feature;
        gradient += gate_deltas[delta_index] * x[x_index];
      }
    }
  } else if (weight_index < input_matrix_elements +
                                 recurrent_matrix_elements) {
    const uint64_t recurrent_index =
        weight_index - input_matrix_elements;
    const uint32_t gate =
        (uint32_t)(recurrent_index / recurrent_gate_elements);
    const uint64_t within_gate = recurrent_index % recurrent_gate_elements;
    const uint32_t hidden = (uint32_t)(within_gate / p.hidden_size);
    const uint32_t feature = (uint32_t)(within_gate % p.hidden_size);
    for (uint32_t time = 0; time < p.max_sequence_length; ++time) {
      for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
        if ((int32_t)time >= rnn_lstm_bwd_sequence_length(
                                 p.device_sequence_lengths, batch,
                                 p.max_sequence_length))
          continue;
        const uint64_t delta_index =
            (uint64_t)time * gate_stride +
            (uint64_t)batch * p.hidden_size * 4u +
            (uint64_t)gate * p.hidden_size + hidden;
        const uint64_t previous_index =
            time == 0u
                ? (uint64_t)batch * p.hx_batch_stride +
                      (uint64_t)feature * p.hx_hidden_stride
                : ((uint64_t)(time - 1u) * p.batch_size + batch) *
                      p.hidden_size +
                      feature;
        const float previous_hidden =
            time == 0u ? (hx ? hx[previous_index] : 0.0f)
                       : y[previous_index];
        gradient += gate_deltas[delta_index] * previous_hidden;
      }
    }
  } else {
    const uint64_t bias_index = weight_index - bias_offset;
    const uint64_t bias_group_index = bias_index % ((uint64_t)4u * p.hidden_size);
    const uint32_t gate =
        (uint32_t)(bias_group_index / p.hidden_size);
    const uint32_t hidden =
        (uint32_t)(bias_group_index % p.hidden_size);
    for (uint32_t time = 0; time < p.max_sequence_length; ++time) {
      for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
        if ((int32_t)time >= rnn_lstm_bwd_sequence_length(
                                 p.device_sequence_lengths, batch,
                                 p.max_sequence_length))
          continue;
        const uint64_t delta_index =
            (uint64_t)time * gate_stride +
            (uint64_t)batch * p.hidden_size * 4u +
            (uint64_t)gate * p.hidden_size + hidden;
        gradient += gate_deltas[delta_index];
      }
    }
  }

  if (p.mode == NVK_CUDNN_RNN_LSTM_WGRAD_ADD)
    gradient += dweight[weight_index];
  dweight[weight_index] = gradient;
}
