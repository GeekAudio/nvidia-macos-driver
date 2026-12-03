#include "rnn_lstm_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE float rnn_sigmoid_f32(float x) {
  if (x >= 0.0f) {
    const float e = nvk_gemm_exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = nvk_gemm_exp(x);
  return e / (1.0f + e);
}

NVK_DEVICE_INLINE float rnn_tanh_f32(float x) {
  if (x > 10.0f)
    return 1.0f;
  if (x < -10.0f)
    return -1.0f;
  const float absolute_x = x < 0.0f ? -x : x;
  const float e = nvk_gemm_exp(-2.0f * absolute_x);
  const float magnitude = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -magnitude : magnitude;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_init_f32_v1(
    const nvk_cudnn_rnn_lstm_init_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t element_count = p.batch_size * p.hidden_size;
  if (index >= element_count)
    return;

  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  const uint64_t hx_index = (uint64_t)batch * p.hx_batch_stride +
                            (uint64_t)hidden * p.hx_hidden_stride;
  const uint64_t cx_index = (uint64_t)batch * p.cx_batch_stride +
                            (uint64_t)hidden * p.cx_hidden_stride;
  const uint64_t hy_index = (uint64_t)batch * p.hy_batch_stride +
                            (uint64_t)hidden * p.hy_hidden_stride;
  const uint64_t cy_index = (uint64_t)batch * p.cy_batch_stride +
                            (uint64_t)hidden * p.cy_hidden_stride;

  const float h = p.hx ? ((const float *)(uintptr_t)p.hx)[hx_index] : 0.0f;
  const float c = p.cx ? ((const float *)(uintptr_t)p.cx)[cx_index] : 0.0f;
  ((float *)(uintptr_t)p.cell_state)[index] = c;
  if (p.hy)
    ((float *)(uintptr_t)p.hy)[hy_index] = h;
  if (p.cy)
    ((float *)(uintptr_t)p.cy)[cy_index] = c;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_init_reserve_f32_v1(
    const nvk_cudnn_rnn_lstm_init_reserve_f32_params p) {
  if (threadIdx.x == 0)
    *(nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)p.reserve_space =
        p.layout;
}

NVK_DEVICE_INLINE void save_training_state(uint64_t reserve_address,
                                          uint64_t time_batch,
                                          uint32_t hidden_size, uint32_t hidden,
                                          float input, float forget,
                                          float candidate, float output,
                                          float cell) {
  if (!reserve_address)
    return;
  const nvk_cudnn_rnn_lstm_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)(uintptr_t)reserve_address;
  float *gates =
      (float *)(uintptr_t)(reserve_address + reserve->gate_values_offset);
  float *cells =
      (float *)(uintptr_t)(reserve_address + reserve->cell_values_offset);
  float *deltas =
      (float *)(uintptr_t)(reserve_address + reserve->gate_deltas_offset);
  const uint64_t gate = time_batch * 4u * hidden_size + hidden;
  gates[gate] = input;
  gates[gate + hidden_size] = forget;
  gates[gate + 2u * hidden_size] = candidate;
  gates[gate + 3u * hidden_size] = output;
  cells[time_batch * hidden_size + hidden] = cell;
  deltas[gate] = 0.0f;
  deltas[gate + hidden_size] = 0.0f;
  deltas[gate + 2u * hidden_size] = 0.0f;
  deltas[gate + 3u * hidden_size] = 0.0f;
}

extern "C" __global__ void nvk_cudnn_rnn_lstm_step_f32_v2(
    const nvk_cudnn_rnn_lstm_step_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t element_count = p.batch_size * p.hidden_size;
  if (index >= element_count)
    return;

  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  int32_t length = (int32_t)p.max_sequence_length;
  if (p.device_sequence_lengths) {
    const uint64_t address =
        p.device_sequence_lengths + (uint64_t)batch * sizeof(int32_t);
    // A conditional generic load can put its fallback value in local memory.
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(length) : "l"(address));
  }
  const uint64_t data_index =
      p.layout == 0
          ? ((uint64_t)p.time * p.batch_size + batch) * p.input_size
          : ((uint64_t)batch * p.max_sequence_length + p.time) * p.input_size;
  const uint64_t output_index =
      p.layout == 0
          ? ((uint64_t)p.time * p.batch_size + batch) * p.hidden_size
          : ((uint64_t)batch * p.max_sequence_length + p.time) * p.hidden_size;
  float *output = (float *)(uintptr_t)p.y;
  float *cell_state = (float *)(uintptr_t)p.cell_state;
  const uint64_t time_batch = (uint64_t)p.time * p.batch_size + batch;
  const float c_prev = cell_state[index];

  if ((int32_t)p.time >= length) {
    output[output_index + hidden] = p.padding_fill;
    save_training_state(p.training_reserve, time_batch, p.hidden_size, hidden,
                        0.0f, 0.0f, 0.0f, 0.0f, c_prev);
    return;
  }

  const float *input = (const float *)(uintptr_t)p.x;
  const float *weight_space = (const float *)(uintptr_t)p.weight_space;
  const float *h_initial = (const float *)(uintptr_t)p.hx;
  const uint64_t previous_output_index =
      p.layout == 0
          ? ((uint64_t)(p.time - 1u) * p.batch_size + batch) * p.hidden_size
          : ((uint64_t)batch * p.max_sequence_length + p.time - 1u) *
                p.hidden_size;
  const uint64_t input_matrix_elements =
      (uint64_t)4u * p.hidden_size * p.input_size;
  const uint64_t recurrent_matrix_elements =
      (uint64_t)4u * p.hidden_size * p.hidden_size;
  const float *weight_ih = weight_space;
  const float *weight_hh = weight_space + input_matrix_elements;
  const float *bias_ih = weight_hh + recurrent_matrix_elements;
  const float *bias_hh = bias_ih + (uint64_t)4u * p.hidden_size;

  float gates[4];
#pragma unroll
  for (uint32_t gate = 0; gate < 4u; ++gate) {
    float value = bias_ih[(uint64_t)gate * p.hidden_size + hidden] +
                  bias_hh[(uint64_t)gate * p.hidden_size + hidden];
    const uint64_t input_row =
        ((uint64_t)gate * p.hidden_size + hidden) * p.input_size;
    const uint64_t recurrent_row =
        ((uint64_t)gate * p.hidden_size + hidden) * p.hidden_size;
    for (uint32_t element = 0; element < p.input_size; ++element)
      value += input[data_index + element] * weight_ih[input_row + element];
    for (uint32_t element = 0; element < p.hidden_size; ++element) {
      const uint64_t initial_hidden_index =
          (uint64_t)batch * p.hx_batch_stride +
          (uint64_t)element * p.hx_hidden_stride;
      const float recurrent_value = p.time == 0
                                        ? (p.hx ? h_initial[initial_hidden_index]
                                                : 0.0f)
                                        : output[previous_output_index + element];
      value += recurrent_value * weight_hh[recurrent_row + element];
    }
    gates[gate] = value;
  }

  const float input_gate = rnn_sigmoid_f32(gates[0]);
  const float forget_gate = rnn_sigmoid_f32(gates[1]);
  const float candidate = rnn_tanh_f32(gates[2]);
  const float output_gate = rnn_sigmoid_f32(gates[3]);
  const float cell = forget_gate * c_prev + input_gate * candidate;
  const float hidden_value = output_gate * rnn_tanh_f32(cell);
  cell_state[index] = cell;
  output[output_index + hidden] = hidden_value;
  save_training_state(p.training_reserve, time_batch, p.hidden_size, hidden,
                      input_gate, forget_gate, candidate, output_gate, cell);

  if ((int32_t)p.time + 1 == length) {
    if (p.hy) {
      const uint64_t hy_index = (uint64_t)batch * p.hy_batch_stride +
                                (uint64_t)hidden * p.hy_hidden_stride;
      ((float *)(uintptr_t)p.hy)[hy_index] = hidden_value;
    }
    if (p.cy) {
      const uint64_t cy_index = (uint64_t)batch * p.cy_batch_stride +
                                (uint64_t)hidden * p.cy_hidden_stride;
      ((float *)(uintptr_t)p.cy)[cy_index] = cell;
    }
  }
}
