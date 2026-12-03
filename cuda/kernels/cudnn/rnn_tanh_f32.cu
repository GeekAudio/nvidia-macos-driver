#include "rnn_tanh_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE float rnn_tanh_f32(float value) {
  if (value > 10.0f)
    return 1.0f;
  if (value < -10.0f)
    return -1.0f;
  const float magnitude_input = value < 0.0f ? -value : value;
  const float e = nvk_gemm_exp(-2.0f * magnitude_input);
  const float magnitude = (1.0f - e) / (1.0f + e);
  return value < 0.0f ? -magnitude : magnitude;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_init_f32_v1(
    const nvk_cudnn_rnn_tanh_init_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t element_count = p.batch_size * p.hidden_size;
  if (index >= element_count)
    return;

  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  const uint64_t hx_index = (uint64_t)batch * p.hx_batch_stride +
                            (uint64_t)hidden * p.hx_hidden_stride;
  const uint64_t hy_index = (uint64_t)batch * p.hy_batch_stride +
                            (uint64_t)hidden * p.hy_hidden_stride;
  const float value = p.hx ? ((const float *)(uintptr_t)p.hx)[hx_index] : 0.0f;
  ((float *)(uintptr_t)p.initial_hidden)[index] = value;
  if (p.hy)
    ((float *)(uintptr_t)p.hy)[hy_index] = value;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_step_f32_v1(
    const nvk_cudnn_rnn_tanh_step_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t element_count = p.batch_size * p.hidden_size;
  if (index >= element_count)
    return;

  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  bool active;
  bool final_step;
  if (p.device_sequence_lengths) {
    const int32_t length =
        ((const int32_t *)(uintptr_t)p.device_sequence_lengths)[batch];
    active = (int32_t)p.time < length;
    final_step = (int32_t)p.time + 1 == length;
  } else {
    active = p.time < p.max_sequence_length;
    final_step = p.time + 1u == p.max_sequence_length;
  }
  const uint64_t output_index =
      ((uint64_t)p.time * p.batch_size + batch) * p.hidden_size + hidden;
  float *output = (float *)(uintptr_t)p.y;
  if (!active) {
    output[output_index] = p.padding_fill;
    return;
  }

  const float *input = (const float *)(uintptr_t)p.x;
  const float *weights = (const float *)(uintptr_t)p.weight_space;
  const float *initial_hidden = (const float *)(uintptr_t)p.initial_hidden;
  const uint64_t input_matrix_elements = (uint64_t)p.hidden_size * p.input_size;
  const uint64_t recurrent_matrix_elements =
      (uint64_t)p.hidden_size * p.hidden_size;
  const float *weight_ih = weights;
  const float *weight_hh = weights + input_matrix_elements;
  const float *bias_ih = weight_hh + recurrent_matrix_elements;
  const float *bias_hh = bias_ih + p.hidden_size;
  const uint64_t input_base =
      ((uint64_t)p.time * p.batch_size + batch) * p.input_size;
  const uint64_t previous_state_base =
      p.time == 0
          ? (uint64_t)batch * p.hidden_size
          : ((uint64_t)(p.time - 1u) * p.batch_size + batch) * p.hidden_size;
  const float *previous_state =
      p.time == 0 ? initial_hidden : output;
  float value = bias_ih[hidden] + bias_hh[hidden];
  const uint64_t input_row = (uint64_t)hidden * p.input_size;
  for (uint32_t element = 0; element < p.input_size; ++element)
    value += input[input_base + element] * weight_ih[input_row + element];

  const uint64_t recurrent_row = (uint64_t)hidden * p.hidden_size;
  for (uint32_t element = 0; element < p.hidden_size; ++element)
    value += previous_state[previous_state_base + element] *
             weight_hh[recurrent_row + element];

  const float hidden_value = rnn_tanh_f32(value);
  output[output_index] = hidden_value;
  if (p.hy && final_step) {
    const uint64_t hy_index = (uint64_t)batch * p.hy_batch_stride +
                              (uint64_t)hidden * p.hy_hidden_stride;
    ((float *)(uintptr_t)p.hy)[hy_index] = hidden_value;
  }
}
