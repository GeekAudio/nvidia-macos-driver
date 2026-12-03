#include "rnn_tanh_f32_abi.h"
#include "rnn_tanh_training_f32_abi.h"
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

__device__ __forceinline__ void rnn_tanh_step_impl(
    const nvk_cudnn_rnn_tanh_step_f32_params p, uint64_t reserve_address,
    bool save_hidden);

extern "C" __global__ void nvk_cudnn_rnn_tanh_step_f32_v1(
    const nvk_cudnn_rnn_tanh_step_f32_params p) {
  rnn_tanh_step_impl(p, 0, false);
}

__device__ __forceinline__ int32_t rnn_tanh_reserve_length(
    uint64_t reserve_address, uint32_t batch) {
  const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)reserve_address;
  const int32_t *lengths = (const int32_t *)
      (uintptr_t)(reserve_address + reserve->sequence_lengths_offset);
  return lengths[batch];
}

__device__ __forceinline__ void rnn_tanh_step_impl(
    const nvk_cudnn_rnn_tanh_step_f32_params p, uint64_t reserve_address,
    bool save_hidden) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t element_count = p.batch_size * p.hidden_size;
  if (index >= element_count)
    return;

  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  bool active;
  bool final_step;
  if (reserve_address) {
    const int32_t length = rnn_tanh_reserve_length(reserve_address, batch);
    active = (int32_t)p.time < length;
    final_step = (int32_t)p.time + 1 == length;
  } else if (p.device_sequence_lengths) {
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
    if (save_hidden) {
      const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
          (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)reserve_address;
      float *saved_hidden = (float *)
          (uintptr_t)(reserve_address + reserve->hidden_values_offset);
      saved_hidden[output_index] = p.padding_fill;
    }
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
  if (save_hidden) {
    const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
        (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)reserve_address;
    float *saved_hidden =
        (float *)(uintptr_t)(reserve_address + reserve->hidden_values_offset);
    saved_hidden[output_index] = hidden_value;
  }
  if (p.hy && final_step) {
    const uint64_t hy_index = (uint64_t)batch * p.hy_batch_stride +
                              (uint64_t)hidden * p.hy_hidden_stride;
    ((float *)(uintptr_t)p.hy)[hy_index] = hidden_value;
  }
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_training_init_f32_v1(
    const nvk_cudnn_rnn_tanh_training_init_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  if (index != 0)
    return;
  nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  reserve->magic = NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_MAGIC;
  reserve->version = NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_VERSION;
  reserve->max_sequence_length = p.max_sequence_length;
  reserve->batch_size = p.batch_size;
  reserve->input_size = p.input_size;
  reserve->hidden_size = p.hidden_size;
  reserve->phase = NVK_CUDNN_RNN_TANH_TRAINING_PHASE_FORWARD_READY;
  reserve->reserved0 = 0;
  reserve->sequence_lengths_offset = p.sequence_lengths_offset;
  reserve->hidden_values_offset = p.hidden_values_offset;
  reserve->hidden_deltas_offset = p.hidden_deltas_offset;
  reserve->total_bytes = p.total_bytes;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_training_lengths_f32_v1(
    const nvk_cudnn_rnn_tanh_training_lengths_f32_params p) {
  const uint32_t batch = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  if (batch >= p.batch_size)
    return;
  const int32_t length =
      ((const int32_t *)(uintptr_t)p.device_sequence_lengths)[batch];
  ((int32_t *)(uintptr_t)(p.reserve_space + p.sequence_lengths_offset))[batch] =
      length;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_training_lengths_full_f32_v1(
    const nvk_cudnn_rnn_tanh_training_lengths_f32_params p) {
  const uint32_t batch = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  if (batch >= p.batch_size)
    return;
  ((int32_t *)(uintptr_t)(p.reserve_space + p.sequence_lengths_offset))[batch] =
      (int32_t)p.max_sequence_length;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_training_step_f32_v1(
    const nvk_cudnn_rnn_tanh_training_step_f32_params p) {
  const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  const nvk_cudnn_rnn_tanh_step_f32_params inference_params = {
      .x = p.x,
      .y = p.y,
      .weight_space = p.weight_space,
      .device_sequence_lengths =
          p.reserve_space + reserve->sequence_lengths_offset,
      .initial_hidden = p.initial_hidden,
      .hy = p.hy,
      .time = p.time,
      .max_sequence_length = p.max_sequence_length,
      .batch_size = p.batch_size,
      .input_size = p.input_size,
      .hidden_size = p.hidden_size,
      .hy_batch_stride = p.hy_batch_stride,
      .hy_hidden_stride = p.hy_hidden_stride,
      .padding_fill = p.padding_fill};
  rnn_tanh_step_impl(inference_params, p.reserve_space, true);
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_backward_delta_f32_v1(
    const nvk_cudnn_rnn_tanh_backward_delta_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t state_count = p.batch_size * p.hidden_size;
  if (index >= state_count)
    return;
  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  const int32_t *lengths = (const int32_t *)(uintptr_t)
      (p.reserve_space + reserve->sequence_lengths_offset);
  const uint64_t sequence_index =
      ((uint64_t)p.time * p.batch_size + batch) * p.hidden_size + hidden;
  float *deltas =
      (float *)(uintptr_t)(p.reserve_space + reserve->hidden_deltas_offset);
  const int32_t length = lengths[batch];
  float value = 0.0f;
  if ((int32_t)p.time < length) {
    const float *weights = (const float *)(uintptr_t)p.weight_space;
    const uint64_t matrix_hh_offset =
        (uint64_t)p.hidden_size * p.input_size;
    const float *weight_hh = weights + matrix_hh_offset;
    float recurrent = 0.0f;
    if ((int32_t)p.time + 1 < length) {
      for (uint32_t next_hidden = 0; next_hidden < p.hidden_size;
           ++next_hidden) {
        const uint64_t next_index =
            ((uint64_t)(p.time + 1u) * p.batch_size + batch) *
                p.hidden_size +
            next_hidden;
        recurrent +=
            weight_hh[(uint64_t)next_hidden * p.hidden_size + hidden] *
            deltas[next_index];
      }
    }
    const float final_hidden_gradient =
        (int32_t)p.time + 1 == length && p.dhy
            ? ((const float *)(uintptr_t)p.dhy)[
                  (uint64_t)batch * p.dhy_batch_stride +
                  (uint64_t)hidden * p.dhy_hidden_stride]
            : 0.0f;
    const float output_gradient =
        p.dy ? ((const float *)(uintptr_t)p.dy)[sequence_index] : 0.0f;
    const float hidden_value =
        ((const float *)(uintptr_t)(p.reserve_space + reserve->hidden_values_offset))[
            sequence_index];
    value = (output_gradient + final_hidden_gradient + recurrent) *
            (1.0f - hidden_value * hidden_value);
  }
  deltas[sequence_index] = value;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_backward_dx_f32_v1(
    const nvk_cudnn_rnn_tanh_backward_dx_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t feature_count = p.batch_size * p.input_size;
  if (index >= (uint64_t)p.max_sequence_length * feature_count)
    return;
  const uint32_t time = index / feature_count;
  const uint32_t batch = (index / p.input_size) % p.batch_size;
  const uint32_t feature = index % p.input_size;
  const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  const int32_t *lengths = (const int32_t *)(uintptr_t)
      (p.reserve_space + reserve->sequence_lengths_offset);
  float gradient = 0.0f;
  if ((int32_t)time < lengths[batch]) {
    const float *weight_ih = (const float *)(uintptr_t)p.weight_space;
    const float *deltas = (const float *)(uintptr_t)
        (p.reserve_space + reserve->hidden_deltas_offset);
    for (uint32_t hidden = 0; hidden < p.hidden_size; ++hidden) {
      const uint64_t delta_index =
          ((uint64_t)time * p.batch_size + batch) * p.hidden_size + hidden;
      gradient += weight_ih[(uint64_t)hidden * p.input_size + feature] *
                  deltas[delta_index];
    }
  }
  ((float *)(uintptr_t)p.dx)[index] = gradient;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_backward_dhx_f32_v1(
    const nvk_cudnn_rnn_tanh_backward_dhx_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t state_count = p.batch_size * p.hidden_size;
  if (index >= state_count || !p.dhx)
    return;
  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  const int32_t *lengths = (const int32_t *)(uintptr_t)
      (p.reserve_space + reserve->sequence_lengths_offset);
  float *dhx = (float *)(uintptr_t)p.dhx;
  if (lengths[batch] == 0) {
    dhx[(uint64_t)batch * p.dhx_batch_stride +
        (uint64_t)hidden * p.dhx_hidden_stride] =
        p.dhy ? ((const float *)(uintptr_t)p.dhy)[
                    (uint64_t)batch * p.dhy_batch_stride +
                    (uint64_t)hidden * p.dhy_hidden_stride]
              : 0.0f;
    return;
  }
  const float *weight_hh = (const float *)(uintptr_t)p.weight_space +
                           (uint64_t)p.hidden_size * p.input_size;
  const float *deltas = (const float *)(uintptr_t)
      (p.reserve_space + reserve->hidden_deltas_offset);
  float gradient = 0.0f;
  for (uint32_t output_hidden = 0; output_hidden < p.hidden_size;
       ++output_hidden) {
    const uint64_t delta_index =
        (uint64_t)batch * p.hidden_size + output_hidden;
    gradient +=
        weight_hh[(uint64_t)output_hidden * p.hidden_size + hidden] *
        deltas[delta_index];
  }
  dhx[(uint64_t)batch * p.dhx_batch_stride +
      (uint64_t)hidden * p.dhx_hidden_stride] = gradient;
}

extern "C" __global__ void nvk_cudnn_rnn_tanh_backward_weights_f32_v1(
    const nvk_cudnn_rnn_tanh_backward_weights_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t matrix_ih_count = p.hidden_size * p.input_size;
  const uint32_t matrix_hh_count = p.hidden_size * p.hidden_size;
  const uint32_t bias_count = 2u * p.hidden_size;
  const uint32_t weight_count = matrix_ih_count + matrix_hh_count + bias_count;
  if (index >= weight_count)
    return;
  const nvk_cudnn_rnn_tanh_training_reserve_v1 *reserve =
      (const nvk_cudnn_rnn_tanh_training_reserve_v1 *)(uintptr_t)p.reserve_space;
  const int32_t *lengths = (const int32_t *)(uintptr_t)
      (p.reserve_space + reserve->sequence_lengths_offset);
  const float *deltas = (const float *)(uintptr_t)
      (p.reserve_space + reserve->hidden_deltas_offset);
  const float *saved_hidden = (const float *)(uintptr_t)
      (p.reserve_space + reserve->hidden_values_offset);
  const float *x = (const float *)(uintptr_t)p.x;
  const float *hx = (const float *)(uintptr_t)p.hx;
  float sum = 0.0f;
  if (index < matrix_ih_count) {
    const uint32_t hidden = index / p.input_size;
    const uint32_t feature = index % p.input_size;
    for (uint32_t time = 0; time < p.max_sequence_length; ++time) {
      for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
        if ((int32_t)time >= lengths[batch])
          continue;
        const uint64_t input_index =
            ((uint64_t)time * p.batch_size + batch) * p.input_size + feature;
        const uint64_t delta_index =
            ((uint64_t)time * p.batch_size + batch) * p.hidden_size + hidden;
        sum += x[input_index] * deltas[delta_index];
      }
    }
  } else if (index < matrix_ih_count + matrix_hh_count) {
    const uint32_t offset = index - matrix_ih_count;
    const uint32_t hidden = offset / p.hidden_size;
    const uint32_t previous_hidden = offset % p.hidden_size;
    for (uint32_t time = 0; time < p.max_sequence_length; ++time) {
      for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
        if ((int32_t)time >= lengths[batch])
          continue;
        const float previous_value =
            time == 0
                ? (p.hx ? hx[(uint64_t)batch * p.hx_batch_stride +
                             (uint64_t)previous_hidden * p.hx_hidden_stride]
                        : 0.0f)
                : saved_hidden[((uint64_t)(time - 1u) * p.batch_size + batch) *
                                   p.hidden_size +
                               previous_hidden];
        const uint64_t delta_index =
            ((uint64_t)time * p.batch_size + batch) * p.hidden_size + hidden;
        sum += previous_value * deltas[delta_index];
      }
    }
  } else {
    const uint32_t bias_hidden =
        (index - matrix_ih_count - matrix_hh_count) % p.hidden_size;
    for (uint32_t time = 0; time < p.max_sequence_length; ++time) {
      for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
        if ((int32_t)time < lengths[batch]) {
          const uint64_t delta_index =
              ((uint64_t)time * p.batch_size + batch) * p.hidden_size +
              bias_hidden;
          sum += deltas[delta_index];
        }
      }
    }
  }
  float *dweight = (float *)(uintptr_t)p.dweight_space;
  if (p.add_grad)
    sum += dweight[index];
  dweight[index] = sum;
}
