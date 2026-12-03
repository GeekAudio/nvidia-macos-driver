#include "ctc_f32_abi.h"

#include <math.h>
#include <stdint.h>

#define NVK_CTC_NORM_NONE 0u
#define NVK_CTC_NORM_SOFTMAX 1u
#define NVK_CTC_GRAD_ZERO_OOB 0u
#define NVK_CTC_GRAD_SKIP_OOB 1u

__device__ __forceinline__ float nvk_ctc_exp(float value) {
  float result;
  asm volatile("ex2.approx.f32 %0, %1;"
               : "=f"(result)
               : "f"(value * 1.4426950408889634074f));
  return result;
}

__device__ __forceinline__ float nvk_ctc_log(float value) {
  float result;
  asm volatile("lg2.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result * 0.69314718055994530942f;
}

__device__ __forceinline__ float nvk_ctc_log_add(float left, float right) {
  if (__builtin_isnan(left) || __builtin_isnan(right))
    return NAN;
  if (__builtin_isinf(left) && left < 0.0f)
    return right;
  if (__builtin_isinf(right) && right < 0.0f)
    return left;
  const float maximum = __builtin_fmaxf(left, right);
  return maximum + nvk_ctc_log(nvk_ctc_exp(left - maximum) +
                               nvk_ctc_exp(right - maximum));
}

extern "C" __global__ void nvk_cudnn_ctc_preprocess_f32_v1(
    const nvk_cudnn_ctc_preprocess_params params) {
  const uint32_t time = (uint32_t)blockIdx.x;
  const uint32_t batch = (uint32_t)blockIdx.y;
  const uint32_t lane = (uint32_t)threadIdx.x;
  if (time >= params.time_steps || batch >= params.batch_size)
    return;

  const float *probs = (const float *)(uintptr_t)params.probs;
  float *log_probs = (float *)(uintptr_t)params.log_probs;
  const uint64_t frame =
      ((uint64_t)time * params.batch_size + batch) * params.alphabet_size;
  if (params.normalization == NVK_CTC_NORM_NONE) {
    for (uint32_t label = lane; label < params.alphabet_size;
         label += NVK_CUDNN_CTC_PREPROCESS_BLOCK) {
      const float value = probs[frame + label];
      log_probs[frame + label] =
          value == 0.0f ? -INFINITY : nvk_ctc_log(value);
    }
    return;
  }

  __shared__ float reduction[NVK_CUDNN_CTC_PREPROCESS_BLOCK];
  __shared__ uint32_t has_nan[NVK_CUDNN_CTC_PREPROCESS_BLOCK];
  float local_max = -INFINITY;
  uint32_t local_nan = 0;
  for (uint32_t label = lane; label < params.alphabet_size;
       label += NVK_CUDNN_CTC_PREPROCESS_BLOCK) {
    const float value = probs[frame + label];
    if (__builtin_isnan(value))
      local_nan = 1;
    else
      local_max = __builtin_fmaxf(local_max, value);
  }
  reduction[lane] = local_max;
  has_nan[lane] = local_nan;
  __syncthreads();
  for (uint32_t stride = NVK_CUDNN_CTC_PREPROCESS_BLOCK / 2u; stride;
       stride >>= 1u) {
    if (lane < stride) {
      reduction[lane] =
          __builtin_fmaxf(reduction[lane], reduction[lane + stride]);
      has_nan[lane] |= has_nan[lane + stride];
    }
    __syncthreads();
  }
  if (has_nan[0]) {
    for (uint32_t label = lane; label < params.alphabet_size;
         label += NVK_CUDNN_CTC_PREPROCESS_BLOCK)
      log_probs[frame + label] = NAN;
    return;
  }

  const float maximum = reduction[0];
  float local_sum = 0.0f;
  for (uint32_t label = lane; label < params.alphabet_size;
       label += NVK_CUDNN_CTC_PREPROCESS_BLOCK)
    local_sum += nvk_ctc_exp(probs[frame + label] - maximum);
  reduction[lane] = local_sum;
  __syncthreads();
  for (uint32_t stride = NVK_CUDNN_CTC_PREPROCESS_BLOCK / 2u; stride;
       stride >>= 1u) {
    if (lane < stride)
      reduction[lane] += reduction[lane + stride];
    __syncthreads();
  }
  const float log_normalizer = maximum + nvk_ctc_log(reduction[0]);
  for (uint32_t label = lane; label < params.alphabet_size;
       label += NVK_CUDNN_CTC_PREPROCESS_BLOCK)
    log_probs[frame + label] = probs[frame + label] - log_normalizer;
}

__device__ __forceinline__ int nvk_ctc_target_symbol(
    const int *labels, uint64_t label_offset, uint32_t label_length,
    uint32_t state) {
  if ((state & 1u) == 0)
    return 0;
  return labels[label_offset + (state >> 1u)];
}

__device__ __forceinline__ void nvk_ctc_fill_sample_gradient(
    float *gradients, uint32_t time_steps, uint32_t batch_size,
    uint32_t batch, uint32_t alphabet_size, float value) {
  for (uint32_t time = 0; time < time_steps; ++time)
    for (uint32_t label = 0; label < alphabet_size; ++label)
      gradients[((uint64_t)time * batch_size + batch) * alphabet_size +
                label] = value;
}

extern "C" __global__ void nvk_cudnn_ctc_loss_f32_v1(
    const nvk_cudnn_ctc_loss_params params) {
  if (threadIdx.x != 0)
    return;
  const uint32_t batch = (uint32_t)blockIdx.x;
  if (batch >= params.batch_size)
    return;

  const float *log_probs = (const float *)(uintptr_t)params.log_probs;
  float *alpha = (float *)(uintptr_t)params.alpha;
  float *beta = (float *)(uintptr_t)params.beta;
  const int *labels = (const int *)(uintptr_t)params.labels;
  const int *label_lengths = (const int *)(uintptr_t)params.label_lengths;
  const int *input_lengths = (const int *)(uintptr_t)params.input_lengths;
  float *costs = (float *)(uintptr_t)params.costs;
  float *gradients = (float *)(uintptr_t)params.gradients;

  uint64_t label_offset = 0;
  bool invalid = false;
  for (uint32_t sample = 0; sample < batch; ++sample) {
    const int length = label_lengths[sample];
    if (length < 0 || (uint32_t)length > params.max_label_length ||
        label_offset > params.label_capacity ||
        (uint32_t)length > params.label_capacity - label_offset) {
      invalid = true;
      break;
    }
    label_offset += (uint32_t)length;
  }
  const int signed_label_length = label_lengths[batch];
  const int signed_time_length = input_lengths[batch];
  if (signed_label_length < 0 ||
      (uint32_t)signed_label_length > params.max_label_length ||
      signed_time_length < 0 ||
      (uint32_t)signed_time_length > params.time_steps ||
      label_offset > params.label_capacity ||
      (uint32_t)signed_label_length >
          params.label_capacity - label_offset)
    invalid = true;
  const uint32_t label_length =
      invalid ? 0u : (uint32_t)signed_label_length;
  const uint32_t time_length = invalid ? 0u : (uint32_t)signed_time_length;
  const uint32_t state_count = 2u * label_length + 1u;
  const uint32_t max_states = 2u * params.max_label_length + 1u;
  const uint64_t alpha_base =
      (uint64_t)batch * params.time_steps * max_states;
  const uint64_t beta_base = (uint64_t)batch * 2u * max_states;
  const uint64_t input_frame_base =
      (uint64_t)batch * params.alphabet_size;
  const uint64_t output_frame_base = input_frame_base;

  if (!invalid) {
    for (uint32_t index = 0; index < label_length; ++index) {
      const int label = labels[label_offset + index];
      if (label <= 0 || (uint32_t)label >= params.alphabet_size) {
        invalid = true;
        break;
      }
    }
  }
  if (invalid) {
    costs[batch] = NAN;
    if (params.write_gradients)
      nvk_ctc_fill_sample_gradient(gradients, params.time_steps,
                                   params.batch_size, batch,
                                   params.alphabet_size, 0.0f);
    return;
  }

  uint32_t repeated = 0;
  for (uint32_t index = 1; index < label_length; ++index)
    repeated += labels[label_offset + index] == labels[label_offset + index - 1u];
  const uint32_t minimum_time = label_length + repeated;
  if (minimum_time > time_length) {
    costs[batch] = INFINITY;
    if (params.write_gradients &&
        params.gradient_mode == NVK_CTC_GRAD_ZERO_OOB)
      nvk_ctc_fill_sample_gradient(gradients, params.time_steps,
                                   params.batch_size, batch,
                                   params.alphabet_size, 0.0f);
    return;
  }
  if (time_length == 0) {
    costs[batch] = 0.0f;
    if (params.write_gradients)
      nvk_ctc_fill_sample_gradient(gradients, params.time_steps,
                                   params.batch_size, batch,
                                   params.alphabet_size, 0.0f);
    return;
  }

  const uint64_t first_frame =
      (uint64_t)batch * params.alphabet_size;
  for (uint32_t state = 0; state < max_states; ++state)
    alpha[alpha_base + state] = -INFINITY;
  alpha[alpha_base] = log_probs[first_frame];
  if (label_length)
    alpha[alpha_base + 1u] = log_probs[first_frame +
                                      (uint32_t)labels[label_offset]];

  for (uint32_t time = 1; time < time_length; ++time) {
    const uint64_t previous_base =
        alpha_base + (uint64_t)(time - 1u) * max_states;
    const uint64_t current_base = alpha_base + (uint64_t)time * max_states;
    const uint64_t frame =
        ((uint64_t)time * params.batch_size + batch) * params.alphabet_size;
    for (uint32_t state = 0; state < state_count; ++state) {
      const int symbol = nvk_ctc_target_symbol(labels, label_offset,
                                               label_length, state);
      float predecessor = alpha[previous_base + state];
      if (state >= 1u)
        predecessor = nvk_ctc_log_add(predecessor,
                                      alpha[previous_base + state - 1u]);
      if (state >= 2u && symbol != 0 &&
          symbol != nvk_ctc_target_symbol(labels, label_offset, label_length,
                                          state - 2u))
        predecessor = nvk_ctc_log_add(predecessor,
                                      alpha[previous_base + state - 2u]);
      alpha[current_base + state] =
          log_probs[frame + (uint32_t)symbol] + predecessor;
    }
    for (uint32_t state = state_count; state < max_states; ++state)
      alpha[current_base + state] = -INFINITY;
  }

  const uint64_t final_base =
      alpha_base + (uint64_t)(time_length - 1u) * max_states;
  float log_likelihood = alpha[final_base + state_count - 1u];
  if (state_count > 1u)
    log_likelihood = nvk_ctc_log_add(
        log_likelihood, alpha[final_base + state_count - 2u]);
  costs[batch] = -log_likelihood;
  if (!params.write_gradients)
    return;
  if (__builtin_isinf(log_likelihood) && log_likelihood < 0.0f) {
    if (params.gradient_mode == NVK_CTC_GRAD_ZERO_OOB)
      nvk_ctc_fill_sample_gradient(gradients, params.time_steps,
                                   params.batch_size, batch,
                                   params.alphabet_size, 0.0f);
    return;
  }

  float *beta_current = beta + beta_base;
  float *beta_previous = beta + beta_base + max_states;
  for (uint32_t state = 0; state < state_count; ++state)
    beta_current[state] = state + 2u >= state_count ? 0.0f : -INFINITY;

  for (uint32_t reverse_time = time_length; reverse_time > 0;
       --reverse_time) {
    const uint32_t time = reverse_time - 1u;
    const uint64_t current_alpha =
        alpha_base + (uint64_t)time * max_states;
    const uint64_t frame =
        ((uint64_t)time * params.batch_size + batch) * params.alphabet_size;
    const uint64_t grad_frame =
        ((uint64_t)time * params.batch_size + batch) * params.alphabet_size;
    if (params.normalization == NVK_CTC_NORM_SOFTMAX) {
      for (uint32_t label = 0; label < params.alphabet_size; ++label)
        gradients[grad_frame + label] = nvk_ctc_exp(log_probs[frame + label]);
    } else {
      for (uint32_t label = 0; label < params.alphabet_size; ++label)
        gradients[grad_frame + label] = 0.0f;
    }
    for (uint32_t state = 0; state < state_count; ++state) {
      const int symbol = nvk_ctc_target_symbol(labels, label_offset,
                                               label_length, state);
      const float posterior = nvk_ctc_exp(alpha[current_alpha + state] +
                                           beta_current[state] -
                                           log_likelihood);
      if (params.normalization == NVK_CTC_NORM_SOFTMAX) {
        gradients[grad_frame + (uint32_t)symbol] -= posterior;
      } else {
        const float probability =
            nvk_ctc_exp(log_probs[frame + (uint32_t)symbol]);
        gradients[grad_frame + (uint32_t)symbol] -=
            posterior == 0.0f
                ? 0.0f
                : (probability > 0.0f ? posterior / probability : INFINITY);
      }
    }

    if (time == 0u)
      break;
    for (uint32_t state = 0; state < state_count; ++state) {
      const int source_symbol = nvk_ctc_target_symbol(
          labels, label_offset, label_length, state);
      float value = log_probs[frame + (uint32_t)source_symbol] +
                    beta_current[state];
      if (state + 1u < state_count) {
        const int next_symbol = nvk_ctc_target_symbol(
            labels, label_offset, label_length, state + 1u);
        value = nvk_ctc_log_add(
            value, log_probs[frame + (uint32_t)next_symbol] +
                       beta_current[state + 1u]);
      }
      if (state + 2u < state_count) {
        const int skip_symbol = nvk_ctc_target_symbol(
            labels, label_offset, label_length, state + 2u);
        if (skip_symbol != 0 && skip_symbol != source_symbol)
          value = nvk_ctc_log_add(
              value, log_probs[frame + (uint32_t)skip_symbol] +
                         beta_current[state + 2u]);
      }
      beta_previous[state] = value;
    }
    float *temporary = beta_current;
    beta_current = beta_previous;
    beta_previous = temporary;
  }

  for (uint32_t time = time_length; time < params.time_steps; ++time) {
    const uint64_t grad_frame =
        ((uint64_t)time * params.batch_size + batch) * params.alphabet_size;
    for (uint32_t label = 0; label < params.alphabet_size; ++label)
      gradients[grad_frame + label] = 0.0f;
  }
}
