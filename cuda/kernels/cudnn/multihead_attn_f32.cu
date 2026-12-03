#include "multihead_attn_f32_abi.h"

#include <stdint.h>

#define NVK_ATTN_DEVICE_INLINE                                                \
  __attribute__((device, always_inline)) static inline

NVK_ATTN_DEVICE_INLINE float nvk_attn_exp_f32(float value) {
  float result;
  asm volatile("ex2.approx.ftz.f32 %0, %1;"
               : "=f"(result)
               : "f"(value * 1.4426950408889634f));
  return result;
}

NVK_ATTN_DEVICE_INLINE uint64_t nvk_attn_input_offset(
    uint32_t time, uint32_t batch, uint32_t beam, uint32_t feature,
    uint64_t stride_time, uint64_t stride_batch, uint64_t stride_beam,
    uint64_t stride_vect) {
  return (uint64_t)time * stride_time + (uint64_t)batch * stride_batch +
         (uint64_t)beam * stride_beam + (uint64_t)feature * stride_vect;
}

NVK_ATTN_DEVICE_INLINE float nvk_attn_query_component(
    const nvk_cudnn_attn_f32_params p, uint32_t head, uint32_t component,
    uint64_t query_base) {
  const float *query = (const float *)(uintptr_t)p.queries;
  if (p.q_proj_size == 0)
    return query[query_base + component * p.q_stride_vect];

  const float *weights = (const float *)(uintptr_t)p.weights;
  const uint64_t matrix = p.q_weight_offset +
      ((uint64_t)head * p.q_proj_size + component) * p.q_size;
  float value = p.use_biases
                    ? weights[p.q_bias_offset + (uint64_t)head * p.q_proj_size +
                              component]
                    : 0.0f;
  for (uint32_t input = 0; input < p.q_size; ++input)
    value += weights[matrix + input] *
             query[query_base + (uint64_t)input * p.q_stride_vect];
  return value;
}

NVK_ATTN_DEVICE_INLINE float nvk_attn_key_component(
    const nvk_cudnn_attn_f32_params p, uint32_t head, uint32_t component,
    uint32_t time, uint32_t batch, uint32_t beam) {
  const float *keys = (const float *)(uintptr_t)p.keys;
  const uint64_t key_base = nvk_attn_input_offset(
      time, batch, beam, 0, p.k_stride_time, p.k_stride_batch,
      p.k_stride_beam, p.k_stride_vect);
  if (p.k_proj_size == 0)
    return keys[key_base + component * p.k_stride_vect];

  const float *weights = (const float *)(uintptr_t)p.weights;
  const uint64_t matrix = p.k_weight_offset +
      ((uint64_t)head * p.k_proj_size + component) * p.k_size;
  float value = p.use_biases
                    ? weights[p.k_bias_offset + (uint64_t)head * p.k_proj_size +
                              component]
                    : 0.0f;
  for (uint32_t input = 0; input < p.k_size; ++input)
    value += weights[matrix + input] *
             keys[key_base + (uint64_t)input * p.k_stride_vect];
  return value;
}

NVK_ATTN_DEVICE_INLINE float nvk_attn_value_component(
    const nvk_cudnn_attn_f32_params p, uint32_t head, uint32_t component,
    uint32_t time, uint32_t batch, uint32_t beam) {
  const float *values = (const float *)(uintptr_t)p.values;
  const uint64_t value_base = nvk_attn_input_offset(
      time, batch, beam, 0, p.v_stride_time, p.v_stride_batch,
      p.v_stride_beam, p.v_stride_vect);
  if (p.v_proj_size == 0)
    return values[value_base + component * p.v_stride_vect];

  const float *weights = (const float *)(uintptr_t)p.weights;
  const uint64_t matrix = p.v_weight_offset +
      ((uint64_t)head * p.v_proj_size + component) * p.v_size;
  float value = p.use_biases
                    ? weights[p.v_bias_offset + (uint64_t)head * p.v_proj_size +
                              component]
                    : 0.0f;
  for (uint32_t input = 0; input < p.v_size; ++input)
    value += weights[matrix + input] *
             values[value_base + (uint64_t)input * p.v_stride_vect];
  return value;
}

NVK_ATTN_DEVICE_INLINE float nvk_attn_score(
    const nvk_cudnn_attn_f32_params p, uint32_t head, uint64_t query_base,
    uint32_t key_time, uint32_t batch, uint32_t kv_beam) {
  float dot = 0.0f;
  const uint32_t qk_width = p.q_proj_size ? p.q_proj_size : p.q_size;
  for (uint32_t component = 0; component < qk_width; ++component) {
    const float q = nvk_attn_query_component(p, head, component, query_base);
    const float k = nvk_attn_key_component(p, head, component, key_time,
                                           batch, kv_beam);
    dot += q * k;
  }
  return dot * p.sm_scaler;
}

NVK_ATTN_DEVICE_INLINE float nvk_attn_context_component(
    const nvk_cudnn_attn_f32_params p, uint32_t head, uint32_t component,
    uint64_t query_base, uint32_t batch, uint32_t kv_beam,
    uint32_t window_lo, uint32_t window_hi, float maximum,
    float denominator) {
  if (window_hi <= window_lo || denominator == 0.0f)
    return 0.0f;
  float context = 0.0f;
  for (uint32_t key_time = window_lo; key_time < window_hi; ++key_time) {
    const float score = nvk_attn_score(p, head, query_base, key_time, batch,
                                       kv_beam);
    const float probability = nvk_attn_exp_f32(score - maximum) / denominator;
    context += probability * nvk_attn_value_component(
                                 p, head, component, key_time, batch, kv_beam);
  }
  return context;
}

extern "C" __global__ void nvk_cudnn_attn_f32_forward_v1(
    const nvk_cudnn_attn_f32_params p) {
  const uint64_t task = p.base_index + (uint64_t)blockIdx.x * blockDim.x +
                        threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.query_beam_size *
                              p.output_size;
  if (task >= task_count)
    return;

  const uint32_t output_feature = (uint32_t)(task % p.output_size);
  const uint64_t sample = task / p.output_size;
  const uint32_t query_beam = (uint32_t)(sample % p.query_beam_size);
  const uint32_t batch = (uint32_t)(sample / p.query_beam_size);
  const uint32_t kv_beam = p.kv_beam_size == 1 ? 0 : query_beam;

  const int32_t *query_lengths =
      (const int32_t *)(uintptr_t)p.dev_seq_lengths_qo;
  const int32_t *kv_lengths = (const int32_t *)(uintptr_t)p.dev_seq_lengths_kv;
  int32_t query_length = query_lengths[(uint64_t)batch * p.query_beam_size +
                                       query_beam];
  int32_t kv_length = kv_lengths[(uint64_t)batch * p.kv_beam_size + kv_beam];
  if (query_length < 0)
    query_length = 0;
  if (query_length > (int32_t)p.q_time_size)
    query_length = (int32_t)p.q_time_size;
  if (kv_length < 0)
    kv_length = 0;
  if (kv_length > (int32_t)p.kv_time_size)
    kv_length = (int32_t)p.kv_time_size;
  if (p.query_time_index >= p.q_time_size ||
      (int32_t)p.query_time_index >= query_length)
    return;

  uint32_t window_lo = p.lo_window < kv_length
                           ? (uint32_t)p.lo_window
                           : (uint32_t)kv_length;
  uint32_t window_hi = p.hi_window < kv_length
                           ? (uint32_t)p.hi_window
                           : (uint32_t)kv_length;
  if (window_hi < window_lo)
    window_hi = window_lo;

  const uint64_t query_base = nvk_attn_input_offset(
      p.query_time_index, batch, query_beam, 0, p.q_stride_time, p.q_stride_batch,
      p.q_stride_beam, p.q_stride_vect);
  float output_value = 0.0f;
  if (p.o_proj_size == 0) {
    const uint32_t v_width = p.v_proj_size ? p.v_proj_size : p.v_size;
    const uint32_t head = output_feature / v_width;
    const uint32_t value_component = output_feature % v_width;
    float maximum = -3.402823466e+38f;
    for (uint32_t key_time = window_lo; key_time < window_hi; ++key_time) {
      const float score = nvk_attn_score(p, head, query_base, key_time, batch,
                                         kv_beam);
      if (score > maximum)
        maximum = score;
    }
    float denominator = 0.0f;
    for (uint32_t key_time = window_lo; key_time < window_hi; ++key_time)
      denominator += nvk_attn_exp_f32(
          nvk_attn_score(p, head, query_base, key_time, batch, kv_beam) -
          maximum);
    output_value = nvk_attn_context_component(
        p, head, value_component, query_base, batch, kv_beam, window_lo,
        window_hi, maximum, denominator);
  } else {
    for (uint32_t head = 0; head < p.n_heads; ++head) {
      float maximum = -3.402823466e+38f;
      for (uint32_t key_time = window_lo; key_time < window_hi; ++key_time) {
        const float score = nvk_attn_score(p, head, query_base, key_time, batch,
                                           kv_beam);
        if (score > maximum)
          maximum = score;
      }
      float denominator = 0.0f;
      for (uint32_t key_time = window_lo; key_time < window_hi; ++key_time)
        denominator += nvk_attn_exp_f32(
            nvk_attn_score(p, head, query_base, key_time, batch, kv_beam) -
            maximum);
      const float *weights = (const float *)(uintptr_t)p.weights;
      const uint32_t v_width = p.v_proj_size ? p.v_proj_size : p.v_size;
      const uint64_t matrix = p.o_weight_offset +
          ((uint64_t)head * p.o_proj_size + output_feature) * v_width;
      float projected = p.use_biases
                            ? weights[p.o_bias_offset +
                                      (uint64_t)head * p.o_proj_size +
                                      output_feature]
                            : 0.0f;
      for (uint32_t value_component = 0; value_component < v_width;
           ++value_component) {
        const float context = nvk_attn_context_component(
            p, head, value_component, query_base, batch, kv_beam, window_lo,
            window_hi, maximum, denominator);
        projected += weights[matrix + value_component] * context;
      }
      output_value += projected;
    }
  }

  if (p.residuals) {
    const float *residuals = (const float *)(uintptr_t)p.residuals;
    output_value += residuals[
        query_base + (uint64_t)output_feature * p.q_stride_vect];
  }
  float *output = (float *)(uintptr_t)p.output;
  const uint64_t output_base = nvk_attn_input_offset(
      p.query_time_index, batch, query_beam, 0, p.o_stride_time, p.o_stride_batch,
      p.o_stride_beam, p.o_stride_vect);
  output[output_base + (uint64_t)output_feature * p.o_stride_vect] =
      output_value;
}
