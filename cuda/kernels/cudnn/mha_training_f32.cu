#include "mha_training_f32_abi.h"

#include <stdint.h>

#define NVK_DEVICE_INLINE __attribute__((device, always_inline)) static inline

NVK_DEVICE_INLINE float nvk_mha_exp_f32(float value) {
  float result;
  asm volatile("ex2.approx.ftz.f32 %0, %1;"
               : "=f"(result)
               : "f"(value * 1.4426950408889634f));
  return result;
}

NVK_DEVICE_INLINE uint32_t nvk_mha_clamp_length(int32_t length,
                                                uint32_t maximum) {
  if (length <= 0) return 0;
  return (uint32_t)length > maximum ? maximum : (uint32_t)length;
}

NVK_DEVICE_INLINE uint32_t nvk_mha_q_width(
    nvk_cudnn_mha_training_f32_params p) {
  return p.query_projection_size ? p.query_projection_size : p.query_size;
}

NVK_DEVICE_INLINE uint32_t nvk_mha_k_width(
    nvk_cudnn_mha_training_f32_params p) {
  return p.key_projection_size ? p.key_projection_size : p.key_size;
}

NVK_DEVICE_INLINE uint32_t nvk_mha_v_width(
    nvk_cudnn_mha_training_f32_params p) {
  return p.value_projection_size ? p.value_projection_size : p.value_size;
}

NVK_DEVICE_INLINE uint64_t nvk_mha_query_row(
    nvk_cudnn_mha_training_f32_params p, uint32_t b, uint32_t qi,
    uint32_t h) {
  return ((uint64_t)qi * p.batch_size + b) * p.head_count + h;
}

NVK_DEVICE_INLINE uint64_t nvk_mha_key_row(
    nvk_cudnn_mha_training_f32_params p, uint32_t b, uint32_t ki,
    uint32_t h) {
  return ((uint64_t)ki * p.batch_size + b) * p.head_count + h;
}

extern "C" __global__ void nvk_cudnn_mha_train_project_kv_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count =
      (uint64_t)p.batch_size * p.key_time_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t h = (uint32_t)(task % p.head_count);
  const uint64_t sample = task / p.head_count;
  const uint32_t b = (uint32_t)(sample % p.batch_size);
  const uint32_t ki = (uint32_t)(sample / p.batch_size);
  const uint32_t kw = nvk_mha_k_width(p);
  const uint32_t vw = nvk_mha_v_width(p);
  const float *keys = (const float *)(uintptr_t)p.keys;
  const float *values = (const float *)(uintptr_t)p.values;
  const float *weights = (const float *)(uintptr_t)p.weights;
  float *k_projected = (float *)(uintptr_t)p.keys_projected;
  float *v_projected = (float *)(uintptr_t)p.values_projected;
  const uint64_t row = nvk_mha_key_row(p, b, ki, h);
  const uint64_t key_base = ((uint64_t)ki * p.batch_size + b) * p.key_size;
  const uint64_t value_base = ((uint64_t)ki * p.batch_size + b) * p.value_size;
  for (uint32_t d = 0; d < kw; ++d) {
    float sum = 0.0f;
    if (p.key_projection_size) {
      if (p.use_projection_biases)
        sum = weights[p.k_bias_offset + (uint64_t)h * kw + d];
      const uint64_t matrix = p.k_matrix_offset +
                              ((uint64_t)h * kw + d) * p.key_size;
      for (uint32_t i = 0; i < p.key_size; ++i)
        sum += weights[matrix + i] * keys[key_base + i];
    } else {
      sum = keys[key_base + d];
    }
    k_projected[row * kw + d] = sum;
  }
  for (uint32_t d = 0; d < vw; ++d) {
    float sum = 0.0f;
    if (p.value_projection_size) {
      if (p.use_projection_biases)
        sum = weights[p.v_bias_offset + (uint64_t)h * vw + d];
      const uint64_t matrix = p.v_matrix_offset +
                              ((uint64_t)h * vw + d) * p.value_size;
      for (uint32_t i = 0; i < p.value_size; ++i)
        sum += weights[matrix + i] * values[value_base + i];
    } else {
      sum = values[value_base + d];
    }
    v_projected[row * vw + d] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_forward_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t b = (uint32_t)(task / p.head_count);
  const uint32_t h = (uint32_t)(task % p.head_count);
  const uint32_t qi = p.query_time_index;
  const uint32_t qw = nvk_mha_q_width(p);
  const uint32_t kw = nvk_mha_k_width(p);
  const uint32_t vw = nvk_mha_v_width(p);
  const float *queries = (const float *)(uintptr_t)p.queries;
  const float *keys_projected = (const float *)(uintptr_t)p.keys_projected;
  const float *values_projected = (const float *)(uintptr_t)p.values_projected;
  const float *weights = (const float *)(uintptr_t)p.weights;
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  const int32_t *klengths = (const int32_t *)(uintptr_t)p.key_lengths;
  float *q_projected = (float *)(uintptr_t)p.queries_projected;
  float *prob = (float *)(uintptr_t)p.probabilities;
  float *context = (float *)(uintptr_t)p.contexts;
  const uint64_t row = nvk_mha_query_row(p, b, qi, h);
  const uint64_t prob_base = row * p.key_time_size;
  const uint64_t context_base = row * vw;
  for (uint32_t ki = 0; ki < p.key_time_size; ++ki)
    prob[prob_base + ki] = 0.0f;
  for (uint32_t vi = 0; vi < vw; ++vi)
    context[context_base + vi] = 0.0f;

  const uint32_t qlen = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
  if (qi >= qlen) {
    for (uint32_t d = 0; d < qw; ++d)
      q_projected[row * qw + d] = 0.0f;
    return;
  }
  const uint64_t query_base = ((uint64_t)qi * p.batch_size + b) * p.query_size;
  for (uint32_t d = 0; d < qw; ++d) {
    float sum = 0.0f;
    if (p.query_projection_size) {
      if (p.use_projection_biases)
        sum = weights[p.q_bias_offset + (uint64_t)h * qw + d];
      const uint64_t matrix = p.q_matrix_offset +
                              ((uint64_t)h * qw + d) * p.query_size;
      for (uint32_t i = 0; i < p.query_size; ++i)
        sum += weights[matrix + i] * queries[query_base + i];
    } else {
      sum = queries[query_base + d];
    }
    q_projected[row * qw + d] = sum;
  }

  const uint32_t klen = nvk_mha_clamp_length(klengths[b], p.key_time_size);
  uint32_t lo = p.window_lo < klen ? p.window_lo : klen;
  uint32_t hi = p.window_hi < klen ? p.window_hi : klen;
  if (hi < lo) hi = lo;
  if (hi == lo) return;
  float maximum = -3.402823466e+38f;
  for (uint32_t ki = lo; ki < hi; ++ki) {
    const uint64_t krow = nvk_mha_key_row(p, b, ki, h);
    float dot = 0.0f;
    for (uint32_t d = 0; d < qw; ++d)
      dot += q_projected[row * qw + d] * keys_projected[krow * kw + d];
    const float score = p.scale * dot;
    if (score > maximum) maximum = score;
  }
  float denominator = 0.0f;
  for (uint32_t ki = lo; ki < hi; ++ki) {
    const uint64_t krow = nvk_mha_key_row(p, b, ki, h);
    float dot = 0.0f;
    for (uint32_t d = 0; d < qw; ++d)
      dot += q_projected[row * qw + d] * keys_projected[krow * kw + d];
    const float score = p.scale * dot;
    const float e = nvk_mha_exp_f32(score - maximum);
    prob[prob_base + ki] = e;
    denominator += e;
  }
  if (denominator == 0.0f) return;
  for (uint32_t ki = lo; ki < hi; ++ki)
    prob[prob_base + ki] /= denominator;
  for (uint32_t vi = 0; vi < vw; ++vi) {
    float sum = 0.0f;
    for (uint32_t ki = lo; ki < hi; ++ki) {
      const uint64_t krow = nvk_mha_key_row(p, b, ki, h);
      sum += prob[prob_base + ki] * values_projected[krow * vw + vi];
    }
    context[context_base + vi] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_output_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.output_size;
  if (task >= task_count) return;
  const uint32_t b = (uint32_t)(task / p.output_size);
  const uint32_t o = (uint32_t)(task % p.output_size);
  const uint32_t qi = p.query_time_index;
  const uint32_t vw = nvk_mha_v_width(p);
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  const float *weights = (const float *)(uintptr_t)p.weights;
  const float *context = (const float *)(uintptr_t)p.contexts;
  const float *residual = (const float *)(uintptr_t)p.residuals;
  float *output = (float *)(uintptr_t)p.output;
  if (qi >= nvk_mha_clamp_length(qlengths[b], p.query_time_size)) return;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h) {
    const uint64_t row = nvk_mha_query_row(p, b, qi, h);
    const uint64_t matrix = p.o_matrix_offset +
                            ((uint64_t)h * p.output_size + o) * vw;
    for (uint32_t vi = 0; vi < vw; ++vi)
      sum += weights[matrix + vi] * context[row * vw + vi];
    if (p.use_projection_biases)
      sum += weights[p.o_bias_offset + (uint64_t)h * p.output_size + o];
  }
  const uint64_t out_index = ((uint64_t)qi * p.batch_size + b) * p.output_size + o;
  output[out_index] = sum + (residual ? residual[out_index] : 0.0f);
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_query_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t b = (uint32_t)(task / p.head_count);
  const uint32_t h = (uint32_t)(task % p.head_count);
  const uint32_t qw = nvk_mha_q_width(p);
  const uint32_t kw = nvk_mha_k_width(p);
  const uint32_t vw = nvk_mha_v_width(p);
  const float *keys_projected = (const float *)(uintptr_t)p.keys_projected;
  const float *values_projected = (const float *)(uintptr_t)p.values_projected;
  const float *dout = (const float *)(uintptr_t)p.dout;
  const float *weights = (const float *)(uintptr_t)p.weights;
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  const int32_t *klengths = (const int32_t *)(uintptr_t)p.key_lengths;
  const float *prob = (const float *)(uintptr_t)p.probabilities;
  const float *context = (const float *)(uintptr_t)p.contexts;
  float *dcontext = (float *)(uintptr_t)p.dcontexts;
  float *dscore = (float *)(uintptr_t)p.dscores;
  float *dq = (float *)(uintptr_t)p.dq_heads;
  const uint32_t qlen = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
  const uint32_t klen = nvk_mha_clamp_length(klengths[b], p.key_time_size);
  for (uint32_t qi = 0; qi < p.query_time_size; ++qi) {
    const uint64_t row = nvk_mha_query_row(p, b, qi, h);
    const uint64_t pbase = row * p.key_time_size;
    const uint64_t cbase = row * vw;
    const uint64_t dybase = ((uint64_t)qi * p.batch_size + b) * p.output_size;
    for (uint32_t vi = 0; vi < vw; ++vi) {
      float sum = 0.0f;
      for (uint32_t o = 0; o < p.output_size; ++o)
        sum += weights[p.o_matrix_offset +
                       ((uint64_t)h * p.output_size + o) * vw + vi] *
               dout[dybase + o];
      dcontext[cbase + vi] = qi < qlen ? sum : 0.0f;
    }
    for (uint32_t ki = 0; ki < p.key_time_size; ++ki)
      dscore[pbase + ki] = 0.0f;
    if (qi >= qlen) {
      for (uint32_t d = 0; d < qw; ++d) dq[row * qw + d] = 0.0f;
      continue;
    }
    float mean = 0.0f;
    for (uint32_t ki = 0; ki < klen; ++ki) {
      const uint64_t krow = nvk_mha_key_row(p, b, ki, h);
      float value_dot = 0.0f;
      for (uint32_t vi = 0; vi < vw; ++vi)
        value_dot += dcontext[cbase + vi] * values_projected[krow * vw + vi];
      mean += prob[pbase + ki] * value_dot;
    }
    for (uint32_t ki = 0; ki < klen; ++ki) {
      const uint64_t krow = nvk_mha_key_row(p, b, ki, h);
      float value_dot = 0.0f;
      for (uint32_t vi = 0; vi < vw; ++vi)
        value_dot += dcontext[cbase + vi] * values_projected[krow * vw + vi];
      dscore[pbase + ki] = prob[pbase + ki] * (value_dot - mean);
    }
    for (uint32_t d = 0; d < qw; ++d) {
      float sum = 0.0f;
      for (uint32_t ki = 0; ki < klen; ++ki) {
        const uint64_t krow = nvk_mha_key_row(p, b, ki, h);
        sum += dscore[pbase + ki] * keys_projected[krow * kw + d];
      }
      dq[row * qw + d] = p.scale * sum;
    }
    (void)context;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_kv_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.key_time_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t h = (uint32_t)(task % p.head_count);
  const uint64_t sample = task / p.head_count;
  const uint32_t b = (uint32_t)(sample % p.batch_size);
  const uint32_t ki = (uint32_t)(sample / p.batch_size);
  const uint32_t qw = nvk_mha_q_width(p);
  const uint32_t kw = nvk_mha_k_width(p);
  const uint32_t vw = nvk_mha_v_width(p);
  const float *q_projected = (const float *)(uintptr_t)p.queries_projected;
  const float *prob = (const float *)(uintptr_t)p.probabilities;
  const float *dcontext = (const float *)(uintptr_t)p.dcontexts;
  const float *dscore = (const float *)(uintptr_t)p.dscores;
  const int32_t *klengths = (const int32_t *)(uintptr_t)p.key_lengths;
  float *dk = (float *)(uintptr_t)p.dk_heads;
  float *dv = (float *)(uintptr_t)p.dv_heads;
  const uint32_t klen = nvk_mha_clamp_length(klengths[b], p.key_time_size);
  const uint64_t kvrow = nvk_mha_key_row(p, b, ki, h);
  if (ki >= klen) {
    for (uint32_t d = 0; d < kw; ++d) dk[kvrow * kw + d] = 0.0f;
    for (uint32_t vi = 0; vi < vw; ++vi) dv[kvrow * vw + vi] = 0.0f;
    return;
  }
  for (uint32_t d = 0; d < kw; ++d) {
    float sum = 0.0f;
    for (uint32_t qi = 0; qi < p.query_time_size; ++qi) {
      const uint64_t row = nvk_mha_query_row(p, b, qi, h);
      sum += dscore[row * p.key_time_size + ki] * q_projected[row * qw + d];
    }
    dk[kvrow * kw + d] = p.scale * sum;
  }
  for (uint32_t vi = 0; vi < vw; ++vi) {
    float sum = 0.0f;
    for (uint32_t qi = 0; qi < p.query_time_size; ++qi) {
      const uint64_t row = nvk_mha_query_row(p, b, qi, h);
      sum += prob[row * p.key_time_size + ki] * dcontext[row * vw + vi];
    }
    dv[kvrow * vw + vi] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_reduce_q_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.query_time_size * p.query_size;
  if (task >= task_count) return;
  const uint32_t i = (uint32_t)(task % p.query_size);
  const uint64_t bq = task / p.query_size;
  const uint32_t b = (uint32_t)(bq / p.query_time_size);
  const uint32_t qi = (uint32_t)(bq % p.query_time_size);
  const uint32_t qw = nvk_mha_q_width(p);
  const float *weights = (const float *)(uintptr_t)p.weights;
  const float *dq_heads = (const float *)(uintptr_t)p.dq_heads;
  float *dq = (float *)(uintptr_t)p.dqueries;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h) {
    const uint64_t row = nvk_mha_query_row(p, b, qi, h);
    if (p.query_projection_size) {
      for (uint32_t d = 0; d < qw; ++d)
        sum += weights[p.q_matrix_offset +
                       ((uint64_t)h * qw + d) * p.query_size + i] *
               dq_heads[row * qw + d];
    } else {
      sum += dq_heads[row * qw + i];
    }
  }
  dq[((uint64_t)qi * p.batch_size + b) * p.query_size + i] = sum;
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_reduce_k_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.key_time_size * p.key_size;
  if (task >= task_count) return;
  const uint32_t i = (uint32_t)(task % p.key_size);
  const uint64_t bk = task / p.key_size;
  const uint32_t b = (uint32_t)(bk / p.key_time_size);
  const uint32_t ki = (uint32_t)(bk % p.key_time_size);
  const uint32_t kw = nvk_mha_k_width(p);
  const float *weights = (const float *)(uintptr_t)p.weights;
  const float *dk_heads = (const float *)(uintptr_t)p.dk_heads;
  float *dk = (float *)(uintptr_t)p.dkeys;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h) {
    const uint64_t row = nvk_mha_key_row(p, b, ki, h);
    if (p.key_projection_size) {
      for (uint32_t d = 0; d < kw; ++d)
        sum += weights[p.k_matrix_offset +
                       ((uint64_t)h * kw + d) * p.key_size + i] *
               dk_heads[row * kw + d];
    } else {
      sum += dk_heads[row * kw + i];
    }
  }
  dk[((uint64_t)ki * p.batch_size + b) * p.key_size + i] = sum;
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_reduce_v_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.key_time_size * p.value_size;
  if (task >= task_count) return;
  const uint32_t i = (uint32_t)(task % p.value_size);
  const uint64_t bk = task / p.value_size;
  const uint32_t b = (uint32_t)(bk / p.key_time_size);
  const uint32_t ki = (uint32_t)(bk % p.key_time_size);
  const uint32_t vw = nvk_mha_v_width(p);
  const float *weights = (const float *)(uintptr_t)p.weights;
  const float *dv_heads = (const float *)(uintptr_t)p.dv_heads;
  float *dv = (float *)(uintptr_t)p.dvalues;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h) {
    const uint64_t row = nvk_mha_key_row(p, b, ki, h);
    if (p.value_projection_size) {
      for (uint32_t d = 0; d < vw; ++d)
        sum += weights[p.v_matrix_offset +
                       ((uint64_t)h * vw + d) * p.value_size + i] *
               dv_heads[row * vw + d];
    } else {
      sum += dv_heads[row * vw + i];
    }
  }
  dv[((uint64_t)ki * p.batch_size + b) * p.value_size + i] = sum;
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_weights_v2(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t qw = nvk_mha_q_width(p);
  const uint32_t kw = nvk_mha_k_width(p);
  const uint32_t vw = nvk_mha_v_width(p);
  const uint64_t q_matrix_count =
      (uint64_t)p.head_count * p.query_projection_size * p.query_size;
  const uint64_t k_matrix_count =
      (uint64_t)p.head_count * p.key_projection_size * p.key_size;
  const uint64_t v_matrix_count =
      (uint64_t)p.head_count * p.value_projection_size * p.value_size;
  const uint64_t o_matrix_count = (uint64_t)p.head_count * p.output_size * vw;
  const uint64_t q_bias_count = p.use_projection_biases
                                    ? (uint64_t)p.head_count * p.query_projection_size
                                    : 0;
  const uint64_t k_bias_count = p.use_projection_biases
                                    ? (uint64_t)p.head_count * p.key_projection_size
                                    : 0;
  const uint64_t v_bias_count = p.use_projection_biases
                                    ? (uint64_t)p.head_count * p.value_projection_size
                                    : 0;
  const uint64_t o_bias_count = p.use_projection_biases
                                    ? (uint64_t)p.head_count * p.output_size
                                    : 0;
  const uint64_t q_end = q_matrix_count;
  const uint64_t k_end = q_end + k_matrix_count;
  const uint64_t v_end = k_end + v_matrix_count;
  const uint64_t o_end = v_end + o_matrix_count;
  const uint64_t qb_end = o_end + q_bias_count;
  const uint64_t kb_end = qb_end + k_bias_count;
  const uint64_t vb_end = kb_end + v_bias_count;
  const uint64_t ob_end = vb_end + o_bias_count;
  if (task >= ob_end) return;
  const float *queries = (const float *)(uintptr_t)p.queries;
  const float *keys = (const float *)(uintptr_t)p.keys;
  const float *values = (const float *)(uintptr_t)p.values;
  const float *dout = (const float *)(uintptr_t)p.dout;
  const float *contexts = (const float *)(uintptr_t)p.contexts;
  const float *dq_heads = (const float *)(uintptr_t)p.dq_heads;
  const float *dk_heads = (const float *)(uintptr_t)p.dk_heads;
  const float *dv_heads = (const float *)(uintptr_t)p.dv_heads;
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  const int32_t *klengths = (const int32_t *)(uintptr_t)p.key_lengths;
  float *dw = (float *)(uintptr_t)p.dweights;
  float sum = 0.0f;

  if (task < q_end) {
    const uint32_t i = (uint32_t)(task % p.query_size);
    const uint64_t hd = task / p.query_size;
    const uint32_t d = (uint32_t)(hd % p.query_projection_size);
    const uint32_t h = (uint32_t)(hd / p.query_projection_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
      for (uint32_t qi = 0; qi < length; ++qi) {
        const uint64_t row = nvk_mha_query_row(p, b, qi, h);
        const uint64_t x = ((uint64_t)qi * p.batch_size + b) * p.query_size + i;
        sum += dq_heads[row * qw + d] * queries[x];
      }
    }
  } else if (task < k_end) {
    const uint64_t local = task - q_end;
    const uint32_t i = (uint32_t)(local % p.key_size);
    const uint64_t hd = local / p.key_size;
    const uint32_t d = (uint32_t)(hd % p.key_projection_size);
    const uint32_t h = (uint32_t)(hd / p.key_projection_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(klengths[b], p.key_time_size);
      for (uint32_t ki = 0; ki < length; ++ki) {
        const uint64_t row = nvk_mha_key_row(p, b, ki, h);
        const uint64_t x = ((uint64_t)ki * p.batch_size + b) * p.key_size + i;
        sum += dk_heads[row * kw + d] * keys[x];
      }
    }
  } else if (task < v_end) {
    const uint64_t local = task - k_end;
    const uint32_t i = (uint32_t)(local % p.value_size);
    const uint64_t hd = local / p.value_size;
    const uint32_t d = (uint32_t)(hd % p.value_projection_size);
    const uint32_t h = (uint32_t)(hd / p.value_projection_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(klengths[b], p.key_time_size);
      for (uint32_t ki = 0; ki < length; ++ki) {
        const uint64_t row = nvk_mha_key_row(p, b, ki, h);
        const uint64_t x = ((uint64_t)ki * p.batch_size + b) * p.value_size + i;
        sum += dv_heads[row * vw + d] * values[x];
      }
    }
  } else if (task < o_end) {
    const uint64_t local = task - v_end;
    const uint32_t vi = (uint32_t)(local % vw);
    const uint64_t ho = local / vw;
    const uint32_t o = (uint32_t)(ho % p.output_size);
    const uint32_t h = (uint32_t)(ho / p.output_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
      for (uint32_t qi = 0; qi < length; ++qi) {
        const uint64_t row = nvk_mha_query_row(p, b, qi, h);
        const uint64_t dy = ((uint64_t)qi * p.batch_size + b) * p.output_size + o;
        sum += dout[dy] * contexts[row * vw + vi];
      }
    }
  } else if (task < qb_end) {
    const uint64_t local = task - o_end;
    const uint32_t d = (uint32_t)(local % p.query_projection_size);
    const uint32_t h = (uint32_t)(local / p.query_projection_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
      for (uint32_t qi = 0; qi < length; ++qi)
        sum += dq_heads[nvk_mha_query_row(p, b, qi, h) * qw + d];
    }
  } else if (task < kb_end) {
    const uint64_t local = task - qb_end;
    const uint32_t d = (uint32_t)(local % p.key_projection_size);
    const uint32_t h = (uint32_t)(local / p.key_projection_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(klengths[b], p.key_time_size);
      for (uint32_t ki = 0; ki < length; ++ki)
        sum += dk_heads[nvk_mha_key_row(p, b, ki, h) * kw + d];
    }
  } else if (task < vb_end) {
    const uint64_t local = task - kb_end;
    const uint32_t d = (uint32_t)(local % p.value_projection_size);
    const uint32_t h = (uint32_t)(local / p.value_projection_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(klengths[b], p.key_time_size);
      for (uint32_t ki = 0; ki < length; ++ki)
        sum += dv_heads[nvk_mha_key_row(p, b, ki, h) * vw + d];
    }
  } else if (task < ob_end) {
    const uint64_t local = task - vb_end;
    const uint32_t o = (uint32_t)(local % p.output_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t length = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
      for (uint32_t qi = 0; qi < length; ++qi)
        sum += dout[((uint64_t)qi * p.batch_size + b) * p.output_size + o];
    }
  }
  if (p.add_grad)
    dw[task] += sum;
  else
    dw[task] = sum;
}
