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

NVK_DEVICE_INLINE float nvk_mha_score(nvk_cudnn_mha_training_f32_params p,
                                      const float *q, const float *k,
                                      uint32_t b, uint32_t qi, uint32_t ki) {
  const uint64_t qbase = ((uint64_t)qi * p.batch_size + b) * p.query_size;
  const uint64_t kbase = ((uint64_t)ki * p.batch_size + b) * p.key_size;
  float dot = 0.0f;
  for (uint32_t d = 0; d < p.query_size; ++d)
    dot += q[qbase + d] * k[kbase + d];
  return p.scale * dot;
}

NVK_DEVICE_INLINE uint32_t nvk_mha_clamp_length(int32_t length, uint32_t maximum) {
  if (length <= 0) return 0;
  return (uint32_t)length > maximum ? maximum : (uint32_t)length;
}

extern "C" __global__ void nvk_cudnn_mha_train_forward_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t b = (uint32_t)(task / p.head_count);
  const uint32_t h = (uint32_t)(task % p.head_count);
  const uint32_t qi = p.query_time_index;
  const float *q = (const float *)(uintptr_t)p.queries;
  const float *k = (const float *)(uintptr_t)p.keys;
  const float *v = (const float *)(uintptr_t)p.values;
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  const int32_t *klengths = (const int32_t *)(uintptr_t)p.key_lengths;
  float *prob = (float *)(uintptr_t)p.probabilities;
  float *context = (float *)(uintptr_t)p.contexts;
  const uint64_t row = ((uint64_t)b * p.query_time_size + qi) * p.head_count + h;
  const uint64_t prob_base = row * p.key_time_size;
  const uint64_t context_base = row * p.value_size;
  for (uint32_t ki = 0; ki < p.key_time_size; ++ki)
    prob[prob_base + ki] = 0.0f;
  for (uint32_t vi = 0; vi < p.value_size; ++vi)
    context[context_base + vi] = 0.0f;

  const uint32_t qlen = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
  if (qi >= qlen) return;
  const uint32_t klen = nvk_mha_clamp_length(klengths[b], p.key_time_size);
  uint32_t lo = p.window_lo < klen ? p.window_lo : klen;
  uint32_t hi = p.window_hi < klen ? p.window_hi : klen;
  if (hi < lo) hi = lo;
  if (hi == lo) return;

  float maximum = -3.402823466e+38f;
  for (uint32_t ki = lo; ki < hi; ++ki) {
    const float s = nvk_mha_score(p, q, k, b, qi, ki);
    if (s > maximum) maximum = s;
  }
  float denominator = 0.0f;
  for (uint32_t ki = lo; ki < hi; ++ki) {
    const float e = nvk_mha_exp_f32(nvk_mha_score(p, q, k, b, qi, ki) - maximum);
    prob[prob_base + ki] = e;
    denominator += e;
  }
  if (denominator == 0.0f) return;
  for (uint32_t ki = lo; ki < hi; ++ki)
    prob[prob_base + ki] /= denominator;
  for (uint32_t vi = 0; vi < p.value_size; ++vi) {
    float sum = 0.0f;
    for (uint32_t ki = lo; ki < hi; ++ki) {
      const uint64_t vindex = ((uint64_t)ki * p.batch_size + b) * p.value_size + vi;
      sum += prob[prob_base + ki] * v[vindex];
    }
    context[context_base + vi] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_output_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.output_size;
  if (task >= task_count) return;
  const uint32_t b = (uint32_t)(task / p.output_size);
  const uint32_t o = (uint32_t)(task % p.output_size);
  const uint32_t qi = p.query_time_index;
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  if (qi >= nvk_mha_clamp_length(qlengths[b], p.query_time_size)) return;
  const float *weights = (const float *)(uintptr_t)p.weights;
  const float *context = (const float *)(uintptr_t)p.contexts;
  const float *residual = (const float *)(uintptr_t)p.residuals;
  float *output = (float *)(uintptr_t)p.output;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h) {
    const uint64_t row = ((uint64_t)b * p.query_time_size + qi) * p.head_count + h;
    const uint64_t matrix = ((uint64_t)h * p.output_size + o) * p.value_size;
    for (uint32_t vi = 0; vi < p.value_size; ++vi)
      sum += weights[matrix + vi] * context[row * p.value_size + vi];
    if (p.use_output_bias)
      sum += weights[(uint64_t)p.head_count * p.output_size * p.value_size +
                     (uint64_t)h * p.output_size + o];
  }
  const uint64_t out_index = ((uint64_t)qi * p.batch_size + b) * p.output_size + o;
  output[out_index] = sum + (residual ? residual[out_index] : 0.0f);
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_query_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t b = (uint32_t)(task / p.head_count);
  const uint32_t h = (uint32_t)(task % p.head_count);
  const float *q = (const float *)(uintptr_t)p.queries;
  const float *k = (const float *)(uintptr_t)p.keys;
  const float *v = (const float *)(uintptr_t)p.values;
  const float *dy = (const float *)(uintptr_t)p.dout;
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
    const uint64_t row = ((uint64_t)b * p.query_time_size + qi) * p.head_count + h;
    const uint64_t pbase = row * p.key_time_size;
    const uint64_t cbase = row * p.value_size;
    const uint64_t dcontext_base = cbase;
    const uint64_t dqbase = (((uint64_t)b * p.query_time_size + qi) * p.head_count + h) * p.query_size;
    const uint64_t dybase = ((uint64_t)qi * p.batch_size + b) * p.output_size;
    for (uint32_t vi = 0; vi < p.value_size; ++vi) {
      float sum = 0.0f;
      for (uint32_t o = 0; o < p.output_size; ++o)
        sum += weights[((uint64_t)h * p.output_size + o) * p.value_size + vi] * dy[dybase + o];
      dcontext[dcontext_base + vi] = qi < qlen ? sum : 0.0f;
    }
    for (uint32_t ki = 0; ki < p.key_time_size; ++ki)
      dscore[pbase + ki] = 0.0f;
    if (qi >= qlen) {
      for (uint32_t d = 0; d < p.query_size; ++d) dq[dqbase + d] = 0.0f;
      continue;
    }
    float mean = 0.0f;
    for (uint32_t ki = 0; ki < klen; ++ki) {
      float value_dot = 0.0f;
      const uint64_t vbase = ((uint64_t)ki * p.batch_size + b) * p.value_size;
      for (uint32_t vi = 0; vi < p.value_size; ++vi)
        value_dot += dcontext[dcontext_base + vi] * v[vbase + vi];
      mean += prob[pbase + ki] * value_dot;
    }
    for (uint32_t ki = 0; ki < klen; ++ki) {
      float value_dot = 0.0f;
      const uint64_t vbase = ((uint64_t)ki * p.batch_size + b) * p.value_size;
      for (uint32_t vi = 0; vi < p.value_size; ++vi)
        value_dot += dcontext[dcontext_base + vi] * v[vbase + vi];
      dscore[pbase + ki] = prob[pbase + ki] * (value_dot - mean);
    }
    const uint64_t qbase = ((uint64_t)qi * p.batch_size + b) * p.query_size;
    for (uint32_t d = 0; d < p.query_size; ++d) {
      float sum = 0.0f;
      for (uint32_t ki = 0; ki < klen; ++ki) {
        const uint64_t kbase = ((uint64_t)ki * p.batch_size + b) * p.key_size;
        sum += dscore[pbase + ki] * k[kbase + d];
      }
      dq[dqbase + d] = p.scale * sum;
    }
    (void)context;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_kv_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.key_time_size * p.head_count;
  if (task >= task_count) return;
  const uint32_t h = (uint32_t)(task % p.head_count);
  const uint64_t key_sample = task / p.head_count;
  const uint32_t ki = (uint32_t)(key_sample % p.key_time_size);
  const uint32_t b = (uint32_t)(key_sample / p.key_time_size);
  const float *q = (const float *)(uintptr_t)p.queries;
  const float *prob = (const float *)(uintptr_t)p.probabilities;
  const float *dcontext = (const float *)(uintptr_t)p.dcontexts;
  const float *dscore = (const float *)(uintptr_t)p.dscores;
  const int32_t *klengths = (const int32_t *)(uintptr_t)p.key_lengths;
  float *dk = (float *)(uintptr_t)p.dk_heads;
  float *dv = (float *)(uintptr_t)p.dv_heads;
  const uint32_t klen = nvk_mha_clamp_length(klengths[b], p.key_time_size);
  const uint64_t kvrow = ((uint64_t)b * p.key_time_size + ki) * p.head_count + h;
  const uint64_t dkbase = kvrow * p.key_size;
  const uint64_t dvbase = kvrow * p.value_size;
  if (ki >= klen) {
    for (uint32_t d = 0; d < p.key_size; ++d) dk[dkbase + d] = 0.0f;
    for (uint32_t vi = 0; vi < p.value_size; ++vi) dv[dvbase + vi] = 0.0f;
    return;
  }
  for (uint32_t d = 0; d < p.key_size; ++d) {
    float sum = 0.0f;
    for (uint32_t qi = 0; qi < p.query_time_size; ++qi) {
      const uint64_t row = ((uint64_t)b * p.query_time_size + qi) * p.head_count + h;
      const uint64_t qbase = ((uint64_t)qi * p.batch_size + b) * p.query_size;
      sum += dscore[row * p.key_time_size + ki] * q[qbase + d];
    }
    dk[dkbase + d] = p.scale * sum;
  }
  for (uint32_t vi = 0; vi < p.value_size; ++vi) {
    float sum = 0.0f;
    for (uint32_t qi = 0; qi < p.query_time_size; ++qi) {
      const uint64_t row = ((uint64_t)b * p.query_time_size + qi) * p.head_count + h;
      sum += prob[row * p.key_time_size + ki] * dcontext[row * p.value_size + vi];
    }
    dv[dvbase + vi] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_reduce_q_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.query_time_size * p.query_size;
  if (task >= task_count) return;
  const uint32_t d = (uint32_t)(task % p.query_size);
  const uint64_t bq = task / p.query_size;
  const uint32_t b = (uint32_t)(bq / p.query_time_size);
  const uint32_t qi = (uint32_t)(bq % p.query_time_size);
  const float *dq_heads = (const float *)(uintptr_t)p.dq_heads;
  float *dq = (float *)(uintptr_t)p.dqueries;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h) {
    const uint64_t index = (((uint64_t)b * p.query_time_size + qi) * p.head_count + h) * p.query_size + d;
    sum += dq_heads[index];
  }
  dq[((uint64_t)qi * p.batch_size + b) * p.query_size + d] = sum;
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_reduce_k_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.key_time_size * p.key_size;
  if (task >= task_count) return;
  const uint32_t d = (uint32_t)(task % p.key_size);
  const uint64_t bk = task / p.key_size;
  const uint32_t b = (uint32_t)(bk / p.key_time_size);
  const uint32_t ki = (uint32_t)(bk % p.key_time_size);
  const float *dk_heads = (const float *)(uintptr_t)p.dk_heads;
  float *dk = (float *)(uintptr_t)p.dkeys;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h)
    sum += dk_heads[((uint64_t)b * p.key_time_size + ki) * p.head_count * p.key_size +
                    (uint64_t)h * p.key_size + d];
  dk[((uint64_t)ki * p.batch_size + b) * p.key_size + d] = sum;
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_reduce_v_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t task_count = (uint64_t)p.batch_size * p.key_time_size * p.value_size;
  if (task >= task_count) return;
  const uint32_t vi = (uint32_t)(task % p.value_size);
  const uint64_t bk = task / p.value_size;
  const uint32_t b = (uint32_t)(bk / p.key_time_size);
  const uint32_t ki = (uint32_t)(bk % p.key_time_size);
  const float *dv_heads = (const float *)(uintptr_t)p.dv_heads;
  float *dv = (float *)(uintptr_t)p.dvalues;
  float sum = 0.0f;
  for (uint32_t h = 0; h < p.head_count; ++h)
    sum += dv_heads[((uint64_t)b * p.key_time_size + ki) * p.head_count * p.value_size +
                    (uint64_t)h * p.value_size + vi];
  dv[((uint64_t)ki * p.batch_size + b) * p.value_size + vi] = sum;
}

extern "C" __global__ void nvk_cudnn_mha_train_bwd_weights_v1(
    const nvk_cudnn_mha_training_f32_params p) {
  const uint64_t task = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t matrix_count = (uint64_t)p.head_count * p.output_size * p.value_size;
  const uint64_t bias_count = p.use_output_bias ? (uint64_t)p.head_count * p.output_size : 0;
  const uint64_t task_count = matrix_count + bias_count;
  if (task >= task_count) return;
  const int32_t *qlengths = (const int32_t *)(uintptr_t)p.query_lengths;
  const float *dy = (const float *)(uintptr_t)p.dout;
  const float *context = (const float *)(uintptr_t)p.contexts;
  float *dw = (float *)(uintptr_t)p.dweights;
  float sum = 0.0f;
  if (task < matrix_count) {
    const uint32_t vi = (uint32_t)(task % p.value_size);
    const uint64_t ho = task / p.value_size;
    const uint32_t o = (uint32_t)(ho % p.output_size);
    const uint32_t h = (uint32_t)(ho / p.output_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t qlen = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
      for (uint32_t qi = 0; qi < qlen; ++qi) {
        const uint64_t row = ((uint64_t)b * p.query_time_size + qi) * p.head_count + h;
        const uint64_t dybase = ((uint64_t)qi * p.batch_size + b) * p.output_size;
        sum += dy[dybase + o] * context[row * p.value_size + vi];
      }
    }
  } else {
    const uint64_t bias_index = task - matrix_count;
    const uint32_t o = (uint32_t)(bias_index % p.output_size);
    for (uint32_t b = 0; b < p.batch_size; ++b) {
      const uint32_t qlen = nvk_mha_clamp_length(qlengths[b], p.query_time_size);
      for (uint32_t qi = 0; qi < qlen; ++qi) {
        const uint64_t dybase = ((uint64_t)qi * p.batch_size + b) * p.output_size;
        sum += dy[dybase + o];
      }
    }
  }
  if (p.add_grad)
    dw[task] += sum;
  else
    dw[task] = sum;
}
