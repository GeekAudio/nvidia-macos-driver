#include "sdpa_device.h"

DEVICE float max_value(float a, float b) {
  float result;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

DEVICE float log2_value(float value) {
  float result;
  asm("lg2.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

DEVICE float reduce(float value, float *scratch, bool maximum) {
  const unsigned lane = threadIdx.x;
  scratch[lane] = value;
  __syncthreads();
  for (unsigned step = NVK_CUDNN_SDPA_THREADS / 2; step; step >>= 1) {
    if (lane < step)
      scratch[lane] = maximum ? max_value(scratch[lane], scratch[lane + step])
                              : scratch[lane] + scratch[lane + step];
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

DEVICE void sdpa_forward_impl(
    const nvk_cudnn_sdpa_forward_params &p,
    const nvk_cudnn_sdpa_bias_tensor *bias,
    const nvk_cudnn_sdpa_forward_sink_params *sink) {
  __attribute__((shared)) float scratch[NVK_CUDNN_SDPA_THREADS];
  __attribute__((shared)) float probabilities[NVK_CUDNN_SDPA_THREADS];
  const unsigned lane = threadIdx.x;
  const unsigned column = blockIdx.y * NVK_CUDNN_SDPA_THREADS + lane;
  const unsigned row = blockIdx.x;
  const unsigned query = row % p.query_length;
  const unsigned head = row / p.query_length % p.query_heads;
  const uint64_t batch = row / p.query_length / p.query_heads;
  const unsigned key_head = head / (p.query_heads / p.key_heads);
  const unsigned value_head = head / (p.query_heads / p.value_heads);
  const KeyRange keys = key_range(p, batch, query);
  const uint64_t first = keys.first, last = keys.last;
  const float scale = attention_scale(p);
  const DropoutRng rng = dropout_rng(p.dropout);
  dump_dropout(p, rng, batch, head, query, row);
  const uint64_t q_offset = row_offset(p, NVK_SDPA_Q, batch, head, query);
  const bool has_sink = sink && sink->sink_address;
  const float sink_value = has_sink
      ? ((const float *)sink->sink_address)[head * sink->sink_head_stride]
      : -__builtin_inff();
  float row_max = sink_value;
  float row_sum = has_sink ? 1.0f : 0.0f;
  float weighted_value = 0.0f;

  // Merge each tile into the same softmax normalization. Shared storage
  // stays constant as the key sequence grows.
  for (uint64_t tile = first; tile < last; tile += NVK_CUDNN_SDPA_THREADS) {
    const uint64_t token = tile + lane;
    float score = -__builtin_inff();
    if (token < last) {
      score = 0.0f;
      const uint64_t offset = row_offset(p, NVK_SDPA_K, batch, key_head, (unsigned)token);
      for (unsigned d = 0; d < p.qk_depth; ++d) {
        const float q = load_value(p.addresses[NVK_SDPA_Q],
            q_offset + d * p.strides[NVK_SDPA_Q][3], p.types[NVK_SDPA_Q]);
        const float k = load_value(p.addresses[NVK_SDPA_K],
            offset + d * p.strides[NVK_SDPA_K][3], p.types[NVK_SDPA_K]);
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(score) : "f"(q), "f"(k));
      }
      score *= scale;
      if (bias && bias->address) {
        const uint64_t bias_offset = batch * bias->strides[0] +
            head * bias->strides[1] + query * bias->strides[2] +
            token * bias->strides[3];
        score += load_value(bias->address, bias_offset, bias->type);
      }
    }
    const float tile_max = reduce(score, scratch, true);
    const float new_max = max_value(row_max, tile_max);
    const bool empty_row = new_max == -__builtin_inff();
    const float previous_weight = row_sum == 0.0f ? 0.0f : exp_value(row_max - new_max);
    const float weight = token < last && !empty_row ? exp_value(score - new_max) : 0.0f;
    probabilities[lane] = token < last && dropout_keep(rng, (uint64_t)row * p.kv_length + token)
        ? weight * rng.inverse_keep : 0.0f;
    row_sum = row_sum * previous_weight + reduce(weight, scratch, false);
    row_max = new_max;

    if (column < p.value_depth) {
      weighted_value *= previous_weight;
      for (unsigned i = 0; i < NVK_CUDNN_SDPA_THREADS && tile + i < last; ++i) {
        if ((p.dropout.seed_address || (bias && bias->address)) &&
            probabilities[i] == 0.0f)
          continue;
        const uint64_t offset = row_offset(p, NVK_SDPA_V, batch, value_head,
                                           (unsigned)(tile + i));
        const float v = load_value(p.addresses[NVK_SDPA_V],
            offset + column * p.strides[NVK_SDPA_V][3], p.types[NVK_SDPA_V]);
        const float probability = probabilities[i];
        asm("fma.rn.f32 %0, %1, %2, %0;"
            : "+f"(weighted_value) : "f"(probability), "f"(v));
      }
    }
    __syncthreads();
  }

  if (column < p.value_depth) {
    const uint64_t offset = row_offset(p, NVK_SDPA_O, batch, head, query);
    const float value = first >= last || row_sum == 0.0f
        ? 0.0f : weighted_value / row_sum;
    store_value(p.addresses[NVK_SDPA_O], offset + column * p.strides[NVK_SDPA_O][3],
                p.types[NVK_SDPA_O], value);
  }
  if (column == 0) {
    if (p.addresses[NVK_SDPA_STATS]) {
      const float log_sum = log2_value(row_sum);
      const float stats = p.stats_log2 ? row_max * 1.4426950408889634f + log_sum
                                      : row_max + log_sum * 0.6931471805599453f;
      ((float *)p.addresses[NVK_SDPA_STATS])[row_offset(p, NVK_SDPA_STATS, batch, head, query)] = stats;
    }
    if (p.addresses[NVK_SDPA_MAX])
      ((float *)p.addresses[NVK_SDPA_MAX])[row_offset(p, NVK_SDPA_MAX, batch, head, query)] = row_max;
    if (p.addresses[NVK_SDPA_SUM_EXP])
      ((float *)p.addresses[NVK_SDPA_SUM_EXP])[row_offset(p, NVK_SDPA_SUM_EXP, batch, head, query)] = row_sum;
  }
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward(nvk_cudnn_sdpa_forward_params p) {
  sdpa_forward_impl(p, nullptr, nullptr);
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward_bias_v1(nvk_cudnn_sdpa_forward_bias_params p) {
  sdpa_forward_impl(p.base, &p.bias, nullptr);
}

extern "C" __global__ void
nvk_cudnn_sdpa_forward_sink_v1(nvk_cudnn_sdpa_forward_sink_params p) {
  sdpa_forward_impl(p.base.base, &p.base.bias, &p);
}
