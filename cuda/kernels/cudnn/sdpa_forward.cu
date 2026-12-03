#include "sdpa_forward_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE uint64_t row_offset(const nvk_cudnn_sdpa_forward_params &p,
                           unsigned tensor, uint64_t batch, unsigned head,
                           unsigned token) {
  return batch * p.strides[tensor][0] + head * p.strides[tensor][1] +
      token * p.strides[tensor][2];
}

DEVICE float load_value(uint64_t address, uint64_t offset, uint32_t type) {
  if (type == 0) // CUDNN_DATA_FLOAT
    return ((const float *)address)[offset];
  const uint16_t bits = ((const uint16_t *)address)[offset];
  float value;
  if (type == 2) // CUDNN_DATA_HALF
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  else
    asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

DEVICE void store_value(uint64_t address, uint64_t offset, uint32_t type,
                        float value) {
  if (type == 0) {
    ((float *)address)[offset] = value;
    return;
  }
  uint16_t bits;
  if (type == 2)
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  ((uint16_t *)address)[offset] = bits;
}

DEVICE unsigned sequence_length(uint64_t address, uint64_t stride, uint32_t type,
                                uint64_t batch, unsigned capacity, unsigned host_length) {
  if (!address)
    return host_length < capacity ? host_length : capacity;
  const uint64_t offset = batch * stride;
  const int64_t length = type == 4 // CUDNN_DATA_INT32
      ? ((const int32_t *)address)[offset] : ((const int64_t *)address)[offset];
  return length <= 0 ? 0u : length < capacity ? (unsigned)length : capacity;
}

DEVICE unsigned padding_length(const nvk_cudnn_sdpa_forward_params &p,
                               unsigned index, uint64_t batch, unsigned capacity) {
  return sequence_length(p.length_addresses[index], p.length_batch_strides[index],
                         p.length_types[index], batch, capacity, capacity);
}

DEVICE int64_t band_shift(const nvk_cudnn_sdpa_forward_params &p,
                          const nvk_cudnn_sdpa_band &band, uint64_t batch) {
  if (!band.shifted)
    return 0;
  const auto &q = band.lengths[0];
  const auto &kv = band.lengths[1];
  const int64_t q_length = sequence_length(q.address, q.batch_stride, q.type,
                                           batch, p.query_length, q.host_length);
  const int64_t kv_length = sequence_length(kv.address, kv.batch_stride, kv.type,
                                            batch, p.kv_length, kv.host_length);
  return kv_length - q_length;
}

DEVICE float max_value(float a, float b) {
  float result;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

DEVICE float exp_value(float value) {
  float result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(value * 1.4426950408889634f));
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

extern "C" __global__ void
nvk_cudnn_sdpa_forward(nvk_cudnn_sdpa_forward_params p) {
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
  const int64_t keys = query < padding_length(p, 0, batch, p.query_length)
      ? padding_length(p, 1, batch, p.kv_length) : 0u;
  const auto &left = p.bands[NVK_SDPA_BAND_LEFT];
  const auto &right = p.bands[NVK_SDPA_BAND_RIGHT];
  // The left comparison is strict. The right comparison includes the diagonal.
  const int64_t lower = left.present ? query + band_shift(p, left, batch) - left.bound + 1 : 0;
  const int64_t upper = right.present ? query + band_shift(p, right, batch) + right.bound + 1 : keys;
  const uint64_t first = lower > 0 ? (uint64_t)lower : 0;
  const int64_t end = upper < keys ? upper : keys;
  const uint64_t last = end > 0 ? (uint64_t)end : 0;
  float scale = p.host_scale;
  if (p.device_scale)
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(scale) : "l"(p.device_scale));
  const uint64_t q_offset = row_offset(p, NVK_SDPA_Q, batch, head, query);
  float row_max = -__builtin_inff();
  float row_sum = 0.0f;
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
    }
    const float new_max = max_value(row_max, reduce(score, scratch, true));
    const float previous_weight = row_sum == 0.0f ? 0.0f : exp_value(row_max - new_max);
    const float weight = token < last ? exp_value(score - new_max) : 0.0f;
    probabilities[lane] = weight;
    row_sum = row_sum * previous_weight + reduce(weight, scratch, false);
    row_max = new_max;

    if (column < p.value_depth) {
      weighted_value *= previous_weight;
      for (unsigned i = 0; i < NVK_CUDNN_SDPA_THREADS && tile + i < last; ++i) {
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
    const float value = first >= last ? 0.0f : weighted_value / row_sum;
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
