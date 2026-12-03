#include "sdpa_backward_abi.h"
#include "sdpa_device.h"

DEVICE float multiply_add(float sum, float a, float b) {
  asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a), "f"(b));
  return sum;
}

DEVICE uint64_t gradient_offset(const nvk_cudnn_sdpa_backward_params &p,
                                unsigned role, uint64_t batch, unsigned head,
                                unsigned token) {
  return batch * p.strides[role][0] + head * p.strides[role][1] +
         token * p.strides[role][2];
}

DEVICE float load_element(const nvk_cudnn_sdpa_forward_params &p, unsigned role,
                          uint64_t row, unsigned column) {
  return load_value(p.addresses[role], row + column * p.strides[role][3], p.types[role]);
}

DEVICE float output_dot(const nvk_cudnn_sdpa_backward_params &p,
                        uint64_t do_row, unsigned role, uint64_t row) {
  float sum = 0.0f;
  for (unsigned column = 0; column < p.attention.value_depth; ++column) {
    const float a = load_value(p.addresses[NVK_SDPA_DO],
        do_row + column * p.strides[NVK_SDPA_DO][3], p.types[NVK_SDPA_DO]);
    sum = multiply_add(sum, a, load_element(p.attention, role, row, column));
  }
  return sum;
}

DEVICE float probability(const nvk_cudnn_sdpa_forward_params &p, uint64_t batch,
                          unsigned head, unsigned query, unsigned key,
                          float scale) {
  const unsigned kh = head / (p.query_heads / p.key_heads);
  const uint64_t q_row = row_offset(p, NVK_SDPA_Q, batch, head, query);
  const uint64_t k_row = row_offset(p, NVK_SDPA_K, batch, kh, key);
  float dot = 0.0f;
  for (unsigned column = 0; column < p.qk_depth; ++column)
    dot = multiply_add(dot, load_element(p, NVK_SDPA_Q, q_row, column),
                       load_element(p, NVK_SDPA_K, k_row, column));
  const uint64_t stats_row = row_offset(p, NVK_SDPA_STATS, batch, head, query);
  const float lse = ((const float *)p.addresses[NVK_SDPA_STATS])[stats_row];
  return exp_value(dot * scale - lse);
}

DEVICE float score_gradient(const nvk_cudnn_sdpa_backward_params &p, uint64_t batch,
                             unsigned head, unsigned key, uint64_t do_row,
                             float prob, float delta, float scale, float multiplier) {
  const auto &a = p.attention;
  const unsigned vh = head / (a.query_heads / a.value_heads);
  const uint64_t v_row = row_offset(a, NVK_SDPA_V, batch, vh, key);
  const float dprob = multiplier == 0.0f ? 0.0f :
      output_dot(p, do_row, NVK_SDPA_V, v_row) * multiplier;
  return scale * prob * (dprob - delta);
}

DEVICE void store_gradient(const nvk_cudnn_sdpa_backward_params &p, unsigned role,
                           uint64_t batch, unsigned head, unsigned token,
                           unsigned column, float result) {
  const uint64_t row = gradient_offset(p, role, batch, head, token);
  store_value(p.addresses[role], row + column * p.strides[role][3],
              p.types[role], result);
}

DEVICE void save_intermediate(const nvk_cudnn_sdpa_backward_params &p, unsigned role,
                              uint64_t batch, unsigned head, unsigned query,
                              unsigned column, float value) {
  const auto &stride = p.saved_strides[role];
  const uint64_t offset = batch * stride[0] + head * stride[1] +
                          query * stride[2] + column * stride[3];
  ((float *)p.saved_addresses[role])[offset] = value;
}

extern "C" __global__ void
nvk_cudnn_sdpa_backward_q(nvk_cudnn_sdpa_backward_params p) {
  __attribute__((shared)) float weights[NVK_CUDNN_SDPA_THREADS];
  __attribute__((shared)) float delta;
  const auto &a = p.attention;
  const unsigned row = blockIdx.x;
  const unsigned query = row % a.query_length;
  const unsigned head = row / a.query_length % a.query_heads;
  const uint64_t batch = row / a.query_length / a.query_heads;
  const unsigned lane = threadIdx.x;
  const unsigned column = blockIdx.y * NVK_CUDNN_SDPA_THREADS + lane;
  const unsigned kh = head / (a.query_heads / a.key_heads);
  const KeyRange keys = key_range(a, batch, query);
  const float scale = attention_scale(a);
  const DropoutRng rng = dropout_rng(a.dropout);
  dump_dropout(a, rng, batch, head, query, row);
  const uint64_t do_row = gradient_offset(p, NVK_SDPA_DO, batch, head, query);
  float result = 0.0f;
  if (lane == 0 && (keys.first < keys.last ||
                    (blockIdx.y == 0 && p.saved_addresses[NVK_SDPA_DELTA]))) {
    const uint64_t o_row = row_offset(a, NVK_SDPA_O, batch, head, query);
    delta = output_dot(p, do_row, NVK_SDPA_O, o_row);
    if (blockIdx.y == 0 && p.saved_addresses[NVK_SDPA_DELTA])
      save_intermediate(p, NVK_SDPA_DELTA, batch, head, query, 0,
                        delta * (1.0f - (float)rng.threshold * 0x1p-32f));
  }
  if (keys.first < keys.last) {
    __syncthreads();
    for (uint64_t tile = keys.first; tile < keys.last; tile += NVK_CUDNN_SDPA_THREADS) {
      const uint64_t key = tile + lane;
      float weight = 0.0f;
      if (key < keys.last) {
        const float prob = probability(a, batch, head, query, (unsigned)key, scale);
        const float multiplier = dropout_keep(rng, (uint64_t)row * a.kv_length + key)
            ? rng.inverse_keep : 0.0f;
        weight = score_gradient(p, batch, head, (unsigned)key, do_row, prob, delta, scale, multiplier);
      }
      weights[lane] = weight;
      __syncthreads();
      if (column < a.qk_depth)
        for (unsigned i = 0; i < NVK_CUDNN_SDPA_THREADS && tile + i < keys.last; ++i) {
          const uint64_t k_row = row_offset(a, NVK_SDPA_K, batch, kh, (unsigned)(tile + i));
          result = multiply_add(result, weights[i], load_element(a, NVK_SDPA_K, k_row, column));
        }
      __syncthreads();
    }
  }
  if (column < a.qk_depth) {
    if (p.saved_addresses[NVK_SDPA_DQ_ACCUM])
      save_intermediate(p, NVK_SDPA_DQ_ACCUM, batch, head, query, column, result);
    store_gradient(p, NVK_SDPA_DQ, batch, head, query, column, result);
  }
}

template <unsigned Role>
DEVICE void backward_kv(const nvk_cudnn_sdpa_backward_params &p, float *weights) {
  const auto &a = p.attention;
  constexpr bool value_gradient = Role == NVK_SDPA_DV;
  const unsigned heads = value_gradient ? a.value_heads : a.key_heads;
  const unsigned width = value_gradient ? a.value_depth : a.qk_depth;
  const unsigned row = blockIdx.x;
  const unsigned key = row % a.kv_length;
  const unsigned head = row / a.kv_length % heads;
  const uint64_t batch = row / a.kv_length / heads;
  const unsigned lane = threadIdx.x;
  const unsigned column = blockIdx.y * NVK_CUDNN_SDPA_THREADS + lane;
  const unsigned group = a.query_heads / heads;
  const unsigned queries = padding_length(a, 0, batch, a.query_length);
  const float scale = attention_scale(a);
  const DropoutRng rng = dropout_rng(a.dropout);
  float result = 0.0f;

  // A single block owns each gradient tile and gathers across its query
  // head group, so grouped heads need no atomics or separate reduction.
  if (key < padding_length(a, 1, batch, a.kv_length))
    for (unsigned h = head * group; h < (head + 1) * group; ++h) {
      for (uint64_t tile = 0; tile < queries; tile += NVK_CUDNN_SDPA_THREADS) {
        const uint64_t query = tile + lane;
        float weight = 0.0f;
        if (query < queries) {
          const KeyRange keys = key_range(a, batch, (unsigned)query);
          if (key >= keys.first && key < keys.last) {
            const uint64_t query_row = (batch * a.query_heads + h) * a.query_length + query;
            const float multiplier = dropout_keep(rng, query_row * a.kv_length + key)
                ? rng.inverse_keep : 0.0f;
            weight = probability(a, batch, h, (unsigned)query, key, scale);
            if (value_gradient) {
              weight *= multiplier;
            } else {
              const uint64_t do_row = gradient_offset(p, NVK_SDPA_DO, batch, h, (unsigned)query);
              const uint64_t o_row = row_offset(a, NVK_SDPA_O, batch, h, (unsigned)query);
              const float delta = output_dot(p, do_row, NVK_SDPA_O, o_row);
              weight = score_gradient(p, batch, h, key, do_row, weight, delta, scale, multiplier);
            }
          }
        }
        weights[lane] = weight;
        __syncthreads();
        if (column < width)
          for (unsigned i = 0; i < NVK_CUDNN_SDPA_THREADS && tile + i < queries; ++i) {
            if (weights[i] == 0.0f)
              continue;
            float input;
            if (value_gradient) {
              const uint64_t do_row = gradient_offset(p, NVK_SDPA_DO, batch, h, (unsigned)(tile + i));
              input = load_value(p.addresses[NVK_SDPA_DO],
                  do_row + column * p.strides[NVK_SDPA_DO][3], p.types[NVK_SDPA_DO]);
            } else {
              const uint64_t q_row = row_offset(a, NVK_SDPA_Q, batch, h, (unsigned)(tile + i));
              input = load_element(a, NVK_SDPA_Q, q_row, column);
            }
            result = multiply_add(result, weights[i], input);
          }
        __syncthreads();
      }
    }
  if (column < width)
    store_gradient(p, Role, batch, head, key, column, result);
}

extern "C" __global__ void
nvk_cudnn_sdpa_backward_k(nvk_cudnn_sdpa_backward_params p) {
  __attribute__((shared)) float weights[NVK_CUDNN_SDPA_THREADS];
  backward_kv<NVK_SDPA_DK>(p, weights);
}

extern "C" __global__ void
nvk_cudnn_sdpa_backward_v(nvk_cudnn_sdpa_backward_params p) {
  __attribute__((shared)) float weights[NVK_CUDNN_SDPA_THREADS];
  backward_kv<NVK_SDPA_DV>(p, weights);
}
