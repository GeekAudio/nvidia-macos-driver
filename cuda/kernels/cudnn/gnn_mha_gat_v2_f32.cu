#include "gnn_mha_gat_v2_f32_abi.h"

#include <stdint.h>

static __device__ __forceinline__ int64_t gatv2_index(uint64_t address,
                                                       uint64_t position,
                                                       uint32_t width) {
  if (width == 4)
    return (int64_t)((const int32_t *)(uintptr_t)address)[position];
  return ((const int64_t *)(uintptr_t)address)[position];
}

static __device__ __forceinline__ float gatv2_exp(float value) {
  float result;
  asm volatile("ex2.approx.ftz.f32 %0, %1;"
               : "=f"(result)
               : "f"(value * 1.4426950408889634f));
  return result;
}

static __device__ __forceinline__ float gatv2_activate(
    float value, const nvk_cudnn_gnn_mha_gat_v2_params *params) {
  switch (params->activation) {
  case 1:
    return value > 0.0f ? value : 0.0f;
  case 2:
    return 1.0f / (1.0f + gatv2_exp(-value));
  case 3:
    return 2.0f / (1.0f + gatv2_exp(-2.0f * value)) - 1.0f;
  case 4:
    return value >= 0.0f ? value : gatv2_exp(value) - 1.0f;
  case 5:
    return value * params->activation_alpha;
  case 6:
    return value >= 0.0f ? value : value * params->activation_alpha;
  default:
    return value;
  }
}

static __device__ __forceinline__ int64_t gatv2_edge_row(
    const nvk_cudnn_gnn_mha_gat_v2_params *params, int64_t edge) {
  return params->map_csc_to_coo
             ? gatv2_index(params->map_csc_to_coo, (uint64_t)edge,
                           params->index_width)
             : edge;
}

static __device__ __forceinline__ float gatv2_activated_feature(
    const nvk_cudnn_gnn_mha_gat_v2_params *params, int64_t destination,
    int64_t source, int64_t edge_row, uint32_t feature) {
  const float *src = (const float *)(uintptr_t)params->src_features;
  const float *dst = (const float *)(uintptr_t)params->dst_features;
  float value = src[(uint64_t)source * params->dim_node + feature] +
                dst[(uint64_t)destination * params->dim_node + feature];
  if (params->edge_features)
    value += ((const float *)(uintptr_t)params->edge_features)
        [(uint64_t)edge_row * params->dim_node + feature];
  return gatv2_activate(value, params);
}

static __device__ __forceinline__ float gatv2_logit_from_acts(
    const nvk_cudnn_gnn_mha_gat_v2_params *params, uint32_t head,
    int64_t edge_row) {
  const float *acts = (const float *)(uintptr_t)params->act_scores;
  const float *weights = (const float *)(uintptr_t)params->attn_weights;
  const uint32_t feature_base = head * params->dim_head;
  float logit = 0.0f;
  for (uint32_t channel = 0; channel < params->dim_head; ++channel) {
    const uint32_t feature = feature_base + channel;
    logit += acts[(uint64_t)edge_row * params->dim_node + feature] *
             weights[feature];
  }
  return logit;
}

extern "C" __global__ void nvk_cudnn_gnn_mha_gat_v2_scores_f32_v1(
    const nvk_cudnn_gnn_mha_gat_v2_params params) {
  const uint64_t total = (uint64_t)params.n_dst_nodes * params.num_heads;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t edge_count = (uint64_t)params.n_indices;
  float *scores = (float *)(uintptr_t)params.sm_scores;
  float *acts = (float *)(uintptr_t)params.act_scores;

  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    const int64_t destination = (int64_t)(linear / params.num_heads);
    const uint32_t head = (uint32_t)(linear % params.num_heads);
    const int64_t begin =
        gatv2_index(params.csc_offsets, (uint64_t)destination,
                    params.index_width);
    const int64_t end =
        gatv2_index(params.csc_offsets, (uint64_t)destination + 1u,
                    params.index_width);
    if (begin < 0 || end < begin || (uint64_t)end > edge_count ||
        begin == end)
      continue;

    float maximum = -__builtin_inff();
    bool has_nan = false;
    const uint32_t feature_base = head * params.dim_head;
    const float *weights = (const float *)(uintptr_t)params.attn_weights;
    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t source =
          gatv2_index(params.csc_indices, (uint64_t)edge,
                      params.index_width);
      const int64_t edge_row = gatv2_edge_row(&params, edge);
      float logit = 0.0f;
      if (source < 0 || source >= params.n_src_nodes || edge_row < 0 ||
          (uint64_t)edge_row >= edge_count) {
        has_nan = true;
        continue;
      }
      for (uint32_t channel = 0; channel < params.dim_head; ++channel) {
        const uint32_t feature = feature_base + channel;
        const float activated = gatv2_activated_feature(
            &params, destination, source, edge_row, feature);
        acts[(uint64_t)edge_row * params.dim_node + feature] = activated;
        logit += activated * weights[feature];
      }
      if (logit != logit)
        has_nan = true;
      else if (logit > maximum)
        maximum = logit;
    }
    if (has_nan)
      maximum = __builtin_nanf("");

    float denominator = 0.0f;
    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t edge_row = gatv2_edge_row(&params, edge);
      if (edge_row < 0 || (uint64_t)edge_row >= edge_count)
        continue;
      denominator += gatv2_exp(
          gatv2_logit_from_acts(&params, head, edge_row) - maximum);
    }

    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t edge_row = gatv2_edge_row(&params, edge);
      if (edge_row < 0 || (uint64_t)edge_row >= edge_count)
        continue;
      const uint64_t score_index = (uint64_t)head * edge_count +
                                   (uint64_t)edge_row;
      const float logit = gatv2_logit_from_acts(&params, head, edge_row);
      scores[score_index] = logit;
      scores[(uint64_t)params.num_heads * edge_count + score_index] =
          gatv2_exp(logit - maximum) / denominator;
    }
  }
}

extern "C" __global__ void nvk_cudnn_gnn_mha_gat_v2_output_f32_v1(
    const nvk_cudnn_gnn_mha_gat_v2_params params) {
  const uint32_t output_width =
      params.concat_heads ? params.dim_node : params.dim_head;
  const uint64_t total = (uint64_t)params.n_dst_nodes * output_width;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t edge_count = (uint64_t)params.n_indices;
  const float *scores = (const float *)(uintptr_t)params.sm_scores;
  const float *dropout = (const float *)(uintptr_t)params.dropout_mask;
  const float *src = (const float *)(uintptr_t)params.src_features;
  float *output = (float *)(uintptr_t)params.output;

  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    const int64_t destination = (int64_t)(linear / output_width);
    const uint32_t output_feature = (uint32_t)(linear % output_width);
    const int64_t begin =
        gatv2_index(params.csc_offsets, (uint64_t)destination,
                    params.index_width);
    const int64_t end =
        gatv2_index(params.csc_offsets, (uint64_t)destination + 1u,
                    params.index_width);
    if (begin < 0 || end < begin || (uint64_t)end > edge_count) {
      output[linear] = __builtin_nanf("");
      continue;
    }

    float result = 0.0f;
    const uint32_t first_head =
        params.concat_heads ? output_feature / params.dim_head : 0u;
    const uint32_t head_limit =
        params.concat_heads ? first_head + 1u : params.num_heads;
    const uint32_t channel = output_feature % params.dim_head;
    for (uint32_t head = first_head; head < head_limit; ++head) {
      float head_output = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t source =
            gatv2_index(params.csc_indices, (uint64_t)edge,
                        params.index_width);
        const int64_t edge_row = gatv2_edge_row(&params, edge);
        if (source < 0 || source >= params.n_src_nodes || edge_row < 0 ||
            (uint64_t)edge_row >= edge_count)
          continue;
        const uint64_t score_index = (uint64_t)head * edge_count +
                                     (uint64_t)edge_row;
        float coefficient =
            scores[(uint64_t)params.num_heads * edge_count + score_index];
        if (dropout)
          coefficient *= dropout[score_index];
        head_output += coefficient *
                       src[(uint64_t)source * params.dim_node +
                           (uint64_t)head * params.dim_head + channel];
      }
      result += head_output;
    }
    if (!params.concat_heads)
      result /= (float)params.num_heads;
    output[linear] = result;
  }
}
