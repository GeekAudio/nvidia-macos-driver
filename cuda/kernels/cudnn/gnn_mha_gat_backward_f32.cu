#include "gnn_mha_gat_backward_f32_abi.h"

#include <stdint.h>

static __device__ __forceinline__ int64_t gatb_index(uint64_t address,
                                                      uint64_t position,
                                                      uint32_t width) {
  if (width == 4)
    return (int64_t)((const int32_t *)(uintptr_t)address)[position];
  return ((const int64_t *)(uintptr_t)address)[position];
}

static __device__ __forceinline__ float gatb_exp(float value) {
  float result;
  asm volatile("ex2.approx.ftz.f32 %0, %1;"
               : "=f"(result)
               : "f"(value * 1.4426950408889634f));
  return result;
}

static __device__ __forceinline__ void gatb_atomic_add(float *address,
                                                        float value) {
  float ignored;
  asm volatile("atom.global.add.f32 %0, [%1], %2;"
               : "=f"(ignored)
               : "l"(address), "f"(value)
               : "memory");
}

static __device__ __forceinline__ int64_t gatb_edge_row(
    const nvk_cudnn_gnn_mha_gat_backward_params *params, int64_t edge) {
  return params->map_csc_to_coo
             ? gatb_index(params->map_csc_to_coo, (uint64_t)edge,
                          params->index_width)
             : edge;
}

static __device__ __forceinline__ float gatb_activate(
    float value,
    const nvk_cudnn_gnn_mha_gat_backward_params *params) {
  switch (params->activation) {
  case 1:
    return value > 0.0f ? value : 0.0f;
  case 2:
    return 1.0f / (1.0f + gatb_exp(-value));
  case 3:
    return 2.0f / (1.0f + gatb_exp(-2.0f * value)) - 1.0f;
  case 4:
    return value >= 0.0f ? value : gatb_exp(value) - 1.0f;
  case 5:
    return value * params->activation_alpha;
  case 6:
    return value >= 0.0f ? value : value * params->activation_alpha;
  default:
    return value;
  }
}

static __device__ __forceinline__ float gatb_activation_derivative(
    float value,
    const nvk_cudnn_gnn_mha_gat_backward_params *params) {
  switch (params->activation) {
  case 1:
    return value > 0.0f ? 1.0f : 0.0f;
  case 2: {
    const float activated = 1.0f / (1.0f + gatb_exp(-value));
    return activated * (1.0f - activated);
  }
  case 3: {
    const float activated = 2.0f / (1.0f + gatb_exp(-2.0f * value)) - 1.0f;
    return 1.0f - activated * activated;
  }
  case 4:
    return value >= 0.0f ? 1.0f : gatb_exp(value);
  case 5:
    return params->activation_alpha;
  case 6:
    return value >= 0.0f ? 1.0f : params->activation_alpha;
  default:
    return 1.0f;
  }
}

static __device__ __forceinline__ float gatb_preactivation(
    const nvk_cudnn_gnn_mha_gat_backward_params *params,
    int64_t destination, uint32_t head, int64_t edge, int64_t edge_row,
    int64_t source) {
  const float *src = (const float *)(uintptr_t)params->src_features;
  const float *dst = (const float *)(uintptr_t)params->dst_features;
  const float *edge_data = (const float *)(uintptr_t)params->edge_features;
  const float *weights = (const float *)(uintptr_t)params->attn_weights;
  (void)edge;
  float value = 0.0f;
  for (uint32_t channel = 0; channel < params->dim_head; ++channel) {
    const uint32_t feature = head * params->dim_head + channel;
    value += src[(uint64_t)source * params->dim_node + feature] *
             weights[feature];
    value += dst[(uint64_t)destination * params->dim_node + feature] *
             weights[params->dim_node + feature];
  }
  if (params->dim_edge != 0) {
    const uint32_t edge_head_dim = params->dim_edge / params->num_heads;
    const uint32_t edge_feature = head * edge_head_dim;
    const uint64_t weight_base =
        (uint64_t)2 * params->dim_node + edge_feature;
    for (uint32_t channel = 0; channel < edge_head_dim; ++channel)
      value += edge_data[(uint64_t)edge_row * params->dim_edge +
                         edge_feature + channel] *
               weights[weight_base + channel];
  }
  return value;
}

static __device__ __forceinline__ uint64_t gatb_score_index(
    const nvk_cudnn_gnn_mha_gat_backward_params *params, uint32_t head,
    int64_t edge_row) {
  return (uint64_t)head * (uint64_t)params->n_indices + (uint64_t)edge_row;
}

static __device__ __forceinline__ float gatb_dropout(
    const nvk_cudnn_gnn_mha_gat_backward_params *params, uint64_t index) {
  return params->dropout_mask
             ? ((const float *)(uintptr_t)params->dropout_mask)[index]
             : 1.0f;
}

extern "C" __global__ void nvk_cudnn_gnn_mha_gat_backward_zero_f32_v1(
    const nvk_cudnn_gnn_mha_gat_backward_params params) {
  float *output = (float *)(uintptr_t)params.init_output;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < params.init_count; index += stride)
    output[index] = 0.0f;
}

extern "C" __global__ void nvk_cudnn_gnn_mha_gat_backward_scores_f32_v1(
    const nvk_cudnn_gnn_mha_gat_backward_params params) {
  const uint64_t total =
      (uint64_t)params.n_dst_nodes * (uint64_t)params.num_heads;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const float *scores = (const float *)(uintptr_t)params.sm_scores;
  const float *dropout = (const float *)(uintptr_t)params.dropout_mask;
  const float *attention_grad =
      (const float *)(uintptr_t)params.grad_attention;
  const float *grad_output = (const float *)(uintptr_t)params.grad_out;
  const float *source_features =
      (const float *)(uintptr_t)params.src_features;
  float *grad_scores = (float *)(uintptr_t)params.grad_sm_scores;
  const uint64_t edge_count = (uint64_t)params.n_indices;
  const float head_scale = params.concat_heads
                               ? 1.0f
                               : 1.0f / (float)params.num_heads;

  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    const int64_t destination = (int64_t)(linear / params.num_heads);
    const uint32_t head = (uint32_t)(linear % params.num_heads);
    const int64_t begin = gatb_index(params.csc_offsets,
                                     (uint64_t)destination,
                                     params.index_width);
    const int64_t end = gatb_index(params.csc_offsets,
                                   (uint64_t)destination + 1u,
                                   params.index_width);
    if (begin < 0 || end < begin || (uint64_t)end > edge_count)
      continue;

    float softmax_dot = 0.0f;
    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t source = gatb_index(params.csc_indices, (uint64_t)edge,
                                         params.index_width);
      const int64_t row = gatb_edge_row(&params, edge);
      if (source < 0 || source >= params.n_src_nodes || row < 0 ||
          row >= params.n_indices)
        continue;
      const uint64_t index = gatb_score_index(&params, head, row);
      const float alpha = scores[edge_count * params.num_heads + index];
      const float mask = dropout ? dropout[index] : 1.0f;
      float output_dot = 0.0f;
      for (uint32_t channel = 0; channel < params.dim_head; ++channel) {
        const uint32_t feature = head * params.dim_head + channel;
        const uint32_t output_channel =
            params.concat_heads ? feature : channel;
        output_dot +=
            grad_output[(uint64_t)destination * params.output_width +
                        output_channel] *
            source_features[(uint64_t)source * params.dim_node + feature];
      }
      const float d_alpha =
          mask * (head_scale * output_dot +
                  (attention_grad ? attention_grad[index] : 0.0f));
      softmax_dot += alpha * d_alpha;
    }

    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t source = gatb_index(params.csc_indices, (uint64_t)edge,
                                         params.index_width);
      const int64_t row = gatb_edge_row(&params, edge);
      if (source < 0 || source >= params.n_src_nodes || row < 0 ||
          row >= params.n_indices)
        continue;
      const uint64_t index = gatb_score_index(&params, head, row);
      const float alpha = scores[edge_count * params.num_heads + index];
      const float mask = dropout ? dropout[index] : 1.0f;
      float output_dot = 0.0f;
      for (uint32_t channel = 0; channel < params.dim_head; ++channel) {
        const uint32_t feature = head * params.dim_head + channel;
        const uint32_t output_channel =
            params.concat_heads ? feature : channel;
        output_dot +=
            grad_output[(uint64_t)destination * params.output_width +
                        output_channel] *
            source_features[(uint64_t)source * params.dim_node + feature];
      }
      const float d_alpha =
          mask * (head_scale * output_dot +
                  (attention_grad ? attention_grad[index] : 0.0f));
      grad_scores[index] = alpha * (d_alpha - softmax_dot);
      grad_scores[edge_count * params.num_heads + index] = d_alpha;
    }
  }
}

extern "C" __global__ void
nvk_cudnn_gnn_mha_gat_backward_features_f32_v1(
    const nvk_cudnn_gnn_mha_gat_backward_params params) {
  const uint64_t total = (uint64_t)params.n_dst_nodes * params.dim_node;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t edge_count = (uint64_t)params.n_indices;
  const float *scores = (const float *)(uintptr_t)params.sm_scores;
  const float *grad_scores = (const float *)(uintptr_t)params.grad_sm_scores;
  const float *grad_output = (const float *)(uintptr_t)params.grad_out;
  const float *source_features =
      (const float *)(uintptr_t)params.src_features;
  const float *destination_features =
      (const float *)(uintptr_t)params.dst_features;
  const float *edge_data = (const float *)(uintptr_t)params.edge_features;
  const float *weights = (const float *)(uintptr_t)params.attn_weights;
  float *grad_source = (float *)(uintptr_t)params.grad_src_features;
  float *grad_destination = (float *)(uintptr_t)params.grad_dst_features;
  float *grad_edge = (float *)(uintptr_t)params.grad_edge_features;
  float *grad_weights = (float *)(uintptr_t)params.grad_weights;
  float *workspace_features =
      (float *)(uintptr_t)params.grad_wspace_feat;
  float *workspace_weights =
      (float *)(uintptr_t)params.grad_wspace_weights;
  const uint32_t weight_count = 2u * params.dim_node + params.dim_edge;
  const float head_scale = params.concat_heads
                               ? 1.0f
                               : 1.0f / (float)params.num_heads;
  const uint32_t edge_head_dim = params.dim_edge / params.num_heads;

  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    const int64_t destination = (int64_t)(linear / params.dim_node);
    const uint32_t feature = (uint32_t)(linear % params.dim_node);
    const uint32_t head = feature / params.dim_head;
    const uint32_t channel = feature % params.dim_head;
    const uint32_t output_channel =
        params.concat_heads ? feature : channel;
    const float output_gradient =
        grad_output[(uint64_t)destination * params.output_width +
                    output_channel];
    const int64_t begin = gatb_index(params.csc_offsets,
                                     (uint64_t)destination,
                                     params.index_width);
    const int64_t end = gatb_index(params.csc_offsets,
                                   (uint64_t)destination + 1u,
                                   params.index_width);
    if (begin < 0 || end < begin || (uint64_t)end > edge_count)
      continue;

    float destination_gradient = 0.0f;
    float source_weight_gradient = 0.0f;
    float destination_weight_gradient = 0.0f;
    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t source = gatb_index(params.csc_indices, (uint64_t)edge,
                                         params.index_width);
      const int64_t row = gatb_edge_row(&params, edge);
      if (source < 0 || source >= params.n_src_nodes || row < 0 ||
          row >= params.n_indices)
        continue;
      const uint64_t index = gatb_score_index(&params, head, row);
      const float logit_gradient = grad_scores[index];
      const float raw = gatb_preactivation(&params, destination, head, edge,
                                           row, source);
      const float d_raw = logit_gradient *
                          gatb_activation_derivative(raw, &params);
      const float source_value =
          source_features[(uint64_t)source * params.dim_node + feature];
      const float destination_value =
          destination_features[(uint64_t)destination * params.dim_node +
                               feature];
      const float source_contribution =
          scores[edge_count * params.num_heads + index] *
              gatb_dropout(&params, index) * head_scale * output_gradient +
          d_raw * weights[feature];
      if (params.deterministic) {
        workspace_features[(uint64_t)row * params.dim_node + feature] =
            source_contribution;
      } else {
        gatb_atomic_add(grad_source +
                            (uint64_t)source * params.dim_node + feature,
                        source_contribution);
      }
      destination_gradient += d_raw * weights[params.dim_node + feature];
      source_weight_gradient += d_raw * source_value;
      destination_weight_gradient += d_raw * destination_value;
    }

    if (params.aliased_node_gradients) {
      if (params.deterministic)
        grad_destination[(uint64_t)destination * params.dim_node + feature] =
            destination_gradient;
      else
        gatb_atomic_add(grad_destination +
                            (uint64_t)destination * params.dim_node + feature,
                        destination_gradient);
    } else {
      grad_destination[(uint64_t)destination * params.dim_node + feature] =
          destination_gradient;
    }
    if (params.deterministic) {
      workspace_weights[(uint64_t)destination * weight_count + feature] =
          source_weight_gradient;
      workspace_weights[(uint64_t)destination * weight_count +
                        params.dim_node + feature] =
          destination_weight_gradient;
    } else {
      gatb_atomic_add(grad_weights + feature, source_weight_gradient);
      gatb_atomic_add(grad_weights + params.dim_node + feature,
                      destination_weight_gradient);
    }

    if (channel == 0 && edge_head_dim != 0) {
      for (uint32_t edge_channel = 0; edge_channel < edge_head_dim;
           ++edge_channel) {
        const uint32_t edge_feature = head * edge_head_dim + edge_channel;
        float edge_weight_gradient = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
          const int64_t source = gatb_index(params.csc_indices,
                                             (uint64_t)edge,
                                             params.index_width);
          const int64_t row = gatb_edge_row(&params, edge);
          if (source < 0 || source >= params.n_src_nodes || row < 0 ||
              row >= params.n_indices)
            continue;
          const uint64_t index = gatb_score_index(&params, head, row);
          const float raw = gatb_preactivation(&params, destination, head,
                                               edge, row, source);
          const float d_raw = grad_scores[index] *
                              gatb_activation_derivative(raw, &params);
          grad_edge[(uint64_t)row * params.dim_edge + edge_feature] =
              d_raw * weights[(uint64_t)2 * params.dim_node + edge_feature];
          edge_weight_gradient +=
              d_raw * edge_data[(uint64_t)row * params.dim_edge +
                                edge_feature];
        }
        const uint32_t weight_index =
            2u * params.dim_node + edge_feature;
        if (params.deterministic)
          workspace_weights[(uint64_t)destination * weight_count +
                            weight_index] = edge_weight_gradient;
        else
          gatb_atomic_add(grad_weights + weight_index,
                          edge_weight_gradient);
      }
    }
  }
}

extern "C" __global__ void
nvk_cudnn_gnn_mha_gat_backward_reduce_source_f32_v1(
    const nvk_cudnn_gnn_mha_gat_backward_params params) {
  const uint64_t total = (uint64_t)params.n_src_nodes * params.dim_node;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const float *workspace =
      (const float *)(uintptr_t)params.grad_wspace_feat;
  float *grad_source = (float *)(uintptr_t)params.grad_src_features;
  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    const int64_t source = (int64_t)(linear / params.dim_node);
    const uint32_t feature = (uint32_t)(linear % params.dim_node);
    const int64_t begin = gatb_index(params.csc_rev_offsets, (uint64_t)source,
                                     params.index_width);
    const int64_t end = gatb_index(params.csc_rev_offsets,
                                   (uint64_t)source + 1u,
                                   params.index_width);
    if (begin < 0 || end < begin || (uint64_t)end > (uint64_t)params.n_indices)
      continue;
    float sum = 0.0f;
    for (int64_t reverse_edge = begin; reverse_edge < end; ++reverse_edge) {
      const int64_t row = gatb_index(params.map_rev_to_coo,
                                     (uint64_t)reverse_edge,
                                     params.index_width);
      if (row < 0 || row >= params.n_indices)
        continue;
      sum += workspace[(uint64_t)row * params.dim_node + feature];
    }
    if (params.aliased_node_gradients)
      sum += grad_source[linear];
    grad_source[linear] = sum;
  }
}

extern "C" __global__ void
nvk_cudnn_gnn_mha_gat_backward_reduce_weights_f32_v1(
    const nvk_cudnn_gnn_mha_gat_backward_params params) {
  const uint32_t weight_count = 2u * params.dim_node + params.dim_edge;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const float *workspace =
      (const float *)(uintptr_t)params.grad_wspace_weights;
  float *grad_weights = (float *)(uintptr_t)params.grad_weights;
  for (uint64_t weight = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       weight < weight_count; weight += stride) {
    float sum = 0.0f;
    for (int64_t destination = 0; destination < params.n_dst_nodes;
         ++destination)
      sum += workspace[(uint64_t)destination * weight_count + weight];
    grad_weights[weight] = sum;
  }
}
