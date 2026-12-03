#include "gnn_agg_simple_abi.h"

#include <stdint.h>

static __device__ __forceinline__ int64_t graph_index(
    uint64_t address, uint64_t position, uint32_t index_width) {
  if (index_width == 4)
    return (int64_t)((const int32_t *)(uintptr_t)address)[position];
  return ((const int64_t *)(uintptr_t)address)[position];
}

static __device__ __forceinline__ void graph_atomic_add(float *address,
                                                        float value) {
  float previous;
  asm volatile("atom.global.add.f32 %0, [%1], %2;"
               : "=f"(previous)
               : "l"(address), "f"(value)
               : "memory");
}

extern "C" __global__ void nvk_cudnn_gnn_agg_simple_forward_f32_v1(
    const nvk_cudnn_gnn_agg_params params) {
  const uint64_t output_width = params.node_feat_dim +
                                params.edge_feat_dim +
                                params.concat_feat_dim;
  const uint64_t total = (uint64_t)params.n_dst_nodes * output_width;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    const uint64_t destination = linear / output_width;
    const uint64_t feature = linear % output_width;
    const int64_t begin = graph_index(params.offsets, destination,
                                      params.index_width);
    const int64_t end = graph_index(params.offsets, destination + 1u,
                                    params.index_width);
    if (begin < 0 || end < begin || end > params.n_indices) {
      ((float *)(uintptr_t)params.output)[linear] = __builtin_nanf("");
      continue;
    }

    if (feature < (uint64_t)params.node_feat_dim +
                      params.edge_feat_dim) {
      const bool node_feature = feature < params.node_feat_dim;
      const uint64_t reduced_feature =
          node_feature ? feature : feature - params.node_feat_dim;
      float sum = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t graph_row =
            node_feature
                ? graph_index(params.indices, (uint64_t)edge,
                              params.index_width)
                : (params.map_csc_to_coo
                       ? graph_index(params.map_csc_to_coo, (uint64_t)edge,
                                     params.index_width)
                       : edge);
        const int64_t row_count =
            node_feature ? params.n_src_nodes : params.n_indices;
        if (graph_row < 0 || graph_row >= row_count)
          continue;
        const uint64_t base = node_feature ? params.node_features
                                           : params.edge_features;
        const uint32_t width = node_feature ? params.node_feat_dim
                                            : params.edge_feat_dim;
        sum += ((const float *)(uintptr_t)base)
            [(uint64_t)graph_row * width + reduced_feature];
      }
      if (params.aggregation == 1u)
        sum /= (float)(end - begin);
      ((float *)(uintptr_t)params.output)[linear] = sum;
      continue;
    }

    const uint64_t concat_feature =
        feature - params.node_feat_dim - params.edge_feat_dim;
    ((float *)(uintptr_t)params.output)[linear] =
        ((const float *)(uintptr_t)params.concat_features)
            [destination * params.concat_feat_dim + concat_feature];
  }
}

extern "C" __global__ void nvk_cudnn_gnn_agg_simple_backward_f32_v1(
    const nvk_cudnn_gnn_agg_params params) {
  const uint64_t output_width = params.node_feat_dim +
                                params.edge_feat_dim +
                                params.concat_feat_dim;
  const uint64_t reduce_width = params.node_feat_dim + params.edge_feat_dim;
  const uint64_t edge_tasks =
      (uint64_t)params.n_indices * reduce_width;
  const uint64_t concat_tasks =
      (uint64_t)params.n_dst_nodes * params.concat_feat_dim;
  const uint64_t total = edge_tasks + concat_tasks;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

  for (uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       linear < total; linear += stride) {
    if (linear < edge_tasks) {
      const uint64_t edge = linear / reduce_width;
      const uint64_t feature = linear % reduce_width;
      // CSC offsets are nondecreasing. Find the first end offset greater than
      // this edge so runs of empty destinations are handled correctly.
      int64_t lower = 0;
      int64_t upper = params.n_dst_nodes;
      while (lower < upper) {
        const int64_t middle = lower + (upper - lower) / 2;
        const int64_t end = graph_index(params.offsets,
                                        (uint64_t)middle + 1u,
                                        params.index_width);
        if (end <= (int64_t)edge)
          lower = middle + 1;
        else
          upper = middle;
      }
      const int64_t destination = lower;
      if (destination >= params.n_dst_nodes)
        continue;

      const int64_t begin =
          graph_index(params.offsets, (uint64_t)destination, params.index_width);
      const int64_t end = graph_index(params.offsets,
                                      (uint64_t)destination + 1u,
                                      params.index_width);
      if (begin < 0 || end <= begin || end > params.n_indices ||
          (int64_t)edge < begin || (int64_t)edge >= end)
        continue;
      float contribution =
          ((const float *)(uintptr_t)params.grad_output)
              [(uint64_t)destination * output_width + feature];
      if (params.aggregation == 1u)
        contribution /= (float)(end - begin);
      if (feature < params.node_feat_dim) {
        const int64_t source = graph_index(params.indices, edge,
                                           params.index_width);
        if (source >= 0 && source < params.n_src_nodes)
          graph_atomic_add(
              &((float *)(uintptr_t)params.grad_node_features)
                  [(uint64_t)source * params.node_feat_dim + feature],
              contribution);
      } else {
        const int64_t edge_row =
            params.map_csc_to_coo
                ? graph_index(params.map_csc_to_coo, edge, params.index_width)
                : (int64_t)edge;
        if (edge_row >= 0 && edge_row < params.n_indices)
          graph_atomic_add(
              &((float *)(uintptr_t)params.grad_edge_features)
                  [(uint64_t)edge_row * params.edge_feat_dim +
                   feature - params.node_feat_dim],
              contribution);
      }
      continue;
    }

    const uint64_t concat_linear = linear - edge_tasks;
    const uint64_t destination = concat_linear / params.concat_feat_dim;
    const uint64_t feature = concat_linear % params.concat_feat_dim;
    ((float *)(uintptr_t)params.grad_concat_features)
        [destination * params.concat_feat_dim + feature] =
        ((const float *)(uintptr_t)params.grad_output)
            [destination * output_width + params.node_feat_dim +
             params.edge_feat_dim + feature];
  }
}
