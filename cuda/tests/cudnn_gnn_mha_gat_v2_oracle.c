#include "cudnn_gnn_mha_gat_v2_oracle.h"

#include <math.h>
#include <stdint.h>

static int64_t host_index(const void *indices, size_t width, int64_t position) {
  return width == sizeof(int32_t) ? ((const int32_t *)indices)[position]
                                  : ((const int64_t *)indices)[position];
}

static int edge_row(const cudnnGnnCscGraph_t *graph, size_t index_width,
                    int64_t edge) {
  return graph->mapCscToCoo
             ? (int)host_index(graph->mapCscToCoo, index_width, edge)
             : (int)edge;
}

static float host_activation(float value, const cudnnGnnMhaParams_t *params) {
  switch (params->activation) {
  case CUDNN_GNN_ACT_RELU:
    return value > 0.0f ? value : 0.0f;
  case CUDNN_GNN_ACT_SIGMOID:
    return 1.0f / (1.0f + expf(-value));
  case CUDNN_GNN_ACT_TANH:
    return tanhf(value);
  case CUDNN_GNN_ACT_ELU:
    return value >= 0.0f ? value : expf(value) - 1.0f;
  case CUDNN_GNN_ACT_SCALAR:
    return value * params->activationAlpha;
  case CUDNN_GNN_ACT_LEAKY_RELU:
    return value >= 0.0f ? value : value * params->activationAlpha;
  default:
    return value;
  }
}

int nvk_cudnn_gnn_mha_gat_v2_reference(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask, float *output,
    float *sm_scores, float *act_scores, int dim_node,
    const cudnnGnnMhaParams_t *params) {
  if (!graph || !params || !graph->cscOffsets || !attn_weights ||
      (graph->nIndices > 0 && !graph->cscIndices) || dim_node <= 0 ||
      params->numHeads <= 0 || dim_node % params->numHeads ||
      (graph->nSrcNodes > 0 && !src_features) ||
      (graph->nDstNodes > 0 && !dst_features) ||
      (graph->nDstNodes > 0 && !output) ||
      (graph->nIndices > 0 && (!sm_scores || !act_scores)))
    return -1;
  const size_t index_width = graph->idxType == CUDNN_DATA_INT32
                                 ? sizeof(int32_t)
                                 : graph->idxType == CUDNN_DATA_INT64
                                       ? sizeof(int64_t)
                                       : 0;
  if (!index_width)
    return -1;
  const int dim_head = dim_node / params->numHeads;
  const int output_width = params->concatHeads ? dim_node : dim_head;
  const int64_t edge_count = graph->nIndices;

  for (int64_t destination = 0; destination < graph->nDstNodes; ++destination) {
    const int64_t begin =
        host_index(graph->cscOffsets, index_width, destination);
    const int64_t end =
        host_index(graph->cscOffsets, index_width, destination + 1);
    if (begin < 0 || end < begin || end > edge_count)
      return -1;
    for (int64_t edge = begin; edge < end; ++edge) {
      const int64_t source =
          host_index(graph->cscIndices, index_width, edge);
      const int row = edge_row(graph, index_width, edge);
      if (source < 0 || source >= graph->nSrcNodes || row < 0 ||
          row >= edge_count)
        return -1;
      for (int feature = 0; feature < dim_node; ++feature) {
        float value = src_features[source * dim_node + feature] +
                      dst_features[destination * dim_node + feature];
        if (edge_features)
          value += edge_features[row * dim_node + feature];
        act_scores[(uint64_t)row * dim_node + feature] =
            host_activation(value, params);
      }
    }

    for (int head = 0; head < params->numHeads; ++head) {
      float maximum = -INFINITY;
      int has_nan = 0;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = edge_row(graph, index_width, edge);
        float logit = 0.0f;
        for (int channel = 0; channel < dim_head; ++channel) {
          const int feature = head * dim_head + channel;
          logit += act_scores[(uint64_t)row * dim_node + feature] *
                   attn_weights[feature];
        }
        if (isnan(logit))
          has_nan = 1;
        else if (logit > maximum)
          maximum = logit;
        sm_scores[(uint64_t)head * edge_count + row] = logit;
      }
      if (has_nan)
        maximum = NAN;
      float denominator = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = edge_row(graph, index_width, edge);
        denominator +=
            expf(sm_scores[(uint64_t)head * edge_count + row] - maximum);
      }
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = edge_row(graph, index_width, edge);
        const uint64_t index = (uint64_t)head * edge_count + row;
        sm_scores[(uint64_t)params->numHeads * edge_count + index] =
            expf(sm_scores[index] - maximum) / denominator;
      }
    }
  }

  for (int64_t destination = 0; destination < graph->nDstNodes; ++destination) {
    const int64_t begin =
        host_index(graph->cscOffsets, index_width, destination);
    const int64_t end =
        host_index(graph->cscOffsets, index_width, destination + 1);
    for (int feature = 0; feature < output_width; ++feature) {
      const int first_head = params->concatHeads ? feature / dim_head : 0;
      const int head_limit = params->concatHeads ? first_head + 1
                                                 : params->numHeads;
      const int channel = feature % dim_head;
      float result = 0.0f;
      for (int head = first_head; head < head_limit; ++head) {
        float head_result = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
          const int64_t source =
              host_index(graph->cscIndices, index_width, edge);
          const int row = edge_row(graph, index_width, edge);
          const uint64_t index = (uint64_t)head * edge_count + row;
          float coefficient =
              sm_scores[(uint64_t)params->numHeads * edge_count + index];
          if (dropout_mask)
            coefficient *= dropout_mask[index];
          head_result += coefficient *
                         src_features[source * dim_node +
                                      head * dim_head + channel];
        }
        result += head_result;
      }
      if (!params->concatHeads)
        result /= (float)params->numHeads;
      output[destination * output_width + feature] = result;
    }
  }
  return 0;
}
