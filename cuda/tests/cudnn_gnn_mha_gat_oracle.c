#include "cudnn_gnn_mha_gat_oracle.h"

#include <math.h>
#include <stdint.h>

static int64_t host_index(const void *indices, size_t width, int64_t position) {
  return width == sizeof(int32_t) ? ((const int32_t *)indices)[position]
                                  : ((const int64_t *)indices)[position];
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

static int edge_row(const cudnnGnnCscGraph_t *graph, size_t index_width,
                    int64_t edge) {
  return graph->mapCscToCoo
             ? (int)host_index(graph->mapCscToCoo, index_width, edge)
             : (int)edge;
}

static float logit_for_edge(const cudnnGnnCscGraph_t *graph,
                            size_t index_width, const float *src_features,
                            const float *dst_features,
                            const float *edge_features,
                            const float *attn_weights, int dim_node,
                            int dim_edge, int head, int dim_head,
                            int64_t destination, int64_t edge,
                            const cudnnGnnMhaParams_t *params) {
  const int64_t source =
      host_index(graph->cscIndices, index_width, edge);
  const int row = edge_row(graph, index_width, edge);
  if (source < 0 || source >= graph->nSrcNodes || row < 0 ||
      row >= graph->nIndices)
    return NAN;
  const int edge_head_dim = dim_edge / params->numHeads;
  const int head_offset = head * dim_head;
  float value = 0.0f;
  for (int channel = 0; channel < dim_head; ++channel) {
    const int feature = head_offset + channel;
    value += src_features[source * dim_node + feature] *
             attn_weights[feature];
    value += dst_features[destination * dim_node + feature] *
             attn_weights[dim_node + feature];
  }
  for (int channel = 0; channel < edge_head_dim; ++channel) {
    const int edge_feature = head * edge_head_dim + channel;
    value += edge_features[row * dim_edge + edge_feature] *
             attn_weights[2 * dim_node + edge_feature];
  }
  return host_activation(value, params);
}

int nvk_cudnn_gnn_mha_gat_reference(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask, float *output,
    float *sm_scores, int dim_node, int dim_edge,
    const cudnnGnnMhaParams_t *params) {
  if (!graph || !params || !graph->cscOffsets || !attn_weights ||
      (graph->nIndices > 0 && !graph->cscIndices) || dim_node <= 0 ||
      dim_edge < 0 || params->numHeads <= 0 ||
      dim_node % params->numHeads || dim_edge % params->numHeads ||
      (dim_edge > 0 && !edge_features) ||
      (graph->nSrcNodes > 0 && !src_features) ||
      (graph->nDstNodes > 0 && !dst_features) ||
      (graph->nDstNodes > 0 && !output) ||
      (graph->nIndices > 0 && !sm_scores))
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
    for (int head = 0; head < params->numHeads; ++head) {
      float maximum = -INFINITY;
      int has_nan = 0;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = edge_row(graph, index_width, edge);
        const float value = logit_for_edge(
            graph, index_width, src_features, dst_features, edge_features,
            attn_weights, dim_node, dim_edge, head, dim_head, destination,
            edge, params);
        if (isnan(value))
          has_nan = 1;
        else if (value > maximum)
          maximum = value;
        if (row < 0 || row >= edge_count)
          return -1;
        sm_scores[(uint64_t)head * edge_count + row] = value;
      }
      if (has_nan)
        maximum = NAN;
      float denominator = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = edge_row(graph, index_width, edge);
        const float value = sm_scores[(uint64_t)head * edge_count + row];
        denominator += expf(value - maximum);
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
          const uint64_t score_index = (uint64_t)head * edge_count + row;
          float coefficient = sm_scores[
              (uint64_t)params->numHeads * edge_count + score_index];
          if (dropout_mask)
            coefficient *= dropout_mask[score_index];
          head_result +=
              coefficient *
              src_features[source * dim_node + head * dim_head + channel];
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
