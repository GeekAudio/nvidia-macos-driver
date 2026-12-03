#include "cudnn_gnn_mha_gat_backward_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int64_t gatb_host_index(const void *indices, size_t width,
                               int64_t position) {
  return width == sizeof(int32_t) ? ((const int32_t *)indices)[position]
                                  : ((const int64_t *)indices)[position];
}

static int gatb_host_edge_row(const cudnnGnnCscGraph_t *graph, size_t width,
                              int64_t edge) {
  return graph->mapCscToCoo
             ? (int)gatb_host_index(graph->mapCscToCoo, width, edge)
             : (int)edge;
}

static float gatb_host_exp(float value) { return expf(value); }

static float gatb_host_activation(float value,
                                  const cudnnGnnMhaParams_t *params) {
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

static float gatb_host_activation_derivative(
    float value, const cudnnGnnMhaParams_t *params) {
  switch (params->activation) {
  case CUDNN_GNN_ACT_RELU:
    return value > 0.0f ? 1.0f : 0.0f;
  case CUDNN_GNN_ACT_SIGMOID: {
    const float sigmoid = 1.0f / (1.0f + expf(-value));
    return sigmoid * (1.0f - sigmoid);
  }
  case CUDNN_GNN_ACT_TANH: {
    const float tanh_value = tanhf(value);
    return 1.0f - tanh_value * tanh_value;
  }
  case CUDNN_GNN_ACT_ELU:
    return value >= 0.0f ? 1.0f : expf(value);
  case CUDNN_GNN_ACT_SCALAR:
    return params->activationAlpha;
  case CUDNN_GNN_ACT_LEAKY_RELU:
    return value >= 0.0f ? 1.0f : params->activationAlpha;
  default:
    return 1.0f;
  }
}

static float gatb_host_preactivation(
    const cudnnGnnCscGraph_t *graph, size_t index_width,
    const float *src_features, const float *dst_features,
    const float *edge_features, const float *attn_weights, int dim_node,
    int dim_edge, int head, int64_t destination, int64_t edge,
    const cudnnGnnMhaParams_t *params, int64_t *source_out,
    int *edge_row_out) {
  const int64_t source =
      gatb_host_index(graph->cscIndices, index_width, edge);
  const int edge_row = gatb_host_edge_row(graph, index_width, edge);
  if (source_out)
    *source_out = source;
  if (edge_row_out)
    *edge_row_out = edge_row;
  if (source < 0 || source >= graph->nSrcNodes || edge_row < 0 ||
      edge_row >= graph->nIndices)
    return NAN;
  const int dim_head = dim_node / params->numHeads;
  const int edge_head_dim = dim_edge / params->numHeads;
  float value = 0.0f;
  for (int channel = 0; channel < dim_head; ++channel) {
    const int feature = head * dim_head + channel;
    value += src_features[source * dim_node + feature] *
             attn_weights[feature];
    value += dst_features[destination * dim_node + feature] *
             attn_weights[dim_node + feature];
  }
  for (int channel = 0; channel < edge_head_dim; ++channel) {
    const int feature = head * edge_head_dim + channel;
    value += edge_features[edge_row * dim_edge + feature] *
             attn_weights[2 * dim_node + feature];
  }
  return value;
}

float nvk_cudnn_gnn_mha_gat_backward_loss(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask,
    const float *grad_attention, const float *grad_out, int dim_node,
    int dim_edge, const cudnnGnnMhaParams_t *params) {
  if (!graph || !params || !graph->cscOffsets || !graph->cscIndices ||
      !src_features || !dst_features || !attn_weights || !grad_out ||
      (dim_edge && !edge_features) || params->numHeads <= 0 ||
      dim_node <= 0 || dim_node % params->numHeads ||
      dim_edge % params->numHeads)
    return NAN;
  const size_t width = graph->idxType == CUDNN_DATA_INT32
                           ? sizeof(int32_t)
                           : graph->idxType == CUDNN_DATA_INT64
                                 ? sizeof(int64_t)
                                 : 0;
  if (!width)
    return NAN;
  const int dim_head = dim_node / params->numHeads;
  const int output_width = params->concatHeads ? dim_node : dim_head;
  const uint64_t edge_count = (uint64_t)graph->nIndices;
  const uint64_t score_count =
      (uint64_t)2 * params->numHeads * edge_count;
  float *scores = score_count ? calloc((size_t)score_count, sizeof(float))
                              : NULL;
  if (score_count && !scores)
    return NAN;
  for (int64_t destination = 0; destination < graph->nDstNodes;
       ++destination) {
    const int64_t begin =
        gatb_host_index(graph->cscOffsets, width, destination);
    const int64_t end =
        gatb_host_index(graph->cscOffsets, width, destination + 1);
    if (begin < 0 || end < begin || end > graph->nIndices) {
      free(scores);
      return NAN;
    }
    for (int head = 0; head < params->numHeads; ++head) {
      float maximum = -INFINITY;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = gatb_host_edge_row(graph, width, edge);
        const float raw = gatb_host_preactivation(
            graph, width, src_features, dst_features, edge_features,
            attn_weights, dim_node, dim_edge, head, destination, edge, params,
            NULL, NULL);
        if (row < 0 || row >= graph->nIndices) {
          free(scores);
          return NAN;
        }
        scores[(uint64_t)head * edge_count + row] =
            gatb_host_activation(raw, params);
        if (scores[(uint64_t)head * edge_count + row] > maximum)
          maximum = scores[(uint64_t)head * edge_count + row];
      }
      float denominator = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = gatb_host_edge_row(graph, width, edge);
        denominator += gatb_host_exp(
            scores[(uint64_t)head * edge_count + row] - maximum);
      }
      for (int64_t edge = begin; edge < end; ++edge) {
        const int row = gatb_host_edge_row(graph, width, edge);
        const uint64_t index = (uint64_t)head * edge_count + row;
        scores[(uint64_t)params->numHeads * edge_count + index] =
            gatb_host_exp(scores[index] - maximum) / denominator;
      }
    }
  }
  float loss = 0.0f;
  for (int64_t destination = 0; destination < graph->nDstNodes;
       ++destination) {
    const int64_t begin =
        gatb_host_index(graph->cscOffsets, width, destination);
    const int64_t end =
        gatb_host_index(graph->cscOffsets, width, destination + 1);
    for (int feature = 0; feature < output_width; ++feature) {
      const int first_head = params->concatHeads ? feature / dim_head : 0;
      const int head_limit =
          params->concatHeads ? first_head + 1 : params->numHeads;
      const int channel = feature % dim_head;
      float result = 0.0f;
      for (int head = first_head; head < head_limit; ++head) {
        for (int64_t edge = begin; edge < end; ++edge) {
          const int64_t source =
              gatb_host_index(graph->cscIndices, width, edge);
          const int row = gatb_host_edge_row(graph, width, edge);
          const uint64_t index = (uint64_t)head * edge_count + row;
          const float alpha = scores[
              (uint64_t)params->numHeads * edge_count + index];
          const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
          result += alpha * mask *
                    src_features[source * dim_node + head * dim_head + channel];
        }
      }
      if (!params->concatHeads)
        result /= (float)params->numHeads;
      loss += result * grad_out[destination * output_width + feature];
    }
    if (grad_attention) {
      for (int head = 0; head < params->numHeads; ++head) {
        for (int64_t edge = begin; edge < end; ++edge) {
          const int row = gatb_host_edge_row(graph, width, edge);
          const uint64_t index = (uint64_t)head * edge_count + row;
          const float alpha = scores[
              (uint64_t)params->numHeads * edge_count + index];
          const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
          loss += grad_attention[index] * alpha * mask;
        }
      }
    }
  }
  free(scores);
  return loss;
}

int nvk_cudnn_gnn_mha_gat_backward_reference(
    const cudnnGnnCscGraph_t *graph, const float *grad_out,
    const float *src_features, const float *dst_features,
    const float *edge_features, const float *attn_weights,
    const float *sm_scores, const float *dropout_mask,
    const float *grad_attention, float *grad_src_features,
    float *grad_dst_features, float *grad_edge_features,
    float *grad_weights, float *grad_sm_scores, float *grad_wspace_feat,
    float *grad_wspace_weights, int dim_node, int dim_edge,
    const cudnnGnnMhaParams_t *params) {
  if (!graph || !params || !graph->cscOffsets || !attn_weights || !sm_scores ||
      !grad_weights || !grad_sm_scores || !grad_out ||
      (graph->nIndices > 0 && !graph->cscIndices) ||
      (graph->nSrcNodes > 0 && (!src_features || !grad_src_features)) ||
      (graph->nDstNodes > 0 && (!dst_features || !grad_dst_features)) ||
      (dim_edge > 0 &&
       (!edge_features || !grad_edge_features)) || dim_node <= 0 ||
      dim_edge < 0 || params->numHeads <= 0 ||
      dim_node % params->numHeads || dim_edge % params->numHeads)
    return -1;
  const size_t width = graph->idxType == CUDNN_DATA_INT32
                           ? sizeof(int32_t)
                           : graph->idxType == CUDNN_DATA_INT64
                                 ? sizeof(int64_t)
                                 : 0;
  if (!width)
    return -1;
  const int deterministic = grad_wspace_feat || grad_wspace_weights;
  if (deterministic &&
      (!grad_wspace_feat || !grad_wspace_weights || !graph->cscRevOffsets ||
       !graph->mapRevToCoo))
    return -1;
  if ((grad_src_features == grad_dst_features) &&
      graph->nSrcNodes != graph->nDstNodes)
    return -1;
  const int dim_head = dim_node / params->numHeads;
  const int output_width = params->concatHeads ? dim_node : dim_head;
  const int edge_head_dim = dim_edge / params->numHeads;
  const int weight_count = 2 * dim_node + dim_edge;
  const uint64_t edge_count = (uint64_t)graph->nIndices;
  if (graph->nSrcNodes > 0)
    memset(grad_src_features, 0,
           (size_t)graph->nSrcNodes * (size_t)dim_node * sizeof(float));
  if (grad_dst_features != grad_src_features)
    if (graph->nDstNodes > 0)
      memset(grad_dst_features, 0,
             (size_t)graph->nDstNodes * (size_t)dim_node * sizeof(float));
  if (dim_edge && graph->nIndices > 0)
    memset(grad_edge_features, 0,
           (size_t)graph->nIndices * (size_t)dim_edge * sizeof(float));
  memset(grad_weights, 0, (size_t)weight_count * sizeof(float));
  if (edge_count > 0)
    memset(grad_sm_scores, 0,
           (size_t)2 * (size_t)params->numHeads * (size_t)edge_count *
               sizeof(float));
  if (deterministic) {
    memset(grad_wspace_feat, 0,
           (size_t)graph->nIndices * (size_t)dim_node * sizeof(float));
    memset(grad_wspace_weights, 0,
           (size_t)graph->nDstNodes * (size_t)weight_count * sizeof(float));
  }

  const float head_scale =
      params->concatHeads ? 1.0f : 1.0f / (float)params->numHeads;
  for (int64_t destination = 0; destination < graph->nDstNodes;
       ++destination) {
    const int64_t begin =
        gatb_host_index(graph->cscOffsets, width, destination);
    const int64_t end =
        gatb_host_index(graph->cscOffsets, width, destination + 1);
    if (begin < 0 || end < begin || end > graph->nIndices)
      return -1;
    for (int head = 0; head < params->numHeads; ++head) {
      float softmax_dot = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t source =
            gatb_host_index(graph->cscIndices, width, edge);
        const int row = gatb_host_edge_row(graph, width, edge);
        if (source < 0 || source >= graph->nSrcNodes || row < 0 ||
            row >= graph->nIndices)
          return -1;
        const uint64_t index = (uint64_t)head * edge_count + row;
        const float alpha = sm_scores[
            (uint64_t)params->numHeads * edge_count + index];
        const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
        float output_dot = 0.0f;
        for (int channel = 0; channel < dim_head; ++channel) {
          const int feature = head * dim_head + channel;
          const int output_channel = params->concatHeads ? feature : channel;
          output_dot += grad_out[destination * output_width + output_channel] *
                        src_features[source * dim_node + feature];
        }
        const float d_alpha =
            mask * (head_scale * output_dot +
                    (grad_attention ? grad_attention[index] : 0.0f));
        softmax_dot += alpha * d_alpha;
      }
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t source =
            gatb_host_index(graph->cscIndices, width, edge);
        const int row = gatb_host_edge_row(graph, width, edge);
        const uint64_t index = (uint64_t)head * edge_count + row;
        const float alpha = sm_scores[
            (uint64_t)params->numHeads * edge_count + index];
        const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
        float output_dot = 0.0f;
        for (int channel = 0; channel < dim_head; ++channel) {
          const int feature = head * dim_head + channel;
          const int output_channel = params->concatHeads ? feature : channel;
          output_dot += grad_out[destination * output_width + output_channel] *
                        src_features[source * dim_node + feature];
        }
        const float d_alpha =
            mask * (head_scale * output_dot +
                    (grad_attention ? grad_attention[index] : 0.0f));
        grad_sm_scores[index] = alpha * (d_alpha - softmax_dot);
        grad_sm_scores[(uint64_t)params->numHeads * edge_count + index] =
            d_alpha;
      }
    }
  }

  for (int64_t destination = 0; destination < graph->nDstNodes;
       ++destination) {
    const int64_t begin =
        gatb_host_index(graph->cscOffsets, width, destination);
    const int64_t end =
        gatb_host_index(graph->cscOffsets, width, destination + 1);
    for (int head = 0; head < params->numHeads; ++head) {
      for (int channel = 0; channel < dim_head; ++channel) {
        const int feature = head * dim_head + channel;
        const int output_channel = params->concatHeads ? feature : channel;
        const float upstream =
            grad_out[destination * output_width + output_channel];
        float d_destination = 0.0f;
        float d_weight_source = 0.0f;
        float d_weight_destination = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
          int64_t source = 0;
          int row = 0;
          const float raw = gatb_host_preactivation(
              graph, width, src_features, dst_features, edge_features,
              attn_weights, dim_node, dim_edge, head, destination, edge,
              params, &source, &row);
          const uint64_t index = (uint64_t)head * edge_count + row;
          const float d_raw =
              grad_sm_scores[index] *
              gatb_host_activation_derivative(raw, params);
          const float alpha = sm_scores[
              (uint64_t)params->numHeads * edge_count + index];
          const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
          const float src_value = src_features[source * dim_node + feature];
          const float dst_value =
              dst_features[destination * dim_node + feature];
          const float src_contribution =
              alpha * mask * head_scale * upstream +
              d_raw * attn_weights[feature];
          if (deterministic) {
            grad_wspace_feat[(uint64_t)row * dim_node + feature] =
                src_contribution;
          } else {
            grad_src_features[source * dim_node + feature] +=
                src_contribution;
          }
          d_destination += d_raw * attn_weights[dim_node + feature];
          d_weight_source += d_raw * src_value;
          d_weight_destination += d_raw * dst_value;
        }
        grad_dst_features[destination * dim_node + feature] += d_destination;
        if (deterministic) {
          grad_wspace_weights[destination * weight_count + feature] =
              d_weight_source;
          grad_wspace_weights[destination * weight_count + dim_node +
                              feature] = d_weight_destination;
        } else {
          grad_weights[feature] += d_weight_source;
          grad_weights[dim_node + feature] += d_weight_destination;
        }
        if (channel == 0 && edge_head_dim > 0) {
          for (int edge_channel = 0; edge_channel < edge_head_dim;
               ++edge_channel) {
            const int edge_feature = head * edge_head_dim + edge_channel;
            float d_weight_edge = 0.0f;
            for (int64_t edge = begin; edge < end; ++edge) {
              int64_t source = 0;
              int row = 0;
              const float raw = gatb_host_preactivation(
                  graph, width, src_features, dst_features, edge_features,
                  attn_weights, dim_node, dim_edge, head, destination, edge,
                  params, &source, &row);
              const uint64_t index = (uint64_t)head * edge_count + row;
              const float d_raw =
                  grad_sm_scores[index] *
                  gatb_host_activation_derivative(raw, params);
              grad_edge_features[row * dim_edge + edge_feature] =
                  d_raw * attn_weights[2 * dim_node + edge_feature];
              d_weight_edge +=
                  d_raw * edge_features[row * dim_edge + edge_feature];
            }
            if (deterministic)
              grad_wspace_weights[destination * weight_count + 2 * dim_node +
                                  edge_feature] = d_weight_edge;
            else
              grad_weights[2 * dim_node + edge_feature] += d_weight_edge;
          }
        }
      }
    }
  }

  if (deterministic) {
    for (int64_t source = 0; source < graph->nSrcNodes; ++source) {
      const int64_t begin =
          gatb_host_index(graph->cscRevOffsets, width, source);
      const int64_t end =
          gatb_host_index(graph->cscRevOffsets, width, source + 1);
      if (begin < 0 || end < begin || end > graph->nIndices)
        return -1;
      for (int feature = 0; feature < dim_node; ++feature) {
        float sum = 0.0f;
        for (int64_t reverse_edge = begin; reverse_edge < end;
             ++reverse_edge) {
          const int row = gatb_host_index(graph->mapRevToCoo, width,
                                          reverse_edge);
          if (row < 0 || row >= graph->nIndices)
            return -1;
          sum += grad_wspace_feat[(uint64_t)row * dim_node + feature];
        }
        grad_src_features[source * dim_node + feature] += sum;
      }
    }
    for (int64_t destination = 0; destination < graph->nDstNodes;
         ++destination)
      for (int weight = 0; weight < weight_count; ++weight)
        grad_weights[weight] +=
            grad_wspace_weights[destination * weight_count + weight];
  }
  return 0;
}
