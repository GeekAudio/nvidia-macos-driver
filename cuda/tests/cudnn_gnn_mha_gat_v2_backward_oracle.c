#include "cudnn_gnn_mha_gat_v2_backward_oracle.h"
#include "cudnn_gnn_mha_gat_v2_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int64_t gatv2b_host_index(const void *indices, size_t width,
                                 int64_t position) {
  return width == sizeof(int32_t) ? ((const int32_t *)indices)[position]
                                  : ((const int64_t *)indices)[position];
}

static int gatv2b_host_edge_row(const cudnnGnnCscGraph_t *graph, size_t width,
                                int64_t edge) {
  return graph->mapCscToCoo
             ? (int)gatv2b_host_index(graph->mapCscToCoo, width, edge)
             : (int)edge;
}

static float gatv2b_activation_derivative(
    float activated, const cudnnGnnMhaParams_t *params) {
  switch (params->activation) {
  case CUDNN_GNN_ACT_RELU:
    return activated > 0.0f ? 1.0f : 0.0f;
  case CUDNN_GNN_ACT_SIGMOID:
    return activated * (1.0f - activated);
  case CUDNN_GNN_ACT_TANH:
    return 1.0f - activated * activated;
  case CUDNN_GNN_ACT_ELU:
    return activated >= 0.0f ? 1.0f : activated + 1.0f;
  case CUDNN_GNN_ACT_SCALAR:
    return params->activationAlpha;
  case CUDNN_GNN_ACT_LEAKY_RELU:
    return activated >= 0.0f ? 1.0f : params->activationAlpha;
  default:
    return 1.0f;
  }
}

float nvk_cudnn_gnn_mha_gat_v2_backward_loss(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask,
    const float *grad_attention, const float *grad_out, int dim_node,
    const cudnnGnnMhaParams_t *params) {
  if (!graph || !params || graph->nIndices < 0 || graph->nDstNodes < 0 ||
      !grad_out || !src_features || !dst_features || !attn_weights ||
      params->numHeads <= 0 || dim_node <= 0 ||
      dim_node % params->numHeads)
    return NAN;
  const uint64_t edge_count = (uint64_t)graph->nIndices;
  const uint64_t score_count =
      (uint64_t)2 * params->numHeads * edge_count;
  const uint64_t act_count = edge_count * (uint64_t)dim_node;
  float *scores = score_count ? calloc((size_t)score_count, sizeof(float))
                              : NULL;
  float *acts = act_count ? calloc((size_t)act_count, sizeof(float)) : NULL;
  const uint32_t output_width =
      params->concatHeads ? (uint32_t)dim_node
                          : (uint32_t)(dim_node / params->numHeads);
  const uint64_t output_count =
      (uint64_t)graph->nDstNodes * (uint64_t)output_width;
  float *output = output_count ? calloc((size_t)output_count, sizeof(float))
                               : NULL;
  if ((score_count && !scores) || (act_count && !acts) ||
      (output_count && !output)) {
    free(scores);
    free(acts);
    free(output);
    return NAN;
  }
  if (nvk_cudnn_gnn_mha_gat_v2_reference(
          graph, src_features, dst_features, edge_features, attn_weights,
          dropout_mask, output, scores, acts, dim_node, params) != 0) {
    free(scores);
    free(acts);
    free(output);
    return NAN;
  }
  float loss = 0.0f;
  for (uint64_t i = 0; i < output_count; ++i)
    loss += output[i] * grad_out[i];
  if (grad_attention) {
    for (uint32_t head = 0; head < (uint32_t)params->numHeads; ++head) {
      for (uint64_t row = 0; row < edge_count; ++row) {
        const uint64_t index = (uint64_t)head * edge_count + row;
        const float alpha = scores[(uint64_t)params->numHeads * edge_count +
                                   index];
        const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
        loss += grad_attention[index] * alpha * mask;
      }
    }
  }
  free(scores);
  free(acts);
  free(output);
  return loss;
}

int nvk_cudnn_gnn_mha_gat_v2_backward_reference(
    const cudnnGnnCscGraph_t *graph, const float *grad_out,
    const float *src_features, const float *dst_features,
    const float *edge_features, const float *attn_weights,
    const float *sm_scores, const float *act_scores,
    const float *dropout_mask, const float *grad_attention,
    float *grad_src_features, float *grad_dst_features,
    float *grad_edge_features, float *grad_weights, float *grad_sm_scores,
    float *grad_wspace_feat, float *grad_wspace_weights, int dim_node,
    const cudnnGnnMhaParams_t *params) {
  if (!graph || !params || !graph->cscOffsets || !attn_weights ||
      !sm_scores || !act_scores || !grad_sm_scores ||
      (graph->nIndices > 0 && !graph->cscIndices) ||
      (graph->nSrcNodes > 0 && (!src_features || !grad_src_features)) ||
      (graph->nDstNodes > 0 && (!dst_features || !grad_dst_features)) ||
      (edge_features == NULL) != (grad_edge_features == NULL) ||
      (graph->nDstNodes > 0 && !grad_out) || dim_node <= 0 ||
      params->numHeads <= 0 || dim_node % params->numHeads)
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
  if (grad_src_features == grad_dst_features &&
      graph->nSrcNodes != graph->nDstNodes)
    return -1;
  const int dim_head = dim_node / params->numHeads;
  const int output_width = params->concatHeads ? dim_node : dim_head;
  const uint64_t edge_count = (uint64_t)graph->nIndices;
  const uint64_t weight_count = (uint64_t)dim_node;
  const uint64_t score_count = (uint64_t)2 * params->numHeads * edge_count;
  if (graph->nSrcNodes > 0)
    memset(grad_src_features, 0,
           (size_t)graph->nSrcNodes * (size_t)dim_node * sizeof(float));
  if (grad_dst_features != grad_src_features && graph->nDstNodes > 0)
    memset(grad_dst_features, 0,
           (size_t)graph->nDstNodes * (size_t)dim_node * sizeof(float));
  if (edge_features && graph->nIndices > 0)
    memset(grad_edge_features, 0,
           (size_t)graph->nIndices * (size_t)dim_node * sizeof(float));
  if (grad_weights)
    memset(grad_weights, 0, (size_t)dim_node * sizeof(float));
  if (score_count)
    memset(grad_sm_scores, 0, (size_t)score_count * sizeof(float));
  if (deterministic) {
    if (edge_count)
      memset(grad_wspace_feat, 0,
             (size_t)graph->nIndices * (size_t)dim_node * sizeof(float));
    if (graph->nDstNodes > 0)
      memset(grad_wspace_weights, 0,
             (size_t)graph->nDstNodes * (size_t)dim_node * sizeof(float));
  }

  const float head_scale =
      params->concatHeads ? 1.0f : 1.0f / (float)params->numHeads;
  for (int64_t destination = 0; destination < graph->nDstNodes;
       ++destination) {
    const int64_t begin =
        gatv2b_host_index(graph->cscOffsets, width, destination);
    const int64_t end =
        gatv2b_host_index(graph->cscOffsets, width, destination + 1);
    if (begin < 0 || end < begin || end > graph->nIndices)
      return -1;
    for (int head = 0; head < params->numHeads; ++head) {
      float softmax_dot = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t source =
            gatv2b_host_index(graph->cscIndices, width, edge);
        const int row = gatv2b_host_edge_row(graph, width, edge);
        if (source < 0 || source >= graph->nSrcNodes || row < 0 ||
            row >= graph->nIndices)
          return -1;
        const uint64_t index = (uint64_t)head * edge_count + row;
        const float alpha =
            sm_scores[(uint64_t)params->numHeads * edge_count + index];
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
            gatv2b_host_index(graph->cscIndices, width, edge);
        const int row = gatv2b_host_edge_row(graph, width, edge);
        const uint64_t index = (uint64_t)head * edge_count + row;
        const float alpha =
            sm_scores[(uint64_t)params->numHeads * edge_count + index];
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
        gatv2b_host_index(graph->cscOffsets, width, destination);
    const int64_t end =
        gatv2b_host_index(graph->cscOffsets, width, destination + 1);
    for (int head = 0; head < params->numHeads; ++head) {
      for (int channel = 0; channel < dim_head; ++channel) {
        const int feature = head * dim_head + channel;
        const int output_channel = params->concatHeads ? feature : channel;
        const float upstream =
            grad_out[destination * output_width + output_channel];
        float destination_gradient = 0.0f;
        float weight_gradient = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
          const int64_t source =
              gatv2b_host_index(graph->cscIndices, width, edge);
          const int row = gatv2b_host_edge_row(graph, width, edge);
          if (source < 0 || source >= graph->nSrcNodes || row < 0 ||
              row >= graph->nIndices)
            return -1;
          const uint64_t index = (uint64_t)head * edge_count + row;
          const float d_logit = grad_sm_scores[index];
          const float activated = act_scores[(uint64_t)row * dim_node + feature];
          const float d_pre =
              d_logit * attn_weights[feature] *
              gatv2b_activation_derivative(activated, params);
          const float alpha =
              sm_scores[(uint64_t)params->numHeads * edge_count + index];
          const float mask = dropout_mask ? dropout_mask[index] : 1.0f;
          const float source_contribution =
              alpha * mask * head_scale * upstream + d_pre;
          if (deterministic) {
            grad_wspace_feat[(uint64_t)row * dim_node + feature] =
                source_contribution;
          } else {
            grad_src_features[source * dim_node + feature] +=
                source_contribution;
          }
          destination_gradient += d_pre;
          if (edge_features)
            grad_edge_features[(uint64_t)row * dim_node + feature] = d_pre;
          weight_gradient += d_logit * activated;
        }
        grad_dst_features[destination * dim_node + feature] +=
            destination_gradient;
        if (deterministic) {
          grad_wspace_weights[destination * dim_node + feature] =
              weight_gradient;
        } else if (grad_weights) {
          grad_weights[feature] += weight_gradient;
        }
      }
    }
  }

  if (deterministic) {
    for (int64_t source = 0; source < graph->nSrcNodes; ++source) {
      const int64_t begin =
          gatv2b_host_index(graph->cscRevOffsets, width, source);
      const int64_t end =
          gatv2b_host_index(graph->cscRevOffsets, width, source + 1);
      if (begin < 0 || end < begin || end > graph->nIndices)
        return -1;
      for (int feature = 0; feature < dim_node; ++feature) {
        float sum = 0.0f;
        for (int64_t reverse_edge = begin; reverse_edge < end;
             ++reverse_edge) {
          const int row = gatv2b_host_index(graph->mapRevToCoo, width,
                                            reverse_edge);
          if (row < 0 || row >= graph->nIndices)
            return -1;
          sum += grad_wspace_feat[(uint64_t)row * dim_node + feature];
        }
        grad_src_features[source * dim_node + feature] += sum;
      }
    }
    if (grad_weights) {
      for (uint64_t feature = 0; feature < weight_count; ++feature)
        for (int64_t destination = 0; destination < graph->nDstNodes;
             ++destination)
          grad_weights[feature] +=
              grad_wspace_weights[(uint64_t)destination * dim_node + feature];
    }
  }
  return 0;
}
