#include "cudnn_gnn_mha_gat_v2_backward_oracle.h"
#include "cudnn_gnn_mha_gat_v2_oracle.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
  NUM_SRC = 4,
  NUM_DST = 3,
  NUM_EDGES = 4,
  DIM_NODE = 4,
  NUM_HEADS = 2,
  WEIGHT_COUNT = DIM_NODE,
  SCORE_COUNT = 2 * NUM_HEADS * NUM_EDGES,
  FEATURE_WORKSPACE_COUNT = NUM_EDGES * DIM_NODE,
  WEIGHT_WORKSPACE_COUNT = NUM_DST * DIM_NODE,
  MAX_OUTPUT_COUNT = NUM_DST * DIM_NODE,
};

static const int32_t kOffsets32[] = {0, 2, 2, 4};
static const int32_t kIndices32[] = {2, 0, 1, 3};
static const int32_t kMap32[] = {3, 1, 0, 2};
static const int32_t kRevOffsets32[] = {0, 1, 2, 3, 4};
static const int32_t kRevMap32[] = {1, 0, 3, 2};
static const int64_t kOffsets64[] = {0, 2, 2, 4};
static const int64_t kIndices64[] = {2, 0, 1, 3};
static const int64_t kMap64[] = {3, 1, 0, 2};
static const int64_t kRevOffsets64[] = {0, 1, 2, 3, 4};
static const int64_t kRevMap64[] = {1, 0, 3, 2};
static const float kSource[NUM_SRC * DIM_NODE] = {
    0.20f, -0.35f, 0.15f, 0.60f, -0.45f, 0.30f, 0.55f, -0.10f,
    0.75f, 0.25f, -0.50f, 0.35f, -0.25f, 0.80f, 0.10f, -0.65f};
static const float kDestination[NUM_DST * DIM_NODE] = {
    0.40f, -0.20f, 0.30f, 0.15f, -0.55f, 0.25f,
    0.65f, -0.35f, 0.10f, 0.50f, -0.40f, 0.20f};
static const float kEdge[NUM_EDGES * DIM_NODE] = {
    0.10f, 0.35f, -0.20f, 0.45f, -0.30f, 0.15f, 0.50f, -0.25f,
    0.40f, -0.10f, 0.20f, 0.30f, -0.15f, 0.55f, -0.35f, 0.25f};
static const float kWeights[DIM_NODE] = {0.30f, -0.20f, 0.40f, 0.15f};
static const float kDropout[NUM_HEADS * NUM_EDGES] = {
    0.75f, 1.10f, 0.60f, 1.25f, 0.90f, 0.55f, 1.15f, 0.80f};
static const float kGradAttention[NUM_HEADS * NUM_EDGES] = {
    0.20f, -0.10f, 0.30f, 0.05f, -0.15f, 0.25f, 0.10f, -0.20f};

static void close_enough(float actual, float expected, float tolerance) {
  assert(isfinite(actual) && isfinite(expected));
  assert(fabsf(actual - expected) <= tolerance * (1.0f + fabsf(expected)));
}

static cudnnGnnCscGraph_t make_graph(int use_int64) {
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = use_int64 ? (const void *)kOffsets64
                              : (const void *)kOffsets32,
      .cscIndices = use_int64 ? (const void *)kIndices64
                              : (const void *)kIndices32,
      .mapCscToCoo = use_int64 ? (const void *)kMap64
                               : (const void *)kMap32,
      .mapRevToCoo = use_int64 ? (const void *)kRevMap64
                               : (const void *)kRevMap32,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = use_int64 ? CUDNN_DATA_INT64 : CUDNN_DATA_INT32,
      .cscRevOffsets = use_int64 ? (const void *)kRevOffsets64
                                 : (const void *)kRevOffsets32};
  return graph;
}

static float evaluate_loss(const cudnnGnnCscGraph_t *graph, float *source,
                           float *destination, float *edge, float *weights,
                           int with_edge, const float *grad_out,
                           const cudnnGnnMhaParams_t *params) {
  return nvk_cudnn_gnn_mha_gat_v2_backward_loss(
      graph, source, destination, with_edge ? edge : NULL, weights,
      kDropout, kGradAttention, grad_out, DIM_NODE, params);
}

static void finite_difference(float *values, const float *analytic,
                              size_t count, float *source,
                              float *destination, float *edge, float *weights,
                              int with_edge, const cudnnGnnCscGraph_t *graph,
                              const float *grad_out,
                              const cudnnGnnMhaParams_t *params,
                              int array_index) {
  const float epsilon = 1.0e-3f;
  for (size_t index = 0; index < count; ++index) {
    const float original = values[index];
    values[index] = original + epsilon;
    const float plus = evaluate_loss(graph, source, destination, edge, weights,
                                     with_edge, grad_out, params);
    values[index] = original - epsilon;
    const float minus = evaluate_loss(graph, source, destination, edge, weights,
                                      with_edge, grad_out, params);
    values[index] = original;
    const float numeric = (plus - minus) / (2.0f * epsilon);
    if (fabsf(numeric - analytic[index]) >
        2.0e-3f * (1.0f + fabsf(numeric))) {
      fprintf(stderr,
              "finite difference array %d[%zu]: analytic %.8g numeric %.8g\n",
              array_index, index, analytic[index], numeric);
      assert(0);
    }
  }
}

static void run_case(int concat_heads, int with_edge, int use_int64,
                     cudnnGnnActivationOp_t activation) {
  float source[NUM_SRC * DIM_NODE];
  float destination[NUM_DST * DIM_NODE];
  float edge[NUM_EDGES * DIM_NODE];
  float weights[DIM_NODE];
  memcpy(source, kSource, sizeof(source));
  memcpy(destination, kDestination, sizeof(destination));
  memcpy(edge, kEdge, sizeof(edge));
  memcpy(weights, kWeights, sizeof(weights));
  const int output_width = concat_heads ? DIM_NODE : DIM_NODE / NUM_HEADS;
  float grad_out[MAX_OUTPUT_COUNT];
  for (int i = 0; i < NUM_DST * output_width; ++i)
    grad_out[i] = 0.15f * (float)(i + 1) - 0.4f;
  const cudnnGnnMhaParams_t params = {
      .activation = activation,
      .activationAlpha = 0.23f,
      .numHeads = NUM_HEADS,
      .concatHeads = concat_heads};
  cudnnGnnCscGraph_t graph = make_graph(use_int64);
  float forward_output[MAX_OUTPUT_COUNT] = {0};
  float saved_scores[SCORE_COUNT] = {0};
  float saved_acts[NUM_EDGES * DIM_NODE] = {0};
  assert(nvk_cudnn_gnn_mha_gat_v2_reference(
             &graph, source, destination, with_edge ? edge : NULL, weights,
             kDropout, forward_output, saved_scores, saved_acts, DIM_NODE,
             &params) == 0);

  float grad_src[NUM_SRC * DIM_NODE] = {0};
  float grad_dst[NUM_DST * DIM_NODE] = {0};
  float grad_edge[NUM_EDGES * DIM_NODE] = {0};
  float grad_weights[DIM_NODE] = {0};
  float grad_scores[SCORE_COUNT] = {0};
  float grad_src_det[NUM_SRC * DIM_NODE] = {0};
  float grad_dst_det[NUM_DST * DIM_NODE] = {0};
  float grad_edge_det[NUM_EDGES * DIM_NODE] = {0};
  float grad_weights_det[DIM_NODE] = {0};
  float grad_scores_det[SCORE_COUNT] = {0};
  float workspace_feat[FEATURE_WORKSPACE_COUNT] = {0};
  float workspace_weights[WEIGHT_WORKSPACE_COUNT] = {0};
  assert(nvk_cudnn_gnn_mha_gat_v2_backward_reference(
             &graph, grad_out, source, destination,
             with_edge ? edge : NULL, weights, saved_scores, saved_acts,
             kDropout, kGradAttention, grad_src, grad_dst,
             with_edge ? grad_edge : NULL, grad_weights, grad_scores, NULL,
             NULL, DIM_NODE, &params) == 0);
  assert(nvk_cudnn_gnn_mha_gat_v2_backward_reference(
             &graph, grad_out, source, destination,
             with_edge ? edge : NULL, weights, saved_scores, saved_acts,
             kDropout, kGradAttention, grad_src_det, grad_dst_det,
             with_edge ? grad_edge_det : NULL, grad_weights_det,
             grad_scores_det, workspace_feat, workspace_weights, DIM_NODE,
             &params) == 0);

  for (size_t i = 0; i < NUM_SRC * DIM_NODE; ++i)
    close_enough(grad_src[i], grad_src_det[i], 2.0e-6f);
  for (size_t i = 0; i < NUM_DST * DIM_NODE; ++i)
    close_enough(grad_dst[i], grad_dst_det[i], 2.0e-6f);
  if (with_edge)
    for (size_t i = 0; i < NUM_EDGES * DIM_NODE; ++i)
      close_enough(grad_edge[i], grad_edge_det[i], 2.0e-6f);
  for (size_t i = 0; i < DIM_NODE; ++i)
    close_enough(grad_weights[i], grad_weights_det[i], 2.0e-6f);
  for (size_t i = 0; i < SCORE_COUNT; ++i)
    close_enough(grad_scores[i], grad_scores_det[i], 2.0e-6f);

  finite_difference(source, grad_src, sizeof(source) / sizeof(float), source,
                    destination, edge, weights, with_edge, &graph, grad_out,
                    &params, 0);
  finite_difference(destination, grad_dst,
                    sizeof(destination) / sizeof(float), source, destination,
                    edge, weights, with_edge, &graph, grad_out, &params, 1);
  if (with_edge)
    finite_difference(edge, grad_edge, sizeof(edge) / sizeof(float), source,
                      destination, edge, weights, with_edge, &graph, grad_out,
                      &params, 2);
  finite_difference(weights, grad_weights, DIM_NODE, source, destination,
                    edge, weights, with_edge, &graph, grad_out, &params, 3);

  for (int head = 0; head < NUM_HEADS; ++head) {
    for (int dst = 0; dst < NUM_DST; ++dst) {
      const int begin = kOffsets32[dst];
      const int end = kOffsets32[dst + 1];
      float softmax_dot = 0.0f;
      for (int edge_index = begin; edge_index < end; ++edge_index) {
        const int row = kMap32[edge_index];
        const int index = head * NUM_EDGES + row;
        const float alpha = saved_scores[NUM_HEADS * NUM_EDGES + index];
        const float d_alpha = grad_scores[NUM_HEADS * NUM_EDGES + index];
        softmax_dot += alpha * d_alpha;
      }
      for (int edge_index = begin; edge_index < end; ++edge_index) {
        const int row = kMap32[edge_index];
        const int index = head * NUM_EDGES + row;
        const float alpha = saved_scores[NUM_HEADS * NUM_EDGES + index];
        const float d_alpha = grad_scores[NUM_HEADS * NUM_EDGES + index];
        close_enough(grad_scores[index],
                     alpha * (d_alpha - softmax_dot), 2.0e-6f);
      }
    }
  }

  float grad_weights_null[DIM_NODE] = {0};
  float workspace_feat_null[FEATURE_WORKSPACE_COUNT] = {0};
  float workspace_weights_null[WEIGHT_WORKSPACE_COUNT] = {0};
  float grad_src_null[NUM_SRC * DIM_NODE] = {0};
  float grad_dst_null[NUM_DST * DIM_NODE] = {0};
  float grad_edge_null[NUM_EDGES * DIM_NODE] = {0};
  float grad_scores_null[SCORE_COUNT] = {0};
  assert(nvk_cudnn_gnn_mha_gat_v2_backward_reference(
             &graph, grad_out, source, destination,
             with_edge ? edge : NULL, weights, saved_scores, saved_acts,
             kDropout, kGradAttention, grad_src_null, grad_dst_null,
             with_edge ? grad_edge_null : NULL, NULL, grad_scores_null,
             workspace_feat_null, workspace_weights_null, DIM_NODE,
             &params) == 0);
  for (size_t i = 0; i < NUM_SRC * DIM_NODE; ++i)
    close_enough(grad_src_null[i], grad_src_det[i], 2.0e-6f);
  for (size_t i = 0; i < NUM_DST * DIM_NODE; ++i)
    close_enough(grad_dst_null[i], grad_dst_det[i], 2.0e-6f);
  (void)grad_weights_null;
}

int main(void) {
  run_case(0, 0, 0, CUDNN_GNN_ACT_TANH);
  run_case(1, 1, 0, CUDNN_GNN_ACT_TANH);
  run_case(1, 1, 1, CUDNN_GNN_ACT_LINEAR);
  puts("cuDNN GNN MHA GATv2 backward CPU finite differences passed: mapped edges, saved activations, dropout, gradAttention, node/edge/weight gradients, concat/mean heads, both workspace paths, optional gradWeights, and int32/int64 indices");
  return 0;
}
