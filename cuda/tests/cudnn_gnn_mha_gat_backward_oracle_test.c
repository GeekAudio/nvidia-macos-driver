#include "cudnn_gnn_mha_gat_backward_oracle.h"
#include "cudnn_gnn_mha_gat_oracle.h"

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
  DIM_EDGE = 4,
  NUM_HEADS = 2,
  WEIGHT_COUNT = 2 * DIM_NODE + DIM_EDGE,
  EDGE_ROWS = NUM_HEADS * NUM_EDGES,
  MAX_OUTPUT = NUM_DST * DIM_NODE,
};

static const int32_t kOffsets[] = {0, 2, 2, 4};
static const int32_t kIndices[] = {2, 0, 1, 3};
static const int32_t kMap[] = {3, 1, 0, 2};
static const int32_t kRevOffsets[] = {0, 1, 2, 3, 4};
static const int32_t kRevMap[] = {1, 0, 3, 2};
static const float kSource[NUM_SRC * DIM_NODE] = {
    0.20f, -0.35f, 0.15f, 0.60f, -0.45f, 0.30f, 0.55f, -0.10f,
    0.75f, 0.25f, -0.50f, 0.35f, -0.25f, 0.80f, 0.10f, -0.65f};
static const float kDestination[NUM_DST * DIM_NODE] = {
    0.40f, -0.20f, 0.30f, 0.15f, -0.55f, 0.25f,
    0.65f, -0.35f, 0.10f, 0.50f, -0.40f, 0.20f};
static const float kEdge[NUM_EDGES * DIM_EDGE] = {
    0.10f, 0.35f, -0.20f, 0.45f, -0.30f, 0.15f, 0.50f, -0.25f,
    0.40f, -0.10f, 0.20f, 0.30f, -0.15f, 0.55f, -0.35f, 0.25f};
static const float kWeights[WEIGHT_COUNT] = {
    0.30f, -0.20f, 0.40f, 0.15f, -0.10f, 0.35f, 0.25f, -0.30f,
    0.20f, -0.15f, 0.45f, 0.10f};
static const float kDropout[EDGE_ROWS] = {
    0.75f, 1.10f, 0.60f, 1.25f, 0.90f, 0.55f, 1.15f, 0.80f};
static const float kGradAttention[EDGE_ROWS] = {
    0.20f, -0.10f, 0.30f, 0.05f, -0.15f, 0.25f, 0.10f, -0.20f};

static void close_enough(float actual, float expected, float tolerance) {
  assert(isfinite(actual) && isfinite(expected));
  assert(fabsf(actual - expected) <= tolerance * (1.0f + fabsf(expected)));
}

static float run_loss(float *source, float *destination, float *edge,
                      float *weights, const float *dropout,
                      const float *grad_attention, const float *grad_out,
                      const cudnnGnnMhaParams_t *params) {
  const cudnnGnnCscGraph_t graph = {
      .cscOffsets = kOffsets,
      .cscIndices = kIndices,
      .mapCscToCoo = kMap,
      .mapRevToCoo = kRevMap,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = kRevOffsets};
  return nvk_cudnn_gnn_mha_gat_backward_loss(
      &graph, source, destination, edge, weights, dropout, grad_attention,
      grad_out, DIM_NODE, DIM_EDGE, params);
}

static void finite_difference(float *values, const float *analytic,
                              size_t count, float *source, float *destination,
                              float *edge, float *weights,
                              const float *grad_out,
                              const cudnnGnnMhaParams_t *params,
                              int array_index) {
  const float epsilon = 1.0e-3f;
  for (size_t index = 0; index < count; ++index) {
    const float original = values[index];
    values[index] = original + epsilon;
    const float plus = run_loss(source, destination, edge, weights, kDropout,
                                kGradAttention, grad_out, params);
    values[index] = original - epsilon;
    const float minus = run_loss(source, destination, edge, weights, kDropout,
                                 kGradAttention, grad_out, params);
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

static void run_case(int concat_heads, cudnnGnnActivationOp_t activation) {
  float source[NUM_SRC * DIM_NODE];
  float destination[NUM_DST * DIM_NODE];
  float edge[NUM_EDGES * DIM_EDGE];
  float weights[WEIGHT_COUNT];
  memcpy(source, kSource, sizeof(source));
  memcpy(destination, kDestination, sizeof(destination));
  memcpy(edge, kEdge, sizeof(edge));
  memcpy(weights, kWeights, sizeof(weights));
  const int output_width = concat_heads ? DIM_NODE : DIM_NODE / NUM_HEADS;
  float grad_out[MAX_OUTPUT];
  for (int i = 0; i < NUM_DST * output_width; ++i)
    grad_out[i] = 0.15f * (float)(i + 1) - 0.4f;
  const cudnnGnnMhaParams_t params = {
      .activation = activation,
      .activationAlpha = 0.23f,
      .numHeads = NUM_HEADS,
      .concatHeads = concat_heads};
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = kOffsets,
      .cscIndices = kIndices,
      .mapCscToCoo = kMap,
      .mapRevToCoo = kRevMap,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = kRevOffsets};
  float expected_output[MAX_OUTPUT] = {0};
  float saved_scores[2 * EDGE_ROWS] = {0};
  assert(nvk_cudnn_gnn_mha_gat_reference(
             &graph, source, destination, edge, weights, kDropout,
             expected_output, saved_scores, DIM_NODE, DIM_EDGE, &params) == 0);

  float grad_src[NUM_SRC * DIM_NODE] = {0};
  float grad_dst[NUM_DST * DIM_NODE] = {0};
  float grad_edge[NUM_EDGES * DIM_EDGE] = {0};
  float grad_weights[WEIGHT_COUNT] = {0};
  float grad_scores[2 * EDGE_ROWS] = {0};
  float grad_src_det[NUM_SRC * DIM_NODE] = {0};
  float grad_dst_det[NUM_DST * DIM_NODE] = {0};
  float grad_edge_det[NUM_EDGES * DIM_EDGE] = {0};
  float grad_weights_det[WEIGHT_COUNT] = {0};
  float grad_scores_det[2 * EDGE_ROWS] = {0};
  float workspace_feat[NUM_EDGES * DIM_NODE] = {0};
  float workspace_weights[NUM_DST * WEIGHT_COUNT] = {0};
  assert(nvk_cudnn_gnn_mha_gat_backward_reference(
             &graph, grad_out, source, destination, edge, weights,
             saved_scores, kDropout, kGradAttention, grad_src, grad_dst,
             grad_edge, grad_weights, grad_scores, NULL, NULL, DIM_NODE,
             DIM_EDGE, &params) == 0);
  assert(nvk_cudnn_gnn_mha_gat_backward_reference(
             &graph, grad_out, source, destination, edge, weights,
             saved_scores, kDropout, kGradAttention, grad_src_det,
             grad_dst_det, grad_edge_det, grad_weights_det, grad_scores_det,
             workspace_feat, workspace_weights, DIM_NODE, DIM_EDGE,
             &params) == 0);

  for (size_t i = 0; i < sizeof(grad_src) / sizeof(float); ++i)
    close_enough(grad_src[i], grad_src_det[i], 2.0e-6f);
  for (size_t i = 0; i < sizeof(grad_dst) / sizeof(float); ++i)
    close_enough(grad_dst[i], grad_dst_det[i], 2.0e-6f);
  for (size_t i = 0; i < sizeof(grad_edge) / sizeof(float); ++i)
    close_enough(grad_edge[i], grad_edge_det[i], 2.0e-6f);
  for (size_t i = 0; i < WEIGHT_COUNT; ++i)
    close_enough(grad_weights[i], grad_weights_det[i], 2.0e-6f);
  for (size_t i = 0; i < 2 * EDGE_ROWS; ++i)
    close_enough(grad_scores[i], grad_scores_det[i], 2.0e-6f);

  finite_difference(source, grad_src, sizeof(source) / sizeof(float), source,
                    destination, edge, weights, grad_out, &params, 0);
  finite_difference(destination, grad_dst,
                    sizeof(destination) / sizeof(float), source, destination,
                    edge, weights, grad_out, &params, 1);
  finite_difference(edge, grad_edge, sizeof(edge) / sizeof(float), source,
                    destination, edge, weights, grad_out, &params, 2);
  finite_difference(weights, grad_weights, WEIGHT_COUNT, source, destination,
                    edge, weights, grad_out, &params, 3);

  for (int head = 0; head < NUM_HEADS; ++head) {
    for (int destination_index = 0; destination_index < NUM_DST;
         ++destination_index) {
      const int begin = kOffsets[destination_index];
      const int end = kOffsets[destination_index + 1];
      float sum = 0.0f;
      for (int e = begin; e < end; ++e) {
        const int row = kMap[e];
        const int index = head * NUM_EDGES + row;
        const float alpha = saved_scores[NUM_HEADS * NUM_EDGES + index];
        const float d_alpha = grad_scores[NUM_HEADS * NUM_EDGES + index];
        sum += alpha * d_alpha;
      }
      for (int e = begin; e < end; ++e) {
        const int row = kMap[e];
        const int index = head * NUM_EDGES + row;
        const float alpha = saved_scores[NUM_HEADS * NUM_EDGES + index];
        const float d_alpha = grad_scores[NUM_HEADS * NUM_EDGES + index];
        close_enough(grad_scores[index], alpha * (d_alpha - sum), 2.0e-6f);
      }
    }
  }
}

static void test_homogeneous_gradient_alias(void) {
  const int32_t offsets[] = {0, 2, 2, 4};
  const int32_t indices[] = {2, 0, 1, 2};
  const int32_t map[] = {3, 1, 0, 2};
  const int32_t reverse_offsets[] = {0, 1, 2, 4};
  const int32_t reverse_map[] = {1, 0, 3, 2};
  float features[NUM_DST * DIM_NODE];
  memcpy(features, kDestination, sizeof(features));
  float edge[NUM_EDGES * DIM_EDGE];
  memcpy(edge, kEdge, sizeof(edge));
  float weights[WEIGHT_COUNT];
  memcpy(weights, kWeights, sizeof(weights));
  const float grad_out[NUM_DST * DIM_NODE] = {
      0.2f, -0.1f, 0.3f, -0.4f, 0, 0, 0, 0, -0.2f, 0.4f, 0.1f, 0.5f};
  const cudnnGnnMhaParams_t params = {
      .activation = CUDNN_GNN_ACT_TANH,
      .activationAlpha = 0.23f,
      .numHeads = NUM_HEADS,
      .concatHeads = 1};
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = offsets,
      .cscIndices = indices,
      .mapCscToCoo = map,
      .mapRevToCoo = reverse_map,
      .nSrcNodes = NUM_DST,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = reverse_offsets};
  float forward[NUM_DST * DIM_NODE] = {0};
  float scores[2 * EDGE_ROWS] = {0};
  assert(nvk_cudnn_gnn_mha_gat_reference(
             &graph, features, features, edge, weights, kDropout, forward,
             scores, DIM_NODE, DIM_EDGE, &params) == 0);
  for (int deterministic = 0; deterministic <= 1; ++deterministic) {
    float separate_src[NUM_DST * DIM_NODE] = {0};
    float separate_dst[NUM_DST * DIM_NODE] = {0};
    float alias[NUM_DST * DIM_NODE] = {0};
    float separate_edge[NUM_EDGES * DIM_EDGE] = {0};
    float alias_edge[NUM_EDGES * DIM_EDGE] = {0};
    float separate_weights[WEIGHT_COUNT] = {0};
    float alias_weights[WEIGHT_COUNT] = {0};
    float separate_scores[2 * EDGE_ROWS] = {0};
    float alias_scores[2 * EDGE_ROWS] = {0};
    float workspace_feat[NUM_EDGES * DIM_NODE] = {0};
    float workspace_weights[NUM_DST * WEIGHT_COUNT] = {0};
    float alias_workspace_feat[NUM_EDGES * DIM_NODE] = {0};
    float alias_workspace_weights[NUM_DST * WEIGHT_COUNT] = {0};
    assert(nvk_cudnn_gnn_mha_gat_backward_reference(
               &graph, grad_out, features, features, edge, weights, scores,
               kDropout, kGradAttention, separate_src, separate_dst,
               separate_edge, separate_weights, separate_scores,
               deterministic ? workspace_feat : NULL,
               deterministic ? workspace_weights : NULL, DIM_NODE, DIM_EDGE,
               &params) == 0);
    assert(nvk_cudnn_gnn_mha_gat_backward_reference(
               &graph, grad_out, features, features, edge, weights, scores,
               kDropout, kGradAttention, alias, alias, alias_edge,
               alias_weights, alias_scores,
               deterministic ? alias_workspace_feat : NULL,
               deterministic ? alias_workspace_weights : NULL, DIM_NODE,
               DIM_EDGE, &params) == 0);
    for (size_t i = 0; i < NUM_DST * DIM_NODE; ++i)
      close_enough(alias[i], separate_src[i] + separate_dst[i], 2.0e-6f);
    for (size_t i = 0; i < NUM_EDGES * DIM_EDGE; ++i)
      close_enough(alias_edge[i], separate_edge[i], 2.0e-6f);
    for (size_t i = 0; i < WEIGHT_COUNT; ++i)
      close_enough(alias_weights[i], separate_weights[i], 2.0e-6f);
    for (size_t i = 0; i < 2 * EDGE_ROWS; ++i)
      close_enough(alias_scores[i], separate_scores[i], 2.0e-6f);
  }
}

int main(void) {
  run_case(0, CUDNN_GNN_ACT_TANH);
  run_case(1, CUDNN_GNN_ACT_TANH);
  run_case(1, CUDNN_GNN_ACT_LINEAR);
  test_homogeneous_gradient_alias();
  puts("cuDNN GNN MHA GAT backward CPU finite differences passed: mapped edges, dropout, gradAttention, edge/node/weight gradients, deterministic reduction, concat/mean heads, and homogeneous gradient alias");
  return 0;
}
