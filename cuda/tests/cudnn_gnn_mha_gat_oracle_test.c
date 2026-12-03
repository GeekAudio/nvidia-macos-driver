#include "cudnn_gnn_mha_gat_oracle.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static void close_enough(float actual, float expected) {
  assert(fabsf(actual - expected) <= 2.0e-5f * (1.0f + fabsf(expected)));
}

static void test_activation_values(void) {
  const int32_t offsets[] = {0, 1};
  const int32_t indices[] = {0};
  const float source[] = {1.0f, 3.0f};
  const float destination[] = {2.0f, 4.0f};
  const float edge[] = {5.0f};
  const float weights[] = {0.0f, 0.0f, 0.0f, 0.0f, -2.0f};
  const float expected_logits[] = {-10.0f, 0.0f, 1.0f / (1.0f + expf(10.0f)),
                                   tanhf(-10.0f), expf(-10.0f) - 1.0f,
                                   -3.0f, -2.5f};
  cudnnGnnCscGraph_t graph = {.cscOffsets = offsets,
                              .cscIndices = indices,
                              .nSrcNodes = 1,
                              .nDstNodes = 1,
                              .nIndices = 1,
                              .idxType = CUDNN_DATA_INT32};
  for (int activation = CUDNN_GNN_ACT_LINEAR;
       activation <= CUDNN_GNN_ACT_LEAKY_RELU; ++activation) {
    const cudnnGnnMhaParams_t params = {
        .activation = (cudnnGnnActivationOp_t)activation,
        .activationAlpha = activation == CUDNN_GNN_ACT_SCALAR ? 0.3f : 0.25f,
        .numHeads = 1,
        .concatHeads = 1};
    float output[2] = {0.0f, 0.0f};
    float scores[2] = {NAN, NAN};
    assert(nvk_cudnn_gnn_mha_gat_reference(
               &graph, source, destination, edge, weights, NULL, output,
               scores, 2, 1, &params) == 0);
    close_enough(scores[0], expected_logits[activation]);
    close_enough(scores[1], 1.0f);
    close_enough(output[0], source[0]);
    close_enough(output[1], source[1]);
  }
}

static void test_mapping_dropout_heads_and_zero_degree(void) {
  const int32_t offsets[] = {0, 2, 2, 3};
  const int32_t indices[] = {0, 2, 1};
  const int32_t map[] = {2, 0, 1};
  const int64_t offsets64[] = {0, 2, 2, 3};
  const int64_t indices64[] = {0, 2, 1};
  const int64_t map64[] = {2, 0, 1};
  const float source[] = {1, 3, 5, 7, 9, 11, 13, 15,
                          17, 19, 21, 23};
  const float destination[] = {0, 0, 0, 0, 0, 0, 0, 0,
                               0, 0, 0, 0};
  const float edge[] = {1, 2, 3, 4, 5, 6};
  const float weights[10] = {0};
  const float dropout[] = {2.0f, 0.0f, 1.0f, 0.0f, 2.0f, 1.0f};
  const float expected_concat[] = {17.5f, 20.5f, 2.5f, 3.5f, 0, 0,
                                   0, 0, 0, 0, 26, 30};
  const float expected_mean[] = {10, 12, 0, 0, 13, 15};
  const float expected_probabilities[] = {0.5f, 1.0f, 0.5f,
                                          0.5f, 1.0f, 0.5f};

  for (int use_int64 = 0; use_int64 < 2; ++use_int64) {
    cudnnGnnCscGraph_t graph = {
        .cscOffsets = use_int64 ? (const void *)offsets64 : (const void *)offsets,
        .cscIndices = use_int64 ? (const void *)indices64 : (const void *)indices,
        .mapCscToCoo = use_int64 ? (const void *)map64 : (const void *)map,
        .nSrcNodes = 3,
        .nDstNodes = 3,
        .nIndices = 3,
        .idxType = use_int64 ? CUDNN_DATA_INT64 : CUDNN_DATA_INT32};
    for (int concat = 0; concat <= 1; ++concat) {
      const cudnnGnnMhaParams_t params = {
          .activation = CUDNN_GNN_ACT_LINEAR,
          .activationAlpha = 0.2f,
          .numHeads = 2,
          .concatHeads = concat};
      float output[12] = {0};
      float scores[12] = {0};
      assert(nvk_cudnn_gnn_mha_gat_reference(
                 &graph, source, destination, edge, weights, dropout, output,
                 scores, 4, 2, &params) == 0);
      const float *expected_output = concat ? expected_concat : expected_mean;
      const size_t output_count = concat ? 12u : 6u;
      for (size_t index = 0; index < output_count; ++index)
        close_enough(output[index], expected_output[index]);
      for (size_t index = 0; index < 6; ++index) {
        close_enough(scores[index], 0.0f);
        close_enough(scores[6 + index], expected_probabilities[index]);
      }
    }
  }
}

int main(void) {
  test_activation_values();
  test_mapping_dropout_heads_and_zero_degree();
  puts("cuDNN GNN MHA GAT CPU oracle: activation, mapping, dropout, heads, and zero-degree cases passed");
  return 0;
}
