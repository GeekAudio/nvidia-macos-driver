#include "include/cudnn_gnn_ops.h"
#include "kernels/cudnn/gnn_agg_simple_abi.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(offsetof(cudnnGnnCscGraph_t, cscOffsets) == 0,
               "cuDNN GNN graph ABI: cscOffsets");
_Static_assert(offsetof(cudnnGnnCscGraph_t, cscIndices) == 8,
               "cuDNN GNN graph ABI: cscIndices");
_Static_assert(offsetof(cudnnGnnCscGraph_t, mapCscToCoo) == 16,
               "cuDNN GNN graph ABI: mapCscToCoo");
_Static_assert(offsetof(cudnnGnnCscGraph_t, mapRevToCoo) == 24,
               "cuDNN GNN graph ABI: mapRevToCoo");
_Static_assert(offsetof(cudnnGnnCscGraph_t, nSrcNodes) == 32,
               "cuDNN GNN graph ABI: nSrcNodes");
_Static_assert(offsetof(cudnnGnnCscGraph_t, nDstNodes) == 40,
               "cuDNN GNN graph ABI: nDstNodes");
_Static_assert(offsetof(cudnnGnnCscGraph_t, nIndices) == 48,
               "cuDNN GNN graph ABI: nIndices");
_Static_assert(offsetof(cudnnGnnCscGraph_t, idxType) == 56,
               "cuDNN GNN graph ABI: idxType");
_Static_assert(offsetof(cudnnGnnCscGraph_t, cscRevOffsets) == 64,
               "cuDNN GNN graph ABI: cscRevOffsets");
_Static_assert(sizeof(cudnnGnnCscGraph_t) == 72,
               "cuDNN 9.28.1 graph descriptor ABI");
_Static_assert(sizeof(nvk_cudnn_gnn_agg_params) == 136,
               "GNN aggregation kernel parameter ABI");

typedef cudnnStatus_t(CUDNNWINAPI *local_gnn_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, void *, void *, int, int, int, cudnnDataType_t,
    cudnnGnnAggOp_t);
typedef cudnnStatus_t(CUDNNWINAPI *local_gnn_backward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    void *, void *, void *, int, int, int, cudnnDataType_t, cudnnGnnAggOp_t);

_Static_assert(_Generic(&cudnnGnnAggSimpleForward,
                        local_gnn_forward_signature: 1, default: 0),
               "local GNN forward declaration ABI");
_Static_assert(_Generic(&cudnnGnnAggSimpleBackward,
                        local_gnn_backward_signature: 1, default: 0),
               "local GNN backward declaration ABI");

enum { NUM_SRC = 4, NUM_DST = 3, NUM_EDGES = 4, NODE_DIM = 2,
       EDGE_DIM = 1, CONCAT_DIM = 1, OUTPUT_DIM = 4 };

static int64_t index_at(const void *indices, size_t width, int64_t position) {
  if (width == sizeof(int32_t))
    return ((const int32_t *)indices)[position];
  return ((const int64_t *)indices)[position];
}

static void check_close(float actual, float expected) {
  if (isnan(expected)) {
    assert(isnan(actual));
    return;
  }
  if (fabsf(actual - expected) >= 1.0e-6f) {
    fprintf(stderr, "CPU oracle mismatch: actual=%g expected=%g\n", actual,
            expected);
    assert(0);
  }
}

static void run_cpu_oracle(const void *offsets, const void *indices,
                           const void *map, size_t index_width) {
  const float node_features[NUM_SRC * NODE_DIM] = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const float edge_features[NUM_EDGES] = {10.0f, 20.0f, 30.0f, 40.0f};
  const float concat_features[NUM_DST] = {100.0f, 200.0f, 300.0f};
  const float grad_output[NUM_DST * OUTPUT_DIM] = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
      7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  const float expected_sum[NUM_DST * OUTPUT_DIM] = {
      6.0f, 8.0f, 60.0f, 100.0f, 0.0f, 0.0f,
      0.0f, 200.0f, 10.0f, 12.0f, 40.0f, 300.0f};
  const float expected_mean[NUM_DST * OUTPUT_DIM] = {
      3.0f, 4.0f, 30.0f, 100.0f, NAN, NAN,
      NAN, 200.0f, 5.0f, 6.0f, 20.0f, 300.0f};
  const float expected_sum_grad_node[NUM_SRC * NODE_DIM] = {
      1.0f, 2.0f, 9.0f, 10.0f, 1.0f, 2.0f, 9.0f, 10.0f};
  const float expected_mean_grad_node[NUM_SRC * NODE_DIM] = {
      0.5f, 1.0f, 4.5f, 5.0f, 0.5f, 1.0f, 4.5f, 5.0f};
  const float expected_sum_grad_edge[NUM_EDGES] = {11.0f, 3.0f, 11.0f, 3.0f};
  const float expected_mean_grad_edge[NUM_EDGES] = {5.5f, 1.5f, 5.5f, 1.5f};
  const float expected_grad_concat[NUM_DST] = {4.0f, 8.0f, 12.0f};

  for (int aggregation = CUDNN_GNN_AGG_SUM;
       aggregation <= CUDNN_GNN_AGG_MEAN; ++aggregation) {
    float output[NUM_DST * OUTPUT_DIM];
    float grad_node[NUM_SRC * NODE_DIM] = {0};
    float grad_edge[NUM_EDGES] = {0};
    float grad_concat[NUM_DST] = {0};
    const float *expected_output = aggregation == CUDNN_GNN_AGG_SUM
                                       ? expected_sum
                                       : expected_mean;
    const float *expected_node_grad = aggregation == CUDNN_GNN_AGG_SUM
                                          ? expected_sum_grad_node
                                          : expected_mean_grad_node;
    const float *expected_edge_grad = aggregation == CUDNN_GNN_AGG_SUM
                                          ? expected_sum_grad_edge
                                          : expected_mean_grad_edge;

    for (int64_t destination = 0; destination < NUM_DST; ++destination) {
      const int64_t begin = index_at(offsets, index_width, destination);
      const int64_t end = index_at(offsets, index_width, destination + 1);
      const int64_t degree = end - begin;
      for (int feature = 0; feature < NODE_DIM; ++feature) {
        float sum = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
          const int64_t source = index_at(indices, index_width, edge);
          sum += node_features[source * NODE_DIM + feature];
        }
        output[destination * OUTPUT_DIM + feature] =
            aggregation == CUDNN_GNN_AGG_MEAN
                ? (degree ? sum / (float)degree : NAN)
                : sum;
      }
      float edge_sum = 0.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t edge_row = index_at(map, index_width, edge);
        edge_sum += edge_features[edge_row];
      }
      output[destination * OUTPUT_DIM + NODE_DIM] =
          aggregation == CUDNN_GNN_AGG_MEAN
              ? (degree ? edge_sum / (float)degree : NAN)
              : edge_sum;
      output[destination * OUTPUT_DIM + NODE_DIM + EDGE_DIM] =
          concat_features[destination];
    }

    for (int64_t destination = 0; destination < NUM_DST; ++destination) {
      const int64_t begin = index_at(offsets, index_width, destination);
      const int64_t end = index_at(offsets, index_width, destination + 1);
      const int64_t degree = end - begin;
      grad_concat[destination] =
          grad_output[destination * OUTPUT_DIM + NODE_DIM + EDGE_DIM];
      if (degree == 0)
        continue;
      const float scale = aggregation == CUDNN_GNN_AGG_MEAN
                              ? 1.0f / (float)degree
                              : 1.0f;
      for (int64_t edge = begin; edge < end; ++edge) {
        const int64_t source = index_at(indices, index_width, edge);
        const int64_t edge_row = index_at(map, index_width, edge);
        for (int feature = 0; feature < NODE_DIM; ++feature)
          grad_node[source * NODE_DIM + feature] +=
              grad_output[destination * OUTPUT_DIM + feature] * scale;
        grad_edge[edge_row] +=
            grad_output[destination * OUTPUT_DIM + NODE_DIM] * scale;
      }
    }

    for (size_t index = 0; index < NUM_DST * OUTPUT_DIM; ++index)
      check_close(output[index], expected_output[index]);
    for (size_t index = 0; index < NUM_SRC * NODE_DIM; ++index)
      check_close(grad_node[index], expected_node_grad[index]);
    for (size_t index = 0; index < NUM_EDGES; ++index)
      check_close(grad_edge[index], expected_edge_grad[index]);
    for (size_t index = 0; index < NUM_DST; ++index)
      check_close(grad_concat[index], expected_grad_concat[index]);
  }
}

int main(void) {
  const int32_t offsets32[] = {0, 2, 2, 4};
  const int32_t indices32[] = {0, 2, 1, 3};
  const int32_t map32[] = {3, 1, 0, 2};
  const int64_t offsets64[] = {0, 2, 2, 4};
  const int64_t indices64[] = {0, 2, 1, 3};
  const int64_t map64[] = {3, 1, 0, 2};

  assert(CUDNN_GNN_AGG_SUM == 0);
  assert(CUDNN_GNN_AGG_MEAN == 1);
  assert(CUDNN_GNN_AGG_MAX == 2);
  assert(CUDNN_GNN_AGG_MIN == 3);
  run_cpu_oracle(offsets32, indices32, map32, sizeof(int32_t));
  run_cpu_oracle(offsets64, indices64, map64, sizeof(int64_t));
  puts("cuDNN GNN AggSimple FP32 CPU oracle passed (SUM/MEAN, int32/int64)");
  return 0;
}
