#include "../include/cudnn_gnn_ops.h"
#include "../kernels/cudnn/gnn_agg_simple_abi.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum { SRC_N = 4, DST_N = 4, EDGES = 6, NODE_DIM = 2, EDGE_DIM = 1,
       CONCAT_DIM = 1, REDUCE_DIM = NODE_DIM + EDGE_DIM,
       OUTPUT_DIM = REDUCE_DIM + CONCAT_DIM };

static int64_t get_index(const void *data, size_t width, int64_t index) {
  return width == sizeof(int32_t) ? ((const int32_t *)data)[index]
                                 : ((const int64_t *)data)[index];
}

static void set_index(void *data, size_t width, int64_t index,
                      int64_t value) {
  if (width == sizeof(int32_t))
    ((int32_t *)data)[index] = (int32_t)value;
  else
    ((int64_t *)data)[index] = value;
}

static void expect_float(float actual, float expected) {
  if (isnan(expected)) {
    assert(isnan(actual));
  } else {
    assert(fabsf(actual - expected) < 1.0e-6f);
  }
}

static void run_oracle(const void *offsets, const void *indices, const void *map,
                       size_t index_width) {
  const float node[SRC_N * NODE_DIM] = {
      5, 10, 5, 8, 2, 6, 9, 6};
  const float edge[EDGES] = {100, 50, 100, 20, 70, 100};
  const float concat[DST_N] = {1000, 2000, 3000, 4000};
  const float dy[DST_N * OUTPUT_DIM] = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  const float expected_value[2][DST_N][REDUCE_DIM] = {
      {{5, 10, 100}, {NAN, NAN, NAN}, {9, 10, 100}, {NAN, NAN, NAN}},
      {{5, 8, 70}, {NAN, NAN, NAN}, {5, 6, 20}, {NAN, NAN, NAN}}};
  const int64_t expected_position[2][DST_N][REDUCE_DIM] = {
      {{0, 1, 0}, {-1, -1, -1}, {3, 4, 3}, {-1, -1, -1}},
      {{0, 0, 2}, {-1, -1, -1}, {4, 3, 4}, {-1, -1, -1}}};
  const float expected_grad_node[2][SRC_N * NODE_DIM] = {
      {0, 12, 1, 0, 0, 0, 9, 0},
      {9, 0, 1, 2, 0, 0, 0, 10}};
  const float expected_grad_edge[2][EDGES] = {
      {11, 0, 0, 0, 0, 3},
      {0, 0, 0, 11, 3, 0}};
  const float expected_grad_concat[DST_N] = {4, 8, 12, 16};

  for (int op_index = 0; op_index < 2; ++op_index) {
    const cudnnGnnAggOp_t op = op_index == 0 ? CUDNN_GNN_AGG_MAX
                                             : CUDNN_GNN_AGG_MIN;
    float output[DST_N * OUTPUT_DIM] = {0};
    int64_t positions[DST_N * REDUCE_DIM];
    float grad_node[SRC_N * NODE_DIM] = {0};
    float grad_edge[EDGES] = {0};
    float grad_concat[DST_N] = {0};

    for (int64_t dst = 0; dst < DST_N; ++dst) {
      const int64_t begin = get_index(offsets, index_width, dst);
      const int64_t end = get_index(offsets, index_width, dst + 1);
      for (int feature = 0; feature < REDUCE_DIM; ++feature) {
        const bool node_feature = feature < NODE_DIM;
        bool found = false;
        bool saw_nan = false;
        float best = op == CUDNN_GNN_AGG_MAX ? -INFINITY : INFINITY;
        int64_t best_edge = -1;
        for (int64_t edge_slot = begin; edge_slot < end; ++edge_slot) {
          const int64_t row = node_feature
                                  ? get_index(indices, index_width, edge_slot)
                                  : get_index(map, index_width, edge_slot);
          const float value = node_feature
                                  ? node[row * NODE_DIM + feature]
                                  : edge[row];
          if (isnan(value)) {
            if (!saw_nan) {
              best = value;
              best_edge = edge_slot;
              saw_nan = true;
            }
          } else if (!saw_nan &&
                     (!found || (op == CUDNN_GNN_AGG_MAX ? value > best
                                                         : value < best))) {
            best = value;
            best_edge = edge_slot;
            found = true;
          }
        }
        const float result = found || saw_nan ? best : NAN;
        output[dst * OUTPUT_DIM + feature] = result;
        positions[dst * REDUCE_DIM + feature] = best_edge;
        expect_float(result, expected_value[op_index][dst][feature]);
        assert(best_edge == expected_position[op_index][dst][feature]);
      }
      output[dst * OUTPUT_DIM + REDUCE_DIM] = concat[dst];
    }

    for (int64_t dst = 0; dst < DST_N; ++dst) {
      const int64_t begin = get_index(offsets, index_width, dst);
      const int64_t end = get_index(offsets, index_width, dst + 1);
      for (int feature = 0; feature < REDUCE_DIM; ++feature) {
        const int64_t edge_slot = positions[dst * REDUCE_DIM + feature];
        if (edge_slot < begin || edge_slot >= end)
          continue;
        const float contribution = dy[dst * OUTPUT_DIM + feature];
        if (feature < NODE_DIM) {
          const int64_t source = get_index(indices, index_width, edge_slot);
          grad_node[source * NODE_DIM + feature] += contribution;
        } else {
          const int64_t edge_row = get_index(map, index_width, edge_slot);
          grad_edge[edge_row] += contribution;
        }
      }
      grad_concat[dst] = dy[dst * OUTPUT_DIM + REDUCE_DIM];
    }

    for (size_t i = 0; i < DST_N * OUTPUT_DIM; ++i) {
      const int feature = (int)(i % OUTPUT_DIM);
      if (feature < REDUCE_DIM)
        expect_float(output[i], expected_value[op_index][i / OUTPUT_DIM][feature]);
      else
        expect_float(output[i], concat[i / OUTPUT_DIM]);
    }
    for (size_t i = 0; i < SRC_N * NODE_DIM; ++i)
      expect_float(grad_node[i], expected_grad_node[op_index][i]);
    for (size_t i = 0; i < EDGES; ++i)
      expect_float(grad_edge[i], expected_grad_edge[op_index][i]);
    for (size_t i = 0; i < DST_N; ++i)
      expect_float(grad_concat[i], expected_grad_concat[i]);

    /* Check the public outPositions storage shape and graph index width. */
    int32_t positions32[DST_N * REDUCE_DIM];
    int64_t positions64[DST_N * REDUCE_DIM];
    for (int64_t i = 0; i < DST_N * REDUCE_DIM; ++i) {
      set_index(index_width == sizeof(int32_t) ? (void *)positions32
                                               : (void *)positions64,
                index_width, i, positions[i]);
      assert(get_index(index_width == sizeof(int32_t) ? (void *)positions32
                                                      : (void *)positions64,
                       index_width, i) == positions[i]);
    }
  }
}

int main(void) {
  const int32_t offsets32[DST_N + 1] = {0, 3, 3, 6, 6};
  const int32_t indices32[EDGES] = {1, 0, 1, 3, 0, 3};
  const int32_t map32[EDGES] = {5, 2, 4, 0, 3, 1};
  const int64_t offsets64[DST_N + 1] = {0, 3, 3, 6, 6};
  const int64_t indices64[EDGES] = {1, 0, 1, 3, 0, 3};
  const int64_t map64[EDGES] = {5, 2, 4, 0, 3, 1};

  _Static_assert(sizeof(nvk_cudnn_gnn_agg_params) == 144,
                 "MAX/MIN GNN kernel ABI");
  run_oracle(offsets32, indices32, map32, sizeof(int32_t));
  run_oracle(offsets64, indices64, map64, sizeof(int64_t));
  puts("cuDNN GNN MAX/MIN CPU oracle passed (FP32, int32/int64 positions)");
  return 0;
}
