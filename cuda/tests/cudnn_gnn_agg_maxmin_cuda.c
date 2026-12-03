#include <cudnn_gnn_ops.h>
#include <cuda_runtime_api.h>

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SRC_N = 4, DST_N = 4, EDGES = 6, NODE_DIM = 2, EDGE_DIM = 1,
       CONCAT_DIM = 1, REDUCE_DIM = NODE_DIM + EDGE_DIM,
       OUTPUT_DIM = REDUCE_DIM + CONCAT_DIM };

#define CUDA(call)                                                            \
  do {                                                                        \
    cudaError_t status = (call);                                               \
    if (status != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status)); \
      abort();                                                                 \
    }                                                                         \
  } while (0)

#define CUDNN(call)                                                           \
  do {                                                                        \
    cudnnStatus_t status = (call);                                             \
    if (status != CUDNN_STATUS_SUCCESS) {                                      \
      fprintf(stderr, "%s failed: %s\n", #call, cudnnGetErrorString(status));\
      abort();                                                                 \
    }                                                                         \
  } while (0)

static void *device_copy(const void *host, size_t bytes) {
  void *device = NULL;
  CUDA(cudaMalloc(&device, bytes));
  if (host)
    CUDA(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
  return device;
}

static void expect_float(float actual, float expected) {
  if (isnan(expected)) {
    assert(isnan(actual));
  } else if (fabsf(actual - expected) >= 1.0e-6f) {
    fprintf(stderr, "MAX/MIN mismatch actual=%g expected=%g\n", actual,
            expected);
    abort();
  }
}

static int64_t get_index(const void *data, size_t width, int64_t index) {
  return width == sizeof(int32_t) ? ((const int32_t *)data)[index]
                                 : ((const int64_t *)data)[index];
}

static void run_index_type(cudnnDataType_t index_type, size_t index_width,
                           const void *host_offsets, const void *host_indices,
                           const void *host_map) {
  const float host_node[SRC_N * NODE_DIM] = {
      5, 10, 5, 8, 2, 6, 9, 6};
  const float host_edge[EDGES] = {100, 50, 100, 20, 70, 100};
  const float host_concat[DST_N] = {1000, 2000, 3000, 4000};
  const float host_dy[DST_N * OUTPUT_DIM] = {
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

  void *d_offsets = device_copy(host_offsets, (DST_N + 1u) * index_width);
  void *d_indices = device_copy(host_indices, EDGES * index_width);
  void *d_map = device_copy(host_map, EDGES * index_width);
  float *d_node = device_copy(host_node, sizeof(host_node));
  float *d_edge = device_copy(host_edge, sizeof(host_edge));
  float *d_concat = device_copy(host_concat, sizeof(host_concat));
  float *d_dy = device_copy(host_dy, sizeof(host_dy));
  float *d_output = device_copy(NULL, DST_N * OUTPUT_DIM * sizeof(float));
  void *d_positions = device_copy(NULL, DST_N * REDUCE_DIM * index_width);
  float *d_grad_node = device_copy(NULL, SRC_N * NODE_DIM * sizeof(float));
  float *d_grad_edge = device_copy(NULL, EDGES * sizeof(float));
  float *d_grad_concat = device_copy(NULL, DST_N * sizeof(float));

  cudnnGnnCscGraph_t graph = {
      .cscOffsets = d_offsets,
      .cscIndices = d_indices,
      .mapCscToCoo = d_map,
      .mapRevToCoo = NULL,
      .nSrcNodes = SRC_N,
      .nDstNodes = DST_N,
      .nIndices = EDGES,
      .idxType = index_type,
      .cscRevOffsets = NULL};
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));

  for (int op_index = 0; op_index < 2; ++op_index) {
    const cudnnGnnAggOp_t op = op_index == 0 ? CUDNN_GNN_AGG_MAX
                                             : CUDNN_GNN_AGG_MIN;
    CUDNN(cudnnGnnAggSimpleForward(
        stream, &graph, d_node, d_edge, d_concat, d_output, d_positions,
        NODE_DIM, EDGE_DIM, CONCAT_DIM, CUDNN_DATA_FLOAT, op));
    CUDA(cudaStreamSynchronize(stream));

    float output[DST_N * OUTPUT_DIM];
    int32_t positions32[DST_N * REDUCE_DIM];
    int64_t positions64[DST_N * REDUCE_DIM];
    void *host_positions = index_width == sizeof(int32_t)
                               ? (void *)positions32
                               : (void *)positions64;
    CUDA(cudaMemcpy(output, d_output, sizeof(output), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_positions, d_positions,
                    DST_N * REDUCE_DIM * index_width,
                    cudaMemcpyDeviceToHost));
    for (int64_t dst = 0; dst < DST_N; ++dst) {
      for (int feature = 0; feature < REDUCE_DIM; ++feature) {
        expect_float(output[dst * OUTPUT_DIM + feature],
                     expected_value[op_index][dst][feature]);
        assert(get_index(host_positions, index_width,
                         dst * REDUCE_DIM + feature) ==
               expected_position[op_index][dst][feature]);
      }
      expect_float(output[dst * OUTPUT_DIM + REDUCE_DIM], host_concat[dst]);
    }

    CUDA(cudaMemset(d_grad_node, 0, SRC_N * NODE_DIM * sizeof(float)));
    CUDA(cudaMemset(d_grad_edge, 0, EDGES * sizeof(float)));
    CUDA(cudaMemset(d_grad_concat, 0, DST_N * sizeof(float)));
    CUDNN(cudnnGnnAggSimpleBackward(
        stream, &graph, d_dy, d_positions, d_grad_node, d_grad_edge,
        d_grad_concat, NODE_DIM, EDGE_DIM, CONCAT_DIM, CUDNN_DATA_FLOAT, op));
    CUDA(cudaStreamSynchronize(stream));
    float grad_node[SRC_N * NODE_DIM];
    float grad_edge[EDGES];
    float grad_concat[DST_N];
    CUDA(cudaMemcpy(grad_node, d_grad_node, sizeof(grad_node),
                    cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(grad_edge, d_grad_edge, sizeof(grad_edge),
                    cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(grad_concat, d_grad_concat, sizeof(grad_concat),
                    cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < SRC_N * NODE_DIM; ++i)
      expect_float(grad_node[i], expected_grad_node[op_index][i]);
    for (size_t i = 0; i < EDGES; ++i)
      expect_float(grad_edge[i], expected_grad_edge[op_index][i]);
    for (size_t i = 0; i < DST_N; ++i)
      expect_float(grad_concat[i], expected_grad_concat[i]);
  }

  /* Required argument and SUM/MEAN null-pointer contracts remain distinct. */
  assert(cudnnGnnAggSimpleForward(
             stream, &graph, d_node, d_edge, d_concat, d_output, NULL,
             NODE_DIM, EDGE_DIM, CONCAT_DIM, CUDNN_DATA_FLOAT,
             CUDNN_GNN_AGG_MAX) == CUDNN_STATUS_BAD_PARAM);

  CUDA(cudaStreamDestroy(stream));
  CUDA(cudaFree(d_offsets));
  CUDA(cudaFree(d_indices));
  CUDA(cudaFree(d_map));
  CUDA(cudaFree(d_node));
  CUDA(cudaFree(d_edge));
  CUDA(cudaFree(d_concat));
  CUDA(cudaFree(d_dy));
  CUDA(cudaFree(d_output));
  CUDA(cudaFree(d_positions));
  CUDA(cudaFree(d_grad_node));
  CUDA(cudaFree(d_grad_edge));
  CUDA(cudaFree(d_grad_concat));
}

int main(void) {
  const int32_t offsets32[DST_N + 1] = {0, 3, 3, 6, 6};
  const int32_t indices32[EDGES] = {1, 0, 1, 3, 0, 3};
  const int32_t map32[EDGES] = {5, 2, 4, 0, 3, 1};
  const int64_t offsets64[DST_N + 1] = {0, 3, 3, 6, 6};
  const int64_t indices64[EDGES] = {1, 0, 1, 3, 0, 3};
  const int64_t map64[EDGES] = {5, 2, 4, 0, 3, 1};

  run_index_type(CUDNN_DATA_INT32, sizeof(int32_t), offsets32, indices32,
                 map32);
  run_index_type(CUDNN_DATA_INT64, sizeof(int64_t), offsets64, indices64,
                 map64);
  puts("cuDNN GNN MAX/MIN CUDA regression passed");
  return 0;
}
