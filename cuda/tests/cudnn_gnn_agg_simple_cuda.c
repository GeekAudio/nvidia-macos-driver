#include <cudnn_gnn_ops.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  NUM_SRC = 4,
  NUM_DST = 3,
  NUM_EDGES = 4,
  NODE_DIM = 2,
  EDGE_DIM = 1,
  CONCAT_DIM = 1,
  OUTPUT_DIM = 4
};

static const uint64_t kCanary = UINT64_C(0x9b7d31e46ac205f8);

typedef struct {
  void *allocation;
  unsigned char *data;
  size_t bytes;
} guarded_device_buffer;

static void fail(const char *message, const char *file, int line) {
  fprintf(stderr, "%s:%d: %s\n", file, line, message);
  exit(1);
}

#define REQUIRE(condition, message) \
  do {                               \
    if (!(condition))                \
      fail((message), __FILE__, __LINE__); \
  } while (0)

#define CUDA(call)                                                            \
  do {                                                                        \
    cudaError_t error_ = (call);                                              \
    if (error_ != cudaSuccess) {                                              \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call,         \
              cudaGetErrorString(error_));                                   \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

#define CUDNN(call)                                                           \
  do {                                                                        \
    cudnnStatus_t status_ = (call);                                           \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call, \
              (int)status_);                                                  \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

static guarded_device_buffer device_buffer_create(const void *initial,
                                                   size_t bytes) {
  guarded_device_buffer buffer = {0};
  const size_t total = bytes + 2u * sizeof(kCanary);
  unsigned char *host = calloc(1, total);
  REQUIRE(host != NULL, "host allocation failed");
  memcpy(host, &kCanary, sizeof(kCanary));
  memcpy(host + sizeof(kCanary) + bytes, &kCanary, sizeof(kCanary));
  if (initial && bytes)
    memcpy(host + sizeof(kCanary), initial, bytes);
  CUDA(cudaMalloc(&buffer.allocation, total));
  CUDA(cudaMemcpy(buffer.allocation, host, total, cudaMemcpyHostToDevice));
  buffer.data = (unsigned char *)buffer.allocation + sizeof(kCanary);
  buffer.bytes = bytes;
  free(host);
  return buffer;
}

static void device_buffer_read(const guarded_device_buffer *buffer,
                               void *destination, size_t bytes) {
  REQUIRE(bytes <= buffer->bytes, "device read exceeds test buffer");
  const size_t total = buffer->bytes + 2u * sizeof(kCanary);
  unsigned char *host = malloc(total);
  REQUIRE(host != NULL, "host allocation failed");
  CUDA(cudaMemcpy(host, buffer->allocation, total, cudaMemcpyDeviceToHost));
  uint64_t first = 0;
  uint64_t last = 0;
  memcpy(&first, host, sizeof(first));
  memcpy(&last, host + sizeof(first) + buffer->bytes, sizeof(last));
  REQUIRE(first == kCanary && last == kCanary,
          "GNN kernel changed a device-buffer canary");
  if (bytes)
    memcpy(destination, host + sizeof(first), bytes);
  free(host);
}

static void device_buffer_check_canaries(const guarded_device_buffer *buffer) {
  device_buffer_read(buffer, NULL, 0);
}

static void device_buffer_destroy(guarded_device_buffer *buffer) {
  if (buffer->allocation)
    CUDA(cudaFree(buffer->allocation));
  memset(buffer, 0, sizeof(*buffer));
}

static void expect_status(cudnnStatus_t actual, cudnnStatus_t expected,
                          const char *what);

static void check_close(float actual, float expected) {
  if (isnan(expected)) {
    REQUIRE(isnan(actual), "expected IEEE NaN for a zero-degree mean");
    return;
  }
  if (fabsf(actual - expected) > 1.0e-5f * (1.0f + fabsf(expected))) {
    fprintf(stderr, "numerical mismatch: actual=%g expected=%g\n", actual,
            expected);
    exit(1);
  }
}

static void check_array(const float *actual, const float *expected,
                        size_t count) {
  for (size_t index = 0; index < count; ++index)
    check_close(actual[index], expected[index]);
}

static void run_valid_case(size_t index_width, cudnnDataType_t index_type) {
  const int32_t offsets32[NUM_DST + 1] = {0, 2, 2, 4};
  const int32_t indices32[NUM_EDGES] = {0, 2, 1, 3};
  const int32_t map32[NUM_EDGES] = {3, 1, 0, 2};
  const int64_t offsets64[NUM_DST + 1] = {0, 2, 2, 4};
  const int64_t indices64[NUM_EDGES] = {0, 2, 1, 3};
  const int64_t map64[NUM_EDGES] = {3, 1, 0, 2};
  const void *offsets = index_width == sizeof(int32_t) ? (const void *)offsets32
                                                       : (const void *)offsets64;
  const void *indices = index_width == sizeof(int32_t) ? (const void *)indices32
                                                       : (const void *)indices64;
  const void *map = index_width == sizeof(int32_t) ? (const void *)map32
                                                   : (const void *)map64;
  const float node_features[NUM_SRC * NODE_DIM] = {
      1, 2, 3, 4, 5, 6, 7, 8};
  const float edge_features[NUM_EDGES] = {10, 20, 30, 40};
  const float concat_features[NUM_DST] = {100, 200, 300};
  const float grad_output[NUM_DST * OUTPUT_DIM] = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const float expected_sum[NUM_DST * OUTPUT_DIM] = {
      6, 8, 60, 100, 0, 0, 0, 200, 10, 12, 40, 300};
  const float expected_mean[NUM_DST * OUTPUT_DIM] = {
      3, 4, 30, 100, NAN, NAN, NAN, 200, 5, 6, 20, 300};
  const float expected_sum_grad_node[NUM_SRC * NODE_DIM] = {
      1, 2, 9, 10, 1, 2, 9, 10};
  const float expected_mean_grad_node[NUM_SRC * NODE_DIM] = {
      0.5f, 1, 4.5f, 5, 0.5f, 1, 4.5f, 5};
  const float expected_sum_grad_edge[NUM_EDGES] = {11, 3, 11, 3};
  const float expected_mean_grad_edge[NUM_EDGES] = {5.5f, 1.5f, 5.5f, 1.5f};
  const float expected_grad_concat[NUM_DST] = {4, 8, 12};

  guarded_device_buffer d_offsets = device_buffer_create(
      offsets, (NUM_DST + 1u) * index_width);
  guarded_device_buffer d_indices =
      device_buffer_create(indices, NUM_EDGES * index_width);
  guarded_device_buffer d_map = device_buffer_create(map, NUM_EDGES * index_width);
  guarded_device_buffer d_node = device_buffer_create(
      node_features, sizeof(node_features));
  guarded_device_buffer d_edge =
      device_buffer_create(edge_features, sizeof(edge_features));
  guarded_device_buffer d_concat =
      device_buffer_create(concat_features, sizeof(concat_features));
  guarded_device_buffer d_grad_output =
      device_buffer_create(grad_output, sizeof(grad_output));
  guarded_device_buffer d_output = device_buffer_create(
      NULL, NUM_DST * OUTPUT_DIM * sizeof(float));
  guarded_device_buffer d_grad_node = device_buffer_create(
      NULL, NUM_SRC * NODE_DIM * sizeof(float));
  guarded_device_buffer d_grad_edge =
      device_buffer_create(NULL, NUM_EDGES * sizeof(float));
  guarded_device_buffer d_grad_concat =
      device_buffer_create(NULL, NUM_DST * sizeof(float));

  cudnnGnnCscGraph_t graph = {
      .cscOffsets = d_offsets.data,
      .cscIndices = d_indices.data,
      .mapCscToCoo = d_map.data,
      .mapRevToCoo = NULL,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = index_type,
      .cscRevOffsets = NULL};
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));

  for (int operation = CUDNN_GNN_AGG_SUM;
       operation <= CUDNN_GNN_AGG_MEAN; ++operation) {
    CUDNN(cudnnGnnAggSimpleForward(
        stream, &graph, d_node.data, d_edge.data, d_concat.data, d_output.data,
        NULL, NODE_DIM, EDGE_DIM, CONCAT_DIM, CUDNN_DATA_FLOAT,
        (cudnnGnnAggOp_t)operation));
    CUDA(cudaStreamSynchronize(stream));
    float actual_output[NUM_DST * OUTPUT_DIM];
    device_buffer_read(&d_output, actual_output, sizeof(actual_output));
    check_array(actual_output,
                operation == CUDNN_GNN_AGG_SUM ? expected_sum : expected_mean,
                NUM_DST * OUTPUT_DIM);

    const float zeros_node[NUM_SRC * NODE_DIM] = {0};
    const float zeros_edge[NUM_EDGES] = {0};
    const float zeros_concat[NUM_DST] = {0};
    CUDA(cudaMemcpy(d_grad_node.data, zeros_node, sizeof(zeros_node),
                   cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_grad_edge.data, zeros_edge, sizeof(zeros_edge),
                   cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_grad_concat.data, zeros_concat, sizeof(zeros_concat),
                   cudaMemcpyHostToDevice));
    CUDNN(cudnnGnnAggSimpleBackward(
        stream, &graph, d_grad_output.data, NULL, d_grad_node.data,
        d_grad_edge.data, d_grad_concat.data, NODE_DIM, EDGE_DIM, CONCAT_DIM,
        CUDNN_DATA_FLOAT, (cudnnGnnAggOp_t)operation));
    CUDA(cudaStreamSynchronize(stream));

    float actual_grad_node[NUM_SRC * NODE_DIM];
    float actual_grad_edge[NUM_EDGES];
    float actual_grad_concat[NUM_DST];
    device_buffer_read(&d_grad_node, actual_grad_node,
                       sizeof(actual_grad_node));
    device_buffer_read(&d_grad_edge, actual_grad_edge,
                       sizeof(actual_grad_edge));
    device_buffer_read(&d_grad_concat, actual_grad_concat,
                       sizeof(actual_grad_concat));
    check_array(actual_grad_node,
                operation == CUDNN_GNN_AGG_SUM ? expected_sum_grad_node
                                               : expected_mean_grad_node,
                NUM_SRC * NODE_DIM);
    check_array(actual_grad_edge,
                operation == CUDNN_GNN_AGG_SUM ? expected_sum_grad_edge
                                               : expected_mean_grad_edge,
                NUM_EDGES);
    check_array(actual_grad_concat, expected_grad_concat, NUM_DST);
  }

  device_buffer_check_canaries(&d_offsets);
  device_buffer_check_canaries(&d_indices);
  device_buffer_check_canaries(&d_map);
  device_buffer_check_canaries(&d_node);
  device_buffer_check_canaries(&d_edge);
  device_buffer_check_canaries(&d_concat);
  device_buffer_check_canaries(&d_grad_output);
  CUDA(cudaStreamDestroy(stream));
  device_buffer_destroy(&d_offsets);
  device_buffer_destroy(&d_indices);
  device_buffer_destroy(&d_map);
  device_buffer_destroy(&d_node);
  device_buffer_destroy(&d_edge);
  device_buffer_destroy(&d_concat);
  device_buffer_destroy(&d_grad_output);
  device_buffer_destroy(&d_output);
  device_buffer_destroy(&d_grad_node);
  device_buffer_destroy(&d_grad_edge);
  device_buffer_destroy(&d_grad_concat);
}

static void run_invalid_index_case(void) {
  const int32_t offsets[NUM_DST + 1] = {0, 2, 2, 4};
  const int32_t indices[NUM_EDGES] = {0, 99, -1, 3};
  const int32_t map[NUM_EDGES] = {3, 99, 0, -1};
  const float node_features[NUM_SRC * NODE_DIM] = {
      1, 2, 3, 4, 5, 6, 7, 8};
  const float edge_features[NUM_EDGES] = {10, 20, 30, 40};
  const float concat_features[NUM_DST] = {100, 200, 300};
  const float grad_output[NUM_DST * OUTPUT_DIM] = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const float expected_output[NUM_DST * OUTPUT_DIM] = {
      1, 2, 40, 100, 0, 0, 0, 200, 7, 8, 10, 300};
  const float expected_grad_node[NUM_SRC * NODE_DIM] = {
      1, 2, 0, 0, 0, 0, 9, 10};
  const float expected_grad_edge[NUM_EDGES] = {11, 0, 0, 3};
  const float expected_grad_concat[NUM_DST] = {4, 8, 12};

  guarded_device_buffer d_offsets = device_buffer_create(offsets, sizeof(offsets));
  guarded_device_buffer d_indices = device_buffer_create(indices, sizeof(indices));
  guarded_device_buffer d_map = device_buffer_create(map, sizeof(map));
  guarded_device_buffer d_node =
      device_buffer_create(node_features, sizeof(node_features));
  guarded_device_buffer d_edge =
      device_buffer_create(edge_features, sizeof(edge_features));
  guarded_device_buffer d_concat =
      device_buffer_create(concat_features, sizeof(concat_features));
  guarded_device_buffer d_grad_output =
      device_buffer_create(grad_output, sizeof(grad_output));
  guarded_device_buffer d_output = device_buffer_create(
      NULL, NUM_DST * OUTPUT_DIM * sizeof(float));
  guarded_device_buffer d_grad_node = device_buffer_create(
      NULL, NUM_SRC * NODE_DIM * sizeof(float));
  guarded_device_buffer d_grad_edge =
      device_buffer_create(NULL, NUM_EDGES * sizeof(float));
  guarded_device_buffer d_grad_concat =
      device_buffer_create(NULL, NUM_DST * sizeof(float));
  const float zeros_node[NUM_SRC * NODE_DIM] = {0};
  const float zeros_edge[NUM_EDGES] = {0};
  const float zeros_concat[NUM_DST] = {0};
  CUDA(cudaMemcpy(d_grad_node.data, zeros_node, sizeof(zeros_node),
                 cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(d_grad_edge.data, zeros_edge, sizeof(zeros_edge),
                 cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(d_grad_concat.data, zeros_concat, sizeof(zeros_concat),
                 cudaMemcpyHostToDevice));

  cudnnGnnCscGraph_t graph = {
      .cscOffsets = d_offsets.data,
      .cscIndices = d_indices.data,
      .mapCscToCoo = d_map.data,
      .mapRevToCoo = NULL,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = NULL};
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  CUDNN(cudnnGnnAggSimpleForward(
      stream, &graph, d_node.data, d_edge.data, d_concat.data, d_output.data,
      NULL, NODE_DIM, EDGE_DIM, CONCAT_DIM, CUDNN_DATA_FLOAT,
      CUDNN_GNN_AGG_SUM));
  CUDA(cudaStreamSynchronize(stream));
  float actual_output[NUM_DST * OUTPUT_DIM];
  device_buffer_read(&d_output, actual_output, sizeof(actual_output));
  check_array(actual_output, expected_output, NUM_DST * OUTPUT_DIM);

  CUDNN(cudnnGnnAggSimpleBackward(
      stream, &graph, d_grad_output.data, NULL, d_grad_node.data,
      d_grad_edge.data, d_grad_concat.data, NODE_DIM, EDGE_DIM, CONCAT_DIM,
      CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM));
  CUDA(cudaStreamSynchronize(stream));
  float actual_grad_node[NUM_SRC * NODE_DIM];
  float actual_grad_edge[NUM_EDGES];
  float actual_grad_concat[NUM_DST];
  device_buffer_read(&d_grad_node, actual_grad_node, sizeof(actual_grad_node));
  device_buffer_read(&d_grad_edge, actual_grad_edge, sizeof(actual_grad_edge));
  device_buffer_read(&d_grad_concat, actual_grad_concat,
                     sizeof(actual_grad_concat));
  check_array(actual_grad_node, expected_grad_node, NUM_SRC * NODE_DIM);
  check_array(actual_grad_edge, expected_grad_edge, NUM_EDGES);
  check_array(actual_grad_concat, expected_grad_concat, NUM_DST);

  device_buffer_check_canaries(&d_offsets);
  device_buffer_check_canaries(&d_indices);
  device_buffer_check_canaries(&d_map);
  CUDA(cudaStreamDestroy(stream));
  device_buffer_destroy(&d_offsets);
  device_buffer_destroy(&d_indices);
  device_buffer_destroy(&d_map);
  device_buffer_destroy(&d_node);
  device_buffer_destroy(&d_edge);
  device_buffer_destroy(&d_concat);
  device_buffer_destroy(&d_grad_output);
  device_buffer_destroy(&d_output);
  device_buffer_destroy(&d_grad_node);
  device_buffer_destroy(&d_grad_edge);
  device_buffer_destroy(&d_grad_concat);
}

static void run_invalid_offsets_case(void) {
  const int32_t offsets[NUM_DST + 1] = {0, 99, 4, 4};
  const int32_t indices[NUM_EDGES] = {0, 2, 1, 3};
  const float node_features[NUM_SRC * NODE_DIM] = {
      1, 2, 3, 4, 5, 6, 7, 8};
  guarded_device_buffer d_offsets = device_buffer_create(offsets, sizeof(offsets));
  guarded_device_buffer d_indices = device_buffer_create(indices, sizeof(indices));
  guarded_device_buffer d_node =
      device_buffer_create(node_features, sizeof(node_features));
  guarded_device_buffer d_output = device_buffer_create(
      NULL, NUM_DST * NODE_DIM * sizeof(float));
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = d_offsets.data,
      .cscIndices = d_indices.data,
      .mapCscToCoo = NULL,
      .mapRevToCoo = NULL,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = NULL};
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  CUDNN(cudnnGnnAggSimpleForward(
      stream, &graph, d_node.data, NULL, NULL, d_output.data, NULL, NODE_DIM,
      0, 0, CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM));
  CUDA(cudaStreamSynchronize(stream));
  float actual[NUM_DST * NODE_DIM];
  device_buffer_read(&d_output, actual, sizeof(actual));
  REQUIRE(isnan(actual[0]) && isnan(actual[1]),
          "malformed offsets must be guarded without an out-of-range read");
  check_close(actual[2], 0.0f);
  check_close(actual[3], 0.0f);
  device_buffer_check_canaries(&d_offsets);
  device_buffer_check_canaries(&d_indices);
  CUDA(cudaStreamDestroy(stream));
  device_buffer_destroy(&d_offsets);
  device_buffer_destroy(&d_indices);
  device_buffer_destroy(&d_node);
  device_buffer_destroy(&d_output);
}

static void run_no_edge_graph_error_case(void) {
  int32_t dummy = 0;
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = &dummy,
      .cscIndices = NULL,
      .mapCscToCoo = NULL,
      .mapRevToCoo = NULL,
      .nSrcNodes = 0,
      .nDstNodes = 1,
      .nIndices = 0,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = NULL};
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, &graph, NULL, NULL, NULL, NULL, NULL, 1, 0, 0,
                    CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_NOT_SUPPORTED,
                "destination graph with no edges (unsupported by GNN backend)");
}

static void run_short_allocation_error_case(void) {
  const int32_t offsets[NUM_DST] = {0, 1, 1};
  const int32_t indices[1] = {0};
  const float node_features[NUM_SRC] = {1, 2, 3, 4};
  float output_initial[NUM_DST] = {-7, -7, -7};
  void *d_short_offsets = NULL;
  CUDA(cudaMalloc(&d_short_offsets, sizeof(offsets)));
  CUDA(cudaMemcpy(d_short_offsets, offsets, sizeof(offsets),
                 cudaMemcpyHostToDevice));
  guarded_device_buffer d_indices = device_buffer_create(indices, sizeof(indices));
  guarded_device_buffer d_node =
      device_buffer_create(node_features, sizeof(node_features));
  guarded_device_buffer d_output =
      device_buffer_create(output_initial, sizeof(output_initial));
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = d_short_offsets,
      .cscIndices = d_indices.data,
      .mapCscToCoo = NULL,
      .mapRevToCoo = NULL,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = 1,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = NULL};
  float *output = (float *)d_output.data;
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, &graph, d_node.data, NULL, NULL, output, NULL, 1, 0,
                    0, CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                "undersized CSC offsets allocation");
  float actual[NUM_DST];
  device_buffer_read(&d_output, actual, sizeof(actual));
  check_array(actual, output_initial, NUM_DST);
  CUDA(cudaFree(d_short_offsets));
  device_buffer_destroy(&d_indices);
  device_buffer_destroy(&d_node);
  device_buffer_destroy(&d_output);
}

static void expect_status(cudnnStatus_t actual, cudnnStatus_t expected,
                          const char *what) {
  if (actual != expected) {
    fprintf(stderr, "%s: got cuDNN status %d, expected %d\n", what,
            (int)actual, (int)expected);
    exit(1);
  }
}

static void run_api_error_cases(void) {
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, NULL, NULL, NULL, NULL, NULL, NULL, 1, 0, 0,
                    CUDNN_DATA_HALF, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE,
                "unsupported FP16 data type");
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, NULL, NULL, NULL, NULL, NULL, NULL, 1, 0, 0,
                    CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_MAX),
                CUDNN_STATUS_BAD_PARAM_NULL_POINTER,
                "MAX requires a valid graph");
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, NULL, NULL, NULL, NULL, NULL, NULL, -1, 0, 0,
                    CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_BAD_PARAM, "negative feature dimension");

  int32_t dummy = 0;
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = &dummy,
      .cscIndices = &dummy,
      .mapCscToCoo = NULL,
      .mapRevToCoo = NULL,
      .nSrcNodes = 1,
      .nDstNodes = 1,
      .nIndices = 1,
      .idxType = CUDNN_DATA_INT32,
      .cscRevOffsets = NULL};
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, &graph, &dummy, NULL, NULL, &dummy, &dummy, 1, 0, 0,
                    CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_BAD_PARAM, "SUM with non-NULL outPositions");
  for (cudnnGnnAggOp_t op = CUDNN_GNN_AGG_MAX; op <= CUDNN_GNN_AGG_MIN;
       op = (cudnnGnnAggOp_t)(op + 1))
    expect_status(cudnnGnnAggSimpleForward(
                      NULL, &graph, &dummy, NULL, NULL, &dummy, NULL, 1, 0, 0,
                      CUDNN_DATA_FLOAT, op),
                  CUDNN_STATUS_BAD_PARAM,
                  "MAX/MIN without required outPositions");
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, &graph, NULL, NULL, NULL, &dummy, NULL, 1, 0, 0,
                    CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_BAD_PARAM,
                "NULL node feature pointer with nonzero feature dimension");
  expect_status(cudnnGnnAggSimpleForward(
                    NULL, &graph, &dummy, &dummy, NULL, &dummy, NULL, 1, 0, 0,
                    CUDNN_DATA_FLOAT, CUDNN_GNN_AGG_SUM),
                CUDNN_STATUS_BAD_PARAM,
                "non-NULL edge pointer with zero edge feature dimension");
}

int main(void) {
  CUDA(cudaSetDevice(0));
  run_api_error_cases();
  run_valid_case(sizeof(int32_t), CUDNN_DATA_INT32);
  run_valid_case(sizeof(int64_t), CUDNN_DATA_INT64);
  run_invalid_index_case();
  run_invalid_offsets_case();
  run_no_edge_graph_error_case();
  run_short_allocation_error_case();
  puts("cuDNN GNN AggSimple SDK regression passed: FP32 SUM/MEAN, int32/int64, index guards and API errors");
  return 0;
}
