#include "cudnn_gnn_mha_gat_v2_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NUM_SRC = 4, NUM_DST = 3, NUM_EDGES = 4, DIM_NODE = 4,
       NUM_HEADS = 2, SCORE_COUNT = 2 * NUM_HEADS * NUM_EDGES };
static const uint64_t kCanary = UINT64_C(0x7b30d6a519e24fc8);

typedef struct {
  void *allocation;
  void *data;
  size_t bytes;
} guarded_buffer;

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
              cudaGetErrorString(error_));                                    \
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

static guarded_buffer device_buffer_create(const void *initial, size_t bytes) {
  guarded_buffer buffer = {0};
  const size_t total = bytes + 2u * sizeof(kCanary);
  unsigned char *host = calloc(1, total);
  REQUIRE(host != NULL, "host buffer allocation failed");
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

static void device_buffer_read(const guarded_buffer *buffer, void *destination,
                               size_t bytes) {
  REQUIRE(bytes <= buffer->bytes, "device read exceeds test buffer");
  const size_t total = buffer->bytes + 2u * sizeof(kCanary);
  unsigned char *host = malloc(total);
  REQUIRE(host != NULL, "host readback allocation failed");
  CUDA(cudaMemcpy(host, buffer->allocation, total, cudaMemcpyDeviceToHost));
  uint64_t first = 0, last = 0;
  memcpy(&first, host, sizeof(first));
  memcpy(&last, host + sizeof(first) + buffer->bytes, sizeof(last));
  REQUIRE(first == kCanary && last == kCanary,
          "GATv2 kernel changed a device-buffer canary");
  if (bytes)
    memcpy(destination, host + sizeof(first), bytes);
  free(host);
}

static void device_buffer_destroy(guarded_buffer *buffer) {
  if (buffer->allocation)
    CUDA(cudaFree(buffer->allocation));
  memset(buffer, 0, sizeof(*buffer));
}

static void check_array(const char *name, const float *actual,
                        const float *expected, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (isnan(expected[index])) {
      REQUIRE(isnan(actual[index]), "expected NaN in GATv2 output");
      continue;
    }
    if (fabsf(actual[index] - expected[index]) >
        5.0e-4f * (1.0f + fabsf(expected[index]))) {
      fprintf(stderr, "%s[%zu] mismatch: %.9g != %.9g\n", name, index,
              actual[index], expected[index]);
      exit(1);
    }
  }
}

static void run_case(size_t index_width, cudnnDataType_t index_type,
                     int activation, int concat_heads) {
  const int32_t offsets32[NUM_DST + 1] = {0, 2, 2, 4};
  const int32_t indices32[NUM_EDGES] = {0, 2, 1, 3};
  const int32_t map32[NUM_EDGES] = {3, 0, 2, 1};
  const int64_t offsets64[NUM_DST + 1] = {0, 2, 2, 4};
  const int64_t indices64[NUM_EDGES] = {0, 2, 1, 3};
  const int64_t map64[NUM_EDGES] = {3, 0, 2, 1};
  const void *host_offsets = index_width == sizeof(int32_t)
                                 ? (const void *)offsets32
                                 : (const void *)offsets64;
  const void *host_indices = index_width == sizeof(int32_t)
                                 ? (const void *)indices32
                                 : (const void *)indices64;
  const void *host_map = index_width == sizeof(int32_t)
                             ? (const void *)map32
                             : (const void *)map64;
  const float source[NUM_SRC * DIM_NODE] = {
      0.1f, 0.4f, -0.3f, 0.8f, -0.6f, 0.2f, 0.9f, -0.1f,
      0.7f, -0.5f, 0.3f, 0.6f, -0.2f, 0.5f, 0.4f, -0.7f};
  const float destination[NUM_DST * DIM_NODE] = {
      0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.7f, -0.3f,
      0.6f, 0.4f, -0.1f, 0.2f};
  const float edge[NUM_EDGES * DIM_NODE] = {
      0.2f, -0.4f, 0.5f, 0.1f, -0.3f, 0.6f, 0.8f, -0.2f,
      0.4f, 0.2f, -0.5f, 0.7f, -0.6f, 0.3f, 0.1f, 0.9f};
  const float weights[DIM_NODE] = {0.4f, -0.2f, 0.3f, 0.1f};
  const float dropout[NUM_HEADS * NUM_EDGES] = {
      0.0f, 1.25f, 0.75f, 1.0f, 1.5f, 0.0f, 1.0f, 0.5f};
  const cudnnGnnMhaParams_t params = {
      .activation = (cudnnGnnActivationOp_t)activation,
      .activationAlpha = activation == CUDNN_GNN_ACT_SCALAR ? 0.35f : 0.2f,
      .numHeads = NUM_HEADS,
      .concatHeads = concat_heads};
  cudnnGnnCscGraph_t host_graph = {
      .cscOffsets = host_offsets,
      .cscIndices = host_indices,
      .mapCscToCoo = host_map,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = index_type};

  const size_t output_count =
      NUM_DST * (concat_heads ? DIM_NODE : DIM_NODE / NUM_HEADS);
  float expected_output[NUM_DST * DIM_NODE] = {0};
  float expected_scores[SCORE_COUNT] = {0};
  float expected_acts[NUM_EDGES * DIM_NODE] = {0};
  REQUIRE(nvk_cudnn_gnn_mha_gat_v2_reference(
              &host_graph, source, destination, edge, weights, dropout,
              expected_output, expected_scores, expected_acts, DIM_NODE,
              &params) == 0,
          "CPU GATv2 reference rejected the GPU fixture");

  guarded_buffer d_offsets =
      device_buffer_create(host_offsets, (NUM_DST + 1u) * index_width);
  guarded_buffer d_indices =
      device_buffer_create(host_indices, NUM_EDGES * index_width);
  guarded_buffer d_map = device_buffer_create(host_map, NUM_EDGES * index_width);
  guarded_buffer d_source = device_buffer_create(source, sizeof(source));
  guarded_buffer d_destination =
      device_buffer_create(destination, sizeof(destination));
  guarded_buffer d_edge = device_buffer_create(edge, sizeof(edge));
  guarded_buffer d_weights = device_buffer_create(weights, sizeof(weights));
  guarded_buffer d_dropout = device_buffer_create(dropout, sizeof(dropout));
  guarded_buffer d_output =
      device_buffer_create(NULL, output_count * sizeof(float));
  guarded_buffer d_scores =
      device_buffer_create(NULL, SCORE_COUNT * sizeof(float));
  guarded_buffer d_acts =
      device_buffer_create(NULL, NUM_EDGES * DIM_NODE * sizeof(float));
  cudnnGnnCscGraph_t graph = {
      .cscOffsets = d_offsets.data,
      .cscIndices = d_indices.data,
      .mapCscToCoo = d_map.data,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = index_type};
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  CUDNN(cudnnGnnMhaGatV2Forward(
      stream, &graph, d_source.data, d_destination.data, d_edge.data,
      d_weights.data, (const float *)d_dropout.data, d_output.data,
      d_scores.data, d_acts.data, DIM_NODE, &params, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamSynchronize(stream));
  float actual_output[NUM_DST * DIM_NODE] = {0};
  float actual_scores[SCORE_COUNT] = {0};
  float actual_acts[NUM_EDGES * DIM_NODE] = {0};
  device_buffer_read(&d_output, actual_output, output_count * sizeof(float));
  device_buffer_read(&d_scores, actual_scores, sizeof(actual_scores));
  device_buffer_read(&d_acts, actual_acts, sizeof(actual_acts));
  check_array("GATv2 output", actual_output, expected_output, output_count);
  check_array("GATv2 scores", actual_scores, expected_scores, SCORE_COUNT);
  check_array("GATv2 actScores", actual_acts, expected_acts,
              NUM_EDGES * DIM_NODE);
  CUDA(cudaStreamDestroy(stream));
  device_buffer_destroy(&d_acts);
  device_buffer_destroy(&d_scores);
  device_buffer_destroy(&d_output);
  device_buffer_destroy(&d_dropout);
  device_buffer_destroy(&d_weights);
  device_buffer_destroy(&d_edge);
  device_buffer_destroy(&d_destination);
  device_buffer_destroy(&d_source);
  device_buffer_destroy(&d_map);
  device_buffer_destroy(&d_indices);
  device_buffer_destroy(&d_offsets);
}

int main(void) {
  CUDA(cudaSetDevice(0));
  for (int activation = CUDNN_GNN_ACT_LINEAR;
       activation <= CUDNN_GNN_ACT_LEAKY_RELU; ++activation) {
    for (int concat = 0; concat <= 1; ++concat) {
      run_case(sizeof(int32_t), CUDNN_DATA_INT32, activation, concat);
      run_case(sizeof(int64_t), CUDNN_DATA_INT64, activation, concat);
    }
  }
  puts("cuDNN GNN MHA GATv2 FP32 GPU fixture passed");
  return 0;
}
