#include "cudnn_gnn_mha_gat_v2_backward_oracle.h"
#include "cudnn_gnn_mha_gat_v2_oracle.h"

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
  DIM_NODE = 4,
  NUM_HEADS = 2,
  SCORE_COUNT = 2 * NUM_HEADS * NUM_EDGES,
  WORKSPACE_FEATURE_COUNT = NUM_EDGES * DIM_NODE,
  WORKSPACE_WEIGHT_COUNT = NUM_DST * DIM_NODE,
};

static const uint64_t kCanary = UINT64_C(0xa7c49310d15be62f);
typedef struct {
  void *allocation;
  void *data;
  size_t bytes;
} test_buffer;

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

static test_buffer device_buffer_create(const void *initial, size_t bytes) {
  test_buffer buffer = {0};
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

static void device_buffer_read(const test_buffer *buffer, void *destination,
                               size_t bytes) {
  REQUIRE(bytes <= buffer->bytes, "device read exceeds test allocation");
  const size_t total = buffer->bytes + 2u * sizeof(kCanary);
  unsigned char *host = malloc(total);
  REQUIRE(host != NULL, "host readback allocation failed");
  CUDA(cudaMemcpy(host, buffer->allocation, total, cudaMemcpyDeviceToHost));
  uint64_t first = 0, last = 0;
  memcpy(&first, host, sizeof(first));
  memcpy(&last, host + sizeof(first) + buffer->bytes, sizeof(last));
  REQUIRE(first == kCanary && last == kCanary,
          "GATv2 backward kernel changed a device buffer canary");
  if (bytes)
    memcpy(destination, host + sizeof(first), bytes);
  free(host);
}

static void device_buffer_destroy(test_buffer *buffer) {
  if (buffer->allocation)
    CUDA(cudaFree(buffer->allocation));
  memset(buffer, 0, sizeof(*buffer));
}

static void compare_array(const char *name, const float *actual,
                          const float *expected, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(actual[i]) || !isfinite(expected[i]) ||
        fabsf(actual[i] - expected[i]) >
            8.0e-4f * (1.0f + fabsf(expected[i]))) {
      fprintf(stderr, "%s[%zu]: GPU %.9g CPU %.9g\n", name, i, actual[i],
              expected[i]);
      exit(1);
    }
  }
}

static cudnnStatus_t launch_backward(
    cudaStream_t stream, cudnnGnnCscGraph_t *graph, const void *grad_out,
    const void *src, const void *dst, const void *edge, const void *weights,
    const void *scores, const void *acts, const float *dropout,
    const float *grad_attention, void *grad_src, void *grad_dst,
    void *grad_edge, void *grad_weights, void *grad_scores,
    void *workspace_feat, void *workspace_weights,
    const cudnnGnnMhaParams_t *params) {
  return cudnnGnnMhaGatV2Backward(
      stream, graph, grad_out, src, dst, edge, weights, scores, acts, dropout,
      grad_attention, grad_src, grad_dst, grad_edge, grad_weights,
      grad_scores, workspace_feat, workspace_weights, DIM_NODE, params,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT);
}

static void run_case(int concat_heads, int with_edge, int deterministic,
                     int use_int64) {
  const int32_t offsets32[NUM_DST + 1] = {0, 2, 2, 4};
  const int32_t indices32[NUM_EDGES] = {2, 0, 1, 3};
  const int32_t map32[NUM_EDGES] = {3, 1, 0, 2};
  const int32_t reverse_offsets32[NUM_SRC + 1] = {0, 1, 2, 3, 4};
  const int32_t reverse_map32[NUM_EDGES] = {1, 0, 3, 2};
  const int64_t offsets64[NUM_DST + 1] = {0, 2, 2, 4};
  const int64_t indices64[NUM_EDGES] = {2, 0, 1, 3};
  const int64_t map64[NUM_EDGES] = {3, 1, 0, 2};
  const int64_t reverse_offsets64[NUM_SRC + 1] = {0, 1, 2, 3, 4};
  const int64_t reverse_map64[NUM_EDGES] = {1, 0, 3, 2};
  const void *host_offsets = use_int64 ? (const void *)offsets64
                                       : (const void *)offsets32;
  const void *host_indices = use_int64 ? (const void *)indices64
                                       : (const void *)indices32;
  const void *host_map = use_int64 ? (const void *)map64 : (const void *)map32;
  const void *host_reverse_offsets =
      use_int64 ? (const void *)reverse_offsets64
                : (const void *)reverse_offsets32;
  const void *host_reverse_map = use_int64 ? (const void *)reverse_map64
                                           : (const void *)reverse_map32;
  const size_t index_width = use_int64 ? sizeof(int64_t) : sizeof(int32_t);
  const float source[NUM_SRC * DIM_NODE] = {
      0.20f, -0.35f, 0.15f, 0.60f, -0.45f, 0.30f, 0.55f, -0.10f,
      0.75f, 0.25f, -0.50f, 0.35f, -0.25f, 0.80f, 0.10f, -0.65f};
  const float destination[NUM_DST * DIM_NODE] = {
      0.40f, -0.20f, 0.30f, 0.15f, -0.55f, 0.25f,
      0.65f, -0.35f, 0.10f, 0.50f, -0.40f, 0.20f};
  const float edge[NUM_EDGES * DIM_NODE] = {
      0.10f, 0.35f, -0.20f, 0.45f, -0.30f, 0.15f, 0.50f, -0.25f,
      0.40f, -0.10f, 0.20f, 0.30f, -0.15f, 0.55f, -0.35f, 0.25f};
  const float weights[DIM_NODE] = {0.30f, -0.20f, 0.40f, 0.15f};
  const float dropout[NUM_HEADS * NUM_EDGES] = {
      0.75f, 1.10f, 0.60f, 1.25f, 0.90f, 0.55f, 1.15f, 0.80f};
  const float grad_attention[NUM_HEADS * NUM_EDGES] = {
      0.20f, -0.10f, 0.30f, 0.05f, -0.15f, 0.25f, 0.10f, -0.20f};
  const int output_width = concat_heads ? DIM_NODE : DIM_NODE / NUM_HEADS;
  float grad_out[NUM_DST * DIM_NODE] = {0};
  for (int i = 0; i < NUM_DST * output_width; ++i)
    grad_out[i] = 0.15f * (float)(i + 1) - 0.4f;
  const cudnnGnnMhaParams_t params = {
      .activation = CUDNN_GNN_ACT_TANH,
      .activationAlpha = 0.23f,
      .numHeads = NUM_HEADS,
      .concatHeads = concat_heads};
  cudnnGnnCscGraph_t host_graph = {
      .cscOffsets = host_offsets,
      .cscIndices = host_indices,
      .mapCscToCoo = host_map,
      .mapRevToCoo = host_reverse_map,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = use_int64 ? CUDNN_DATA_INT64 : CUDNN_DATA_INT32,
      .cscRevOffsets = host_reverse_offsets};
  float output[NUM_DST * DIM_NODE] = {0};
  float scores[SCORE_COUNT] = {0};
  float acts[NUM_EDGES * DIM_NODE] = {0};
  float expected_src[NUM_SRC * DIM_NODE] = {0};
  float expected_dst[NUM_DST * DIM_NODE] = {0};
  float expected_edge[NUM_EDGES * DIM_NODE] = {0};
  float expected_weights[DIM_NODE] = {0};
  float expected_scores[SCORE_COUNT] = {0};
  float expected_workspace_feat[WORKSPACE_FEATURE_COUNT] = {0};
  float expected_workspace_weights[WORKSPACE_WEIGHT_COUNT] = {0};
  REQUIRE(nvk_cudnn_gnn_mha_gat_v2_reference(
              &host_graph, source, destination, with_edge ? edge : NULL,
              weights, dropout, output, scores, acts, DIM_NODE, &params) == 0,
          "CPU GATv2 forward rejected the backward fixture");
  REQUIRE(nvk_cudnn_gnn_mha_gat_v2_backward_reference(
              &host_graph, grad_out, source, destination,
              with_edge ? edge : NULL, weights, scores, acts, dropout,
              grad_attention, expected_src, expected_dst,
              with_edge ? expected_edge : NULL, expected_weights,
              expected_scores,
              deterministic ? expected_workspace_feat : NULL,
              deterministic ? expected_workspace_weights : NULL, DIM_NODE,
              &params) == 0,
          "CPU GATv2 backward reference rejected the fixture");

  test_buffer d_offsets = device_buffer_create(host_offsets,
                                               (NUM_DST + 1u) * index_width);
  test_buffer d_indices = device_buffer_create(host_indices,
                                               NUM_EDGES * index_width);
  test_buffer d_map = device_buffer_create(host_map, NUM_EDGES * index_width);
  test_buffer d_rev_offsets = deterministic
                                  ? device_buffer_create(
                                        host_reverse_offsets,
                                        (NUM_SRC + 1u) * index_width)
                                  : (test_buffer){0};
  test_buffer d_rev_map = deterministic
                              ? device_buffer_create(
                                    host_reverse_map, NUM_EDGES * index_width)
                              : (test_buffer){0};
  test_buffer d_grad_out = device_buffer_create(grad_out, sizeof(grad_out));
  test_buffer d_source = device_buffer_create(source, sizeof(source));
  test_buffer d_destination =
      device_buffer_create(destination, sizeof(destination));
  test_buffer d_edge = with_edge ? device_buffer_create(edge, sizeof(edge))
                                 : (test_buffer){0};
  test_buffer d_weights = device_buffer_create(weights, sizeof(weights));
  test_buffer d_scores = device_buffer_create(scores, sizeof(scores));
  test_buffer d_acts = device_buffer_create(acts, sizeof(acts));
  test_buffer d_dropout = device_buffer_create(dropout, sizeof(dropout));
  test_buffer d_grad_attention =
      device_buffer_create(grad_attention, sizeof(grad_attention));
  test_buffer d_grad_src = device_buffer_create(NULL, sizeof(expected_src));
  test_buffer d_grad_dst = device_buffer_create(NULL, sizeof(expected_dst));
  test_buffer d_grad_edge =
      with_edge ? device_buffer_create(NULL, sizeof(expected_edge))
                : (test_buffer){0};
  test_buffer d_grad_weights =
      device_buffer_create(NULL, sizeof(expected_weights));
  test_buffer d_grad_scores =
      device_buffer_create(NULL, sizeof(expected_scores));
  test_buffer d_workspace_feat =
      deterministic
          ? device_buffer_create(NULL, sizeof(expected_workspace_feat))
          : (test_buffer){0};
  test_buffer d_workspace_weights =
      deterministic
          ? device_buffer_create(NULL, sizeof(expected_workspace_weights))
          : (test_buffer){0};

  cudnnGnnCscGraph_t device_graph = {
      .cscOffsets = d_offsets.data,
      .cscIndices = d_indices.data,
      .mapCscToCoo = d_map.data,
      .mapRevToCoo = deterministic ? d_rev_map.data : NULL,
      .nSrcNodes = NUM_SRC,
      .nDstNodes = NUM_DST,
      .nIndices = NUM_EDGES,
      .idxType = use_int64 ? CUDNN_DATA_INT64 : CUDNN_DATA_INT32,
      .cscRevOffsets = deterministic ? d_rev_offsets.data : NULL};
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  CUDNN(launch_backward(
      stream, &device_graph, d_grad_out.data, d_source.data,
      d_destination.data, with_edge ? d_edge.data : NULL, d_weights.data,
      d_scores.data, d_acts.data, (const float *)d_dropout.data,
      (const float *)d_grad_attention.data, d_grad_src.data, d_grad_dst.data,
      with_edge ? d_grad_edge.data : NULL, d_grad_weights.data,
      d_grad_scores.data,
      deterministic ? d_workspace_feat.data : NULL,
      deterministic ? d_workspace_weights.data : NULL, &params));
  CUDA(cudaStreamSynchronize(stream));

  float actual_src[NUM_SRC * DIM_NODE] = {0};
  float actual_dst[NUM_DST * DIM_NODE] = {0};
  float actual_edge[NUM_EDGES * DIM_NODE] = {0};
  float actual_weights[DIM_NODE] = {0};
  float actual_scores[SCORE_COUNT] = {0};
  float actual_workspace_feat[WORKSPACE_FEATURE_COUNT] = {0};
  float actual_workspace_weights[WORKSPACE_WEIGHT_COUNT] = {0};
  device_buffer_read(&d_grad_src, actual_src, sizeof(actual_src));
  device_buffer_read(&d_grad_dst, actual_dst, sizeof(actual_dst));
  if (with_edge)
    device_buffer_read(&d_grad_edge, actual_edge, sizeof(actual_edge));
  device_buffer_read(&d_grad_weights, actual_weights, sizeof(actual_weights));
  device_buffer_read(&d_grad_scores, actual_scores, sizeof(actual_scores));
  compare_array("GATv2 backward gradSrc", actual_src, expected_src,
                NUM_SRC * DIM_NODE);
  compare_array("GATv2 backward gradDst", actual_dst, expected_dst,
                NUM_DST * DIM_NODE);
  if (with_edge)
    compare_array("GATv2 backward gradEdge", actual_edge, expected_edge,
                  NUM_EDGES * DIM_NODE);
  compare_array("GATv2 backward gradWeights", actual_weights,
                expected_weights, DIM_NODE);
  compare_array("GATv2 backward gradSmScores", actual_scores,
                expected_scores, SCORE_COUNT);
  if (deterministic) {
    device_buffer_read(&d_workspace_feat, actual_workspace_feat,
                       sizeof(actual_workspace_feat));
    device_buffer_read(&d_workspace_weights, actual_workspace_weights,
                       sizeof(actual_workspace_weights));
    compare_array("GATv2 backward gradWspaceFeat", actual_workspace_feat,
                  expected_workspace_feat, WORKSPACE_FEATURE_COUNT);
    compare_array("GATv2 backward gradWspaceWeights", actual_workspace_weights,
                  expected_workspace_weights, WORKSPACE_WEIGHT_COUNT);
  }

  /* Warmed outside capture above; this graph tests the stream-capture path. */
  cudaGraph_t captured_graph = NULL;
  cudaGraphExec_t graph_exec = NULL;
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  CUDNN(launch_backward(
      stream, &device_graph, d_grad_out.data, d_source.data,
      d_destination.data, with_edge ? d_edge.data : NULL, d_weights.data,
      d_scores.data, d_acts.data, (const float *)d_dropout.data,
      (const float *)d_grad_attention.data, d_grad_src.data, d_grad_dst.data,
      with_edge ? d_grad_edge.data : NULL, d_grad_weights.data,
      d_grad_scores.data,
      deterministic ? d_workspace_feat.data : NULL,
      deterministic ? d_workspace_weights.data : NULL, &params));
  CUDA(cudaStreamEndCapture(stream, &captured_graph));
  CUDA(cudaGraphInstantiate(&graph_exec, captured_graph, 0));
  CUDA(cudaGraphLaunch(graph_exec, stream));
  CUDA(cudaStreamSynchronize(stream));
  CUDA(cudaGraphExecDestroy(graph_exec));
  CUDA(cudaGraphDestroy(captured_graph));
  CUDA(cudaStreamDestroy(stream));

  device_buffer_destroy(&d_workspace_weights);
  device_buffer_destroy(&d_workspace_feat);
  device_buffer_destroy(&d_grad_scores);
  device_buffer_destroy(&d_grad_weights);
  device_buffer_destroy(&d_grad_edge);
  device_buffer_destroy(&d_grad_dst);
  device_buffer_destroy(&d_grad_src);
  device_buffer_destroy(&d_grad_attention);
  device_buffer_destroy(&d_dropout);
  device_buffer_destroy(&d_acts);
  device_buffer_destroy(&d_scores);
  device_buffer_destroy(&d_weights);
  device_buffer_destroy(&d_edge);
  device_buffer_destroy(&d_destination);
  device_buffer_destroy(&d_source);
  device_buffer_destroy(&d_grad_out);
  device_buffer_destroy(&d_rev_map);
  device_buffer_destroy(&d_rev_offsets);
  device_buffer_destroy(&d_map);
  device_buffer_destroy(&d_indices);
  device_buffer_destroy(&d_offsets);
}

int main(void) {
  CUDA(cudaSetDevice(0));
  for (int concat = 0; concat <= 1; ++concat)
    for (int with_edge = 0; with_edge <= 1; ++with_edge)
      for (int deterministic = 0; deterministic <= 1; ++deterministic)
        run_case(concat, with_edge, deterministic,
                 deterministic && concat ? 1 : 0);
  puts("cuDNN GNN MHA GATv2 backward FP32 GPU and capture fixture passed");
  return 0;
}
