/* RTX-only regression for the scoped legacy MHA FP32 training path. */
#ifdef NVK_TEST_OFFICIAL_HEADERS
#include <cudnn_adv_v9.h>
#include <cudnn_version.h>

#if CUDNN_MAJOR != 9 || CUDNN_MINOR != 28 || CUDNN_PATCHLEVEL != 1
#error "This regression fixture targets the official cuDNN 9.28.1 ABI"
#endif
#else
#include <cudnn_attn.h>
#endif
#include <cuda_runtime_api.h>

#include "cudnn_mha_training_f32_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef NVK_MHA_TEST_QUERY_DIM
#define NVK_MHA_TEST_QUERY_DIM 3
#endif
#ifndef NVK_MHA_TEST_KEY_DIM
#define NVK_MHA_TEST_KEY_DIM NVK_MHA_TEST_QUERY_DIM
#endif
#ifndef NVK_MHA_TEST_Q_PROJ
#define NVK_MHA_TEST_Q_PROJ 0
#endif
#ifndef NVK_MHA_TEST_K_PROJ
#define NVK_MHA_TEST_K_PROJ 0
#endif
#ifndef NVK_MHA_TEST_V_PROJ
#define NVK_MHA_TEST_V_PROJ 0
#endif

enum {
  BATCH = 2,
  QUERY_TIME = 3,
  KEY_TIME = 4,
  HEADS = 2,
  QUERY_SIZE = NVK_MHA_TEST_QUERY_DIM,
  KEY_SIZE = NVK_MHA_TEST_KEY_DIM,
  VALUE_SIZE = 2,
  OUTPUT_SIZE = 3,
  Q_PROJ = NVK_MHA_TEST_Q_PROJ,
  K_PROJ = NVK_MHA_TEST_K_PROJ,
  V_PROJ = NVK_MHA_TEST_V_PROJ,
  Q_WIDTH = Q_PROJ ? Q_PROJ : QUERY_SIZE,
  K_WIDTH = K_PROJ ? K_PROJ : KEY_SIZE,
  V_WIDTH = V_PROJ ? V_PROJ : VALUE_SIZE,
  WEIGHT_COUNT = HEADS * Q_PROJ * QUERY_SIZE +
                 HEADS * K_PROJ * KEY_SIZE +
                 HEADS * V_PROJ * VALUE_SIZE +
                 HEADS * OUTPUT_SIZE * V_WIDTH +
                 HEADS * (Q_PROJ + K_PROJ + V_PROJ + OUTPUT_SIZE)
};

struct gpu_case {
  cudnnHandle_t handle;
  cudaStream_t stream;
  float *queries;
  float *keys;
  float *values;
  float *residuals;
  float *output;
  float *weights;
  float *dout;
  float *dqueries;
  float *dkeys;
  float *dvalues;
  float *dweights;
  int *query_lengths;
  int *key_lengths;
  void *reserve;
};

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "cuDNN legacy MHA training GPU regression: %s: %s\n",
          operation, detail);
  exit(EXIT_FAILURE);
}

static void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

static void check_cudnn(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS)
    fail(operation, cudnnGetErrorString(status));
}

#define CUDA(call) check_cuda((call), #call)
#define CUDNN(call) check_cudnn((call), #call)

static float *device_f32(size_t count) {
  float *pointer = NULL;
  CUDA(cudaMalloc((void **)&pointer, count * sizeof(float)));
  return pointer;
}

static void copy_f32_to_device(float *device, const float *host, size_t count) {
  CUDA(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice));
}

static void pack_time_major(const float *batch_major, float *time_major,
                            int time, int batch, int width) {
  for (int t = 0; t < time; ++t)
    for (int b = 0; b < batch; ++b)
      for (int f = 0; f < width; ++f)
        time_major[((size_t)t * batch + b) * width + f] =
            batch_major[((size_t)b * time + t) * width + f];
}

static void unpack_time_major(const float *time_major, float *batch_major,
                              int time, int batch, int width) {
  for (int t = 0; t < time; ++t)
    for (int b = 0; b < batch; ++b)
      for (int f = 0; f < width; ++f)
        batch_major[((size_t)b * time + t) * width + f] =
            time_major[((size_t)t * batch + b) * width + f];
}

static int near_value(float actual, float expected) {
  const float error = fabsf(actual - expected);
  return isfinite(actual) && error <= 2.0e-3f * (1.0f + fabsf(expected));
}

static void compare_valid_output(const char *name, const float *actual,
                                const float *expected,
                                const int lengths[BATCH]) {
  for (int b = 0; b < BATCH; ++b) {
    for (int t = 0; t < lengths[b]; ++t) {
      for (int f = 0; f < OUTPUT_SIZE; ++f) {
        const size_t index = ((size_t)b * QUERY_TIME + t) * OUTPUT_SIZE + f;
        if (!near_value(actual[index], expected[index])) {
          fprintf(stderr, "%s[%zu]: got %.9g expected %.9g\n", name, index,
                  actual[index], expected[index]);
          exit(EXIT_FAILURE);
        }
      }
    }
  }
}

static void compare_all(const char *name, const float *actual,
                        const float *expected, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!near_value(actual[i], expected[i])) {
      fprintf(stderr, "%s[%zu]: got %.9g expected %.9g\n", name, i,
              actual[i], expected[i]);
      exit(EXIT_FAILURE);
    }
  }
}

static void set_sequence(cudnnSeqDataDescriptor_t *descriptor, int time,
                         int vector_size, const int lengths[BATCH]) {
  const int dimensions[CUDNN_SEQDATA_DIM_COUNT] = {
      time, BATCH, 1, vector_size};
  const cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT] = {
      CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_BATCH_DIM,
      CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_VECT_DIM};
  CUDNN(cudnnCreateSeqDataDescriptor(descriptor));
  CUDNN(cudnnSetSeqDataDescriptor(*descriptor, CUDNN_DATA_FLOAT,
                                  CUDNN_SEQDATA_DIM_COUNT, dimensions, axes,
                                  BATCH, lengths, NULL));
}

static void allocate_case(struct gpu_case *g, cudaStream_t stream,
                          size_t reserve_bytes, const float *host_q_batch,
                          const float *host_k_batch,
                          const float *host_v_batch,
                          const float *host_residual_batch,
                          const float *host_dout_batch,
                          const float host_weights[WEIGHT_COUNT],
                          const int q_lengths[BATCH],
                          const int k_lengths[BATCH], int add_mode) {
  memset(g, 0, sizeof(*g));
  g->stream = stream;
  CUDNN(cudnnCreate(&g->handle));
  CUDNN(cudnnSetStream(g->handle, stream));
  g->queries = device_f32(BATCH * QUERY_TIME * QUERY_SIZE);
  g->keys = device_f32(BATCH * KEY_TIME * KEY_SIZE);
  g->values = device_f32(BATCH * KEY_TIME * VALUE_SIZE);
  if (host_residual_batch)
    g->residuals = device_f32(BATCH * QUERY_TIME * OUTPUT_SIZE);
  g->output = device_f32(BATCH * QUERY_TIME * OUTPUT_SIZE);
  g->weights = device_f32(WEIGHT_COUNT);
  g->dout = device_f32(BATCH * QUERY_TIME * OUTPUT_SIZE);
  g->dqueries = device_f32(BATCH * QUERY_TIME * QUERY_SIZE);
  g->dkeys = device_f32(BATCH * KEY_TIME * KEY_SIZE);
  g->dvalues = device_f32(BATCH * KEY_TIME * VALUE_SIZE);
  g->dweights = device_f32(WEIGHT_COUNT);
  CUDA(cudaMalloc((void **)&g->query_lengths, BATCH * sizeof(int)));
  CUDA(cudaMalloc((void **)&g->key_lengths, BATCH * sizeof(int)));
  CUDA(cudaMalloc(&g->reserve, reserve_bytes));

  float packed_q[BATCH * QUERY_TIME * QUERY_SIZE];
  float packed_k[BATCH * KEY_TIME * KEY_SIZE];
  float packed_v[BATCH * KEY_TIME * VALUE_SIZE];
  float packed_residual[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float packed_dout[BATCH * QUERY_TIME * OUTPUT_SIZE];
  pack_time_major(host_q_batch, packed_q, QUERY_TIME, BATCH, QUERY_SIZE);
  pack_time_major(host_k_batch, packed_k, KEY_TIME, BATCH, KEY_SIZE);
  pack_time_major(host_v_batch, packed_v, KEY_TIME, BATCH, VALUE_SIZE);
  pack_time_major(host_dout_batch, packed_dout, QUERY_TIME, BATCH, OUTPUT_SIZE);
  copy_f32_to_device(g->queries, packed_q, BATCH * QUERY_TIME * QUERY_SIZE);
  copy_f32_to_device(g->keys, packed_k, BATCH * KEY_TIME * KEY_SIZE);
  copy_f32_to_device(g->values, packed_v, BATCH * KEY_TIME * VALUE_SIZE);
  if (host_residual_batch) {
    pack_time_major(host_residual_batch, packed_residual, QUERY_TIME, BATCH,
                    OUTPUT_SIZE);
    copy_f32_to_device(g->residuals, packed_residual,
                       BATCH * QUERY_TIME * OUTPUT_SIZE);
  }
  copy_f32_to_device(g->weights, host_weights, WEIGHT_COUNT);
  copy_f32_to_device(g->dout, packed_dout, BATCH * QUERY_TIME * OUTPUT_SIZE);
  CUDA(cudaMemcpy(g->query_lengths, q_lengths, BATCH * sizeof(int),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(g->key_lengths, k_lengths, BATCH * sizeof(int),
                  cudaMemcpyHostToDevice));
  float initial_output[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float initial_gradients[BATCH * QUERY_TIME * QUERY_SIZE];
  float initial_key_gradients[BATCH * KEY_TIME * KEY_SIZE];
  float initial_value_gradients[BATCH * KEY_TIME * VALUE_SIZE];
  float initial_weight_gradients[WEIGHT_COUNT];
  for (size_t i = 0; i < sizeof(initial_output) / sizeof(float); ++i)
    initial_output[i] = -301.25f;
  for (size_t i = 0; i < sizeof(initial_gradients) / sizeof(float); ++i)
    initial_gradients[i] = -113.0f;
  for (size_t i = 0; i < sizeof(initial_key_gradients) / sizeof(float); ++i)
    initial_key_gradients[i] = -127.0f;
  for (size_t i = 0; i < sizeof(initial_value_gradients) / sizeof(float); ++i)
    initial_value_gradients[i] = -139.0f;
  for (size_t i = 0; i < WEIGHT_COUNT; ++i)
    initial_weight_gradients[i] = add_mode ? 0.25f : -151.0f;
  copy_f32_to_device(g->output, initial_output,
                     BATCH * QUERY_TIME * OUTPUT_SIZE);
  copy_f32_to_device(g->dqueries, initial_gradients,
                     BATCH * QUERY_TIME * QUERY_SIZE);
  copy_f32_to_device(g->dkeys, initial_key_gradients,
                     BATCH * KEY_TIME * KEY_SIZE);
  copy_f32_to_device(g->dvalues, initial_value_gradients,
                     BATCH * KEY_TIME * VALUE_SIZE);
  copy_f32_to_device(g->dweights, initial_weight_gradients, WEIGHT_COUNT);
}

static cudnnStatus_t backward_data(struct gpu_case *g,
                                   cudnnAttnDescriptor_t attn,
                                   cudnnSeqDataDescriptor_t q_desc,
                                   cudnnSeqDataDescriptor_t k_desc,
                                   cudnnSeqDataDescriptor_t v_desc,
                                   cudnnSeqDataDescriptor_t o_desc,
                                   const int lo[QUERY_TIME],
                                   const int hi[QUERY_TIME], size_t weight_bytes,
                                   size_t reserve_bytes) {
  return cudnnMultiHeadAttnBackwardData(
      g->handle, attn, lo, hi, g->query_lengths, g->key_lengths, o_desc,
      g->dout, q_desc, g->dqueries, g->queries, k_desc, g->dkeys, g->keys,
      v_desc, g->dvalues, g->values, weight_bytes, g->weights, 0, NULL,
      reserve_bytes, g->reserve);
}

static cudnnStatus_t backward_weights(struct gpu_case *g,
                                      cudnnAttnDescriptor_t attn,
                                      cudnnWgradMode_t mode,
                                      cudnnSeqDataDescriptor_t q_desc,
                                      cudnnSeqDataDescriptor_t k_desc,
                                      cudnnSeqDataDescriptor_t v_desc,
                                      cudnnSeqDataDescriptor_t o_desc,
                                      size_t weight_bytes,
                                      size_t reserve_bytes) {
  return cudnnMultiHeadAttnBackwardWeights(
      g->handle, attn, mode, q_desc, g->queries, k_desc, g->keys, v_desc,
      g->values, o_desc, g->dout, weight_bytes, g->weights, g->dweights, 0,
      NULL, reserve_bytes, g->reserve);
}

static void download_case(struct gpu_case *g, float *out_batch,
                          float *dq_batch, float *dk_batch, float *dv_batch,
                          float *dw) {
  float out_time[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float dq_time[BATCH * QUERY_TIME * QUERY_SIZE];
  float dk_time[BATCH * KEY_TIME * KEY_SIZE];
  float dv_time[BATCH * KEY_TIME * VALUE_SIZE];
  CUDA(cudaMemcpy(out_time, g->output, sizeof(out_time), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(dq_time, g->dqueries, sizeof(dq_time), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(dk_time, g->dkeys, sizeof(dk_time), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(dv_time, g->dvalues, sizeof(dv_time), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(dw, g->dweights, WEIGHT_COUNT * sizeof(float),
                  cudaMemcpyDeviceToHost));
  unpack_time_major(out_time, out_batch, QUERY_TIME, BATCH, OUTPUT_SIZE);
  unpack_time_major(dq_time, dq_batch, QUERY_TIME, BATCH, QUERY_SIZE);
  unpack_time_major(dk_time, dk_batch, KEY_TIME, BATCH, KEY_SIZE);
  unpack_time_major(dv_time, dv_batch, KEY_TIME, BATCH, VALUE_SIZE);
}

static void free_case(struct gpu_case *g) {
  CUDA(cudaFree(g->queries)); CUDA(cudaFree(g->keys)); CUDA(cudaFree(g->values));
  if (g->residuals) CUDA(cudaFree(g->residuals));
  CUDA(cudaFree(g->output));
  CUDA(cudaFree(g->weights)); CUDA(cudaFree(g->dout));
  CUDA(cudaFree(g->dqueries)); CUDA(cudaFree(g->dkeys));
  CUDA(cudaFree(g->dvalues)); CUDA(cudaFree(g->dweights));
  CUDA(cudaFree(g->query_lengths)); CUDA(cudaFree(g->key_lengths));
  CUDA(cudaFree(g->reserve));
  CUDNN(cudnnDestroy(g->handle));
}

int main(void) {
  const int q_lengths[BATCH] = {3, 2};
  const int k_lengths[BATCH] = {4, 3};
  const int lo[QUERY_TIME] = {0, 1, 0};
  const int hi[QUERY_TIME] = {KEY_TIME, INT32_MAX, 3};
  float host_q[BATCH * QUERY_TIME * QUERY_SIZE];
  float host_k[BATCH * KEY_TIME * KEY_SIZE];
  float host_v[BATCH * KEY_TIME * VALUE_SIZE];
  float host_residual[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float host_dout[BATCH * QUERY_TIME * OUTPUT_SIZE];
  for (size_t i = 0; i < sizeof(host_q) / sizeof(float); ++i)
    host_q[i] = ((int)(i * 7u % 23u) - 11) * 0.037f;
  for (size_t i = 0; i < sizeof(host_k) / sizeof(float); ++i)
    host_k[i] = ((int)(i * 5u % 19u) - 9) * 0.041f;
  for (size_t i = 0; i < sizeof(host_v) / sizeof(float); ++i)
    host_v[i] = ((int)(i * 3u % 17u) - 8) * 0.053f;
  for (size_t i = 0; i < sizeof(host_residual) / sizeof(float); ++i)
    host_residual[i] = ((int)(i * 11u % 13u) - 6) * 0.029f;
  for (size_t i = 0; i < sizeof(host_dout) / sizeof(float); ++i)
    host_dout[i] = ((int)(i * 13u % 17u) - 8) * 0.047f;
  float host_weights[WEIGHT_COUNT];
  for (size_t i = 0; i < WEIGHT_COUNT; ++i)
    host_weights[i] = ((int)(i * 17u % 29u) - 14) * 0.019f;

  struct nvk_mha_training_f32_case oracle = {
      .batch = BATCH, .query_time = QUERY_TIME, .key_time = KEY_TIME,
      .heads = HEADS, .query_size = QUERY_SIZE, .key_size = KEY_SIZE,
      .value_size = VALUE_SIZE, .query_projection_size = Q_PROJ,
      .key_projection_size = K_PROJ, .value_projection_size = V_PROJ,
      .output_size = OUTPUT_SIZE, .scale = 0.41f,
      .query_lengths = q_lengths, .key_lengths = k_lengths,
      .window_lo = lo, .window_hi = hi, .queries = host_q, .keys = host_k,
      .values = host_v, .weights = host_weights, .use_biases = 1};
  const size_t tape_bytes = nvk_mha_training_f32_tape_bytes(&oracle);
  float *tape_memory = malloc(tape_bytes);
  if (!tape_memory) fail("CPU oracle", "training tape allocation failed");
  struct nvk_mha_training_f32_tape tape;
  if (!nvk_mha_training_f32_tape_bind(&oracle, tape_memory, tape_bytes, &tape))
    fail("CPU oracle", "training tape layout failed");
  float expected_train_output[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float expected_inference_output[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float expected_dq[BATCH * QUERY_TIME * QUERY_SIZE];
  float expected_dk[BATCH * KEY_TIME * KEY_SIZE];
  float expected_dv[BATCH * KEY_TIME * VALUE_SIZE];
  float expected_dw[WEIGHT_COUNT];
  if (!nvk_mha_training_f32_forward(&oracle, &tape, NULL,
                                    expected_train_output) ||
      !nvk_mha_training_f32_backward_data(&oracle, &tape, host_dout,
                                          expected_dq, expected_dk,
                                          expected_dv) ||
      !nvk_mha_training_f32_backward_weights(&oracle, &tape, host_dout,
                                            expected_dw))
    fail("CPU oracle", "training forward or gradient oracle failed");
  if (!nvk_mha_training_f32_forward(&oracle, &tape, host_residual,
                                    expected_inference_output))
    fail("CPU oracle", "inference compatibility oracle failed");
  free(tape_memory);

  cudnnAttnDescriptor_t attn = NULL;
  CUDNN(cudnnCreateAttnDescriptor(&attn));
  CUDNN(cudnnSetAttnDescriptor(
      attn, CUDNN_ATTN_ENABLE_PROJ_BIASES, HEADS, 0.41, CUDNN_DATA_FLOAT,
      CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, NULL, NULL, QUERY_SIZE,
      KEY_SIZE, VALUE_SIZE, Q_PROJ, K_PROJ, V_PROJ, OUTPUT_SIZE, QUERY_TIME, KEY_TIME,
      BATCH, 1));

  cudaStream_t stream_a = NULL, stream_b = NULL;
  CUDA(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));
  struct gpu_case a, b;
  size_t weight_bytes = 0, workspace_bytes = SIZE_MAX, reserve_bytes = 0;
  CUDNN(cudnnCreate(&a.handle));
  CUDNN(cudnnSetStream(a.handle, stream_a));
  CUDNN(cudnnGetMultiHeadAttnBuffers(a.handle, attn, &weight_bytes,
                                     &workspace_bytes, NULL));
  if (workspace_bytes != 0 || weight_bytes != WEIGHT_COUNT * sizeof(float))
    fail("inference buffer query", "unexpected weight/workspace size");
  CUDNN(cudnnGetMultiHeadAttnBuffers(a.handle, attn, &weight_bytes,
                                     &workspace_bytes, &reserve_bytes));
  if (workspace_bytes != 0 || reserve_bytes < 16 || (reserve_bytes & 15u) != 0)
    fail("training buffer query", "invalid reserve size/alignment");
  CUDNN(cudnnDestroy(a.handle));
  memset(&a, 0, sizeof(a));

  cudnnSeqDataDescriptor_t q_desc = NULL, k_desc = NULL;
  cudnnSeqDataDescriptor_t v_desc = NULL, o_desc = NULL;
  set_sequence(&q_desc, QUERY_TIME, QUERY_SIZE, q_lengths);
  set_sequence(&k_desc, KEY_TIME, KEY_SIZE, k_lengths);
  set_sequence(&v_desc, KEY_TIME, VALUE_SIZE, k_lengths);
  set_sequence(&o_desc, QUERY_TIME, OUTPUT_SIZE, q_lengths);

  allocate_case(&a, stream_a, reserve_bytes, host_q, host_k, host_v,
                host_residual, host_dout, host_weights, q_lengths, k_lengths, 0);
  allocate_case(&b, stream_b, reserve_bytes, host_q, host_k, host_v,
                NULL, host_dout, host_weights, q_lengths, k_lengths, 1);

  /* Legacy inference with reserve=NULL must remain usable beside training. */
  float inference_host[BATCH * QUERY_TIME * OUTPUT_SIZE];
  for (size_t i = 0; i < BATCH * QUERY_TIME * OUTPUT_SIZE; ++i)
    inference_host[i] = -301.25f;
  float *d_inference_output = device_f32(BATCH * QUERY_TIME * OUTPUT_SIZE);
  copy_f32_to_device(d_inference_output, inference_host,
                     BATCH * QUERY_TIME * OUTPUT_SIZE);
  CUDNN(cudnnMultiHeadAttnForward(
      a.handle, attn, -1, lo, hi, a.query_lengths, a.key_lengths, q_desc,
      a.queries, a.residuals, k_desc, a.keys, v_desc, a.values, o_desc,
      d_inference_output, weight_bytes, a.weights, 0, NULL, 0, NULL));

  /* Submit both streams before synchronizing; each owns an independent reserve. */
  CUDNN(cudnnMultiHeadAttnForward(
      a.handle, attn, -1, lo, hi, a.query_lengths, a.key_lengths, q_desc,
      a.queries, NULL, k_desc, a.keys, v_desc, a.values, o_desc, a.output,
      weight_bytes, a.weights, 0, NULL, reserve_bytes, a.reserve));
  CUDNN(cudnnMultiHeadAttnForward(
      b.handle, attn, -1, lo, hi, b.query_lengths, b.key_lengths, q_desc,
      b.queries, NULL, k_desc, b.keys, v_desc, b.values, o_desc, b.output,
      weight_bytes, b.weights, 0, NULL, reserve_bytes, b.reserve));

  /* A backward call on a different stream and weights-before-data must fail. */
  CUDNN(cudnnSetStream(a.handle, stream_b));
  if (backward_data(&a, attn, q_desc, k_desc, v_desc, o_desc, lo, hi,
                    weight_bytes, reserve_bytes) != CUDNN_STATUS_BAD_PARAM)
    fail("stream ownership", "accepted backward data on another stream");
  CUDNN(cudnnSetStream(a.handle, stream_a));
  if (backward_weights(&a, attn, CUDNN_WGRAD_MODE_SET, q_desc, k_desc, v_desc,
                       o_desc, weight_bytes, reserve_bytes) !=
      CUDNN_STATUS_BAD_PARAM)
    fail("reserve ordering", "accepted backward weights before backward data");
  if (backward_weights(&b, attn, CUDNN_WGRAD_MODE_SET, q_desc, k_desc, v_desc,
                       o_desc, weight_bytes, reserve_bytes) !=
      CUDNN_STATUS_BAD_PARAM)
    fail("reserve ordering", "accepted backward weights before backward data");

  CUDNN(backward_data(&a, attn, q_desc, k_desc, v_desc, o_desc, lo, hi,
                      weight_bytes, reserve_bytes));
  CUDNN(backward_data(&b, attn, q_desc, k_desc, v_desc, o_desc, lo, hi,
                      weight_bytes, reserve_bytes));
  if (backward_data(&a, attn, q_desc, k_desc, v_desc, o_desc, lo, hi,
                    weight_bytes, reserve_bytes) != CUDNN_STATUS_BAD_PARAM)
    fail("reserve ordering", "accepted a duplicate backward-data call");
  CUDNN(backward_weights(&a, attn, CUDNN_WGRAD_MODE_SET, q_desc, k_desc,
                         v_desc, o_desc, weight_bytes, reserve_bytes));
  CUDNN(backward_weights(&b, attn, CUDNN_WGRAD_MODE_ADD, q_desc, k_desc,
                         v_desc, o_desc, weight_bytes, reserve_bytes));
  CUDA(cudaStreamSynchronize(stream_a));
  CUDA(cudaStreamSynchronize(stream_b));

  float actual_out_a[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float actual_out_b[BATCH * QUERY_TIME * OUTPUT_SIZE];
  float actual_dq_a[BATCH * QUERY_TIME * QUERY_SIZE];
  float actual_dq_b[BATCH * QUERY_TIME * QUERY_SIZE];
  float actual_dk_a[BATCH * KEY_TIME * KEY_SIZE];
  float actual_dk_b[BATCH * KEY_TIME * KEY_SIZE];
  float actual_dv_a[BATCH * KEY_TIME * VALUE_SIZE];
  float actual_dv_b[BATCH * KEY_TIME * VALUE_SIZE];
  float actual_dw_set[WEIGHT_COUNT], actual_dw_add[WEIGHT_COUNT];
  float expected_dw_add[WEIGHT_COUNT];
  download_case(&a, actual_out_a, actual_dq_a, actual_dk_a, actual_dv_a,
                actual_dw_set);
  download_case(&b, actual_out_b, actual_dq_b, actual_dk_b, actual_dv_b,
                actual_dw_add);
  compare_valid_output("train/forward/stream-a", actual_out_a,
                       expected_train_output, q_lengths);
  compare_valid_output("train/forward/stream-b", actual_out_b,
                       expected_train_output, q_lengths);
  compare_all("stream-a/dqueries", actual_dq_a, expected_dq,
              BATCH * QUERY_TIME * QUERY_SIZE);
  compare_all("stream-a/dkeys", actual_dk_a, expected_dk,
              BATCH * KEY_TIME * KEY_SIZE);
  compare_all("stream-a/dvalues", actual_dv_a, expected_dv,
              BATCH * KEY_TIME * VALUE_SIZE);
  compare_all("stream-b/dqueries", actual_dq_b, expected_dq,
              BATCH * QUERY_TIME * QUERY_SIZE);
  compare_all("stream-b/dkeys", actual_dk_b, expected_dk,
              BATCH * KEY_TIME * KEY_SIZE);
  compare_all("stream-b/dvalues", actual_dv_b, expected_dv,
              BATCH * KEY_TIME * VALUE_SIZE);
  memcpy(expected_dw_add, expected_dw, sizeof(expected_dw_add));
  for (size_t i = 0; i < WEIGHT_COUNT; ++i) expected_dw_add[i] += 0.25f;
  compare_all("stream-a/dweights-set/all Q/K/V/O matrices and biases",
              actual_dw_set, expected_dw, WEIGHT_COUNT);
  compare_all("stream-b/dweights-add/all Q/K/V/O matrices and biases",
              actual_dw_add, expected_dw_add, WEIGHT_COUNT);

  /* The inference call above must still match and must not consume reserve state. */
  float inference_packed[BATCH * QUERY_TIME * OUTPUT_SIZE];
  CUDA(cudaMemcpy(inference_packed, d_inference_output,
                  sizeof(inference_packed),
                  cudaMemcpyDeviceToHost));
  unpack_time_major(inference_packed, inference_host, QUERY_TIME, BATCH,
                    OUTPUT_SIZE);
  compare_valid_output("legacy-inference/reserve-null", inference_host,
                       expected_inference_output, q_lengths);

  /* A completed reserve may be reused on the same stream for another chain. */
  CUDNN(cudnnMultiHeadAttnForward(
      a.handle, attn, -1, lo, hi, a.query_lengths, a.key_lengths, q_desc,
      a.queries, NULL, k_desc, a.keys, v_desc, a.values, o_desc, a.output,
      weight_bytes, a.weights, 0, NULL, reserve_bytes, a.reserve));
  CUDNN(backward_data(&a, attn, q_desc, k_desc, v_desc, o_desc, lo, hi,
                      weight_bytes, reserve_bytes));
  CUDNN(backward_weights(&a, attn, CUDNN_WGRAD_MODE_SET, q_desc, k_desc,
                         v_desc, o_desc, weight_bytes, reserve_bytes));
  CUDA(cudaStreamSynchronize(stream_a));
  download_case(&a, actual_out_a, actual_dq_a, actual_dk_a, actual_dv_a,
                actual_dw_set);
  compare_valid_output("reserve-reuse/forward", actual_out_a,
                       expected_train_output, q_lengths);
  compare_all("reserve-reuse/dqueries", actual_dq_a, expected_dq,
              BATCH * QUERY_TIME * QUERY_SIZE);
  compare_all("reserve-reuse/dkeys", actual_dk_a, expected_dk,
              BATCH * KEY_TIME * KEY_SIZE);
  compare_all("reserve-reuse/dvalues", actual_dv_a, expected_dv,
              BATCH * KEY_TIME * VALUE_SIZE);
  compare_all("reserve-reuse/dweights-set/all Q/K/V/O matrices and biases",
              actual_dw_set, expected_dw, WEIGHT_COUNT);
  puts("PASS MHA FP32 training, backward gradients, ADD/SET and two-stream reserve lifecycle");

  free_case(&a); free_case(&b);
  CUDA(cudaFree(d_inference_output));
  CUDNN(cudnnDestroySeqDataDescriptor(q_desc));
  CUDNN(cudnnDestroySeqDataDescriptor(k_desc));
  CUDNN(cudnnDestroySeqDataDescriptor(v_desc));
  CUDNN(cudnnDestroySeqDataDescriptor(o_desc));
  CUDNN(cudnnDestroyAttnDescriptor(attn));
  CUDA(cudaStreamDestroy(stream_a)); CUDA(cudaStreamDestroy(stream_b));
  return EXIT_SUCCESS;
}
