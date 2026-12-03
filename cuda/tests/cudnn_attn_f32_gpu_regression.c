/*
 * RTX numerical fixture for the legacy cuDNN MHA FP32 inference subset.
 * This test intentionally requires a live CUDA device; do not run it from the
 * static-fixture lane. It exercises non-square Q/KV time dimensions, a
 * non-default sequence axis order, device sequence lengths, clipped windows,
 * projection+bias and all-projections-disabled clients, residuals, and the
 * single-currIdx dispatch path.
 */
#ifdef NVK_TEST_OFFICIAL_HEADERS
#include <cudnn_adv_v9.h>
#else
#include <cudnn_attn.h>
#endif
#include <cuda_runtime_api.h>

#include "cudnn_attn_f32_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 2, Q_TIME = 2, KV_TIME = 3, FEATURES = 2, OUTPUTS = 2 };
static const float kSentinel = -301.25f;

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "cuDNN MHA FP32 GPU regression: %s: %s\n", operation,
          detail);
  exit(EXIT_FAILURE);
}

static void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    fail(operation, cudaGetErrorString(status));
}

static void check_cudnn(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS)
    fail(operation, cudnnGetErrorString(status));
}

#define CUDA(call) check_cuda((call), #call)
#define CUDNN(call) check_cudnn((call), #call)

static float *allocate_device_f32(size_t count) {
  float *pointer = NULL;
  CUDA(cudaMalloc((void **)&pointer, count * sizeof(float)));
  return pointer;
}

static void copy_to_device(float *device, const float *host, size_t count) {
  CUDA(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice));
}

static void create_sequence_descriptor(cudnnSeqDataDescriptor_t *out,
                                       int time, int vector_size,
                                       const int lengths[BATCH]) {
  const int dimensions[CUDNN_SEQDATA_DIM_COUNT] = {
      time, BATCH, 1, vector_size};
  const cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT] = {
      CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_TIME_DIM,
      CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_VECT_DIM};
  CUDNN(cudnnCreateSeqDataDescriptor(out));
  CUDNN(cudnnSetSeqDataDescriptor(*out, CUDNN_DATA_FLOAT,
                                  CUDNN_SEQDATA_DIM_COUNT, dimensions, axes,
                                  BATCH, lengths, NULL));
}

static void make_inputs(float query[BATCH * Q_TIME * FEATURES],
                        float keys[BATCH * KV_TIME * FEATURES],
                        float values[BATCH * KV_TIME * FEATURES],
                        float residual[BATCH * Q_TIME * OUTPUTS]) {
  for (int i = 0; i < BATCH * Q_TIME * FEATURES; ++i) {
    query[i] = ((i * 5) % 11 - 5) * 0.13f;
    residual[i] = ((i * 7) % 9 - 4) * 0.09f;
  }
  for (int i = 0; i < BATCH * KV_TIME * FEATURES; ++i) {
    keys[i] = ((i * 3) % 13 - 6) * 0.11f;
    values[i] = ((i * 7) % 17 - 8) * 0.08f;
  }
}

static void fill_projected_weights(float weights[24]) {
  const float values[24] = {
      0.8f, -0.2f, 0.1f, 0.7f,  /* Q */
      0.4f, 0.3f, -0.6f, 0.9f,  /* K */
      1.2f, -0.1f, 0.2f, 0.8f,  /* V */
      0.9f, 0.1f, -0.3f, 1.1f, /* O */
      0.1f, -0.2f,              /* Q bias */
      0.2f, 0.05f,              /* K bias */
      -0.1f, 0.15f,              /* V bias */
      0.04f, -0.08f};            /* O bias */
  memcpy(weights, values, sizeof(values));
}

static int compare_case(const char *name, const float *actual,
                        const float *expected, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (actual[i] == kSentinel && expected[i] == kSentinel)
      continue;
    const float error = fabsf(actual[i] - expected[i]);
    if (!isfinite(actual[i]) ||
        error > 6.0e-4f * (1.0f + fabsf(expected[i]))) {
      fprintf(stderr,
              "%s[%zu]: got %.9g expected %.9g abs-error %.9g\n",
              name, i, actual[i], expected[i], error);
      return 0;
    }
  }
  return 1;
}

static void build_expected(const struct nvk_attn_f32_oracle_params *params,
                           const struct nvk_attn_f32_oracle_weights *weights,
                           const float *query, const float *keys,
                           const float *values, const float *residual,
                           const int qo_lengths[BATCH],
                           const int kv_lengths[BATCH], const int lo[Q_TIME],
                           const int hi[Q_TIME], int only_time,
                           float expected[BATCH * Q_TIME * OUTPUTS]) {
  for (int i = 0; i < BATCH * Q_TIME * OUTPUTS; ++i)
    expected[i] = kSentinel;
  for (int batch = 0; batch < BATCH; ++batch) {
    for (int time = 0; time < Q_TIME; ++time) {
      if ((only_time >= 0 && time != only_time) || time >= qo_lengths[batch])
        continue;
      const float *q = query + (batch * Q_TIME + time) * FEATURES;
      const float *r = residual + (batch * Q_TIME + time) * OUTPUTS;
      const float *k = keys + batch * KV_TIME * FEATURES;
      const float *v = values + batch * KV_TIME * FEATURES;
      int hi_clipped = hi[time] < kv_lengths[batch]
                           ? hi[time]
                           : kv_lengths[batch];
      if (hi_clipped < lo[time])
        hi_clipped = lo[time];
      const int count = nvk_attn_f32_oracle_forward(
          params, weights, q, k, v, kv_lengths[batch], lo[time], hi_clipped,
          r, expected + (batch * Q_TIME + time) * OUTPUTS, OUTPUTS);
      if (count != OUTPUTS)
        fail("CPU oracle", "rejected valid MHA case");
    }
  }
}

static void run_projected_case(cudnnHandle_t handle,
                               cudnnSeqDataDescriptor_t q_desc,
                               cudnnSeqDataDescriptor_t k_desc,
                               cudnnSeqDataDescriptor_t v_desc,
                               cudnnSeqDataDescriptor_t o_desc,
                               float *device_q, float *device_k,
                               float *device_v, float *device_residual) {
  cudnnAttnDescriptor_t attn = NULL;
  CUDNN(cudnnCreateAttnDescriptor(&attn));
  CUDNN(cudnnSetAttnDescriptor(
      attn, CUDNN_ATTN_ENABLE_PROJ_BIASES, 1, 0.5, CUDNN_DATA_FLOAT,
      CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, NULL, NULL, FEATURES, FEATURES,
      FEATURES, FEATURES, FEATURES, FEATURES, FEATURES, Q_TIME, KV_TIME,
      BATCH, 1));

  size_t weight_bytes = 0, workspace_bytes = SIZE_MAX;
  CUDNN(cudnnGetMultiHeadAttnBuffers(handle, attn, &weight_bytes,
                                     &workspace_bytes, NULL));
  if (weight_bytes != 24 * sizeof(float) || workspace_bytes != 0)
    fail("projected buffer query", "unexpected weight/workspace size");

  float host_weights[24];
  fill_projected_weights(host_weights);
  float *device_weights = allocate_device_f32(24);
  copy_to_device(device_weights, host_weights, 24);
  float host_output[BATCH * Q_TIME * OUTPUTS];
  float expected[BATCH * Q_TIME * OUTPUTS];
  for (int i = 0; i < BATCH * Q_TIME * OUTPUTS; ++i)
    host_output[i] = kSentinel;
  float *device_output = allocate_device_f32(BATCH * Q_TIME * OUTPUTS);
  copy_to_device(device_output, host_output, BATCH * Q_TIME * OUTPUTS);

  const int host_qo_lengths[BATCH] = {2, 1};
  const int host_kv_lengths[BATCH] = {3, 2};
  int *device_qo = NULL;
  int *device_kv = NULL;
  CUDA(cudaMalloc((void **)&device_qo, sizeof(host_qo_lengths)));
  CUDA(cudaMalloc((void **)&device_kv, sizeof(host_kv_lengths)));
  CUDA(cudaMemcpy(device_qo, host_qo_lengths, sizeof(host_qo_lengths),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_kv, host_kv_lengths, sizeof(host_kv_lengths),
                  cudaMemcpyHostToDevice));

  const int lo[Q_TIME] = {0, 1};
  const int hi[Q_TIME] = {KV_TIME, INT32_MAX};
  CUDNN(cudnnMultiHeadAttnForward(
      handle, attn, -1, lo, hi, device_qo, device_kv, q_desc, device_q,
      device_residual, k_desc, device_k, v_desc, device_v, o_desc,
      device_output, weight_bytes, device_weights, 0, NULL, 0, NULL));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                  cudaMemcpyDeviceToHost));

  const struct nvk_attn_f32_oracle_params params = {
      .n_heads = 1,
      .q_size = FEATURES,
      .k_size = FEATURES,
      .v_size = FEATURES,
      .q_proj_size = FEATURES,
      .k_proj_size = FEATURES,
      .v_proj_size = FEATURES,
      .o_proj_size = OUTPUTS,
      .sm_scaler = 0.5f,
      .use_biases = 1};
  const struct nvk_attn_f32_oracle_weights weights = {
      .q = host_weights,
      .k = host_weights + 4,
      .v = host_weights + 8,
      .o = host_weights + 12,
      .q_bias = host_weights + 16,
      .k_bias = host_weights + 18,
      .v_bias = host_weights + 20,
      .o_bias = host_weights + 22};
  float host_q[BATCH * Q_TIME * FEATURES];
  float host_k[BATCH * KV_TIME * FEATURES];
  float host_v[BATCH * KV_TIME * FEATURES];
  float host_residual[BATCH * Q_TIME * OUTPUTS];
  make_inputs(host_q, host_k, host_v, host_residual);
  build_expected(&params, &weights, host_q, host_k, host_v, host_residual,
                 host_qo_lengths, host_kv_lengths, lo, hi, -1, expected);
  if (!compare_case("projected/full-sweep", host_output, expected,
                    BATCH * Q_TIME * OUTPUTS))
    exit(EXIT_FAILURE);

  for (int i = 0; i < BATCH * Q_TIME * OUTPUTS; ++i)
    host_output[i] = kSentinel;
  copy_to_device(device_output, host_output, BATCH * Q_TIME * OUTPUTS);
  CUDNN(cudnnMultiHeadAttnForward(
      handle, attn, 1, lo, hi, device_qo, device_kv, q_desc, device_q,
      device_residual, k_desc, device_k, v_desc, device_v, o_desc,
      device_output, weight_bytes, device_weights, 0, NULL, 0, NULL));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                  cudaMemcpyDeviceToHost));
  build_expected(&params, &weights, host_q, host_k, host_v, host_residual,
                 host_qo_lengths, host_kv_lengths, lo, hi, 1, expected);
  if (!compare_case("projected/single-step", host_output, expected,
                    BATCH * Q_TIME * OUTPUTS))
    exit(EXIT_FAILURE);

  CUDA(cudaFree(device_qo));
  CUDA(cudaFree(device_kv));
  CUDA(cudaFree(device_output));
  CUDA(cudaFree(device_weights));
  CUDNN(cudnnDestroyAttnDescriptor(attn));
}

static void run_no_projection_case(cudnnHandle_t handle,
                                   cudnnSeqDataDescriptor_t q_desc,
                                   cudnnSeqDataDescriptor_t k_desc,
                                   cudnnSeqDataDescriptor_t v_desc,
                                   cudnnSeqDataDescriptor_t o_desc,
                                   float *device_q, float *device_k,
                                   float *device_v, float *device_residual) {
  cudnnAttnDescriptor_t attn = NULL;
  CUDNN(cudnnCreateAttnDescriptor(&attn));
  CUDNN(cudnnSetAttnDescriptor(
      attn, CUDNN_ATTN_DISABLE_PROJ_BIASES, 1, 0.5, CUDNN_DATA_FLOAT,
      CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, NULL, NULL, FEATURES, FEATURES,
      FEATURES, 0, 0, 0, 0, Q_TIME, KV_TIME, BATCH, 1));

  size_t weight_bytes = SIZE_MAX, workspace_bytes = SIZE_MAX;
  CUDNN(cudnnGetMultiHeadAttnBuffers(handle, attn, &weight_bytes,
                                     &workspace_bytes, NULL));
  if (weight_bytes != 0 || workspace_bytes != 0)
    fail("no-projection buffer query", "expected zero weights/workspace");

  cudnnTensorDescriptor_t weight_desc = NULL;
  CUDNN(cudnnCreateTensorDescriptor(&weight_desc));
  const cudnnMultiHeadAttnWeightKind_t kinds[] = {
      CUDNN_MH_ATTN_Q_WEIGHTS, CUDNN_MH_ATTN_O_BIASES};
  const int nonempty_dims[] = {1, 2, 2}, nonempty_strides[] = {4, 2, 1};
  for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); ++i) {
    CUDNN(cudnnSetTensorNdDescriptor(weight_desc, CUDNN_DATA_FLOAT, 3,
                                    nonempty_dims, nonempty_strides));
    size_t size = SIZE_MAX;
    CUDNN(cudnnGetTensorSizeInBytes(weight_desc, &size));
    if (size != 4 * sizeof(float))
      fail("weight metadata", "descriptor reuse did not restore its size");
    void *address = device_q;
    CUDNN(cudnnGetMultiHeadAttnWeights(handle, attn, kinds[i], 0, NULL,
                                      weight_desc, &address));
    cudnnDataType_t type;
    int rank = -1, dims[] = {-1, -1, -1}, strides[] = {-1, -1, -1};
    CUDNN(cudnnGetTensorNdDescriptor(weight_desc, 3, &type, &rank, dims, strides));
    CUDNN(cudnnGetTensorSizeInBytes(weight_desc, &size));
    if (address || rank != 3 || size || dims[0] || dims[1] || dims[2] ||
        strides[0] || strides[1] || strides[2])
      fail("absent weight query", "expected a null address and zero tensor metadata");
  }
  CUDNN(cudnnDestroyTensorDescriptor(weight_desc));

  float host_output[BATCH * Q_TIME * OUTPUTS];
  float expected[BATCH * Q_TIME * OUTPUTS];
  for (int i = 0; i < BATCH * Q_TIME * OUTPUTS; ++i)
    host_output[i] = kSentinel;
  float *device_output = allocate_device_f32(BATCH * Q_TIME * OUTPUTS);
  copy_to_device(device_output, host_output, BATCH * Q_TIME * OUTPUTS);
  const int host_qo_lengths[BATCH] = {2, 1};
  const int host_kv_lengths[BATCH] = {3, 2};
  int *device_qo = NULL;
  int *device_kv = NULL;
  CUDA(cudaMalloc((void **)&device_qo, sizeof(host_qo_lengths)));
  CUDA(cudaMalloc((void **)&device_kv, sizeof(host_kv_lengths)));
  CUDA(cudaMemcpy(device_qo, host_qo_lengths, sizeof(host_qo_lengths),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_kv, host_kv_lengths, sizeof(host_kv_lengths),
                  cudaMemcpyHostToDevice));
  const int lo[Q_TIME] = {0, 1};
  const int hi[Q_TIME] = {KV_TIME, INT32_MAX};

  CUDNN(cudnnMultiHeadAttnForward(
      handle, attn, -1, lo, hi, device_qo, device_kv, q_desc, device_q,
      device_residual, k_desc, device_k, v_desc, device_v, o_desc,
      device_output, 0, NULL, 0, NULL, 0, NULL));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                  cudaMemcpyDeviceToHost));

  const struct nvk_attn_f32_oracle_params params = {
      .n_heads = 1,
      .q_size = FEATURES,
      .k_size = FEATURES,
      .v_size = FEATURES,
      .q_proj_size = 0,
      .k_proj_size = 0,
      .v_proj_size = 0,
      .o_proj_size = 0,
      .sm_scaler = 0.5f,
      .use_biases = 0};
  const struct nvk_attn_f32_oracle_weights weights = {0};
  float host_q[BATCH * Q_TIME * FEATURES];
  float host_k[BATCH * KV_TIME * FEATURES];
  float host_v[BATCH * KV_TIME * FEATURES];
  float host_residual[BATCH * Q_TIME * OUTPUTS];
  make_inputs(host_q, host_k, host_v, host_residual);
  build_expected(&params, &weights, host_q, host_k, host_v, host_residual,
                 host_qo_lengths, host_kv_lengths, lo, hi, -1, expected);
  if (!compare_case("none/full-sweep", host_output, expected,
                    BATCH * Q_TIME * OUTPUTS))
    exit(EXIT_FAILURE);

  CUDA(cudaFree(device_qo));
  CUDA(cudaFree(device_kv));
  CUDA(cudaFree(device_output));
  CUDNN(cudnnDestroyAttnDescriptor(attn));
}

int main(void) {
  cudnnHandle_t handle = NULL;
  CUDNN(cudnnCreate(&handle));
  const int q_lengths[BATCH] = {2, 1};
  const int kv_lengths[BATCH] = {3, 2};
  cudnnSeqDataDescriptor_t q_desc = NULL, k_desc = NULL, v_desc = NULL,
                           o_desc = NULL;
  create_sequence_descriptor(&q_desc, Q_TIME, FEATURES, q_lengths);
  create_sequence_descriptor(&k_desc, KV_TIME, FEATURES, kv_lengths);
  create_sequence_descriptor(&v_desc, KV_TIME, FEATURES, kv_lengths);
  create_sequence_descriptor(&o_desc, Q_TIME, OUTPUTS, q_lengths);

  float host_q[BATCH * Q_TIME * FEATURES];
  float host_k[BATCH * KV_TIME * FEATURES];
  float host_v[BATCH * KV_TIME * FEATURES];
  float host_residual[BATCH * Q_TIME * OUTPUTS];
  make_inputs(host_q, host_k, host_v, host_residual);
  float *device_q = allocate_device_f32(BATCH * Q_TIME * FEATURES);
  float *device_k = allocate_device_f32(BATCH * KV_TIME * FEATURES);
  float *device_v = allocate_device_f32(BATCH * KV_TIME * FEATURES);
  float *device_residual = allocate_device_f32(BATCH * Q_TIME * OUTPUTS);
  copy_to_device(device_q, host_q, BATCH * Q_TIME * FEATURES);
  copy_to_device(device_k, host_k, BATCH * KV_TIME * FEATURES);
  copy_to_device(device_v, host_v, BATCH * KV_TIME * FEATURES);
  copy_to_device(device_residual, host_residual,
                 BATCH * Q_TIME * OUTPUTS);

  run_projected_case(handle, q_desc, k_desc, v_desc, o_desc, device_q,
                     device_k, device_v, device_residual);
  run_no_projection_case(handle, q_desc, k_desc, v_desc, o_desc, device_q,
                         device_k, device_v, device_residual);

  CUDA(cudaFree(device_q));
  CUDA(cudaFree(device_k));
  CUDA(cudaFree(device_v));
  CUDA(cudaFree(device_residual));
  CUDNN(cudnnDestroySeqDataDescriptor(q_desc));
  CUDNN(cudnnDestroySeqDataDescriptor(k_desc));
  CUDNN(cudnnDestroySeqDataDescriptor(v_desc));
  CUDNN(cudnnDestroySeqDataDescriptor(o_desc));
  CUDNN(cudnnDestroy(handle));
  puts("cuDNN MHA FP32 GPU regression passed");
  return 0;
}
