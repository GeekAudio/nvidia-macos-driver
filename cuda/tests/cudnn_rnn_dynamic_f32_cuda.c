#include <cudnn.h>
#include <cudnn_graph.h>
#include <cuda_runtime_api.h>

#include "cudnn_rnn_tanh_f32_oracle.h"
#include "cudnn_rnn_tanh_f32_test_data.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define CHECK_CUDA(expression)                                                 \
  do {                                                                         \
    cudaError_t check_status = (expression);                                   \
    if (check_status != cudaSuccess) {                                         \
      fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__,         \
              #expression, (int)check_status);                                \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expression)                                               \
  do {                                                                         \
    cudnnStatus_t check_status = (expression);                                \
    if (check_status != CUDNN_STATUS_SUCCESS) {                               \
      char cudnn_detail[768] = {0};                                           \
      cudnnGetLastErrorString(cudnn_detail, sizeof(cudnn_detail));            \
      fprintf(stderr, "%s:%d: %s failed: %d (%s)\n", __FILE__, __LINE__,    \
              #expression, (int)check_status,                                 \
              cudnnGetErrorString(check_status));                              \
      if (cudnn_detail[0])                                                     \
        fprintf(stderr, "cuDNN diagnostic: %s\n", cudnn_detail);             \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static int close_array(const char *name, const float *actual,
                       const float *expected, size_t count, float tolerance) {
  for (size_t index = 0; index < count; ++index) {
    const float difference = fabsf(actual[index] - expected[index]);
    if (difference > tolerance * (1.0f + fabsf(expected[index]))) {
      fprintf(stderr, "%s[%zu] = %.9g, expected %.9g\n", name, index,
              actual[index], expected[index]);
      return 0;
    }
  }
  return 1;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL;
  cudnnDropoutDescriptor_t dropout_desc = NULL;
  cudnnRNNDescriptor_t rnn_desc = NULL;
  cudnnRNNDataDescriptor_t x_desc = NULL;
  cudnnRNNDataDescriptor_t y_desc = NULL;
  cudnnTensorDescriptor_t h_desc = NULL;
  float *device_x = NULL;
  float *device_weight_space = NULL;
  float *device_y = NULL;
  float *device_workspace = NULL;
  float *device_hx = NULL;
  float *device_hy = NULL;
  int32_t *device_lengths = NULL;
  size_t weight_space_size = 0;
  size_t workspace_size = 0;
  size_t reserve_space_size = 0;
  int result = 1;
  const float padding_fill = -7.5f;
  const int32_t full_lengths[NVK_RNN_TANH_FIXTURE_BATCH] = {3, 3};
  const int state_dimensions[3] = {
      1, NVK_RNN_TANH_FIXTURE_BATCH, NVK_RNN_TANH_FIXTURE_HIDDEN};
  const int state_strides[3] = {
      NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN,
      NVK_RNN_TANH_FIXTURE_HIDDEN, 1};
  float host_y[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
               NVK_RNN_TANH_FIXTURE_HIDDEN];
  float host_hy[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  float oracle_y[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
                 NVK_RNN_TANH_FIXTURE_HIDDEN];
  float oracle_hy[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  float y_guard[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
                NVK_RNN_TANH_FIXTURE_HIDDEN];
  const size_t expected_weight_bytes =
      NVK_RNN_TANH_FIXTURE_WEIGHT_ELEMENTS * sizeof(float);
  const size_t expected_workspace_bytes =
      NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN *
      sizeof(float);

  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights, full_lengths,
          nvk_rnn_tanh_fixture_hx, NVK_RNN_TANH_FIXTURE_TIME,
          NVK_RNN_TANH_FIXTURE_BATCH, NVK_RNN_TANH_FIXTURE_INPUT,
          NVK_RNN_TANH_FIXTURE_HIDDEN, 0, padding_fill, oracle_y,
          oracle_hy) != 0)
    goto cleanup;

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnCreateDropoutDescriptor(&dropout_desc));
  CHECK_CUDNN(cudnnSetDropoutDescriptor(dropout_desc, handle, 0.0f, NULL, 0,
                                        0x44594e414d4943ULL));
  CHECK_CUDNN(cudnnCreateRNNDescriptor(&rnn_desc));
  CHECK_CUDNN(cudnnSetRNNDescriptor_v8(
      rnn_desc, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, CUDNN_RNN_TANH,
      CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
      NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, 1,
      dropout_desc, CUDNN_RNN_PADDED_IO_ENABLED));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&y_desc));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      x_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_INPUT, full_lengths, NULL));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      y_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_HIDDEN, full_lengths, (void *)&padding_fill));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&h_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(h_desc, CUDNN_DATA_FLOAT, 3,
                                         state_dimensions, state_strides));
  CHECK_CUDNN(cudnnGetRNNWeightSpaceSize(handle, rnn_desc,
                                          &weight_space_size));
  CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, x_desc, &workspace_size,
      &reserve_space_size));
  if (weight_space_size != expected_weight_bytes ||
      workspace_size != expected_workspace_bytes || reserve_space_size != 0) {
    fputs("dynamic TANH RNN returned unexpected workspace sizes\n", stderr);
    goto cleanup;
  }

  CHECK_CUDA(cudaMalloc((void **)&device_x, sizeof(nvk_rnn_tanh_fixture_x)));
  CHECK_CUDA(cudaMalloc((void **)&device_weight_space, weight_space_size));
  CHECK_CUDA(cudaMalloc((void **)&device_y, sizeof(host_y)));
  CHECK_CUDA(cudaMalloc((void **)&device_workspace, workspace_size));
  CHECK_CUDA(cudaMalloc((void **)&device_hx, sizeof(nvk_rnn_tanh_fixture_hx)));
  CHECK_CUDA(cudaMalloc((void **)&device_hy, sizeof(host_hy)));
  CHECK_CUDA(cudaMalloc((void **)&device_lengths, sizeof(full_lengths)));
  CHECK_CUDA(cudaMemcpy(device_x, nvk_rnn_tanh_fixture_x,
                        sizeof(nvk_rnn_tanh_fixture_x), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_weight_space, nvk_rnn_tanh_fixture_weights,
                        weight_space_size, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_hx, nvk_rnn_tanh_fixture_hx,
                        sizeof(nvk_rnn_tanh_fixture_hx), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_lengths, full_lengths, sizeof(full_lengths),
                        cudaMemcpyHostToDevice));

  for (size_t index = 0; index < sizeof(y_guard) / sizeof(y_guard[0]); ++index)
    y_guard[index] = -99.0f;
  CHECK_CUDA(cudaMemcpy(device_y, y_guard, sizeof(y_guard),
                        cudaMemcpyHostToDevice));
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, NULL, x_desc, device_x,
          y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL, NULL,
          weight_space_size, device_weight_space, workspace_size,
          device_workspace, 0, NULL) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("dynamic TANH forward ran before a matching build\n", stderr);
    goto cleanup;
  }
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y), cudaMemcpyDeviceToHost));
  for (size_t index = 0; index < sizeof(host_y) / sizeof(host_y[0]); ++index) {
    if (host_y[index] != -99.0f) {
      fputs("unbuilt dynamic RNN modified output memory\n", stderr);
      goto cleanup;
    }
  }

  CHECK_CUDNN(cudnnBuildRNNDynamic(handle, rnn_desc, 1));
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, NULL, x_desc, device_x,
          y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL, NULL,
          weight_space_size, device_weight_space, workspace_size,
          device_workspace, 0, NULL) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("dynamic TANH forward accepted a different mini-batch\n", stderr);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnBuildRNNDynamic(handle, rnn_desc,
                                   NVK_RNN_TANH_FIXTURE_BATCH));
  CHECK_CUDNN(cudnnBuildRNNDynamic(handle, rnn_desc,
                                   NVK_RNN_TANH_FIXTURE_BATCH));

  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, device_lengths, x_desc,
          device_x, y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL,
          NULL, weight_space_size, device_weight_space, workspace_size,
          device_workspace, 0, NULL) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("dynamic TANH forward accepted device sequence lengths\n", stderr);
    goto cleanup;
  }
  size_t training_workspace = 0, training_reserve = 0;
  if (cudnnGetRNNTempSpaceSizes(
          handle, rnn_desc, CUDNN_FWD_MODE_TRAINING, x_desc,
          &training_workspace, &training_reserve) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("dynamic TANH sizing accepted unsupported training mode\n", stderr);
    goto cleanup;
  }
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_TRAINING, NULL, x_desc, device_x,
          y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL, NULL,
          weight_space_size, device_weight_space, workspace_size,
          device_workspace, 0, NULL) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("dynamic TANH forward accepted unsupported training mode\n", stderr);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnRNNForward(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, NULL, x_desc, device_x,
      y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL, NULL,
      weight_space_size, device_weight_space, workspace_size, device_workspace,
      0, NULL));
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_hy, device_hy, sizeof(host_hy), cudaMemcpyDeviceToHost));
  if (!close_array("dynamic GPU y vs CPU oracle", host_y, oracle_y,
                   sizeof(host_y) / sizeof(host_y[0]), 2.0e-5f) ||
      !close_array("dynamic GPU hy vs CPU oracle", host_hy, oracle_hy,
                   sizeof(host_hy) / sizeof(host_hy[0]), 2.0e-5f))
    goto cleanup;

  result = 0;
  puts("RNN PERSIST_DYNAMIC TANH FP32 GPU fixture passed");

cleanup:
  if (device_lengths)
    (void)cudaFree(device_lengths);
  if (device_hy)
    (void)cudaFree(device_hy);
  if (device_hx)
    (void)cudaFree(device_hx);
  if (device_workspace)
    (void)cudaFree(device_workspace);
  if (device_y)
    (void)cudaFree(device_y);
  if (device_weight_space)
    (void)cudaFree(device_weight_space);
  if (device_x)
    (void)cudaFree(device_x);
  if (h_desc)
    (void)cudnnDestroyTensorDescriptor(h_desc);
  if (y_desc)
    (void)cudnnDestroyRNNDataDescriptor(y_desc);
  if (x_desc)
    (void)cudnnDestroyRNNDataDescriptor(x_desc);
  if (rnn_desc)
    (void)cudnnDestroyRNNDescriptor(rnn_desc);
  if (dropout_desc)
    (void)cudnnDestroyDropoutDescriptor(dropout_desc);
  if (handle)
    (void)cudnnDestroy(handle);
  if (stream)
    (void)cudaStreamDestroy(stream);
  return result;
}
