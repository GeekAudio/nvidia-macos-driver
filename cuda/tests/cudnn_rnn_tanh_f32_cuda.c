#include <cudnn.h>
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
              #expression, (int)check_status);                                 \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expression)                                               \
  do {                                                                         \
    cudnnStatus_t check_status = (expression);                                \
    if (check_status != CUDNN_STATUS_SUCCESS) {                               \
      fprintf(stderr, "%s:%d: %s failed: %d (%s)\n", __FILE__, __LINE__,    \
              #expression, (int)check_status,                                 \
              cudnnGetErrorString(check_status));                              \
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

static int check_weight_params(cudnnHandle_t handle,
                               cudnnRNNDescriptor_t rnn_desc,
                               size_t weight_space_size,
                               const void *device_weight_space,
                               cudnnTensorDescriptor_t matrix_desc,
                               cudnnTensorDescriptor_t bias_desc) {
  const size_t input_matrix_elements =
      NVK_RNN_TANH_FIXTURE_HIDDEN * NVK_RNN_TANH_FIXTURE_INPUT;
  const size_t recurrent_matrix_elements =
      NVK_RNN_TANH_FIXTURE_HIDDEN * NVK_RNN_TANH_FIXTURE_HIDDEN;
  const size_t bias_element_offset =
      input_matrix_elements + recurrent_matrix_elements;
  for (int32_t linear_id = 0; linear_id < 2; ++linear_id) {
    void *matrix = NULL;
    void *bias = NULL;
    CHECK_CUDNN(cudnnGetRNNWeightParams(
        handle, rnn_desc, 0, weight_space_size, device_weight_space,
        linear_id, matrix_desc, &matrix, bias_desc, &bias));
    const size_t matrix_offset =
        linear_id == 0 ? 0 : input_matrix_elements;
    const size_t bias_offset =
        bias_element_offset + (size_t)linear_id * NVK_RNN_TANH_FIXTURE_HIDDEN;
    if ((uintptr_t)matrix != (uintptr_t)device_weight_space +
                                 matrix_offset * sizeof(float) ||
        (uintptr_t)bias != (uintptr_t)device_weight_space +
                               bias_offset * sizeof(float)) {
      fprintf(stderr, "vanilla TANH linear ID %d returned wrong weight offsets\n",
              (int)linear_id);
      return 0;
    }
    cudnnDataType_t type = (cudnnDataType_t)-1;
    int rank = 0;
    int dimensions[5] = {0};
    int strides[5] = {0};
    CHECK_CUDNN(cudnnGetTensorNdDescriptor(matrix_desc, 5, &type, &rank,
                                            dimensions, strides));
    if (type != CUDNN_DATA_FLOAT || rank != 3 || dimensions[0] != 1 ||
        dimensions[1] != NVK_RNN_TANH_FIXTURE_HIDDEN ||
        dimensions[2] != (linear_id == 0 ? NVK_RNN_TANH_FIXTURE_INPUT
                                         : NVK_RNN_TANH_FIXTURE_HIDDEN)) {
      fputs("vanilla TANH matrix descriptor has an unexpected shape\n", stderr);
      return 0;
    }
    CHECK_CUDNN(cudnnGetTensorNdDescriptor(bias_desc, 5, &type, &rank,
                                            dimensions, strides));
    if (type != CUDNN_DATA_FLOAT || rank != 3 || dimensions[0] != 1 ||
        dimensions[1] != 1 ||
        dimensions[2] != NVK_RNN_TANH_FIXTURE_HIDDEN) {
      fputs("vanilla TANH bias descriptor has an unexpected shape\n", stderr);
      return 0;
    }
  }
  return 1;

cleanup:
  return 0;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL;
  cudnnDropoutDescriptor_t dropout_desc = NULL;
  cudnnRNNDescriptor_t rnn_desc = NULL;
  cudnnRNNDataDescriptor_t x_desc = NULL;
  cudnnRNNDataDescriptor_t y_desc = NULL;
  cudnnTensorDescriptor_t h_desc = NULL;
  cudnnTensorDescriptor_t matrix_desc = NULL;
  cudnnTensorDescriptor_t bias_desc = NULL;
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
  const int state_dimensions[3] = {
      1, NVK_RNN_TANH_FIXTURE_BATCH, NVK_RNN_TANH_FIXTURE_HIDDEN};
  const int state_strides[3] = {
      NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN,
      NVK_RNN_TANH_FIXTURE_HIDDEN, 1};
  float host_y[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
               NVK_RNN_TANH_FIXTURE_HIDDEN];
  float host_hy[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  float host_oracle_y[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
                      NVK_RNN_TANH_FIXTURE_HIDDEN];
  float host_oracle_hy[NVK_RNN_TANH_FIXTURE_BATCH *
                       NVK_RNN_TANH_FIXTURE_HIDDEN];
  float y_guard[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
                NVK_RNN_TANH_FIXTURE_HIDDEN];
  const size_t expected_weight_bytes =
      NVK_RNN_TANH_FIXTURE_WEIGHT_ELEMENTS * sizeof(float);
  const size_t expected_workspace_bytes =
      NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN * sizeof(float);

  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          nvk_rnn_tanh_fixture_lengths, nvk_rnn_tanh_fixture_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0,
          padding_fill, host_oracle_y, host_oracle_hy) != 0 ||
      !close_array("CPU oracle y", host_oracle_y,
                   nvk_rnn_tanh_fixture_expected_y,
                   sizeof(host_oracle_y) / sizeof(host_oracle_y[0]), 2.0e-6f) ||
      !close_array("CPU oracle hy", host_oracle_hy,
                   nvk_rnn_tanh_fixture_expected_hy,
                   sizeof(host_oracle_hy) / sizeof(host_oracle_hy[0]), 2.0e-6f))
    goto cleanup;

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnCreateDropoutDescriptor(&dropout_desc));
  CHECK_CUDNN(cudnnSetDropoutDescriptor(dropout_desc, handle, 0.0f, NULL, 0,
                                        0x54414e48ULL));
  CHECK_CUDNN(cudnnCreateRNNDescriptor(&rnn_desc));
  CHECK_CUDNN(cudnnSetRNNDescriptor_v8(
      rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_TANH,
      CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
      NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, 1,
      dropout_desc, CUDNN_RNN_PADDED_IO_ENABLED));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&y_desc));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      x_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_INPUT, nvk_rnn_tanh_fixture_lengths, NULL));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      y_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_HIDDEN, nvk_rnn_tanh_fixture_lengths,
      (void *)&padding_fill));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&h_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&matrix_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(h_desc, CUDNN_DATA_FLOAT, 3,
                                         state_dimensions, state_strides));
  CHECK_CUDNN(cudnnGetRNNWeightSpaceSize(handle, rnn_desc,
                                          &weight_space_size));
  if (weight_space_size != expected_weight_bytes) {
    fprintf(stderr, "weight-space size %zu, expected %zu\n", weight_space_size,
            expected_weight_bytes);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, x_desc, &workspace_size,
      &reserve_space_size));
  if (workspace_size != expected_workspace_bytes || reserve_space_size != 0) {
    fprintf(stderr, "workspace/reserve sizes %zu/%zu, expected %zu/0\n",
            workspace_size, reserve_space_size, expected_workspace_bytes);
    goto cleanup;
  }

  CHECK_CUDA(cudaMalloc((void **)&device_x, sizeof(nvk_rnn_tanh_fixture_x)));
  CHECK_CUDA(cudaMalloc((void **)&device_weight_space, weight_space_size));
  CHECK_CUDA(cudaMalloc((void **)&device_y, sizeof(host_y)));
  CHECK_CUDA(cudaMalloc((void **)&device_workspace, workspace_size));
  CHECK_CUDA(cudaMalloc((void **)&device_hx, sizeof(nvk_rnn_tanh_fixture_hx)));
  CHECK_CUDA(cudaMalloc((void **)&device_hy, sizeof(host_hy)));
  CHECK_CUDA(cudaMalloc((void **)&device_lengths,
                        sizeof(nvk_rnn_tanh_fixture_lengths)));
  CHECK_CUDA(cudaMemcpy(device_x, nvk_rnn_tanh_fixture_x,
                        sizeof(nvk_rnn_tanh_fixture_x), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_weight_space, nvk_rnn_tanh_fixture_weights,
                        weight_space_size, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_hx, nvk_rnn_tanh_fixture_hx,
                        sizeof(nvk_rnn_tanh_fixture_hx), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_lengths, nvk_rnn_tanh_fixture_lengths,
                        sizeof(nvk_rnn_tanh_fixture_lengths),
                        cudaMemcpyHostToDevice));
  if (!check_weight_params(handle, rnn_desc, weight_space_size,
                           device_weight_space, matrix_desc, bias_desc))
    goto cleanup;

  for (size_t index = 0; index < sizeof(y_guard) / sizeof(y_guard[0]); ++index)
    y_guard[index] = -99.0f;
  CHECK_CUDA(cudaMemcpy(device_y, y_guard, sizeof(y_guard),
                        cudaMemcpyHostToDevice));
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, device_lengths,
          x_desc, device_x, y_desc, device_y, h_desc, device_hx, device_hy,
          NULL, NULL, NULL, weight_space_size, device_weight_space,
          workspace_size - sizeof(float), device_workspace, 0, NULL) !=
      CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT) {
    fputs("vanilla TANH forward accepted undersized workspace\n", stderr);
    goto cleanup;
  }
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_TRAINING, device_lengths,
          x_desc, device_x, y_desc, device_y, h_desc, device_hx, device_hy,
          NULL, NULL, NULL, weight_space_size, device_weight_space,
          workspace_size, device_workspace, 0, NULL) !=
      CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT) {
    fputs("vanilla TANH training accepted inference-only workspace and reserve\n",
          stderr);
    goto cleanup;
  }
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y), cudaMemcpyDeviceToHost));
  for (size_t index = 0; index < sizeof(host_y) / sizeof(host_y[0]); ++index) {
    if (host_y[index] != -99.0f) {
      fputs("rejected vanilla TANH call modified output memory\n", stderr);
      goto cleanup;
    }
  }
  CHECK_CUDNN(cudnnRNNForward(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, device_lengths, x_desc,
      device_x, y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL,
      NULL, weight_space_size, device_weight_space, workspace_size,
      device_workspace, 0, NULL));
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_hy, device_hy, sizeof(host_hy), cudaMemcpyDeviceToHost));
  if (!close_array("GPU y vs fixed", host_y, nvk_rnn_tanh_fixture_expected_y,
                   sizeof(host_y) / sizeof(host_y[0]), 2.0e-5f) ||
      !close_array("GPU hy vs fixed", host_hy,
                   nvk_rnn_tanh_fixture_expected_hy,
                   sizeof(host_hy) / sizeof(host_hy[0]), 2.0e-5f) ||
      !close_array("GPU y vs CPU oracle", host_y, host_oracle_y,
                   sizeof(host_y) / sizeof(host_y[0]), 2.0e-5f) ||
      !close_array("GPU hy vs CPU oracle", host_hy, host_oracle_hy,
                   sizeof(host_hy) / sizeof(host_hy[0]), 2.0e-5f))
    goto cleanup;

  const int32_t zero_length_sequences[NVK_RNN_TANH_FIXTURE_BATCH] = {3, 0};
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      x_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_INPUT, zero_length_sequences, NULL));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      y_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_HIDDEN, zero_length_sequences,
      (void *)&padding_fill));
  CHECK_CUDA(cudaMemcpy(device_lengths, zero_length_sequences,
                        sizeof(zero_length_sequences), cudaMemcpyHostToDevice));
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          zero_length_sequences, nvk_rnn_tanh_fixture_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0,
          padding_fill, host_oracle_y, host_oracle_hy) != 0)
    goto cleanup;
  CHECK_CUDNN(cudnnRNNForward(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, device_lengths, x_desc,
      device_x, y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL,
      NULL, weight_space_size, device_weight_space, workspace_size,
      device_workspace, 0, NULL));
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_hy, device_hy, sizeof(host_hy), cudaMemcpyDeviceToHost));
  if (!close_array("zero-length GPU y", host_y, host_oracle_y,
                   sizeof(host_y) / sizeof(host_y[0]), 2.0e-5f) ||
      !close_array("zero-length GPU hy", host_hy, host_oracle_hy,
                   sizeof(host_hy) / sizeof(host_hy[0]), 2.0e-5f) ||
      host_hy[2] != nvk_rnn_tanh_fixture_hx[2] ||
      host_hy[3] != nvk_rnn_tanh_fixture_hx[3]) {
    fputs("zero-length sequence did not preserve its initial hidden state\n",
          stderr);
    goto cleanup;
  }

  const int32_t full_length_sequences[NVK_RNN_TANH_FIXTURE_BATCH] = {3, 3};
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      x_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_INPUT, full_length_sequences, NULL));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      y_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
      NVK_RNN_TANH_FIXTURE_HIDDEN, full_length_sequences,
      (void *)&padding_fill));
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights, NULL,
          nvk_rnn_tanh_fixture_hx, NVK_RNN_TANH_FIXTURE_TIME,
          NVK_RNN_TANH_FIXTURE_BATCH, NVK_RNN_TANH_FIXTURE_INPUT,
          NVK_RNN_TANH_FIXTURE_HIDDEN, 0, padding_fill, host_oracle_y,
          host_oracle_hy) != 0)
    goto cleanup;
  CHECK_CUDNN(cudnnRNNForward(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, NULL, x_desc, device_x,
      y_desc, device_y, h_desc, device_hx, device_hy, NULL, NULL, NULL,
      weight_space_size, device_weight_space, workspace_size,
      device_workspace, 0, NULL));
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_hy, device_hy, sizeof(host_hy), cudaMemcpyDeviceToHost));
  if (!close_array("NULL-length GPU y", host_y, host_oracle_y,
                   sizeof(host_y) / sizeof(host_y[0]), 2.0e-5f) ||
      !close_array("NULL-length GPU hy", host_hy, host_oracle_hy,
                   sizeof(host_hy) / sizeof(host_hy[0]), 2.0e-5f))
    goto cleanup;
  result = 0;
  puts("RNN vanilla TANH FP32 GPU fixture passed");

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
  if (bias_desc)
    (void)cudnnDestroyTensorDescriptor(bias_desc);
  if (matrix_desc)
    (void)cudnnDestroyTensorDescriptor(matrix_desc);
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
