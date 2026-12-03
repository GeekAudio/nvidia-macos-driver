#include "cudnn.h"
#include "cudnn_rnn_lstm_f32_oracle.h"
#include "cudnn_rnn_lstm_f32_test_data.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK_CUDA(expression)                                                 \
  do {                                                                         \
    cudaError_t check_status = (expression);                                   \
    if (check_status != cudaSuccess) {                                         \
      fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__,          \
              #expression, (int)check_status);                                 \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expression)                                               \
  do {                                                                         \
    cudnnStatus_t check_status = (expression);                                \
    if (check_status != CUDNN_STATUS_SUCCESS) {                               \
      fprintf(stderr, "%s:%d: %s failed: %d (%s)\n", __FILE__, __LINE__,     \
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
      fprintf(stderr, "%s[%zu]=%.9g expected %.9g\n", name, index,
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
      4u * NVK_RNN_FIXTURE_HIDDEN * NVK_RNN_FIXTURE_INPUT;
  const size_t recurrent_matrix_elements =
      4u * NVK_RNN_FIXTURE_HIDDEN * NVK_RNN_FIXTURE_HIDDEN;
  const size_t bias_element_offset =
      input_matrix_elements + recurrent_matrix_elements;
  for (int32_t linear_id = 0; linear_id < 8; ++linear_id) {
    void *matrix = NULL;
    void *bias = NULL;
    cudnnStatus_t status = cudnnGetRNNWeightParams(
        handle, rnn_desc, 0, weight_space_size, device_weight_space,
        linear_id, matrix_desc, &matrix, bias_desc, &bias);
    if (status != CUDNN_STATUS_SUCCESS) {
      fprintf(stderr, "cudnnGetRNNWeightParams(%d) failed: %d\n",
              (int)linear_id, (int)status);
      return 0;
    }
    const size_t gate = (size_t)linear_id % 4u;
    const size_t matrix_offset =
        linear_id < 4
            ? (size_t)linear_id * NVK_RNN_FIXTURE_HIDDEN *
                  NVK_RNN_FIXTURE_INPUT
            : input_matrix_elements + gate * NVK_RNN_FIXTURE_HIDDEN *
                                          NVK_RNN_FIXTURE_HIDDEN;
    const size_t bias_offset =
        bias_element_offset +
        (linear_id < 4
             ? gate * NVK_RNN_FIXTURE_HIDDEN
             : 4u * NVK_RNN_FIXTURE_HIDDEN +
                   gate * NVK_RNN_FIXTURE_HIDDEN);
    if ((uintptr_t)matrix !=
            (uintptr_t)device_weight_space + matrix_offset * sizeof(float) ||
        (uintptr_t)bias !=
            (uintptr_t)device_weight_space + bias_offset * sizeof(float)) {
      fprintf(stderr, "linear layer %d returned a wrong packed-weight offset\n",
              (int)linear_id);
      return 0;
    }
    cudnnDataType_t type = (cudnnDataType_t)-1;
    int rank = 0;
    int dimensions[5] = {0};
    int strides[5] = {0};
    if (cudnnGetTensorNdDescriptor(matrix_desc, 5, &type, &rank, dimensions,
                                   strides) != CUDNN_STATUS_SUCCESS ||
        type != CUDNN_DATA_FLOAT || rank != 3 || dimensions[0] != 1 ||
        dimensions[1] != NVK_RNN_FIXTURE_HIDDEN ||
        dimensions[2] != (linear_id < 4 ? NVK_RNN_FIXTURE_INPUT
                                        : NVK_RNN_FIXTURE_HIDDEN)) {
      fputs("matrix weight descriptor has unexpected shape\n", stderr);
      return 0;
    }
    if (cudnnGetTensorNdDescriptor(bias_desc, 5, &type, &rank, dimensions,
                                   strides) != CUDNN_STATUS_SUCCESS ||
        type != CUDNN_DATA_FLOAT || rank != 3 || dimensions[0] != 1 ||
        dimensions[1] != 1 || dimensions[2] != NVK_RNN_FIXTURE_HIDDEN) {
      fputs("bias weight descriptor has unexpected shape\n", stderr);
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
  cudnnRNNDataDescriptor_t packed_desc = NULL;
  cudnnTensorDescriptor_t h_desc = NULL;
  cudnnTensorDescriptor_t c_desc = NULL;
  cudnnTensorDescriptor_t matrix_desc = NULL;
  cudnnTensorDescriptor_t bias_desc = NULL;
  float *device_x = NULL;
  float *device_weight_space = NULL;
  float *device_y = NULL;
  float *device_workspace = NULL;
  float *device_hx = NULL;
  float *device_cx = NULL;
  float *device_hy = NULL;
  float *device_cy = NULL;
  int32_t *device_lengths = NULL;
  size_t weight_space_size = 0;
  size_t workspace_size = 0;
  size_t reserve_space_size = 0;
  int result = 1;
  const float padding_fill = -7.5f;
  const int state_dimensions[3] = {1, NVK_RNN_FIXTURE_BATCH,
                                   NVK_RNN_FIXTURE_HIDDEN};
  const int state_strides[3] = {
      NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN,
      NVK_RNN_FIXTURE_HIDDEN, 1};
  float host_weight_space[NVK_RNN_FIXTURE_WEIGHT_ELEMENTS];
  float host_y[NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH *
               NVK_RNN_FIXTURE_HIDDEN];
  float host_hy[NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN];
  float host_cy[NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN];
  float host_oracle_y[NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH *
                      NVK_RNN_FIXTURE_HIDDEN];
  float host_oracle_hy[NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN];
  float host_oracle_cy[NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN];
  float y_guard[NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH *
                NVK_RNN_FIXTURE_HIDDEN];
  nvk_rnn_fixture_make_weights(host_weight_space);

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnCreateDropoutDescriptor(&dropout_desc));
  CHECK_CUDNN(cudnnSetDropoutDescriptor(dropout_desc, handle, 0.0f, NULL, 0,
                                        7));
  CHECK_CUDNN(cudnnCreateRNNDescriptor(&rnn_desc));
  CHECK_CUDNN(cudnnSetRNNDescriptor_v8(
      rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
      CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
      NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN,
      NVK_RNN_FIXTURE_HIDDEN, 1, dropout_desc,
      CUDNN_RNN_PADDED_IO_ENABLED));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&y_desc));
  CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&packed_desc));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      x_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
      nvk_rnn_fixture_lengths, NULL));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      y_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_HIDDEN,
      nvk_rnn_fixture_lengths, (void *)&padding_fill));
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      packed_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED,
      NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
      nvk_rnn_fixture_lengths, NULL));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&h_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&c_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&matrix_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(h_desc, CUDNN_DATA_FLOAT, 3,
                                         state_dimensions, state_strides));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(c_desc, CUDNN_DATA_FLOAT, 3,
                                         state_dimensions, state_strides));
  CHECK_CUDNN(cudnnGetRNNWeightSpaceSize(handle, rnn_desc,
                                          &weight_space_size));
  if (weight_space_size != sizeof(host_weight_space[0]) *
                               NVK_RNN_FIXTURE_WEIGHT_ELEMENTS) {
    fprintf(stderr, "weight space size=%zu unexpected\n", weight_space_size);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, x_desc, &workspace_size,
      &reserve_space_size));
  if (workspace_size != sizeof(float) * NVK_RNN_FIXTURE_BATCH *
                            NVK_RNN_FIXTURE_HIDDEN ||
      reserve_space_size != 0) {
    fprintf(stderr, "workspace/reserve sizes=%zu/%zu unexpected\n",
            workspace_size, reserve_space_size);
    goto cleanup;
  }

  CHECK_CUDA(cudaMalloc((void **)&device_x, sizeof(nvk_rnn_fixture_x)));
  CHECK_CUDA(cudaMalloc((void **)&device_weight_space, weight_space_size));
  CHECK_CUDA(cudaMalloc((void **)&device_y, sizeof(host_y)));
  CHECK_CUDA(cudaMalloc((void **)&device_workspace, workspace_size));
  CHECK_CUDA(cudaMalloc((void **)&device_hx, sizeof(nvk_rnn_fixture_hx)));
  CHECK_CUDA(cudaMalloc((void **)&device_cx, sizeof(nvk_rnn_fixture_cx)));
  CHECK_CUDA(cudaMalloc((void **)&device_hy, sizeof(host_hy)));
  CHECK_CUDA(cudaMalloc((void **)&device_cy, sizeof(host_cy)));
  CHECK_CUDA(cudaMalloc((void **)&device_lengths,
                        sizeof(nvk_rnn_fixture_lengths)));
  CHECK_CUDA(cudaMemcpy(device_x, nvk_rnn_fixture_x,
                        sizeof(nvk_rnn_fixture_x), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_weight_space, host_weight_space,
                        weight_space_size, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_hx, nvk_rnn_fixture_hx,
                        sizeof(nvk_rnn_fixture_hx), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_cx, nvk_rnn_fixture_cx,
                        sizeof(nvk_rnn_fixture_cx), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_lengths, nvk_rnn_fixture_lengths,
                        sizeof(nvk_rnn_fixture_lengths),
                        cudaMemcpyHostToDevice));

  if (!check_weight_params(handle, rnn_desc, weight_space_size,
                           device_weight_space, matrix_desc, bias_desc))
    goto cleanup;

  for (size_t index = 0; index < sizeof(y_guard) / sizeof(y_guard[0]);
       ++index)
    y_guard[index] = -99.0f;
  CHECK_CUDA(cudaMemcpy(device_y, y_guard, sizeof(y_guard),
                        cudaMemcpyHostToDevice));
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, device_lengths,
          x_desc, device_x, y_desc, device_y, h_desc, device_hx, device_hy,
          c_desc, device_cx, device_cy, weight_space_size,
          device_weight_space, workspace_size - sizeof(float),
          device_workspace, 0, NULL) != CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT) {
    fputs("forward accepted undersized workspace\n", stderr);
    goto cleanup;
  }
  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_TRAINING, device_lengths, x_desc,
          device_x, y_desc, device_y, h_desc, device_hx, device_hy, c_desc,
          device_cx, device_cy, weight_space_size, device_weight_space,
          workspace_size, device_workspace, 0, NULL) !=
      CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT) {
    fputs("training forward accepted missing training workspace and reserve\n", stderr);
    goto cleanup;
  }
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y),
                        cudaMemcpyDeviceToHost));
  for (size_t index = 0; index < sizeof(host_y) / sizeof(host_y[0]); ++index) {
    if (host_y[index] != -99.0f) {
      fputs("rejected RNN calls modified output memory\n", stderr);
      goto cleanup;
    }
  }

  if (cudnnGetRNNTempSpaceSizes(handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE,
                                packed_desc, &workspace_size,
                                &reserve_space_size) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("workspace query accepted packed sequence layout\n", stderr);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetRNNDataDescriptor(
      packed_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED,
      NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
      nvk_rnn_fixture_lengths, NULL));
  if (cudnnGetRNNTempSpaceSizes(handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE,
                                packed_desc, &workspace_size,
                                &reserve_space_size) != CUDNN_STATUS_NOT_SUPPORTED) {
    fputs("workspace query accepted batch-major layout\n", stderr);
    goto cleanup;
  }
  size_t rejected_weight_space_size = 123;
  CHECK_CUDNN(cudnnSetRNNDescriptor_v8(
      rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
      CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
      NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN,
      NVK_RNN_FIXTURE_HIDDEN, 1, dropout_desc,
      CUDNN_RNN_PADDED_IO_DISABLED));
  if (cudnnGetRNNWeightSpaceSize(handle, rnn_desc,
                                 &rejected_weight_space_size) !=
          CUDNN_STATUS_NOT_SUPPORTED ||
      rejected_weight_space_size != 123) {
    fputs("weight query accepted disabled padded I/O\n", stderr);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetRNNDescriptor_v8(
      rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
      CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
      NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN,
      NVK_RNN_FIXTURE_HIDDEN, 1, dropout_desc,
      CUDNN_RNN_PADDED_IO_ENABLED));
  CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, x_desc, &workspace_size,
      &reserve_space_size));

  CHECK_CUDNN(cudnnRNNForward(
      handle, rnn_desc, CUDNN_FWD_MODE_INFERENCE, device_lengths, x_desc,
      device_x, y_desc, device_y, h_desc, device_hx, device_hy, c_desc,
      device_cx, device_cy, weight_space_size, device_weight_space,
      workspace_size, device_workspace, 0, NULL));
  CHECK_CUDA(cudaMemcpy(host_y, device_y, sizeof(host_y),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_hy, device_hy, sizeof(host_hy),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_cy, device_cy, sizeof(host_cy),
                        cudaMemcpyDeviceToHost));
  if (nvk_cudnn_rnn_lstm_f32_cpu_oracle(
          nvk_rnn_fixture_x, host_weight_space, nvk_rnn_fixture_lengths,
          nvk_rnn_fixture_hx, nvk_rnn_fixture_cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 0, padding_fill, host_oracle_y,
          host_oracle_hy, host_oracle_cy) != 0) {
    fputs("CPU oracle rejected the GPU fixture\n", stderr);
    goto cleanup;
  }
  if (!close_array("RNN y", host_y, host_oracle_y,
                   sizeof(host_y) / sizeof(host_y[0]), 4.0e-5f) ||
      !close_array("RNN hy", host_hy, host_oracle_hy,
                   sizeof(host_hy) / sizeof(host_hy[0]), 4.0e-5f) ||
      !close_array("RNN cy", host_cy, host_oracle_cy,
                   sizeof(host_cy) / sizeof(host_cy[0]), 4.0e-5f))
    goto cleanup;
  result = 0;
  puts("cuDNN RNN LSTM FP32 GPU fixture passed");

cleanup:
  if (device_lengths)
    (void)cudaFree(device_lengths);
  if (device_cy)
    (void)cudaFree(device_cy);
  if (device_hy)
    (void)cudaFree(device_hy);
  if (device_cx)
    (void)cudaFree(device_cx);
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
  if (c_desc)
    (void)cudnnDestroyTensorDescriptor(c_desc);
  if (h_desc)
    (void)cudnnDestroyTensorDescriptor(h_desc);
  if (packed_desc)
    (void)cudnnDestroyRNNDataDescriptor(packed_desc);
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
