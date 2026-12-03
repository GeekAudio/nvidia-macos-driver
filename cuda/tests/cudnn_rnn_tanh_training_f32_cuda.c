#include <cudnn.h>
#include <cuda_runtime_api.h>

#include "cudnn_rnn_tanh_f32_oracle.h"
#include "cudnn_rnn_tanh_f32_test_data.h"
#include "../kernels/cudnn/rnn_tanh_training_f32_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK_CUDA(expression)                                                \
  do {                                                                        \
    cudaError_t check_status = (expression);                                  \
    if (check_status != cudaSuccess) {                                        \
      fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__,       \
              #expression, (int)check_status);                               \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

#define CHECK_CUDNN(expression)                                              \
  do {                                                                        \
    cudnnStatus_t check_status = (expression);                               \
    if (check_status != CUDNN_STATUS_SUCCESS) {                               \
      fprintf(stderr, "%s:%d: %s failed: %d (%s)\n", __FILE__, __LINE__,  \
              #expression, (int)check_status,                                \
              cudnnGetErrorString(check_status));                             \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

static int close_array(const char *name, const float *actual,
                       const float *expected, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    const float tolerance = 3.0e-5f * (1.0f + fabsf(expected[index]));
    if (!isfinite(actual[index]) || fabsf(actual[index] - expected[index]) >
                                         tolerance) {
      fprintf(stderr, "%s[%zu] = %.9g, expected %.9g\n", name, index,
              actual[index], expected[index]);
      return 0;
    }
  }
  return 1;
}

static int run_training_case(
    cudnnHandle_t handle, cudaStream_t stream,
    cudnnRNNDescriptor_t rnn_desc,
    cudnnRNNDataDescriptor_t x_desc, cudnnRNNDataDescriptor_t y_desc,
    cudnnTensorDescriptor_t h_desc, const int32_t *sequence_lengths,
    const int32_t *device_sequence_lengths, const float *host_x,
    const float *host_hx, const float *host_weights, const float *host_dy,
    const float *host_dhy, float *device_x, float *device_hx,
    float *device_weights, float *device_y, float *device_hy,
    float *device_dy, float *device_dhy, float *device_dx, float *device_dhx,
    float *device_dweights, void *device_workspace, size_t workspace_size,
    void *device_reserve, size_t reserve_size, size_t weight_space_size,
    size_t state_bytes, size_t output_bytes, size_t input_bytes,
    float padding_fill) {
  const int32_t full_lengths[NVK_RNN_TANH_FIXTURE_BATCH] = {
      NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_TIME};
  const int32_t *descriptor_lengths =
      sequence_lengths ? sequence_lengths : full_lengths;
  float host_y[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
               NVK_RNN_TANH_FIXTURE_HIDDEN];
  float host_hy[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  float oracle_y[sizeof(host_y) / sizeof(host_y[0])];
  float oracle_hy[sizeof(host_hy) / sizeof(host_hy[0])];
  float oracle_dx[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
                  NVK_RNN_TANH_FIXTURE_INPUT];
  float oracle_dhx[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  float oracle_dweights[NVK_RNN_TANH_FIXTURE_WEIGHT_ELEMENTS];
  float actual_dx[sizeof(oracle_dx) / sizeof(oracle_dx[0])];
  float actual_dhx[sizeof(oracle_dhx) / sizeof(oracle_dhx[0])];
  float actual_dweights[sizeof(oracle_dweights) / sizeof(oracle_dweights[0])];
  float seed[sizeof(oracle_dweights) / sizeof(oracle_dweights[0])];
  float add_expected[sizeof(oracle_dweights) / sizeof(oracle_dweights[0])];
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          host_x, host_weights, sequence_lengths, host_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0,
          padding_fill, oracle_y, oracle_hy) != 0 ||
      nvk_cudnn_rnn_tanh_f32_training_cpu_oracle(
          host_x, host_weights, sequence_lengths, host_hx, host_dy, host_dhy,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0,
          padding_fill, oracle_dx, oracle_dhx, oracle_dweights) != 0)
    return 0;
  if (cudnnSetRNNDataDescriptor(
          x_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, descriptor_lengths, NULL) !=
          CUDNN_STATUS_SUCCESS ||
      cudnnSetRNNDataDescriptor(
          y_desc, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_HIDDEN, descriptor_lengths, &padding_fill) !=
          CUDNN_STATUS_SUCCESS)
    return 0;
  if (cudaMemcpy(device_x, host_x, input_bytes, cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(device_hx, host_hx, state_bytes, cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(device_weights, host_weights, weight_space_size,
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(device_dy, host_dy, output_bytes, cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(device_dhy, host_dhy, state_bytes, cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      (device_sequence_lengths &&
       cudaMemcpy((void *)device_sequence_lengths, descriptor_lengths,
                  NVK_RNN_TANH_FIXTURE_BATCH * sizeof(int32_t),
                  cudaMemcpyHostToDevice) != cudaSuccess))
    return 0;

  if (cudnnRNNForward(
          handle, rnn_desc, CUDNN_FWD_MODE_TRAINING,
          device_sequence_lengths, x_desc, device_x, y_desc, device_y, h_desc,
          device_hx, device_hy, NULL, NULL, NULL, weight_space_size,
          device_weights, workspace_size, device_workspace, reserve_size,
          device_reserve) != CUDNN_STATUS_SUCCESS ||
      cudnnRNNBackwardData_v8(
          handle, rnn_desc, device_sequence_lengths, y_desc, device_y,
          device_dy, x_desc, device_dx, h_desc, device_hx, device_dhy,
          device_dhx, NULL, NULL, NULL, NULL, weight_space_size, device_weights,
          workspace_size, device_workspace, reserve_size, device_reserve) !=
          CUDNN_STATUS_SUCCESS)
    return 0;

  for (size_t index = 0; index < sizeof(seed) / sizeof(seed[0]); ++index)
    seed[index] = 0.025f * (float)(index + 1u);
  if (cudaMemcpy(device_dweights, seed, sizeof(seed), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudnnRNNBackwardWeights_v8(
          handle, rnn_desc, CUDNN_WGRAD_MODE_ADD, device_sequence_lengths,
          x_desc, device_x, h_desc, device_hx, y_desc, device_y,
          weight_space_size, device_dweights, workspace_size, device_workspace,
          reserve_size, device_reserve) != CUDNN_STATUS_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return 0;
  for (size_t index = 0; index < sizeof(seed) / sizeof(seed[0]); ++index)
    add_expected[index] = seed[index] + oracle_dweights[index];
  if (cudaMemcpy(actual_dweights, device_dweights, sizeof(actual_dweights),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      !close_array("dWeight ADD", actual_dweights, add_expected,
                   sizeof(actual_dweights) / sizeof(actual_dweights[0])))
    return 0;
  if (cudnnRNNBackwardWeights_v8(
          handle, rnn_desc, CUDNN_WGRAD_MODE_SET, device_sequence_lengths,
          x_desc, device_x, h_desc, device_hx, y_desc, device_y,
          weight_space_size, device_dweights, workspace_size, device_workspace,
          reserve_size, device_reserve) != CUDNN_STATUS_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return 0;
  if (cudaMemcpy(host_y, device_y, output_bytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      cudaMemcpy(host_hy, device_hy, state_bytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      cudaMemcpy(actual_dx, device_dx, input_bytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      cudaMemcpy(actual_dhx, device_dhx, state_bytes,
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(actual_dweights, device_dweights, sizeof(actual_dweights),
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return 0;
  return close_array("y", host_y, oracle_y,
                     sizeof(host_y) / sizeof(host_y[0])) &&
         close_array("hy", host_hy, oracle_hy,
                     sizeof(host_hy) / sizeof(host_hy[0])) &&
         close_array("dX", actual_dx, oracle_dx,
                     sizeof(actual_dx) / sizeof(actual_dx[0])) &&
         close_array("dhx", actual_dhx, oracle_dhx,
                     sizeof(actual_dhx) / sizeof(actual_dhx[0])) &&
         close_array("dWeight SET", actual_dweights, oracle_dweights,
                     sizeof(actual_dweights) / sizeof(actual_dweights[0]));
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
  float *device_hx = NULL;
  float *device_weights = NULL;
  float *device_y = NULL;
  float *device_hy = NULL;
  float *device_dy = NULL;
  float *device_dhy = NULL;
  float *device_dx = NULL;
  float *device_dhx = NULL;
  float *device_dweights = NULL;
  int32_t *device_lengths = NULL;
  void *device_workspace = NULL;
  void *device_reserve = NULL;
  const float padding_fill = -7.5f;
  const int state_dimensions[3] = {
      1, NVK_RNN_TANH_FIXTURE_BATCH, NVK_RNN_TANH_FIXTURE_HIDDEN};
  const int state_strides[3] = {
      NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN,
      NVK_RNN_TANH_FIXTURE_HIDDEN, 1};
  const size_t input_bytes = sizeof(nvk_rnn_tanh_fixture_x);
  const size_t output_bytes = sizeof(nvk_rnn_tanh_fixture_expected_y);
  const size_t state_bytes = sizeof(nvk_rnn_tanh_fixture_hx);
  size_t weight_space_size = 0;
  size_t workspace_size = 0;
  size_t reserve_size = 0;
  int result = 1;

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
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(h_desc, CUDNN_DATA_FLOAT, 3,
                                         state_dimensions, state_strides));
  CHECK_CUDNN(cudnnGetRNNWeightSpaceSize(handle, rnn_desc,
                                          &weight_space_size));
  CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
      handle, rnn_desc, CUDNN_FWD_MODE_TRAINING, x_desc, &workspace_size,
      &reserve_size));
  if (weight_space_size != sizeof(nvk_rnn_tanh_fixture_weights) ||
      workspace_size != state_bytes || reserve_size != 168u) {
    fprintf(stderr, "unexpected training sizes: weights=%zu workspace=%zu "
                    "reserve=%zu\n",
            weight_space_size, workspace_size, reserve_size);
    goto cleanup;
  }
  CHECK_CUDA(cudaMalloc((void **)&device_x, input_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_hx, state_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_weights, weight_space_size));
  CHECK_CUDA(cudaMalloc((void **)&device_y, output_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_hy, state_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_dy, output_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_dhy, state_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_dx, input_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_dhx, state_bytes));
  CHECK_CUDA(cudaMalloc((void **)&device_dweights, weight_space_size));
  CHECK_CUDA(cudaMalloc((void **)&device_lengths,
                        NVK_RNN_TANH_FIXTURE_BATCH * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&device_workspace, workspace_size));
  CHECK_CUDA(cudaMalloc(&device_reserve, reserve_size));

  if (!run_training_case(
          handle, stream, rnn_desc, x_desc, y_desc, h_desc,
          nvk_rnn_tanh_fixture_lengths, device_lengths,
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_hx,
          nvk_rnn_tanh_fixture_weights, nvk_rnn_tanh_fixture_dy,
          nvk_rnn_tanh_fixture_dhy, device_x, device_hx, device_weights,
          device_y, device_hy, device_dy, device_dhy, device_dx, device_dhx,
          device_dweights, device_workspace, workspace_size, device_reserve,
          reserve_size, weight_space_size, state_bytes, output_bytes,
          input_bytes, padding_fill))
    goto cleanup;
  if (!run_training_case(
          handle, stream, rnn_desc, x_desc, y_desc, h_desc,
          nvk_rnn_tanh_fixture_lengths, NULL,
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_hx,
          nvk_rnn_tanh_fixture_weights, nvk_rnn_tanh_fixture_dy,
          nvk_rnn_tanh_fixture_dhy, device_x, device_hx, device_weights,
          device_y, device_hy, device_dy, device_dhy, device_dx, device_dhx,
          device_dweights, device_workspace, workspace_size, device_reserve,
          reserve_size, weight_space_size, state_bytes, output_bytes,
          input_bytes, padding_fill))
    goto cleanup;
  if (!run_training_case(
          handle, stream, rnn_desc, x_desc, y_desc, h_desc, NULL, NULL,
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_hx,
          nvk_rnn_tanh_fixture_weights, nvk_rnn_tanh_fixture_dy,
          nvk_rnn_tanh_fixture_dhy, device_x, device_hx, device_weights,
          device_y, device_hy, device_dy, device_dhy, device_dx, device_dhx,
          device_dweights, device_workspace, workspace_size, device_reserve,
          reserve_size, weight_space_size, state_bytes, output_bytes,
          input_bytes, padding_fill))
    goto cleanup;
  result = 0;
  puts("RNN vanilla TANH FP32 training forward/backward fixture passed");

cleanup:
  if (device_reserve)
    (void)cudaFree(device_reserve);
  if (device_workspace)
    (void)cudaFree(device_workspace);
  if (device_lengths)
    (void)cudaFree(device_lengths);
  if (device_dweights)
    (void)cudaFree(device_dweights);
  if (device_dhx)
    (void)cudaFree(device_dhx);
  if (device_dx)
    (void)cudaFree(device_dx);
  if (device_dhy)
    (void)cudaFree(device_dhy);
  if (device_dy)
    (void)cudaFree(device_dy);
  if (device_hy)
    (void)cudaFree(device_hy);
  if (device_y)
    (void)cudaFree(device_y);
  if (device_weights)
    (void)cudaFree(device_weights);
  if (device_hx)
    (void)cudaFree(device_hx);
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
