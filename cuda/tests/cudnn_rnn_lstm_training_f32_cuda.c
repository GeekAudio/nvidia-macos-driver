#include <cudnn.h>
#include <cuda_runtime_api.h>

#include "cudnn_rnn_lstm_backward_f32_oracle.h"
#include "cudnn_rnn_lstm_f32_test_data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define ASSERT(condition) do { \
  if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    exit(1); \
  } \
} while (0)

#define CUDA(call) do { \
  cudaError_t status = (call); \
  if (status != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
    exit(1); \
  } \
} while (0)

#define DNN(call) do { \
  cudnnStatus_t status = (call); \
  if (status != CUDNN_STATUS_SUCCESS) { \
    fprintf(stderr, "%s: %s (%d)\n", #call, cudnnGetErrorString(status), status); \
    exit(1); \
  } \
} while (0)

enum {
  T = NVK_RNN_FIXTURE_TIME, B = NVK_RNN_FIXTURE_BATCH,
  I = NVK_RNN_FIXTURE_INPUT, H = NVK_RNN_FIXTURE_HIDDEN,
  O = T * B * H, X = T * B * I, S = B * H,
  W = NVK_RNN_FIXTURE_WEIGHT_ELEMENTS
};

static void *device_buffer(size_t bytes, const void *values) {
  void *pointer = NULL;
  CUDA(cudaMalloc(&pointer, bytes));
  if (values)
    CUDA(cudaMemcpy(pointer, values, bytes, cudaMemcpyHostToDevice));
  return pointer;
}

static void check_values(const char *label, const void *device,
                         const float *expected, size_t count) {
  float actual[W];
  ASSERT(count <= W);
  CUDA(cudaMemcpy(actual, device, count * sizeof(*actual), cudaMemcpyDeviceToHost));
  for (size_t index = 0; index < count; ++index) {
    if (!isfinite(actual[index]) ||
        fabsf(actual[index] - expected[index]) >
            3.0e-5f + 2.0e-4f * fabsf(expected[index])) {
      fprintf(stderr, "%s[%zu] got %.9g expected %.9g\n",
              label, index, actual[index], expected[index]);
      exit(1);
    }
  }
}

int main(void) {
  static const float dy[O] = {
      0.11f, -0.07f, 0.03f, 0.09f, -0.12f, 0.04f,
      0.08f, 0.02f, -0.05f, 0.13f, -0.06f, 0.07f};
  static const float dhy[S] = {0.17f, -0.09f, 0.04f, 0.12f};
  static const float dcy[S] = {-0.08f, 0.15f, 0.03f, -0.11f};
  static const int dimensions[] = {1, B, H};
  static const int strides[] = {S, H, 1};
  float weights[W], y[O], hy[S], cy[S], dx[X], dhx[S], dcx[S], dw[W] = {0};
  float weight_seed[W];
  float padding = -7.5f;
  nvk_rnn_fixture_make_weights(weights);
  for (size_t index = 0; index < W; ++index)
    weight_seed[index] = 0.125f;

  size_t reserve_bytes = 0;
  ASSERT(nvk_cudnn_rnn_lstm_training_f32_reserve_size(T, B, I, H, &reserve_bytes) == 0);
  void *cpu_reserve = malloc(reserve_bytes);
  ASSERT(cpu_reserve);
  ASSERT(nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
      nvk_rnn_fixture_x, weights, nvk_rnn_fixture_lengths, nvk_rnn_fixture_hx,
      nvk_rnn_fixture_cx, T, B, I, H, 0, padding, y, hy, cy,
      cpu_reserve, reserve_bytes) == 0);
  ASSERT(nvk_cudnn_rnn_lstm_backward_data_f32_cpu_oracle(
      dy, dhy, dcy, nvk_rnn_fixture_cx, weights, nvk_rnn_fixture_lengths,
      T, B, I, H, 0, cpu_reserve, reserve_bytes, dx, dhx, dcx) == 0);
  ASSERT(nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
      nvk_rnn_fixture_x, y, nvk_rnn_fixture_hx, nvk_rnn_fixture_lengths,
      T, B, I, H, H, 1, 0, cpu_reserve, reserve_bytes,
      NVK_CUDNN_RNN_LSTM_WGRAD_SET, dw) == 0);

  cudaStream_t stream = NULL;
  cudnnHandle_t handle = NULL;
  cudnnDropoutDescriptor_t dropout = NULL;
  cudnnRNNDescriptor_t rnn = NULL;
  cudnnRNNDataDescriptor_t x_desc = NULL, y_desc = NULL;
  cudnnTensorDescriptor_t state = NULL;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DNN(cudnnCreate(&handle));
  DNN(cudnnSetStream(handle, stream));
  DNN(cudnnCreateDropoutDescriptor(&dropout));
  DNN(cudnnSetDropoutDescriptor(dropout, handle, 0.0f, NULL, 0, 7));
  DNN(cudnnCreateRNNDescriptor(&rnn));
  DNN(cudnnSetRNNDescriptor_v8(
      rnn, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS,
      CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT,
      CUDNN_DATA_FLOAT, CUDNN_FMA_MATH, I, H, H, 1, dropout,
      CUDNN_RNN_PADDED_IO_ENABLED));
  DNN(cudnnCreateRNNDataDescriptor(&x_desc));
  DNN(cudnnCreateRNNDataDescriptor(&y_desc));
  DNN(cudnnSetRNNDataDescriptor(x_desc, CUDNN_DATA_FLOAT,
      CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B, I, nvk_rnn_fixture_lengths, NULL));
  DNN(cudnnSetRNNDataDescriptor(y_desc, CUDNN_DATA_FLOAT,
      CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B, H, nvk_rnn_fixture_lengths, &padding));
  DNN(cudnnCreateTensorDescriptor(&state));
  DNN(cudnnSetTensorNdDescriptor(state, CUDNN_DATA_FLOAT, 3, dimensions, strides));
  size_t weight_bytes = 0, workspace_bytes = 0, queried_reserve = 0;
  DNN(cudnnGetRNNWeightSpaceSize(handle, rnn, &weight_bytes));
  DNN(cudnnGetRNNTempSpaceSizes(handle, rnn, CUDNN_FWD_MODE_TRAINING, x_desc,
                               &workspace_bytes, &queried_reserve));
  ASSERT(weight_bytes == sizeof(weights) && queried_reserve == reserve_bytes);
  ASSERT(workspace_bytes == 4 * S * sizeof(float));

  void *dev_x = device_buffer(sizeof(nvk_rnn_fixture_x), nvk_rnn_fixture_x);
  void *dev_hx = device_buffer(sizeof(nvk_rnn_fixture_hx), nvk_rnn_fixture_hx);
  void *dev_cx = device_buffer(sizeof(nvk_rnn_fixture_cx), nvk_rnn_fixture_cx);
  void *dev_lengths = device_buffer(sizeof(nvk_rnn_fixture_lengths), nvk_rnn_fixture_lengths);
  void *dev_weights = device_buffer(weight_bytes, weights);
  void *dev_y = device_buffer(sizeof(y), NULL);
  void *dev_hy = device_buffer(sizeof(hy), NULL);
  void *dev_cy = device_buffer(sizeof(cy), NULL);
  void *dev_dy = device_buffer(sizeof(dy), dy);
  void *dev_dhy = device_buffer(sizeof(dhy), dhy);
  void *dev_dcy = device_buffer(sizeof(dcy), dcy);
  void *dev_dx = device_buffer(sizeof(dx), NULL);
  void *dev_dhx = device_buffer(sizeof(dhx), NULL);
  void *dev_dcx = device_buffer(sizeof(dcx), NULL);
  void *dev_dw = device_buffer(sizeof(dw), weight_seed);
  void *work = device_buffer(workspace_bytes, NULL);
  void *reserve = device_buffer(reserve_bytes, NULL);
  ASSERT(cudnnRNNForward(handle, rnn, CUDNN_FWD_MODE_TRAINING, dev_lengths,
      x_desc, dev_x, y_desc, dev_y, state, dev_hx, dev_hy, state, dev_cx, dev_cy,
      weight_bytes, dev_weights, workspace_bytes, work, reserve_bytes - 1, reserve) ==
      CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT);
  DNN(cudnnRNNForward(handle, rnn, CUDNN_FWD_MODE_TRAINING, dev_lengths,
      x_desc, dev_x, y_desc, dev_y, state, dev_hx, dev_hy, state, dev_cx, dev_cy,
      weight_bytes, dev_weights, workspace_bytes, work, reserve_bytes, reserve));
  DNN(cudnnRNNBackwardData_v8(handle, rnn, dev_lengths, y_desc, dev_y, dev_dy,
      x_desc, dev_dx, state, dev_hx, dev_dhy, dev_dhx, state, dev_cx, dev_dcy,
      dev_dcx, weight_bytes, dev_weights, workspace_bytes, work, reserve_bytes, reserve));
  DNN(cudnnRNNBackwardWeights_v8(handle, rnn, CUDNN_WGRAD_MODE_ADD, dev_lengths,
      x_desc, dev_x, state, dev_hx, y_desc, dev_y, weight_bytes, dev_dw,
      workspace_bytes, work, reserve_bytes, reserve));
  CUDA(cudaStreamSynchronize(stream));

  check_values("y", dev_y, y, O);
  check_values("hy", dev_hy, hy, S);
  check_values("cy", dev_cy, cy, S);
  check_values("dx", dev_dx, dx, X);
  check_values("dhx", dev_dhx, dhx, S);
  check_values("dcx", dev_dcx, dcx, S);
  for (size_t index = 0; index < W; ++index)
    weight_seed[index] += dw[index];
  check_values("dweights ADD", dev_dw, weight_seed, W);
  DNN(cudnnRNNBackwardWeights_v8(handle, rnn, CUDNN_WGRAD_MODE_SET, dev_lengths,
      x_desc, dev_x, state, dev_hx, y_desc, dev_y, weight_bytes, dev_dw,
      workspace_bytes, work, reserve_bytes, reserve));
  CUDA(cudaStreamSynchronize(stream));
  check_values("dweights SET", dev_dw, dw, W);

  free(cpu_reserve);
  void *allocations[] = {dev_x, dev_hx, dev_cx, dev_lengths, dev_weights,
      dev_y, dev_hy, dev_cy, dev_dy, dev_dhy, dev_dcy, dev_dx, dev_dhx,
      dev_dcx, dev_dw, work, reserve};
  for (size_t index = 0; index < sizeof(allocations) / sizeof(allocations[0]); ++index)
    CUDA(cudaFree(allocations[index]));
  DNN(cudnnDestroyTensorDescriptor(state));
  DNN(cudnnDestroyRNNDataDescriptor(x_desc));
  DNN(cudnnDestroyRNNDataDescriptor(y_desc));
  DNN(cudnnDestroyRNNDescriptor(rnn));
  DNN(cudnnDestroyDropoutDescriptor(dropout));
  DNN(cudnnDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  puts("PASS cuDNN FP32 LSTM training forward, data gradients and ADD/SET weight gradients");
  return 0;
}
