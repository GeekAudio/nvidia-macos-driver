/*
 * RTX numerical regression for the official cuDNN 9.28.1 medium FFT causal
 * forward ABI. Shape B=2,D=3,L=256,K=128 exercises two overlap-add tiles,
 * channel/batch strides, first/last samples, and stream selection.
 */
#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>
#include <cuda_runtime_api.h>

#define NVK_CUDNN_FFT_CAUSAL_ORACLE_NO_MAIN
#include "cudnn_fft_causal_conv1d_cpu_oracle.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const float kNoWriteSentinel = -71.25f;

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "FFT causal convolution GPU regression: %s: %s\n",
          operation, detail);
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

static void expect_cudnn(cudnnStatus_t actual, cudnnStatus_t expected,
                         const char *operation) {
  if (actual != expected) {
    fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n", operation,
            cudnnGetErrorString(actual), (int)actual,
            cudnnGetErrorString(expected), (int)expected);
    exit(EXIT_FAILURE);
  }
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

static void copy_from_device(float *host, const float *device, size_t count) {
  CUDA(cudaMemcpy(host, device, count * sizeof(float), cudaMemcpyDeviceToHost));
}

static float compare_arrays(const float *actual, const float *expected,
                            size_t count) {
  float max_error = 0.0f;
  for (size_t index = 0; index < count; ++index) {
    const float error = fabsf(actual[index] - expected[index]);
    if (!isfinite(actual[index]) ||
        error > 4.0e-5f * (1.0f + fabsf(expected[index]))) {
      fprintf(stderr, "output[%zu]: got %.9g, expected %.9g, error %.9g\n",
              index, actual[index], expected[index], error);
      exit(EXIT_FAILURE);
    }
    if (error > max_error)
      max_error = error;
  }
  return max_error;
}

static void check_unchanged(const float *values, size_t count) {
  for (size_t index = 0; index < count; ++index)
    if (values[index] != kNoWriteSentinel) {
      fprintf(stderr, "output[%zu] changed after rejected call: %.9g\n",
              index, values[index]);
      exit(EXIT_FAILURE);
    }
}

static void run_regression(void) {
  enum { kColdKernelSize = 256, kColdWeightCount = DIM * kColdKernelSize };
  float x[X_COUNT], weight[WEIGHT_COUNT], expected[X_COUNT];
  float actual0[X_COUNT], actual1[X_COUNT], no_write[X_COUNT];
  float cold_weight[kColdWeightCount];
  fill_fixture(x, weight);
  for (int index = 0; index < kColdWeightCount; ++index)
    cold_weight[index] = (float)(index % 13 - 6) * 0.015625f;
  forward_reference(x, weight, expected);
  verify_overlap_add(x, weight, expected);
  float *device_x = allocate_device_f32(X_COUNT);
  float *device_weight = allocate_device_f32(WEIGHT_COUNT);
  float *device_y0 = allocate_device_f32(X_COUNT);
  float *device_y1 = allocate_device_f32(X_COUNT);
  float *device_no_write = allocate_device_f32(X_COUNT);
  float *device_cold_weight = allocate_device_f32(kColdWeightCount);
  cudaStream_t stream0 = NULL, stream1 = NULL;
  CUDA(cudaStreamCreate(&stream0));
  CUDA(cudaStreamCreate(&stream1));
  copy_to_device(device_x, x, X_COUNT);
  copy_to_device(device_weight, weight, WEIGHT_COUNT);
  copy_to_device(device_cold_weight, cold_weight, kColdWeightCount);

  if (cudnnGetVersion() != 92801)
    fail("cuDNN version", "fixture requires version 9.28.1");
  CUDNN(cudnnFFTCausalConv1dForward(stream0, device_x, device_weight,
                                    device_y0, BATCH, DIM, SEQ_LEN,
                                    KERNEL_SIZE, CUDNN_DATA_FLOAT));
  CUDNN(cudnnFFTCausalConv1dForward(stream1, device_x, device_weight,
                                    device_y1, BATCH, DIM, SEQ_LEN,
                                    KERNEL_SIZE, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamSynchronize(stream0));
  CUDA(cudaStreamSynchronize(stream1));
  copy_from_device(actual0, device_y0, X_COUNT);
  copy_from_device(actual1, device_y1, X_COUNT);
  const float max_error = compare_arrays(actual0, expected, X_COUNT);
  (void)compare_arrays(actual1, expected, X_COUNT);

  for (int index = 0; index < X_COUNT; ++index)
    no_write[index] = kNoWriteSentinel;
  copy_to_device(device_no_write, no_write, X_COUNT);
  expect_cudnn(cudnnFFTCausalConv1dForward(
                   stream0, device_x, device_weight, device_no_write, BATCH,
                   DIM, SEQ_LEN - 1, KERNEL_SIZE, CUDNN_DATA_FLOAT),
               CUDNN_STATUS_NOT_SUPPORTED_SHAPE,
               "non-multiple sequence length");
  copy_from_device(no_write, device_no_write, X_COUNT);
  check_unchanged(no_write, X_COUNT);
  expect_cudnn(cudnnFFTCausalConv1dForward(
                   stream0, device_x, device_weight, device_no_write, BATCH,
                   DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_HALF),
               CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE,
               "unsupported data type");
  copy_from_device(no_write, device_no_write, X_COUNT);
  check_unchanged(no_write, X_COUNT);

  for (int index = 0; index < X_COUNT; ++index)
    no_write[index] = kNoWriteSentinel;
  copy_to_device(device_no_write, no_write, X_COUNT);
  cudaGraph_t warm_graph = NULL;
  cudaGraphExec_t warm_graph_exec = NULL;
  CUDA(cudaStreamBeginCapture(stream0, cudaStreamCaptureModeGlobal));
  CUDNN(cudnnFFTCausalConv1dForward(
      stream0, device_x, device_weight, device_no_write, BATCH, DIM, SEQ_LEN,
      KERNEL_SIZE, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamEndCapture(stream0, &warm_graph));
  CUDA(cudaGraphInstantiate(&warm_graph_exec, warm_graph, 0));
  CUDA(cudaGraphLaunch(warm_graph_exec, stream0));
  CUDA(cudaStreamSynchronize(stream0));
  copy_from_device(actual0, device_no_write, X_COUNT);
  (void)compare_arrays(actual0, expected, X_COUNT);
  CUDA(cudaGraphExecDestroy(warm_graph_exec));
  CUDA(cudaGraphDestroy(warm_graph));

  for (int index = 0; index < X_COUNT; ++index)
    no_write[index] = kNoWriteSentinel;
  copy_to_device(device_no_write, no_write, X_COUNT);
  cudaGraph_t cold_graph = NULL;
  CUDA(cudaStreamBeginCapture(stream0, cudaStreamCaptureModeGlobal));
  expect_cudnn(cudnnFFTCausalConv1dForward(
                   stream0, device_x, device_cold_weight, device_no_write,
                   BATCH, DIM, SEQ_LEN, kColdKernelSize,
                   CUDNN_DATA_FLOAT),
               CUDNN_STATUS_NOT_SUPPORTED,
               "cold-plan CUDA Graph capture");
  CUDA(cudaStreamEndCapture(stream0, &cold_graph));
  CUDA(cudaGraphDestroy(cold_graph));
  copy_from_device(no_write, device_no_write, X_COUNT);
  check_unchanged(no_write, X_COUNT);

  CUDA(cudaStreamDestroy(stream0));
  CUDA(cudaStreamDestroy(stream1));
  CUDA(cudaFree(device_x));
  CUDA(cudaFree(device_weight));
  CUDA(cudaFree(device_y0));
  CUDA(cudaFree(device_y1));
  CUDA(cudaFree(device_no_write));
  CUDA(cudaFree(device_cold_weight));
  printf("FFT causal convolution GPU fixture passed: B=%d D=%d L=%d K=%d; "
         "max abs error=%.3g\n",
         BATCH, DIM, SEQ_LEN, KERNEL_SIZE, max_error);
}

static void run_impulse_widths(void) {
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int width = 128; width <= 16384; width *= 2) {
    const int length = 2 * width;
    const int impulse = width - 1;
    float *x = calloc((size_t)length, sizeof(*x));
    float *weight = malloc((size_t)width * sizeof(*weight));
    float *expected = calloc((size_t)length, sizeof(*expected));
    float *actual = malloc((size_t)length * sizeof(*actual));
    if (!x || !weight || !expected || !actual)
      fail("allocate host arrays", "out of memory");
    x[impulse] = 1.25f;
    for (int i = 0; i < width; ++i) {
      weight[i] = (float)(i % 17 - 8) * 0.03125f;
      expected[impulse + i] = x[impulse] * weight[i];
    }
    float *device_x = allocate_device_f32((size_t)length);
    float *device_weight = allocate_device_f32((size_t)width);
    float *device_y = allocate_device_f32((size_t)length);
    copy_to_device(device_x, x, (size_t)length);
    copy_to_device(device_weight, weight, (size_t)width);
    CUDNN(cudnnFFTCausalConv1dForward(stream, device_x, device_weight, device_y,
        1, 1, length, width, CUDNN_DATA_FLOAT));
    CUDA(cudaStreamSynchronize(stream));
    copy_from_device(actual, device_y, (size_t)length);
    const float max_error = compare_arrays(actual, expected, (size_t)length);
    printf("PASS cuDNN FFT causal Conv1d FP32 K=%d, max abs error=%.3g\n",
           width, max_error);
    CUDA(cudaFree(device_y));
    CUDA(cudaFree(device_weight));
    CUDA(cudaFree(device_x));
    free(actual);
    free(expected);
    free(weight);
    free(x);
  }
  CUDA(cudaStreamDestroy(stream));
}

int main(void) {
  run_regression();
  run_impulse_widths();
  return EXIT_SUCCESS;
}
