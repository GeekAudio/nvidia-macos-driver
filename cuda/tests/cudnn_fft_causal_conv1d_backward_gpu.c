/*
 * Runtime fixture for the official cuDNN medium FFT causal-convolution
 * backward ABI. Shape B=2,D=3,L=256,K=128 exercises multiple tiles and verifies
 * that dx and dweight are overwritten according to the FFT API contract.
 * Impulse cases cover every medium filter size on sm_86.
 */
#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>
#include <cuda_runtime_api.h>

#define NVK_CUDNN_FFT_CAUSAL_BWD_ORACLE_NO_MAIN
#include "cudnn_fft_causal_conv1d_backward_cpu_oracle.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const float kNoWriteSentinel = -71.25f;

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "FFT causal convolution backward GPU fixture: %s: %s\n",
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

static float compare_arrays(const char *name, const float *actual,
                            const float *expected, size_t count) {
  float max_error = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float error = fabsf(actual[i] - expected[i]);
    if (!isfinite(actual[i]) ||
        error > 5.0e-5f * (1.0f + fabsf(expected[i]))) {
      fprintf(stderr,
              "%s[%zu]: got %.9g, expected %.9g, error %.9g\n",
              name, i, actual[i], expected[i], error);
      exit(EXIT_FAILURE);
    }
    if (error > max_error)
      max_error = error;
  }
  return max_error;
}

static void check_unchanged(const float *values, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (values[i] != kNoWriteSentinel) {
      fprintf(stderr, "output[%zu] changed after rejected call: %.9g\n", i,
              values[i]);
      exit(EXIT_FAILURE);
    }
}

static void run_regression(void) {
  float x[ELEMENTS], weight[WEIGHTS], dy[ELEMENTS];
  float expected_dx[ELEMENTS], expected_dw[WEIGHTS];
  float actual_dx[ELEMENTS], actual_dw[WEIGHTS];
  float no_write_dx[ELEMENTS], no_write_dw[WEIGHTS];
  fill_fixture(x, weight, dy);
  backward_reference(x, weight, dy, expected_dx, expected_dw);
  for (int i = 0; i < ELEMENTS; ++i) {
    no_write_dx[i] = kNoWriteSentinel;
    actual_dx[i] = -11.0f;
  }
  for (int i = 0; i < WEIGHTS; ++i) {
    no_write_dw[i] = kNoWriteSentinel;
    actual_dw[i] = 13.0f;
  }

  float *device_x = allocate_device_f32(ELEMENTS);
  float *device_weight = allocate_device_f32(WEIGHTS);
  float *device_dy = allocate_device_f32(ELEMENTS);
  float *device_dx = allocate_device_f32(ELEMENTS);
  float *device_dweight = allocate_device_f32(WEIGHTS);
  float *device_no_write_dx = allocate_device_f32(ELEMENTS);
  float *device_no_write_dw = allocate_device_f32(WEIGHTS);
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  copy_to_device(device_x, x, ELEMENTS);
  copy_to_device(device_weight, weight, WEIGHTS);
  copy_to_device(device_dy, dy, ELEMENTS);
  copy_to_device(device_dx, actual_dx, ELEMENTS);
  copy_to_device(device_dweight, actual_dw, WEIGHTS);

  if (cudnnGetVersion() != 92801)
    fail("cuDNN version", "fixture requires version 9.28.1");
  cudaGraph_t cold_graph = NULL;
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  expect_cudnn(cudnnFFTCausalConv1dBackward(
                   stream, device_x, device_weight, device_dy, device_dx,
                   device_dweight, BATCH, DIM, SEQ_LEN, KERNEL_SIZE,
                   CUDNN_DATA_FLOAT),
               CUDNN_STATUS_NOT_SUPPORTED, "cold CUDA Graph capture");
  CUDA(cudaStreamEndCapture(stream, &cold_graph));
  CUDA(cudaGraphDestroy(cold_graph));
  copy_from_device(actual_dx, device_dx, ELEMENTS);
  copy_from_device(actual_dw, device_dweight, WEIGHTS);
  for (int i = 0; i < ELEMENTS; ++i)
    if (actual_dx[i] != -11.0f)
      fail("cold CUDA Graph capture", "input gradients changed");
  for (int i = 0; i < WEIGHTS; ++i)
    if (actual_dw[i] != 13.0f)
      fail("cold CUDA Graph capture", "weight gradients changed");

  CUDNN(cudnnFFTCausalConv1dBackward(
      stream, device_x, device_weight, device_dy, device_dx, device_dweight,
      BATCH, DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(actual_dx, device_dx, ELEMENTS);
  copy_from_device(actual_dw, device_dweight, WEIGHTS);
  const float max_dx_error =
      compare_arrays("dx", actual_dx, expected_dx, ELEMENTS);
  const float max_dw_error =
      compare_arrays("dweight", actual_dw, expected_dw, WEIGHTS);

  copy_to_device(device_no_write_dx, no_write_dx, ELEMENTS);
  copy_to_device(device_no_write_dw, no_write_dw, WEIGHTS);
  expect_cudnn(cudnnFFTCausalConv1dBackward(
                   stream, device_x, device_weight, device_dy,
                   device_no_write_dx, device_no_write_dw, BATCH, DIM,
                   SEQ_LEN - 1, KERNEL_SIZE, CUDNN_DATA_FLOAT),
               CUDNN_STATUS_NOT_SUPPORTED_SHAPE, "non-multiple sequence length");
  copy_from_device(no_write_dx, device_no_write_dx, ELEMENTS);
  copy_from_device(no_write_dw, device_no_write_dw, WEIGHTS);
  check_unchanged(no_write_dx, ELEMENTS);
  check_unchanged(no_write_dw, WEIGHTS);
  expect_cudnn(cudnnFFTCausalConv1dBackward(
                   stream, device_x, device_weight, device_dy,
                   device_no_write_dx, device_no_write_dw, BATCH, DIM,
                   SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_HALF),
               CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE, "unsupported data type");
  copy_from_device(no_write_dx, device_no_write_dx, ELEMENTS);
  copy_from_device(no_write_dw, device_no_write_dw, WEIGHTS);
  check_unchanged(no_write_dx, ELEMENTS);
  check_unchanged(no_write_dw, WEIGHTS);

  cudaGraph_t warm_graph = NULL;
  cudaGraphExec_t graph_exec = NULL;
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CUDNN(cudnnFFTCausalConv1dBackward(
      stream, device_x, device_weight, device_dy, device_no_write_dx,
      device_no_write_dw, BATCH, DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamEndCapture(stream, &warm_graph));
  CUDA(cudaGraphInstantiate(&graph_exec, warm_graph, 0));
  CUDA(cudaGraphLaunch(graph_exec, stream));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(actual_dx, device_no_write_dx, ELEMENTS);
  copy_from_device(actual_dw, device_no_write_dw, WEIGHTS);
  compare_arrays("graph dx", actual_dx, expected_dx, ELEMENTS);
  compare_arrays("graph dweight", actual_dw, expected_dw, WEIGHTS);
  CUDA(cudaGraphExecDestroy(graph_exec));
  CUDA(cudaGraphDestroy(warm_graph));

  CUDA(cudaStreamDestroy(stream));
  CUDA(cudaFree(device_x));
  CUDA(cudaFree(device_weight));
  CUDA(cudaFree(device_dy));
  CUDA(cudaFree(device_dx));
  CUDA(cudaFree(device_dweight));
  CUDA(cudaFree(device_no_write_dx));
  CUDA(cudaFree(device_no_write_dw));
  printf("FFT causal convolution backward GPU fixture passed: B=%d D=%d "
         "L=%d K=%d; max |dx error|=%.3g, max |dweight error|=%.3g\n",
         BATCH, DIM, SEQ_LEN, KERNEL_SIZE, max_dx_error, max_dw_error);
  puts("PASS FFT causal convolution backward CUDA Graph replay and cold capture");
}

static void run_impulse_width(int width, cudaStream_t stream) {
  const int length = 2 * width;
  float *x = calloc((size_t)length, sizeof(*x));
  float *dy = calloc((size_t)length, sizeof(*dy));
  float *weight = malloc((size_t)width * sizeof(*weight));
  float *dx = malloc((size_t)length * sizeof(*dx));
  float *dweight = malloc((size_t)width * sizeof(*dweight));
  if (!x || !dy || !weight || !dx || !dweight)
    fail("impulse fixture", "host allocation failed");

  x[width - 1] = 1.25f;
  dy[length - 2] = 0.75f;
  for (int i = 0; i < width; ++i)
    weight[i] = ((i % 17) - 8) * 0.0625f;

  float *device_x = allocate_device_f32(length);
  float *device_dy = allocate_device_f32(length);
  float *device_weight = allocate_device_f32(width);
  float *device_dx = allocate_device_f32(length);
  float *device_dweight = allocate_device_f32(width);
  copy_to_device(device_x, x, length);
  copy_to_device(device_dy, dy, length);
  copy_to_device(device_weight, weight, width);
  CUDNN(cudnnFFTCausalConv1dBackward(stream, device_x, device_weight, device_dy,
                                   device_dx, device_dweight, 1, 1, length,
                                   width, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(dx, device_dx, length);
  copy_from_device(dweight, device_dweight, width);

  /* Reuse the impulse input buffers for the closed-form gradients. */
  for (int i = width - 1; i <= length - 2; ++i)
    x[i] = 0.75f * weight[length - 2 - i];
  dy[length - 2] = 0.0f;
  dy[width - 1] = 0.9375f;
  const float dx_error = compare_arrays("impulse dx", dx, x, length);
  const float dw_error = compare_arrays("impulse dweight", dweight, dy, width);
  printf("PASS FFT causal convolution backward K=%d dx=%.3g dweight=%.3g\n",
         width, dx_error, dw_error);

  CUDA(cudaFree(device_x));
  CUDA(cudaFree(device_dy));
  CUDA(cudaFree(device_weight));
  CUDA(cudaFree(device_dx));
  CUDA(cudaFree(device_dweight));
  free(x);
  free(dy);
  free(weight);
  free(dx);
  free(dweight);
}

int main(void) {
  run_regression();
  cudaStream_t stream = NULL;
  CUDA(cudaStreamCreate(&stream));
  for (int width = 128; width <= 8192; width *= 2)
    run_impulse_width(width, stream);
  CUDA(cudaStreamDestroy(stream));
  return EXIT_SUCCESS;
}
