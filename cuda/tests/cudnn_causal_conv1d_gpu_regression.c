/*
 * RTX numerical regression for cuDNN 9.28.1 SubquadraticOps.
 * The tensor uses B=2, D=3, L=5, K=4 to exercise non-square dimensions,
 * causal left padding, and the first/last temporal positions.
 */
#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>
#include <cuda_runtime_api.h>

#define NVK_CUDNN_CAUSAL_ORACLE_NO_MAIN
#include "cudnn_causal_conv1d_cpu_oracle.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { API_ACTIVATION_IDENTITY = 0, API_ACTIVATION_SILU = 1 };
enum { API_UNSUPPORTED_ACTIVATION = 99 };
static const float kNoWriteSentinel = -123.375f;

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "causal convolution GPU regression: %s: %s\n", operation,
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
  float max_abs_error = 0.0f;
  for (size_t index = 0; index < count; ++index) {
    const float error = fabsf(actual[index] - expected[index]);
    if (!isfinite(actual[index]) ||
        error > 4.0e-5f * (1.0f + fabsf(expected[index]))) {
      fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g, abs error %.9g\n",
              name, index, actual[index], expected[index], error);
      exit(EXIT_FAILURE);
    }
    if (error > max_abs_error)
      max_abs_error = error;
  }
  return max_abs_error;
}

static void check_unchanged(const char *name, const float *actual,
                            size_t count) {
  for (size_t index = 0; index < count; ++index)
    if (actual[index] != kNoWriteSentinel) {
      fprintf(stderr, "%s[%zu] changed on rejected call: %.9g\n", name,
              index, actual[index]);
      exit(EXIT_FAILURE);
    }
}

static void fill_inputs(float *x, float *weight, float *bias, float *dy) {
  for (int index = 0; index < ELEMENTS; ++index) {
    x[index] = ((index * 7) % 19 - 9) * 0.071f;
    dy[index] = ((index * 11) % 17 - 8) * 0.083f;
  }
  for (int index = 0; index < WEIGHTS; ++index)
    weight[index] = ((index * 5) % 13 - 6) * 0.097f;
  for (int index = 0; index < DIM; ++index)
    bias[index] = (index - 1) * 0.13f;
}

static void run_regression(void) {
  float x[ELEMENTS], weight[WEIGHTS], bias[DIM], dy[ELEMENTS];
  float expected_identity[ELEMENTS], expected_silu[ELEMENTS];
  float expected_dx_identity[ELEMENTS], expected_dx_silu[ELEMENTS];
  float expected_dw_identity[WEIGHTS], expected_dw_silu[WEIGHTS];
  float expected_db_identity[DIM], expected_db_silu[DIM];
  float initial_dw_identity[WEIGHTS], initial_dw_silu[WEIGHTS];
  float initial_db_identity[DIM], initial_db_silu[DIM];
  float actual_y_identity[ELEMENTS], actual_y_silu[ELEMENTS];
  float actual_y_stream[ELEMENTS], actual_dx_identity[ELEMENTS];
  float actual_dx_silu[ELEMENTS], actual_dw_identity[WEIGHTS];
  float actual_dw_silu[WEIGHTS], actual_db_identity[DIM], actual_db_silu[DIM];
  fill_inputs(x, weight, bias, dy);

  forward(x, weight, bias, ACTIVATION_IDENTITY, expected_identity);
  forward(x, weight, bias, ACTIVATION_SILU, expected_silu);
  for (int index = 0; index < WEIGHTS; ++index) {
    initial_dw_identity[index] = 0.17f + index * 0.003f;
    initial_dw_silu[index] = -0.11f + index * 0.002f;
    expected_dw_identity[index] = initial_dw_identity[index];
    expected_dw_silu[index] = initial_dw_silu[index];
  }
  for (int index = 0; index < DIM; ++index) {
    initial_db_identity[index] = -0.21f + index * 0.04f;
    initial_db_silu[index] = 0.09f - index * 0.025f;
    expected_db_identity[index] = initial_db_identity[index];
    expected_db_silu[index] = initial_db_silu[index];
  }
  backward(x, weight, bias, dy, ACTIVATION_IDENTITY, expected_dx_identity,
           expected_dw_identity, expected_db_identity);
  backward(x, weight, bias, dy, ACTIVATION_SILU, expected_dx_silu,
           expected_dw_silu, expected_db_silu);

  float *device_x = allocate_device_f32(ELEMENTS);
  float *device_weight = allocate_device_f32(WEIGHTS);
  float *device_bias = allocate_device_f32(DIM);
  float *device_dy = allocate_device_f32(ELEMENTS);
  float *device_y_identity = allocate_device_f32(ELEMENTS);
  float *device_y_silu = allocate_device_f32(ELEMENTS);
  float *device_y_stream = allocate_device_f32(ELEMENTS);
  float *device_dx_identity = allocate_device_f32(ELEMENTS);
  float *device_dx_silu = allocate_device_f32(ELEMENTS);
  float *device_dw_identity = allocate_device_f32(WEIGHTS);
  float *device_dw_silu = allocate_device_f32(WEIGHTS);
  float *device_db_identity = allocate_device_f32(DIM);
  float *device_db_silu = allocate_device_f32(DIM);
  float *device_no_write_y = allocate_device_f32(ELEMENTS);
  float *device_no_write_dx = allocate_device_f32(ELEMENTS);
  float *device_no_write_dw = allocate_device_f32(WEIGHTS);
  float *device_no_write_db = allocate_device_f32(DIM);
  cudaStream_t stream0 = NULL, stream1 = NULL;
  CUDA(cudaStreamCreate(&stream0));
  CUDA(cudaStreamCreate(&stream1));
  copy_to_device(device_x, x, ELEMENTS);
  copy_to_device(device_weight, weight, WEIGHTS);
  copy_to_device(device_bias, bias, DIM);
  copy_to_device(device_dy, dy, ELEMENTS);
  copy_to_device(device_dw_identity, initial_dw_identity, WEIGHTS);
  copy_to_device(device_dw_silu, initial_dw_silu, WEIGHTS);
  copy_to_device(device_db_identity, initial_db_identity, DIM);
  copy_to_device(device_db_silu, initial_db_silu, DIM);

  CUDNN(cudnnSubquadraticOpsVersionCheck());
  CUDNN(cudnnCausalConv1dForward(
      stream0, device_x, device_weight, device_bias, device_y_identity, BATCH,
      DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY));
  CUDNN(cudnnCausalConv1dForward(
      stream1, device_x, device_weight, device_bias, device_y_silu, BATCH, DIM,
      SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU));
  CUDNN(cudnnCausalConv1dForward(
      stream1, device_x, device_weight, device_bias, device_y_stream, BATCH,
      DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY));
  CUDA(cudaStreamSynchronize(stream0));
  CUDA(cudaStreamSynchronize(stream1));
  copy_from_device(actual_y_identity, device_y_identity, ELEMENTS);
  copy_from_device(actual_y_silu, device_y_silu, ELEMENTS);
  copy_from_device(actual_y_stream, device_y_stream, ELEMENTS);

  const float max_forward_identity =
      compare_arrays("forward identity", actual_y_identity, expected_identity,
                     ELEMENTS);
  const float max_forward_silu =
      compare_arrays("forward SiLU", actual_y_silu, expected_silu, ELEMENTS);
  (void)compare_arrays("forward non-default stream", actual_y_stream,
                       expected_identity, ELEMENTS);

  CUDNN(cudnnCausalConv1dBackward(
      stream0, device_x, device_weight, device_bias, device_dy,
      device_dx_identity, device_dw_identity, device_db_identity, BATCH, DIM,
      SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY));
  CUDNN(cudnnCausalConv1dBackward(
      stream1, device_x, device_weight, device_bias, device_dy, device_dx_silu,
      device_dw_silu, device_db_silu, BATCH, DIM, SEQ_LEN, KERNEL_SIZE,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU));
  CUDA(cudaStreamSynchronize(stream0));
  CUDA(cudaStreamSynchronize(stream1));
  copy_from_device(actual_dx_identity, device_dx_identity, ELEMENTS);
  copy_from_device(actual_dx_silu, device_dx_silu, ELEMENTS);
  copy_from_device(actual_dw_identity, device_dw_identity, WEIGHTS);
  copy_from_device(actual_dw_silu, device_dw_silu, WEIGHTS);
  copy_from_device(actual_db_identity, device_db_identity, DIM);
  copy_from_device(actual_db_silu, device_db_silu, DIM);

  const float max_dx_identity =
      compare_arrays("backward dx identity", actual_dx_identity,
                     expected_dx_identity, ELEMENTS);
  const float max_dx_silu =
      compare_arrays("backward dx SiLU", actual_dx_silu, expected_dx_silu,
                     ELEMENTS);
  const float max_dw_identity =
      compare_arrays("backward dweight identity", actual_dw_identity,
                     expected_dw_identity, WEIGHTS);
  const float max_dw_silu =
      compare_arrays("backward dweight SiLU", actual_dw_silu,
                     expected_dw_silu, WEIGHTS);
  const float max_db_identity =
      compare_arrays("backward dbias identity", actual_db_identity,
                     expected_db_identity, DIM);
  const float max_db_silu =
      compare_arrays("backward dbias SiLU", actual_db_silu, expected_db_silu,
                     DIM);

  float no_write[ELEMENTS];
  for (int index = 0; index < ELEMENTS; ++index)
    no_write[index] = kNoWriteSentinel;
  copy_to_device(device_no_write_y, no_write, ELEMENTS);
  expect_cudnn(cudnnCausalConv1dForward(
                   stream0, device_x, device_weight, device_bias,
                   device_no_write_y, BATCH, DIM, SEQ_LEN, KERNEL_SIZE,
                   CUDNN_DATA_FLOAT,
                   (cudnnCausalConv1dActivation_t)API_UNSUPPORTED_ACTIVATION),
               CUDNN_STATUS_BAD_PARAM, "invalid activation forward");
  copy_from_device(no_write, device_no_write_y, ELEMENTS);
  check_unchanged("forward output", no_write, ELEMENTS);

  copy_to_device(device_no_write_y, no_write, ELEMENTS);
  expect_cudnn(cudnnCausalConv1dForward(
                   stream0, device_x, device_weight, device_bias,
                   device_no_write_y, BATCH, DIM, SEQ_LEN, 9, CUDNN_DATA_FLOAT,
                   CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY),
               CUDNN_STATUS_NOT_SUPPORTED_SHAPE, "unsupported kernel width");
  copy_from_device(no_write, device_no_write_y, ELEMENTS);
  check_unchanged("unsupported-width output", no_write, ELEMENTS);

  float no_write_dx_host[ELEMENTS], no_write_dw_host[WEIGHTS];
  float no_write_db_host[DIM];
  for (int index = 0; index < ELEMENTS; ++index)
    no_write_dx_host[index] = kNoWriteSentinel;
  for (int index = 0; index < WEIGHTS; ++index)
    no_write_dw_host[index] = kNoWriteSentinel;
  for (int index = 0; index < DIM; ++index)
    no_write_db_host[index] = kNoWriteSentinel;
  copy_to_device(device_no_write_dx, no_write_dx_host, ELEMENTS);
  copy_to_device(device_no_write_dw, no_write_dw_host, WEIGHTS);
  copy_to_device(device_no_write_db, no_write_db_host, DIM);
  expect_cudnn(cudnnCausalConv1dBackward(
                   stream0, device_x, device_weight, device_bias, device_dy,
                   device_no_write_dx, device_no_write_dw, device_no_write_db,
                   BATCH, DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
                   CUDNN_DATA_HALF, CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY),
               CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE,
               "unsupported gradient data type");
  copy_from_device(no_write_dx_host, device_no_write_dx, ELEMENTS);
  copy_from_device(no_write_dw_host, device_no_write_dw, WEIGHTS);
  copy_from_device(no_write_db_host, device_no_write_db, DIM);
  check_unchanged("rejected dx", no_write_dx_host, ELEMENTS);
  check_unchanged("rejected dweight", no_write_dw_host, WEIGHTS);
  check_unchanged("rejected dbias", no_write_db_host, DIM);

  printf("causal conv1d RTX regression passed: B=%d D=%d L=%d K=%d; "
         "max abs errors forward=(%.3g, %.3g), dx=(%.3g, %.3g), "
         "dweight=(%.3g, %.3g), dbias=(%.3g, %.3g)\n",
         BATCH, DIM, SEQ_LEN, KERNEL_SIZE, max_forward_identity,
         max_forward_silu, max_dx_identity, max_dx_silu, max_dw_identity,
         max_dw_silu, max_db_identity, max_db_silu);

  CUDA(cudaStreamDestroy(stream1));
  CUDA(cudaStreamDestroy(stream0));
  CUDA(cudaFree(device_no_write_db));
  CUDA(cudaFree(device_no_write_dw));
  CUDA(cudaFree(device_no_write_dx));
  CUDA(cudaFree(device_no_write_y));
  CUDA(cudaFree(device_db_silu));
  CUDA(cudaFree(device_db_identity));
  CUDA(cudaFree(device_dw_silu));
  CUDA(cudaFree(device_dw_identity));
  CUDA(cudaFree(device_dx_silu));
  CUDA(cudaFree(device_dx_identity));
  CUDA(cudaFree(device_y_stream));
  CUDA(cudaFree(device_y_silu));
  CUDA(cudaFree(device_y_identity));
  CUDA(cudaFree(device_dy));
  CUDA(cudaFree(device_bias));
  CUDA(cudaFree(device_weight));
  CUDA(cudaFree(device_x));
}

int main(void) {
  /* The CPU oracle's finite-difference checks run before any GPU allocation. */
  run_case(ACTIVATION_IDENTITY);
  run_case(ACTIVATION_SILU);
  run_regression();
  return EXIT_SUCCESS;
}
