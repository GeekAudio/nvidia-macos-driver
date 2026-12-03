/*
 * Numeric CUDA regression for the official cuDNN 9.28.1 B2B causal-conv
 * forward ABI. Compile against NVIDIA's official headers and matching
 * libcuDNN/libcudart. This fixture uses B=2, D=2, L=4, Kproj=3, Kmixer=2 to
 * cover non-square dimensions, causal left padding, both outputs, and two
 * streams. It is deliberately not executed by the static validation lane.
 */
#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>
#include <cuda_runtime_api.h>

#define NVK_CUDNN_B2B_CAUSAL_ORACLE_NO_MAIN
#include "cudnn_b2b_causal_conv1d_cpu_oracle.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { API_UNSUPPORTED_KERNEL_PROJ = 33 };
static const float kNoWriteSentinel = -123.375f;

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "B2B causal convolution GPU regression: %s: %s\n",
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
  float max_abs_error = 0.0f;
  for (size_t index = 0; index < count; ++index) {
    const float error = fabsf(actual[index] - expected[index]);
    if (!isfinite(actual[index]) ||
        error > 5.0e-5f * (1.0f + fabsf(expected[index]))) {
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

static void fill_fixture(float *x, float *weights_proj, float *weights_mixer,
                         float *skip_bias) {
  for (int index = 0; index < X_COUNT; ++index)
    x[index] = ((index * 7) % 17 - 8) * 0.063f;
  for (int index = 0; index < PROJ_WEIGHT_COUNT; ++index)
    weights_proj[index] = ((index * 5) % 11 - 5) * 0.081f;
  for (int index = 0; index < MIXER_WEIGHT_COUNT; ++index)
    weights_mixer[index] = ((index * 3) % 9 - 4) * 0.073f;
  for (int index = 0; index < DIM; ++index)
    skip_bias[index] = (index - 1) * 0.17f;
}

static void run_regression(void) {
  float x[X_COUNT], weights_proj[PROJ_WEIGHT_COUNT];
  float weights_mixer[MIXER_WEIGHT_COUNT], skip_bias[DIM];
  float expected_y[OUTPUT_COUNT], expected_y_gated[OUTPUT_COUNT];
  float actual_y0[OUTPUT_COUNT], actual_y_gated0[OUTPUT_COUNT];
  float actual_y1[OUTPUT_COUNT], actual_y_gated1[OUTPUT_COUNT];
  float no_write_y[OUTPUT_COUNT], no_write_y_gated[OUTPUT_COUNT];
  fill_fixture(x, weights_proj, weights_mixer, skip_bias);
  forward(x, weights_proj, weights_mixer, skip_bias, expected_y,
          expected_y_gated);

  float *device_x = allocate_device_f32(X_COUNT);
  float *device_weights_proj = allocate_device_f32(PROJ_WEIGHT_COUNT);
  float *device_weights_mixer = allocate_device_f32(MIXER_WEIGHT_COUNT);
  float *device_skip_bias = allocate_device_f32(DIM);
  float *device_y0 = allocate_device_f32(OUTPUT_COUNT);
  float *device_y_gated0 = allocate_device_f32(OUTPUT_COUNT);
  float *device_y1 = allocate_device_f32(OUTPUT_COUNT);
  float *device_y_gated1 = allocate_device_f32(OUTPUT_COUNT);
  float *device_no_write_y = allocate_device_f32(OUTPUT_COUNT);
  float *device_no_write_y_gated = allocate_device_f32(OUTPUT_COUNT);
  cudaStream_t stream0 = NULL, stream1 = NULL;
  CUDA(cudaStreamCreate(&stream0));
  CUDA(cudaStreamCreate(&stream1));
  copy_to_device(device_x, x, X_COUNT);
  copy_to_device(device_weights_proj, weights_proj, PROJ_WEIGHT_COUNT);
  copy_to_device(device_weights_mixer, weights_mixer, MIXER_WEIGHT_COUNT);
  copy_to_device(device_skip_bias, skip_bias, DIM);

  if (cudnnGetVersion() != 92801)
    fail("cuDNN version", "fixture requires version 9.28.1");
  CUDNN(cudnnSubquadraticOpsVersionCheck());
  CUDNN(cudnnB2BCausalConv1dForward(
      stream0, device_x, device_weights_proj, device_weights_mixer,
      device_skip_bias, device_y0, device_y_gated0, BATCH, DIM, SEQ_LEN,
      KERNEL_PROJ, KERNEL_MIXER, CUDNN_DATA_FLOAT));
  CUDNN(cudnnB2BCausalConv1dForward(
      stream1, device_x, device_weights_proj, device_weights_mixer,
      device_skip_bias, device_y1, device_y_gated1, BATCH, DIM, SEQ_LEN,
      KERNEL_PROJ, KERNEL_MIXER, CUDNN_DATA_FLOAT));
  CUDA(cudaStreamSynchronize(stream0));
  CUDA(cudaStreamSynchronize(stream1));
  copy_from_device(actual_y0, device_y0, OUTPUT_COUNT);
  copy_from_device(actual_y_gated0, device_y_gated0, OUTPUT_COUNT);
  copy_from_device(actual_y1, device_y1, OUTPUT_COUNT);
  copy_from_device(actual_y_gated1, device_y_gated1, OUTPUT_COUNT);

  const float max_y_error = compare_arrays("y", actual_y0, expected_y,
                                           OUTPUT_COUNT);
  const float max_y_gated_error =
      compare_arrays("yGated", actual_y_gated0, expected_y_gated,
                     OUTPUT_COUNT);
  (void)compare_arrays("y stream1", actual_y1, expected_y, OUTPUT_COUNT);
  (void)compare_arrays("yGated stream1", actual_y_gated1, expected_y_gated,
                       OUTPUT_COUNT);

  for (int index = 0; index < OUTPUT_COUNT; ++index) {
    no_write_y[index] = kNoWriteSentinel;
    no_write_y_gated[index] = kNoWriteSentinel;
  }
  copy_to_device(device_no_write_y, no_write_y, OUTPUT_COUNT);
  copy_to_device(device_no_write_y_gated, no_write_y_gated, OUTPUT_COUNT);
  expect_cudnn(cudnnB2BCausalConv1dForward(
                   stream0, device_x, device_weights_proj,
                   device_weights_mixer, device_skip_bias, device_no_write_y,
                   device_no_write_y_gated, BATCH, DIM, SEQ_LEN,
                   API_UNSUPPORTED_KERNEL_PROJ, KERNEL_MIXER,
                   CUDNN_DATA_FLOAT),
               CUDNN_STATUS_NOT_SUPPORTED_SHAPE,
               "unsupported projection kernel width");
  copy_from_device(no_write_y, device_no_write_y, OUTPUT_COUNT);
  copy_from_device(no_write_y_gated, device_no_write_y_gated, OUTPUT_COUNT);
  check_unchanged("rejected y", no_write_y, OUTPUT_COUNT);
  check_unchanged("rejected yGated", no_write_y_gated, OUTPUT_COUNT);

  CUDA(cudaStreamDestroy(stream0));
  CUDA(cudaStreamDestroy(stream1));
  CUDA(cudaFree(device_x));
  CUDA(cudaFree(device_weights_proj));
  CUDA(cudaFree(device_weights_mixer));
  CUDA(cudaFree(device_skip_bias));
  CUDA(cudaFree(device_y0));
  CUDA(cudaFree(device_y_gated0));
  CUDA(cudaFree(device_y1));
  CUDA(cudaFree(device_y_gated1));
  CUDA(cudaFree(device_no_write_y));
  CUDA(cudaFree(device_no_write_y_gated));
  printf("B2B causal convolution GPU fixture passed: B=%d D=%d L=%d ", BATCH,
         DIM, SEQ_LEN);
  printf("Kproj=%d Kmixer=%d; max abs errors y=%.3g yGated=%.3g\n",
         KERNEL_PROJ, KERNEL_MIXER, max_y_error, max_y_gated_error);
}

int main(void) {
  /* Keep the separately validated analytic gradient oracle in this fixture. */
  verify_gradients();
  run_regression();
  return EXIT_SUCCESS;
}
