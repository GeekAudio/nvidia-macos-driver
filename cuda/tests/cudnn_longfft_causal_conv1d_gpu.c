#include <cudnn.h>
#include <cuda_runtime_api.h>
#include <cudnn_subquadratic_ops.h>

#define NVK_CUDNN_LONGFFT_ORACLE_NO_MAIN
#define NVK_LONGFFT_ORACLE_DIRECT_ONLY
#include "cudnn_long_fft_causal_conv1d_cpu_oracle.c"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
  TENSOR_COUNT = BATCH * DIM * SEQ_LEN,
  FILTER_COUNT = DIM * SEQ_LEN
};

static void fail(const char *operation, const char *detail) {
  fprintf(stderr, "LongFFT causal Conv1d fixture: %s: %s\n", operation,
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

static void *allocate_device(size_t bytes) {
  void *pointer = NULL;
  CUDA(cudaMalloc(&pointer, bytes));
  return pointer;
}

static float compare(const char *name, const float *actual,
                     const float *expected, size_t count) {
  float maximum = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float error = fabsf(actual[i] - expected[i]);
    const float limit = 1.0e-4f * (1.0f + fabsf(expected[i]));
    if (!isfinite(actual[i]) || error > limit) {
      fprintf(stderr,
              "%s[%zu]: actual=%.9g expected=%.9g error=%.9g limit=%.9g\n",
              name, i, actual[i], expected[i], error, limit);
      exit(EXIT_FAILURE);
    }
    if (error > maximum)
      maximum = error;
  }
  return maximum;
}

int main(void) {
  float *x = calloc(TENSOR_COUNT, sizeof(float));
  float *weight = calloc(FILTER_COUNT, sizeof(float));
  float *dy = calloc(TENSOR_COUNT, sizeof(float));
  float *expected_y = calloc(TENSOR_COUNT, sizeof(float));
  float *expected_dx = calloc(TENSOR_COUNT, sizeof(float));
  float *expected_dweight = calloc(FILTER_COUNT, sizeof(float));
  float *actual_y = calloc(TENSOR_COUNT, sizeof(float));
  float *actual_dx = calloc(TENSOR_COUNT, sizeof(float));
  float *actual_dweight = calloc(FILTER_COUNT, sizeof(float));
  if (!x || !weight || !dy || !expected_y || !expected_dx ||
      !expected_dweight || !actual_y || !actual_dx || !actual_dweight)
    fail("host allocation", "out of memory");

  fill_inputs(x, weight, dy);
  direct_reference(x, weight, dy, expected_y, expected_dx, expected_dweight);

  size_t workspace_bytes = 0, reserve_bytes = 0;
  CUDNN(cudnnLongFFTCausalConv1dGetBufferSizes(
      BATCH, DIM, SEQ_LEN, SEQ_LEN, CUDNN_DATA_FLOAT, &workspace_bytes,
      &reserve_bytes));
  if (workspace_bytes != 458816u || reserve_bytes != 196704u)
    fail("size query", "unexpected 4096-point workspace/reserve layout");

  void *device_x = allocate_device(sizeof(float) * TENSOR_COUNT);
  void *device_weight = allocate_device(sizeof(float) * FILTER_COUNT);
  void *device_dy = allocate_device(sizeof(float) * TENSOR_COUNT);
  void *device_y = allocate_device(sizeof(float) * TENSOR_COUNT);
  void *device_dx = allocate_device(sizeof(float) * TENSOR_COUNT);
  void *device_dweight = allocate_device(sizeof(float) * FILTER_COUNT);
  void *workspace = allocate_device(workspace_bytes);
  void *reserve = allocate_device(reserve_bytes);
  cudaStream_t forward_stream = NULL, backward_stream = NULL;
  cudaEvent_t saved = NULL;
  CUDA(cudaStreamCreateWithFlags(&forward_stream, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&backward_stream, cudaStreamNonBlocking));
  CUDA(cudaEventCreateWithFlags(&saved, cudaEventDisableTiming));
  CUDA(cudaMemcpy(device_x, x, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_weight, weight, sizeof(float) * FILTER_COUNT,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_dy, dy, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyHostToDevice));

  CUDA(cudaMemset(device_y, 0x35, sizeof(float) * TENSOR_COUNT));
  cudnnStatus_t rejected = cudnnLongFFTCausalConv1dForward(
      forward_stream, device_x, device_weight, device_y, BATCH, DIM, SEQ_LEN,
      SEQ_LEN, CUDNN_DATA_FLOAT, workspace, workspace_bytes - 1, reserve,
      reserve_bytes);
  if (rejected != CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT)
    fail("undersized workspace", cudnnGetErrorString(rejected));
  uint32_t guard = 0;
  CUDA(cudaMemcpy(&guard, device_y, sizeof(guard), cudaMemcpyDeviceToHost));
  if (guard != UINT32_C(0x35353535))
    fail("undersized workspace", "output changed");

  CUDNN(cudnnLongFFTCausalConv1dForward(
      forward_stream, device_x, device_weight, device_y, BATCH, DIM, SEQ_LEN, SEQ_LEN,
      CUDNN_DATA_FLOAT, workspace, workspace_bytes, reserve, reserve_bytes));
  CUDA(cudaEventRecord(saved, forward_stream));
  CUDA(cudaStreamWaitEvent(backward_stream, saved, 0));
  CUDA(cudaMemsetAsync(device_x, 0, sizeof(float) * TENSOR_COUNT, backward_stream));
  CUDA(cudaMemsetAsync(device_weight, 0, sizeof(float) * FILTER_COUNT, backward_stream));
  CUDNN(cudnnLongFFTCausalConv1dBackward(
      backward_stream, device_dy, device_dx, device_dweight, BATCH, DIM, SEQ_LEN,
      SEQ_LEN, CUDNN_DATA_FLOAT, workspace, workspace_bytes, reserve,
      reserve_bytes));
  CUDA(cudaStreamSynchronize(backward_stream));
  CUDA(cudaMemcpy(actual_y, device_y, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(actual_dx, device_dx, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(actual_dweight, device_dweight,
                  sizeof(float) * FILTER_COUNT, cudaMemcpyDeviceToHost));

  printf("LongFFT GPU fixture max abs errors y=%g dx=%g dweight=%g\n",
         compare("y", actual_y, expected_y, TENSOR_COUNT),
         compare("dx", actual_dx, expected_dx, TENSOR_COUNT),
         compare("dweight", actual_dweight, expected_dweight, FILTER_COUNT));

  CUDA(cudaMemcpy(device_x, x, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_weight, weight, sizeof(float) * FILTER_COUNT,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemset(device_y, 0, sizeof(float) * TENSOR_COUNT));
  CUDA(cudaMemset(device_dx, 0, sizeof(float) * TENSOR_COUNT));
  CUDA(cudaMemset(device_dweight, 0, sizeof(float) * FILTER_COUNT));
  cudaGraph_t graph = NULL;
  cudaGraphExec_t exec = NULL;
  CUDA(cudaStreamBeginCapture(forward_stream, cudaStreamCaptureModeThreadLocal));
  CUDNN(cudnnLongFFTCausalConv1dForward(
      forward_stream, device_x, device_weight, device_y, BATCH, DIM, SEQ_LEN,
      SEQ_LEN, CUDNN_DATA_FLOAT, workspace, workspace_bytes, reserve, reserve_bytes));
  CUDNN(cudnnLongFFTCausalConv1dBackward(
      forward_stream, device_dy, device_dx, device_dweight, BATCH, DIM, SEQ_LEN,
      SEQ_LEN, CUDNN_DATA_FLOAT, workspace, workspace_bytes, reserve, reserve_bytes));
  CUDA(cudaStreamEndCapture(forward_stream, &graph));
  CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  CUDA(cudaGraphLaunch(exec, forward_stream));
  CUDA(cudaStreamSynchronize(forward_stream));
  CUDA(cudaMemcpy(actual_y, device_y, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(actual_dx, device_dx, sizeof(float) * TENSOR_COUNT,
                  cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(actual_dweight, device_dweight, sizeof(float) * FILTER_COUNT,
                  cudaMemcpyDeviceToHost));
  compare("replayed y", actual_y, expected_y, TENSOR_COUNT);
  compare("replayed dx", actual_dx, expected_dx, TENSOR_COUNT);
  compare("replayed dweight", actual_dweight, expected_dweight, FILTER_COUNT);
  CUDA(cudaGraphExecDestroy(exec));
  CUDA(cudaGraphDestroy(graph));
  CUDA(cudaEventDestroy(saved));
  CUDA(cudaStreamDestroy(backward_stream));
  CUDA(cudaStreamDestroy(forward_stream));
  CUDA(cudaFree(reserve));
  CUDA(cudaFree(workspace));
  CUDA(cudaFree(device_dweight));
  CUDA(cudaFree(device_dx));
  CUDA(cudaFree(device_y));
  CUDA(cudaFree(device_dy));
  CUDA(cudaFree(device_weight));
  CUDA(cudaFree(device_x));
  free(actual_dweight);
  free(actual_dx);
  free(actual_y);
  free(expected_dweight);
  free(expected_dx);
  free(expected_y);
  free(dy);
  free(weight);
  free(x);
  puts("PASS LongFFT forward, reserve-backed backward, and CPU comparison");
  puts("PASS LongFFT cross-stream reserve dependency and CUDA Graph replay");
  return 0;
}
