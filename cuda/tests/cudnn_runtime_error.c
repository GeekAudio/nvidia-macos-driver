#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_graph.h>

#include <float.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA(call) do { \
  cudaError_t result_ = (call); \
  if (result_ != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(result_)); \
    exit(1); \
  } \
} while (0)

#define DNN(call) do { \
  cudnnStatus_t result_ = (call); \
  if (result_ != CUDNN_STATUS_SUCCESS) { \
    fprintf(stderr, "%s: %s\n", #call, cudnnGetErrorString(result_)); \
    exit(1); \
  } \
} while (0)

#define REQUIRE(test) do { \
  if (!(test)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #test); \
    exit(1); \
  } \
} while (0)

static cudnnStatus_t query(cudnnHandle_t handle, cudnnErrQueryMode_t mode) {
  cudnnStatus_t remote = CUDNN_STATUS_INTERNAL_ERROR;
  DNN(cudnnQueryRuntimeError(handle, &remote, mode, NULL));
  return remote;
}

static void expect_overflow_after_persistent_bn(cudnnHandle_t handle,
                                                cudnnBatchNormMode_t mode,
                                                const cudnnTensorDescriptor_t x_desc,
                                                const float *x,
                                                const cudnnTensorDescriptor_t y_desc,
                                                float *y,
                                                const cudnnTensorDescriptor_t parameter_desc,
                                                const float *scale,
                                                const float *bias) {
  const float alpha = 1.0f, beta = 0.0f;
  DNN(cudnnBatchNormalizationForwardTraining(
      handle, mode, &alpha, &beta, x_desc, x, y_desc, y, parameter_desc,
      scale, bias, 1.0, NULL, NULL, 1.0e-5, NULL, NULL));
  cudnnStatus_t remote = query(handle, CUDNN_ERRQUERY_RAWCODE);
  if (remote == CUDNN_STATUS_RUNTIME_IN_PROGRESS)
    remote = query(handle, CUDNN_ERRQUERY_BLOCKING);
  REQUIRE(remote == CUDNN_STATUS_RUNTIME_FP_OVERFLOW);
}

int main(void) {
  cudnnHandle_t handle;
  cudnnTensorDescriptor_t x_desc, y_desc, parameter_desc;
  cudaStream_t first_stream, second_stream;
  float *x, *y, *scale, *bias;
  const float host_x[2] = {-1.0f, 1.0f};
  const float host_scale = FLT_MAX;
  const float host_bias = FLT_MAX;

  DNN(cudnnCreate(&handle));
  CUDA(cudaStreamCreateWithFlags(&first_stream, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&second_stream, cudaStreamNonBlocking));
  DNN(cudnnSetStream(handle, first_stream));
  DNN(cudnnCreateTensorDescriptor(&x_desc));
  DNN(cudnnCreateTensorDescriptor(&y_desc));
  DNN(cudnnCreateTensorDescriptor(&parameter_desc));
  DNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
                                 CUDNN_DATA_FLOAT, 2, 1, 1, 1));
  DNN(cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW,
                                 CUDNN_DATA_FLOAT, 2, 1, 1, 1));
  DNN(cudnnSetTensor4dDescriptor(parameter_desc, CUDNN_TENSOR_NCHW,
                                 CUDNN_DATA_FLOAT, 1, 1, 1, 1));
  CUDA(cudaMalloc((void **)&x, sizeof(host_x)));
  CUDA(cudaMalloc((void **)&y, sizeof(host_x)));
  CUDA(cudaMalloc((void **)&scale, sizeof(host_scale)));
  CUDA(cudaMalloc((void **)&bias, sizeof(host_bias)));
  CUDA(cudaMemcpy(x, host_x, sizeof(host_x), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(scale, &host_scale, sizeof(host_scale), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(bias, &host_bias, sizeof(host_bias), cudaMemcpyHostToDevice));

  REQUIRE(cudnnQueryRuntimeError(handle, NULL, CUDNN_ERRQUERY_RAWCODE, NULL) ==
          CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
  REQUIRE(cudnnQueryRuntimeError(handle, &(cudnnStatus_t){0},
                                 CUDNN_ERRQUERY_RAWCODE,
                                 (cudnnRuntimeTag_t *)(uintptr_t)1) ==
          CUDNN_STATUS_BAD_PARAM);
  REQUIRE(cudnnQueryRuntimeError(handle, &(cudnnStatus_t){0},
                                 (cudnnErrQueryMode_t)99, NULL) ==
          CUDNN_STATUS_BAD_PARAM);
  REQUIRE(query(handle, CUDNN_ERRQUERY_RAWCODE) == CUDNN_STATUS_SUCCESS);

  /* A non-persistent call writes the same overflowing result but does not
   * participate in the remote BatchNorm runtime status. */
  {
    const float alpha = 1.0f, beta = 0.0f;
    DNN(cudnnBatchNormalizationForwardTraining(
        handle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, x_desc, x, y_desc, y,
        parameter_desc, scale, bias, 1.0, NULL, NULL, 1.0e-5, NULL, NULL));
    REQUIRE(query(handle, CUDNN_ERRQUERY_BLOCKING) == CUDNN_STATUS_SUCCESS);
  }

  expect_overflow_after_persistent_bn(
      handle, CUDNN_BATCHNORM_SPATIAL_PERSISTENT, x_desc, x, y_desc, y,
      parameter_desc, scale, bias);
  REQUIRE(query(handle, CUDNN_ERRQUERY_RAWCODE) == CUDNN_STATUS_SUCCESS);

  /* The report event follows the persistent kernel on the first stream. A
   * later query must also drain the handle's current second stream. */
  DNN(cudnnSetStream(handle, first_stream));
  {
    const float alpha = 1.0f, beta = 0.0f;
    DNN(cudnnBatchNormalizationForwardTraining(
        handle, CUDNN_BATCHNORM_SPATIAL_PERSISTENT, &alpha, &beta,
        x_desc, x, y_desc, y, parameter_desc, scale, bias, 1.0,
        NULL, NULL, 1.0e-5, NULL, NULL));
  }
  DNN(cudnnSetStream(handle, second_stream));
  cudnnStatus_t remote = query(handle, CUDNN_ERRQUERY_NONBLOCKING);
  if (remote == CUDNN_STATUS_RUNTIME_IN_PROGRESS)
    remote = query(handle, CUDNN_ERRQUERY_BLOCKING);
  REQUIRE(remote == CUDNN_STATUS_RUNTIME_FP_OVERFLOW);
  REQUIRE(query(handle, CUDNN_ERRQUERY_RAWCODE) == CUDNN_STATUS_SUCCESS);

  /* Captured launches keep the pre-existing capture path and deliberately do
   * not carry the host telemetry pointer or add a captured event node. */
  DNN(cudnnSetStream(handle, first_stream));
  CUDA(cudaStreamBeginCapture(first_stream, cudaStreamCaptureModeThreadLocal));
  {
    const float alpha = 1.0f, beta = 0.0f;
    DNN(cudnnBatchNormalizationForwardTraining(
        handle, CUDNN_BATCHNORM_SPATIAL_PERSISTENT, &alpha, &beta,
        x_desc, x, y_desc, y, parameter_desc, scale, bias, 1.0,
        NULL, NULL, 1.0e-5, NULL, NULL));
  }
  cudnnStatus_t captured_remote = CUDNN_STATUS_INTERNAL_ERROR;
  REQUIRE(cudnnQueryRuntimeError(handle, &captured_remote,
                                 CUDNN_ERRQUERY_NONBLOCKING, NULL) ==
          CUDNN_STATUS_NOT_SUPPORTED);
  cudaGraph_t graph;
  cudaGraphExec_t graph_exec;
  CUDA(cudaStreamEndCapture(first_stream, &graph));
  CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
  CUDA(cudaGraphLaunch(graph_exec, first_stream));
  CUDA(cudaStreamSynchronize(first_stream));
  REQUIRE(query(handle, CUDNN_ERRQUERY_RAWCODE) == CUDNN_STATUS_SUCCESS);
  CUDA(cudaGraphExecDestroy(graph_exec));
  CUDA(cudaGraphDestroy(graph));

  DNN(cudnnDestroyTensorDescriptor(parameter_desc));
  DNN(cudnnDestroyTensorDescriptor(y_desc));
  DNN(cudnnDestroyTensorDescriptor(x_desc));
  DNN(cudnnDestroy(handle));
  CUDA(cudaFree(bias));
  CUDA(cudaFree(scale));
  CUDA(cudaFree(y));
  CUDA(cudaFree(x));
  CUDA(cudaStreamDestroy(second_stream));
  CUDA(cudaStreamDestroy(first_stream));
  puts("PASS cuDNN runtime error RAWCODE, stream queries, F32 persistent BN overflow, and capture compatibility");
  return 0;
}
