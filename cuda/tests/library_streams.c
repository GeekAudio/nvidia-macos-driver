#include <cublas_v2.h>
#include <cudnn.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define REQUIRE(condition, message)                                            \
  do {                                                                         \
    if (!(condition)) {                                                         \
      fprintf(stderr, "%s failed at line %d\n", message, __LINE__);           \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CUDA_REQUIRE(call)                                                     \
  do {                                                                         \
    cudaError_t status_ = (call);                                              \
    if (status_ != cudaSuccess) {                                              \
      fprintf(stderr, "%s failed with CUDA error %d\n", #call, (int)status_); \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CUBLAS_REQUIRE(call)                                                   \
  do {                                                                         \
    cublasStatus_t status_ = (call);                                           \
    if (status_ != CUBLAS_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "%s failed with cuBLAS status %d\n", #call,             \
              (int)status_);                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CUDNN_REQUIRE(call)                                                    \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed with cuDNN status %d\n", #call,              \
              (int)status_);                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

struct SharedGemm {
  cublasHandle_t handle;
  cudaStream_t stream;
  const float *left;
  const float *right;
  float *output;
  float alpha;
  atomic_uint *ready;
  int passed;
};

static void *run_shared_gemm(void *opaque)
{
  struct SharedGemm *gemm = opaque;
  cudaError_t bind = cudaSetDevice(0);
  atomic_fetch_add_explicit(gemm->ready, 1, memory_order_release);
  CUDA_REQUIRE(bind);
  const struct timespec delay = {.tv_nsec = 1000000};
  for (unsigned int attempt = 0; attempt < 5000; ++attempt) {
    if (atomic_load_explicit(gemm->ready, memory_order_acquire) == 2)
      break;
    nanosleep(&delay, NULL);
  }
  REQUIRE(atomic_load_explicit(gemm->ready, memory_order_acquire) == 2,
          "shared cuBLAS workers reached submission");

  cudaStream_t observed = NULL;
  CUBLAS_REQUIRE(cublasGetStream_v2(gemm->handle, &observed));
  REQUIRE(observed == gemm->stream, "shared cuBLAS stream");
  const float beta = 0.0f;
  for (unsigned int iteration = 0; iteration < 8; ++iteration) {
    const float alpha = gemm->alpha * (float)(iteration + 1) / 8.0f;
    CUBLAS_REQUIRE(cublasSgemm_v2(gemm->handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 2, 2, 2, &alpha, gemm->left, 2, gemm->right, 2,
                                 &beta, gemm->output, 2));
  }
  gemm->passed = 1;
cleanup:
  return NULL;
}

int main(void)
{
  const float left[] = {1, 2, 3, 4};
  const float right[] = {5, 6, 7, 8};
  const float filter_value = 2.0f;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float guard = -9876.5f;
  const float expected[] = {46, 68, 62, 92};
  float output[6] = {guard, 0, 0, 0, 0, guard};
  void *device_left = NULL;
  void *device_right = NULL;
  float *device_gemm_allocation = NULL;
  float *device_gemm = NULL;
  void *device_filter = NULL;
  float *device_output_allocation = NULL;
  float *device_output = NULL;
  cudaStream_t stream_gemm = NULL;
  cudaStream_t stream_conv = NULL;
  cudaEvent_t gemm_finished = NULL;
  cudaEvent_t convolution_finished = NULL;
  cublasHandle_t blas = NULL;
  cudnnHandle_t dnn = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  cudaGraph_t graph = NULL;
  cudaGraphExec_t graph_exec = NULL;
  cudnnTensorDescriptor_t input_desc = NULL;
  cudnnFilterDescriptor_t filter_desc = NULL;
  cudnnConvolutionDescriptor_t convolution_desc = NULL;
  int success = 0;

  CUDA_REQUIRE(cudaSetDevice(0));
  CUDA_REQUIRE(cudaStreamCreateWithFlags(&stream_gemm, cudaStreamNonBlocking));
  CUDA_REQUIRE(cudaStreamCreateWithFlags(&stream_conv, cudaStreamNonBlocking));
  CUDA_REQUIRE(cudaEventCreateWithFlags(&gemm_finished, cudaEventDisableTiming));
  CUDA_REQUIRE(cudaEventCreateWithFlags(&convolution_finished,
                                       cudaEventDisableTiming));
  CUBLAS_REQUIRE(cublasCreate_v2(&blas));
  CUDNN_REQUIRE(cudnnCreate(&dnn));
  CUBLAS_REQUIRE(cublasSetStream_v2(blas, stream_gemm));
  CUDNN_REQUIRE(cudnnSetStream(dnn, stream_conv));

  cudaStream_t observed_stream = NULL;
  CUBLAS_REQUIRE(cublasGetStream_v2(blas, &observed_stream));
  REQUIRE(observed_stream == stream_gemm, "cuBLAS stream query");
  CUDNN_REQUIRE(cudnnGetStream(dnn, &observed_stream));
  REQUIRE(observed_stream == stream_conv, "cuDNN stream query");

  REQUIRE(cublasSetStream_v2(blas, (cudaStream_t)(uintptr_t)0x12345) ==
              CUBLAS_STATUS_INVALID_VALUE,
          "cuBLAS rejects an invalid stream");
  REQUIRE(cudnnSetStream(dnn, (cudaStream_t)(uintptr_t)0x12345) ==
              CUDNN_STATUS_BAD_PARAM,
          "cuDNN rejects an invalid stream");

  CUDA_REQUIRE(cudaMalloc(&device_left, sizeof(left)));
  CUDA_REQUIRE(cudaMalloc(&device_right, sizeof(right)));
  CUDA_REQUIRE(cudaMalloc((void **)&device_gemm_allocation,
                         sizeof(float) * 6));
  CUDA_REQUIRE(cudaMalloc(&device_filter, sizeof(filter_value)));
  CUDA_REQUIRE(cudaMalloc((void **)&device_output_allocation,
                         sizeof(output)));
  device_gemm = device_gemm_allocation + 1;
  device_output = device_output_allocation + 1;
  CUDA_REQUIRE(cudaMemcpy(device_left, left, sizeof(left),
                         cudaMemcpyHostToDevice));
  CUDA_REQUIRE(cudaMemcpy(device_right, right, sizeof(right),
                         cudaMemcpyHostToDevice));
  CUDA_REQUIRE(cudaMemcpy(device_gemm_allocation, output, sizeof(output),
                         cudaMemcpyHostToDevice));
  CUDA_REQUIRE(cudaMemcpy(device_filter, &filter_value,
                         sizeof(filter_value), cudaMemcpyHostToDevice));
  CUDA_REQUIRE(cudaMemcpy(device_output_allocation, output, sizeof(output),
                         cudaMemcpyHostToDevice));

  CUBLAS_REQUIRE(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                2, 2, 2, &alpha,
                                device_left, 2, device_right, 2,
                                &beta, device_gemm, 2));
  CUDA_REQUIRE(cudaEventRecord(gemm_finished, stream_gemm));
  CUDA_REQUIRE(cudaStreamWaitEvent(stream_conv, gemm_finished, 0));

  CUDNN_REQUIRE(cudnnCreateTensorDescriptor(&input_desc));
  CUDNN_REQUIRE(cudnnCreateFilterDescriptor(&filter_desc));
  CUDNN_REQUIRE(cudnnCreateConvolutionDescriptor(&convolution_desc));
  CUDNN_REQUIRE(cudnnSetTensor4dDescriptor(
      input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, 2, 2));
  CUDNN_REQUIRE(cudnnSetFilter4dDescriptor(
      filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, 1, 1, 1, 1));
  CUDNN_REQUIRE(cudnnSetConvolution2dDescriptor(
      convolution_desc, 0, 0, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  CUDNN_REQUIRE(cudnnConvolutionForward(
      dnn, &alpha, input_desc, device_gemm, filter_desc, device_filter,
      convolution_desc, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0,
      &beta, input_desc, device_output));
  CUDA_REQUIRE(cudaEventRecord(convolution_finished, stream_conv));

  cudaError_t query_status = cudaEventQuery(gemm_finished);
  REQUIRE(query_status == cudaSuccess || query_status == cudaErrorNotReady,
          "GEMM event query result");
  CUDA_REQUIRE(cudaEventSynchronize(convolution_finished));
  CUDA_REQUIRE(cudaMemcpy(output, device_output_allocation, sizeof(output),
                         cudaMemcpyDeviceToHost));
  REQUIRE(output[0] == guard && output[5] == guard,
          "cross-library output guard words");
  for (size_t index = 0; index < 4; ++index) {
    if (!isfinite(output[index + 1]) || output[index + 1] != expected[index]) {
      fprintf(stderr, "result %zu: expected %.9g, got %.9g\n", index,
              expected[index], output[index + 1]);
      goto cleanup;
    }
  }

  printf("PASS two-stream event dependency: cuBLAS GEMM -> cuDNN forward "
         "on four guarded values\n");
  CUDNN_REQUIRE(cudnnCreateActivationDescriptor(&activation));
  CUDNN_REQUIRE(cudnnSetActivationDescriptor(
      activation, CUDNN_ACTIVATION_RELU, CUDNN_PROPAGATE_NAN, 0.0));

  CUDA_REQUIRE(cudaStreamBeginCapture(stream_gemm, cudaStreamCaptureModeGlobal));
  CUBLAS_REQUIRE(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                2, 2, 2, &alpha, device_left, 2,
                                device_right, 2, &beta, device_gemm, 2));
  CUDA_REQUIRE(cudaEventRecord(gemm_finished, stream_gemm));
  CUDA_REQUIRE(cudaStreamWaitEvent(stream_conv, gemm_finished, 0));
  CUDNN_REQUIRE(cudnnActivationForward(dnn, activation, &alpha, input_desc,
                                        device_gemm, &beta, input_desc, device_output));
  CUDA_REQUIRE(cudaEventRecord(convolution_finished, stream_conv));
  CUDA_REQUIRE(cudaStreamWaitEvent(stream_gemm, convolution_finished, 0));
  CUDA_REQUIRE(cudaStreamEndCapture(stream_gemm, &graph));
  CUDA_REQUIRE(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
  CUDA_REQUIRE(cudaGraphLaunch(graph_exec, stream_conv));
  CUDA_REQUIRE(cudaStreamSynchronize(stream_conv));
  CUDA_REQUIRE(cudaMemcpy(output, device_output_allocation, sizeof(output),
                           cudaMemcpyDeviceToHost));
  REQUIRE(output[0] == guard && output[5] == guard, "CUDA Graph output guards");
  for (size_t i = 0; i < 4; ++i)
    REQUIRE(output[i + 1] == expected[i] * 0.5f, "CUDA Graph GEMM and activation result");
  puts("PASS CUDA Graph replay: cuBLAS GEMM -> cuDNN ReLU on four guarded values");

  atomic_uint ready = 0;
  struct SharedGemm worker = {blas, stream_gemm, device_left, device_right,
                              device_gemm, -2.0f, &ready, 0};
  struct SharedGemm main_gemm = {blas, stream_gemm, device_left, device_right,
                                 device_output, 3.0f, &ready, 0};
  pthread_t thread;
  REQUIRE(pthread_create(&thread, NULL, run_shared_gemm, &worker) == 0,
          "create shared cuBLAS worker");
  (void)run_shared_gemm(&main_gemm);
  REQUIRE(pthread_join(thread, NULL) == 0, "join shared cuBLAS worker");
  REQUIRE(worker.passed && main_gemm.passed, "shared cuBLAS calls");
  CUDA_REQUIRE(cudaStreamSynchronize(stream_gemm));
  const struct SharedGemm *cases[] = {&worker, &main_gemm};
  for (size_t case_index = 0; case_index < sizeof(cases) / sizeof(cases[0]); ++case_index) {
    const struct SharedGemm *gemm = cases[case_index];
    CUDA_REQUIRE(cudaMemcpy(output, gemm->output - 1, sizeof(output), cudaMemcpyDeviceToHost));
    REQUIRE(output[0] == guard && output[5] == guard, "shared cuBLAS output guards");
    for (size_t i = 0; i < 4; ++i)
      REQUIRE(output[i + 1] == gemm->alpha * expected[i] * 0.5f, "shared cuBLAS GPU result");
  }
  puts("PASS shared classic cuBLAS handle on two host threads, eight guarded GPU values");
  success = 1;

cleanup:
  if (graph_exec)
    (void)cudaGraphExecDestroy(graph_exec);
  if (graph)
    (void)cudaGraphDestroy(graph);
  if (activation)
    (void)cudnnDestroyActivationDescriptor(activation);
  if (dnn)
    (void)cudnnDestroy(dnn);
  if (blas)
    (void)cublasDestroy_v2(blas);
  if (convolution_desc)
    (void)cudnnDestroyConvolutionDescriptor(convolution_desc);
  if (filter_desc)
    (void)cudnnDestroyFilterDescriptor(filter_desc);
  if (input_desc)
    (void)cudnnDestroyTensorDescriptor(input_desc);
  if (convolution_finished)
    (void)cudaEventDestroy(convolution_finished);
  if (gemm_finished)
    (void)cudaEventDestroy(gemm_finished);
  if (stream_conv)
    (void)cudaStreamDestroy(stream_conv);
  if (stream_gemm)
    (void)cudaStreamDestroy(stream_gemm);
  if (device_output_allocation)
    (void)cudaFree(device_output_allocation);
  if (device_filter)
    (void)cudaFree(device_filter);
  if (device_gemm_allocation)
    (void)cudaFree(device_gemm_allocation);
  if (device_right)
    (void)cudaFree(device_right);
  if (device_left)
    (void)cudaFree(device_left);
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
