/*
 * Runtime regression for the CTC legacy and v8 GPU APIs. The shared CPU-only
 * oracle is included to compare loss and gradients without fixed goldens.
 */
#include <cudnn.h>
#include <cuda_runtime_api.h>

#define NVK_CTC_CPU_ORACLE_NO_MAIN
#include "cudnn_ctc_cpu_oracle.c"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TIME_STEPS = 4, BATCH_SIZE = 2, ALPHABET_SIZE = 3 };
#define OUTPUT_GUARD 12345.25f
#define OUTPUT_INITIAL -71.5f

static void fail(const char *message) {
  fprintf(stderr, "CTC GPU regression: %s\n", message);
  exit(1);
}

static void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudaGetErrorString(status), (int)status);
    exit(1);
  }
}

static void check_cudnn(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudnnGetErrorString(status), (int)status);
    exit(1);
  }
}

#define CUDA(call) check_cuda((call), #call)
#define CUDNN(call) check_cudnn((call), #call)

static void require_close(const char *name, float actual, float expected) {
  check_close(name, actual, expected, 8e-5f);
}

static void run_ctc_case(cudnnHandle_t handle, cudaStream_t stream,
                         bool use_v8, bool capture,
                         const float *logits, const int *host_labels,
                         const int *label_lengths, const int *input_lengths,
                         const float *expected_costs,
                         const float *expected_gradients) {
  const size_t input_bytes =
      (size_t)TIME_STEPS * BATCH_SIZE * ALPHABET_SIZE * sizeof(float);
  const size_t gradient_count = (size_t)TIME_STEPS * BATCH_SIZE * ALPHABET_SIZE;
  const int label_count = label_lengths[0] + label_lengths[1];
  cudnnTensorDescriptor_t probs_desc = NULL, gradients_desc = NULL;
  cudnnCTCLossDescriptor_t ctc_desc = NULL;
  float *device_logits = NULL, *device_cost_guard = NULL;
  float *device_gradient_guard = NULL;
  void *device_workspace = NULL;
  int *device_labels = NULL, *device_label_lengths = NULL;
  int *device_input_lengths = NULL;
  float host_cost_guard[BATCH_SIZE + 2] = {0};
  float host_gradient_guard[TIME_STEPS * BATCH_SIZE * ALPHABET_SIZE + 2] = {0};

  const int rank = use_v8 ? 4 : 3;
  const int dimensions[4] = {TIME_STEPS, BATCH_SIZE, ALPHABET_SIZE, 1};
  const int strides[4] = {BATCH_SIZE * ALPHABET_SIZE, ALPHABET_SIZE, 1, 1};
  CUDNN(cudnnCreateTensorDescriptor(&probs_desc));
  CUDNN(cudnnSetTensorNdDescriptor(probs_desc, CUDNN_DATA_FLOAT, rank,
                                    dimensions, strides));
  CUDNN(cudnnCreateTensorDescriptor(&gradients_desc));
  CUDNN(cudnnSetTensorNdDescriptor(gradients_desc, CUDNN_DATA_FLOAT, rank,
                                    dimensions, strides));
  CUDNN(cudnnCreateCTCLossDescriptor(&ctc_desc));
  if (use_v8) {
    CUDNN(cudnnSetCTCLossDescriptor_v9(
        ctc_desc, CUDNN_DATA_FLOAT, CUDNN_LOSS_NORMALIZATION_SOFTMAX,
        CUDNN_CTC_ZERO_OOB_GRADIENTS, 255));
  } else {
    CUDNN(cudnnSetCTCLossDescriptorEx(
        ctc_desc, CUDNN_DATA_FLOAT, CUDNN_LOSS_NORMALIZATION_SOFTMAX,
        CUDNN_NOT_PROPAGATE_NAN));
  }

  size_t workspace_size = 0;
  if (use_v8) {
    CUDNN(cudnnGetCTCLossWorkspaceSize_v8(
        handle, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctc_desc, probs_desc,
        gradients_desc, &workspace_size));
  } else {
    CUDNN(cudnnGetCTCLossWorkspaceSize(
        handle, probs_desc, gradients_desc, host_labels, label_lengths,
        input_lengths, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctc_desc,
        &workspace_size));
  }
  if (workspace_size == 0)
    fail("workspace query returned zero bytes");

  CUDA(cudaMalloc((void **)&device_logits, input_bytes));
  CUDA(cudaMalloc((void **)&device_cost_guard,
                  (BATCH_SIZE + 2u) * sizeof(float)));
  CUDA(cudaMalloc((void **)&device_gradient_guard,
                  (gradient_count + 2u) * sizeof(float)));
  CUDA(cudaMalloc(&device_workspace, workspace_size));
  if (use_v8) {
    CUDA(cudaMalloc((void **)&device_labels,
                    (size_t)label_count * sizeof(int)));
    CUDA(cudaMalloc((void **)&device_label_lengths,
                    BATCH_SIZE * sizeof(int)));
    CUDA(cudaMalloc((void **)&device_input_lengths,
                    BATCH_SIZE * sizeof(int)));
  }

  float output_cost_guard[BATCH_SIZE + 2u];
  float output_gradient_guard[gradient_count + 2u];
  output_cost_guard[0] = output_cost_guard[BATCH_SIZE + 1u] = OUTPUT_GUARD;
  output_gradient_guard[0] =
      output_gradient_guard[gradient_count + 1u] = OUTPUT_GUARD;
  for (int batch = 0; batch < BATCH_SIZE; ++batch)
    output_cost_guard[batch + 1] = OUTPUT_INITIAL;
  for (size_t index = 0; index < gradient_count; ++index)
    output_gradient_guard[index + 1u] = OUTPUT_INITIAL;

  CUDA(cudaMemcpy(device_logits, logits, input_bytes, cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_cost_guard, output_cost_guard,
                  sizeof(output_cost_guard), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device_gradient_guard, output_gradient_guard,
                  sizeof(output_gradient_guard), cudaMemcpyHostToDevice));
  if (use_v8) {
    CUDA(cudaMemcpy(device_labels, host_labels,
                    (size_t)label_count * sizeof(int), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(device_label_lengths, label_lengths,
                    BATCH_SIZE * sizeof(int), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(device_input_lengths, input_lengths,
                    BATCH_SIZE * sizeof(int), cudaMemcpyHostToDevice));
  }

  float *device_costs = device_cost_guard + 1;
  float *device_gradients = device_gradient_guard + 1;
  if (capture)
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  if (use_v8) {
    CUDNN(cudnnCTCLoss_v8(
        handle, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctc_desc, probs_desc,
        device_logits, device_labels, device_label_lengths,
        device_input_lengths, device_costs, gradients_desc, device_gradients,
        workspace_size, device_workspace));
  } else {
    CUDNN(cudnnCTCLoss(
        handle, probs_desc, device_logits, host_labels, label_lengths,
        input_lengths, device_costs, gradients_desc, device_gradients,
        CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctc_desc, device_workspace,
        workspace_size));
  }
  if (capture) {
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaMemcpy(host_cost_guard, device_cost_guard,
                    sizeof(output_cost_guard), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_gradient_guard, device_gradient_guard,
                    sizeof(output_gradient_guard), cudaMemcpyDeviceToHost));
    if (memcmp(host_cost_guard, output_cost_guard, sizeof(output_cost_guard)) ||
        memcmp(host_gradient_guard, output_gradient_guard,
               sizeof(output_gradient_guard)))
      fail("CTC wrote output during CUDA Graph capture");
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    CUDA(cudaGraphLaunch(executable, stream));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
  }
  CUDA(cudaStreamSynchronize(stream));
  CUDA(cudaMemcpy(host_cost_guard, device_cost_guard, sizeof(output_cost_guard),
                  cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(host_gradient_guard, device_gradient_guard,
                  sizeof(output_gradient_guard), cudaMemcpyDeviceToHost));

  if (host_cost_guard[0] != OUTPUT_GUARD ||
      host_cost_guard[BATCH_SIZE + 1u] != OUTPUT_GUARD ||
      host_gradient_guard[0] != OUTPUT_GUARD ||
      host_gradient_guard[gradient_count + 1u] != OUTPUT_GUARD)
    fail("CTC wrote outside the requested cost or gradient ranges");
  for (int batch = 0; batch < BATCH_SIZE; ++batch) {
    char name[80];
    snprintf(name, sizeof(name), "%s loss[%d]", use_v8 ? "v8" : "legacy",
             batch);
    require_close(name, host_cost_guard[batch + 1], expected_costs[batch]);
  }
  for (size_t index = 0; index < gradient_count; ++index) {
    char name[80];
    snprintf(name, sizeof(name), "%s gradient[%zu]",
             use_v8 ? "v8" : "legacy", index);
    require_close(name, host_gradient_guard[index + 1u],
                  expected_gradients[index]);
  }

  if (device_input_lengths)
    CUDA(cudaFree(device_input_lengths));
  if (device_label_lengths)
    CUDA(cudaFree(device_label_lengths));
  if (device_labels)
    CUDA(cudaFree(device_labels));
  CUDA(cudaFree(device_workspace));
  CUDA(cudaFree(device_gradient_guard));
  CUDA(cudaFree(device_cost_guard));
  CUDA(cudaFree(device_logits));
  CUDNN(cudnnDestroyCTCLossDescriptor(ctc_desc));
  CUDNN(cudnnDestroyTensorDescriptor(gradients_desc));
  CUDNN(cudnnDestroyTensorDescriptor(probs_desc));
}

int main(void) {
  const float logits[TIME_STEPS * BATCH_SIZE * ALPHABET_SIZE] = {
      -0.8f, 0.4f, 0.2f,  0.3f, -0.5f, 0.9f,  0.6f, 0.1f, -0.3f,
      -0.2f, 0.8f, 0.0f,  0.4f, -0.7f, 0.3f,  0.1f, 0.2f, -0.4f,
      0.7f, -0.1f, 0.5f, -0.6f, 0.9f, 0.0f};
  const int labels[] = {1, 1, 2};
  const int label_lengths[BATCH_SIZE] = {2, 1};
  const int input_lengths[BATCH_SIZE] = {4, 2};
  float probabilities[TIME_STEPS * BATCH_SIZE * ALPHABET_SIZE];
  float expected_costs[BATCH_SIZE];
  float expected_gradients[TIME_STEPS * BATCH_SIZE * ALPHABET_SIZE];
  for (size_t index = 0;
       index < sizeof(expected_gradients) / sizeof(expected_gradients[0]);
       ++index)
    expected_gradients[index] = OUTPUT_INITIAL;

  /* Also execute the small standalone CPU fixtures before touching CUDA. */
  test_softmax_finite_difference();
  test_zero_probability_class();
  make_probabilities(logits, TIME_STEPS, BATCH_SIZE, ALPHABET_SIZE,
                     CTC_NORM_SOFTMAX, probabilities);
  int label_offset = 0;
  for (int batch = 0; batch < BATCH_SIZE; ++batch) {
    enumerated_reference(
        probabilities, TIME_STEPS, BATCH_SIZE, ALPHABET_SIZE, batch,
        labels + label_offset, label_lengths[batch], input_lengths[batch],
        CTC_NORM_SOFTMAX, CTC_GRAD_ZERO_OOB, &expected_costs[batch],
        expected_gradients);
    label_offset += label_lengths[batch];
  }

  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL;
  CUDNN(cudnnCreate(&handle));
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CUDNN(cudnnSetStream(handle, stream));
  run_ctc_case(handle, stream, false, false, logits, labels, label_lengths, input_lengths,
               expected_costs, expected_gradients);
  run_ctc_case(handle, stream, true, false, logits, labels, label_lengths, input_lengths,
               expected_costs, expected_gradients);
  run_ctc_case(handle, stream, true, true, logits, labels, label_lengths, input_lengths,
               expected_costs, expected_gradients);
  CUDNN(cudnnDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  puts("PASS cuDNN CTC loss and gradients: legacy rank-3, v8 rank-4 and CUDA Graph replay");
  return 0;
}
