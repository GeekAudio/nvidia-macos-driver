/*
 * cuDNN folded backward-data descriptor probe.
 *
 * Build and run this on an NVIDIA platform with the matching CUDA toolkit and
 * cuDNN headers/libraries. It prints every returned descriptor and transform,
 * then compares the documented folded execution sequence against ordinary
 * cudnnConvolutionBackwardData. This file intentionally stays outside the
 * project's public API and build targets until NVIDIA's transform format is
 * available as an oracle.
 *
 * Example build:
 *   nvcc -x cu -O2 cudnn_folded_conv_backward_data_probe.c -lcudnn -o folded-probe
 */
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDNN(call)                                                       \
  do {                                                                          \
    status = (call);                                                            \
    if (status != CUDNN_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuDNN failure at line %d: %s -> %s (%d)\n", __LINE__,  \
              #call, cudnnGetErrorString(status), (int)status);                 \
      goto cleanup;                                                             \
    }                                                                           \
  } while (0)

#define CHECK_CUDA(call)                                                        \
  do {                                                                          \
    cuda_status = (call);                                                       \
    if (cuda_status != cudaSuccess) {                                           \
      fprintf(stderr, "CUDA failure at line %d: %s -> %s (%d)\n", __LINE__,   \
              #call, cudaGetErrorString(cuda_status), (int)cuda_status);        \
      goto cleanup;                                                             \
    }                                                                           \
  } while (0)

static int dump_tensor(const char *name, cudnnTensorDescriptor_t desc) {
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  int rank = 0;
  int dims[4] = {0};
  int strides[4] = {0};
  cudnnStatus_t status =
      cudnnGetTensorNdDescriptor(desc, 4, &type, &rank, dims, strides);
  if (status != CUDNN_STATUS_SUCCESS || rank != 4) {
    fprintf(stderr, "%s: tensor descriptor query failed (status=%d rank=%d)\n",
            name, (int)status, rank);
    return 0;
  }
  printf("%s: type=%d rank=%d dims=[%d,%d,%d,%d] strides=[%d,%d,%d,%d]\n",
         name, (int)type, rank, dims[0], dims[1], dims[2], dims[3],
         strides[0], strides[1], strides[2], strides[3]);
  return 1;
}

static int dump_filter(const char *name, cudnnFilterDescriptor_t desc) {
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  int rank = 0;
  int dims[4] = {0};
  cudnnStatus_t status =
      cudnnGetFilterNdDescriptor(desc, 4, &type, &format, &rank, dims);
  if (status != CUDNN_STATUS_SUCCESS || rank != 4) {
    fprintf(stderr, "%s: filter descriptor query failed (status=%d rank=%d)\n",
            name, (int)status, rank);
    return 0;
  }
  printf("%s: type=%d format=%d rank=%d dims=[%d,%d,%d,%d]\n", name,
         (int)type, (int)format, rank, dims[0], dims[1], dims[2], dims[3]);
  return 1;
}

static int dump_conv(const char *name, cudnnConvolutionDescriptor_t desc) {
  int rank = 0;
  int padding[2] = {0};
  int stride[2] = {0};
  int dilation[2] = {0};
  cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
  cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
  cudnnStatus_t status = cudnnGetConvolutionNdDescriptor(
      desc, 2, &rank, padding, stride, dilation, &mode, &compute_type);
  if (status != CUDNN_STATUS_SUCCESS || rank != 2) {
    fprintf(stderr, "%s: convolution descriptor query failed (status=%d rank=%d)\n",
            name, (int)status, rank);
    return 0;
  }
  printf("%s: rank=%d padding=[%d,%d] stride=[%d,%d] dilation=[%d,%d] "
         "mode=%d computeType=%d\n",
         name, rank, padding[0], padding[1], stride[0], stride[1],
         dilation[0], dilation[1], (int)mode, (int)compute_type);
  return 1;
}

static int dump_transform(const char *name,
                          cudnnTensorTransformDescriptor_t desc) {
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  cudnnFoldingDirection_t direction = CUDNN_TRANSFORM_FOLD;
  int32_t pad_before[4] = {0};
  int32_t pad_after[4] = {0};
  uint32_t fold[2] = {0};
  cudnnStatus_t status = cudnnGetTensorTransformDescriptor(
      desc, 4, &format, pad_before, pad_after, fold, &direction);
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s: transform descriptor query failed (status=%d)\n",
            name, (int)status);
    return 0;
  }
  printf("%s: format=%d direction=%d padBefore=[%d,%d,%d,%d] "
         "padAfter=[%d,%d,%d,%d] fold=[%u,%u]\n",
         name, (int)format, (int)direction, pad_before[0], pad_before[1],
         pad_before[2], pad_before[3], pad_after[0], pad_after[1],
         pad_after[2], pad_after[3], fold[0], fold[1]);
  return 1;
}

int main(void) {
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  cudaError_t cuda_status = cudaSuccess;
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t grad_desc = NULL;
  cudnnTensorDescriptor_t diff_desc = NULL;
  cudnnTensorDescriptor_t padded_diff_desc = NULL;
  cudnnTensorDescriptor_t folded_grad_desc = NULL;
  cudnnFilterDescriptor_t filter_desc = NULL;
  cudnnFilterDescriptor_t folded_filter_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  cudnnConvolutionDescriptor_t folded_conv_desc = NULL;
  cudnnTensorTransformDescriptor_t filter_fold = NULL;
  cudnnTensorTransformDescriptor_t diff_pad = NULL;
  cudnnTensorTransformDescriptor_t grad_fold = NULL;
  cudnnTensorTransformDescriptor_t grad_unfold = NULL;
  float *host_filter = NULL;
  float *host_diff = NULL;
  float *host_folded_result = NULL;
  float *host_direct_result = NULL;
  void *device_filter = NULL;
  void *device_diff = NULL;
  void *device_folded_filter = NULL;
  void *device_padded_diff = NULL;
  void *device_folded_grad = NULL;
  void *device_folded_result = NULL;
  void *device_folded_workspace = NULL;
  void *device_direct_grad = NULL;
  void *device_direct_workspace = NULL;
  size_t filter_bytes = 0;
  size_t diff_bytes = 0;
  size_t folded_filter_bytes = 0;
  size_t padded_diff_bytes = 0;
  size_t folded_grad_bytes = 0;
  size_t direct_grad_bytes = 0;
  size_t folded_workspace_bytes = 0;
  size_t direct_workspace_bytes = 0;
  float one = 1.0f;
  float zero = 0.0f;
  int exit_code = 1;

  const int n = 1;
  const int c = 1;
  const int h = 9;
  const int w = 11;
  const int k = 2;
  const int r = 3;
  const int s = 3;
  const int stride_h = 2;
  const int stride_w = 3;
  const int dilation_h = 1;
  const int dilation_w = 1;
  const int pad_h = 1;
  const int pad_w = 1;
  const int diff_h = 5;
  const int diff_w = 4;

  printf("cuDNN runtime version: %zu\n", cudnnGetVersion());
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&grad_desc));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(grad_desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, c, h, w));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&diff_desc));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(diff_desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, k, diff_h,
                                         diff_w));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&filter_desc));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(filter_desc, CUDNN_DATA_FLOAT,
                                         CUDNN_TENSOR_NCHW, k, c, r, s));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
      conv_desc, pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));

  {
    int out_n = 0;
    int out_c = 0;
    int out_h = 0;
    int out_w = 0;
    CHECK_CUDNN(cudnnGetConvolution2dForwardOutputDim(
        conv_desc, grad_desc, filter_desc, &out_n, &out_c, &out_h, &out_w));
    if (out_n != n || out_c != k || out_h != diff_h || out_w != diff_w) {
      fprintf(stderr, "probe dimensions inconsistent: expected diff=[%d,%d,%d,%d] "
                      "computed=[%d,%d,%d,%d]\n",
              n, k, diff_h, diff_w, out_n, out_c, out_h, out_w);
      goto cleanup;
    }
  }

  CHECK_CUDNN(cudnnCreateFilterDescriptor(&folded_filter_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&padded_diff_desc));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&folded_conv_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&folded_grad_desc));
  CHECK_CUDNN(cudnnCreateTensorTransformDescriptor(&filter_fold));
  CHECK_CUDNN(cudnnCreateTensorTransformDescriptor(&diff_pad));
  CHECK_CUDNN(cudnnCreateTensorTransformDescriptor(&grad_fold));
  CHECK_CUDNN(cudnnCreateTensorTransformDescriptor(&grad_unfold));
  CHECK_CUDNN(cudnnGetFoldedConvBackwardDataDescriptors(
      handle, filter_desc, diff_desc, conv_desc, grad_desc, CUDNN_TENSOR_NCHW,
      folded_filter_desc, padded_diff_desc, folded_conv_desc,
      folded_grad_desc, filter_fold, diff_pad, grad_fold, grad_unfold));

  if (!dump_filter("filter", filter_desc) ||
      !dump_filter("folded_filter", folded_filter_desc) ||
      !dump_tensor("diff", diff_desc) ||
      !dump_tensor("padded_diff", padded_diff_desc) ||
      !dump_tensor("grad", grad_desc) ||
      !dump_tensor("folded_grad", folded_grad_desc) ||
      !dump_conv("conv", conv_desc) ||
      !dump_conv("folded_conv", folded_conv_desc) ||
      !dump_transform("filter_fold", filter_fold) ||
      !dump_transform("diff_pad", diff_pad) ||
      !dump_transform("grad_fold", grad_fold) ||
      !dump_transform("grad_unfold", grad_unfold))
    goto cleanup;

  CHECK_CUDNN(cudnnGetFilterSizeInBytes(filter_desc, &filter_bytes));
  CHECK_CUDNN(cudnnGetTensorSizeInBytes(diff_desc, &diff_bytes));
  CHECK_CUDNN(cudnnGetFilterSizeInBytes(folded_filter_desc,
                                        &folded_filter_bytes));
  CHECK_CUDNN(cudnnGetTensorSizeInBytes(padded_diff_desc,
                                        &padded_diff_bytes));
  CHECK_CUDNN(cudnnGetTensorSizeInBytes(folded_grad_desc,
                                        &folded_grad_bytes));
  CHECK_CUDNN(cudnnGetTensorSizeInBytes(grad_desc, &direct_grad_bytes));
  if (filter_bytes % sizeof(float) || diff_bytes % sizeof(float) ||
      direct_grad_bytes % sizeof(float)) {
    fprintf(stderr, "unexpected non-FP32 descriptor byte size\n");
    goto cleanup;
  }
  const size_t filter_count = filter_bytes / sizeof(float);
  const size_t diff_count = diff_bytes / sizeof(float);
  const size_t grad_count = direct_grad_bytes / sizeof(float);
  host_filter = (float *)calloc(filter_count, sizeof(float));
  host_diff = (float *)calloc(diff_count, sizeof(float));
  host_folded_result = (float *)calloc(grad_count, sizeof(float));
  host_direct_result = (float *)calloc(grad_count, sizeof(float));
  if (!host_filter || !host_diff || !host_folded_result ||
      !host_direct_result) {
    fprintf(stderr, "host allocation failed\n");
    goto cleanup;
  }
  for (size_t i = 0; i < filter_count; ++i)
    host_filter[i] = ((int)(i % 17u) - 8) * 0.125f;
  for (size_t i = 0; i < diff_count; ++i)
    host_diff[i] = ((int)(i % 13u) - 6) * 0.2f;

  CHECK_CUDA(cudaMalloc(&device_filter, filter_bytes));
  CHECK_CUDA(cudaMalloc(&device_diff, diff_bytes));
  CHECK_CUDA(cudaMalloc(&device_folded_filter, folded_filter_bytes));
  CHECK_CUDA(cudaMalloc(&device_padded_diff, padded_diff_bytes));
  CHECK_CUDA(cudaMalloc(&device_folded_grad, folded_grad_bytes));
  CHECK_CUDA(cudaMalloc(&device_folded_result, direct_grad_bytes));
  CHECK_CUDA(cudaMalloc(&device_direct_grad, direct_grad_bytes));
  CHECK_CUDA(cudaMemcpy(device_filter, host_filter, filter_bytes,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_diff, host_diff, diff_bytes,
                        cudaMemcpyHostToDevice));

  CHECK_CUDNN(cudnnTransformFilter(handle, filter_fold, &one, filter_desc,
                                   device_filter, &zero, folded_filter_desc,
                                   device_folded_filter));
  CHECK_CUDNN(cudnnTransformTensorEx(handle, diff_pad, &one, diff_desc,
                                     device_diff, &zero, padded_diff_desc,
                                     device_padded_diff));

  CHECK_CUDNN(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, folded_filter_desc, padded_diff_desc, folded_conv_desc,
      folded_grad_desc, CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING,
      &folded_workspace_bytes));
  CHECK_CUDNN(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, filter_desc, diff_desc, conv_desc, grad_desc,
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, &direct_workspace_bytes));
  if (folded_workspace_bytes)
    CHECK_CUDA(cudaMalloc(&device_folded_workspace, folded_workspace_bytes));
  if (direct_workspace_bytes)
    CHECK_CUDA(cudaMalloc(&device_direct_workspace, direct_workspace_bytes));

  CHECK_CUDA(cudaMemset(device_folded_grad, 0, folded_grad_bytes));
  CHECK_CUDA(cudaMemset(device_folded_result, 0, direct_grad_bytes));
  CHECK_CUDA(cudaMemset(device_direct_grad, 0, direct_grad_bytes));
  CHECK_CUDNN(cudnnConvolutionBackwardData(
      handle, &one, folded_filter_desc, device_folded_filter, padded_diff_desc,
      device_padded_diff, folded_conv_desc,
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING, device_folded_workspace,
      folded_workspace_bytes, &zero, folded_grad_desc, device_folded_grad));
  CHECK_CUDNN(cudnnTransformTensorEx(handle, grad_unfold, &one,
                                     folded_grad_desc, device_folded_grad,
                                     &zero, grad_desc, device_folded_result));
  CHECK_CUDNN(cudnnConvolutionBackwardData(
      handle, &one, filter_desc, device_filter, diff_desc, device_diff,
      conv_desc, CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, device_direct_workspace,
      direct_workspace_bytes, &zero, grad_desc, device_direct_grad));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(host_folded_result, device_folded_result,
                        direct_grad_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_direct_result, device_direct_grad,
                        direct_grad_bytes, cudaMemcpyDeviceToHost));

  {
    float max_abs_error = 0.0f;
    float max_scaled_error = 0.0f;
    size_t mismatches = 0;
    for (size_t i = 0; i < grad_count; ++i) {
      const float abs_error = fabsf(host_folded_result[i] - host_direct_result[i]);
      const float scale = fmaxf(1.0f, fabsf(host_direct_result[i]));
      const float scaled_error = abs_error / scale;
      if (abs_error > max_abs_error)
        max_abs_error = abs_error;
      if (scaled_error > max_scaled_error)
        max_scaled_error = scaled_error;
      if (abs_error > 2.0e-4f * scale)
        ++mismatches;
    }
    printf("folded/direct backwardData: maxAbsError=%g maxScaledError=%g "
           "mismatches=%zu/%zu\n",
           (double)max_abs_error, (double)max_scaled_error, mismatches,
           grad_count);
    if (mismatches) {
      fprintf(stderr, "FAIL: folded path does not match direct backwardData\n");
      goto cleanup;
    }
  }

  puts("PASS: queried descriptors drive an equivalent folded backwardData path");
  exit_code = 0;

cleanup:
  free(host_filter);
  free(host_diff);
  free(host_folded_result);
  free(host_direct_result);
  if (device_filter)
    cudaFree(device_filter);
  if (device_diff)
    cudaFree(device_diff);
  if (device_folded_filter)
    cudaFree(device_folded_filter);
  if (device_padded_diff)
    cudaFree(device_padded_diff);
  if (device_folded_grad)
    cudaFree(device_folded_grad);
  if (device_folded_result)
    cudaFree(device_folded_result);
  if (device_folded_workspace)
    cudaFree(device_folded_workspace);
  if (device_direct_grad)
    cudaFree(device_direct_grad);
  if (device_direct_workspace)
    cudaFree(device_direct_workspace);
  if (grad_unfold)
    cudnnDestroyTensorTransformDescriptor(grad_unfold);
  if (grad_fold)
    cudnnDestroyTensorTransformDescriptor(grad_fold);
  if (diff_pad)
    cudnnDestroyTensorTransformDescriptor(diff_pad);
  if (filter_fold)
    cudnnDestroyTensorTransformDescriptor(filter_fold);
  if (folded_grad_desc)
    cudnnDestroyTensorDescriptor(folded_grad_desc);
  if (folded_conv_desc)
    cudnnDestroyConvolutionDescriptor(folded_conv_desc);
  if (padded_diff_desc)
    cudnnDestroyTensorDescriptor(padded_diff_desc);
  if (folded_filter_desc)
    cudnnDestroyFilterDescriptor(folded_filter_desc);
  if (conv_desc)
    cudnnDestroyConvolutionDescriptor(conv_desc);
  if (filter_desc)
    cudnnDestroyFilterDescriptor(filter_desc);
  if (diff_desc)
    cudnnDestroyTensorDescriptor(diff_desc);
  if (grad_desc)
    cudnnDestroyTensorDescriptor(grad_desc);
  if (handle)
    cudnnDestroy(handle);
  return exit_code;
}
