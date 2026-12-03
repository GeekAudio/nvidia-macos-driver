#include "cuda_runtime_api.h"
#include "cudnn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed: %s (%d)\n", #call, cudaGetErrorString(error_), \
              (int)error_);                                                    \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(call)                                                     \
  do {                                                                        \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s (%d)\n", #call,                        \
              cudnnGetErrorString(status_), (int)status_);                     \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

enum { kN = 2, kC = 2, kH = 2, kW = 3 };
static const int kADims[4] = {kN, kC, kH, kW};
static const int kAStrides[4] = {16, 8, 4, 1};
static const int kBDims[4] = {1, kC, 1, kW};
static const int kBStrides[4] = {8, 3, 3, 1};
static const int kCStrides[4] = {20, 9, 4, 1};
static const size_t kASize = 31;
static const size_t kBSize = 6;
static const size_t kCSize = 36;
static const float kGuard = -9876.5f;

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] +
         (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] +
         (size_t)w * (size_t)strides[3];
}

static float apply_op(cudnnOpTensorOp_t op, float a, float b) {
  switch (op) {
  case CUDNN_OP_TENSOR_ADD: return a + b;
  case CUDNN_OP_TENSOR_MUL: return a * b;
  case CUDNN_OP_TENSOR_MIN: return fminf(a, b);
  case CUDNN_OP_TENSOR_MAX: return fmaxf(a, b);
  case CUDNN_OP_TENSOR_SQRT: return sqrtf(a);
  case CUDNN_OP_TENSOR_NOT: return a == 0.0f ? 1.0f : 0.0f;
  }
  return NAN;
}

static int make_tensor(cudnnTensorDescriptor_t *descriptor,
                       const int dimensions[4], const int strides[4]) {
  return cudnnCreateTensorDescriptor(descriptor) == CUDNN_STATUS_SUCCESS &&
         cudnnSetTensorNdDescriptor(*descriptor, CUDNN_DATA_FLOAT, 4,
                                    dimensions, strides) == CUDNN_STATUS_SUCCESS;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudnnOpTensorDescriptor_t op_desc = NULL;
  cudnnTensorDescriptor_t a_desc = NULL, b_desc = NULL, c_desc = NULL;
  cudaStream_t stream = NULL;
  float *device_a = NULL, *device_b = NULL, *device_c = NULL;
  float host_a[kASize], host_b[kBSize], host_c[kCSize], actual_c[kCSize];
  float expected_c[kCSize];
  int passed = 0;
  const float alpha1 = 0.5f, alpha2 = 2.0f, beta = -0.25f;
  const cudnnOpTensorOp_t operations[] = {
      CUDNN_OP_TENSOR_ADD, CUDNN_OP_TENSOR_MUL, CUDNN_OP_TENSOR_MIN,
      CUDNN_OP_TENSOR_MAX, CUDNN_OP_TENSOR_SQRT, CUDNN_OP_TENSOR_NOT};

  if (cudnnCreateOpTensorDescriptor(NULL) != CUDNN_STATUS_BAD_PARAM_NULL_POINTER ||
      cudnnGetOpTensorDescriptor(NULL, NULL, NULL, NULL) != CUDNN_STATUS_BAD_PARAM)
    goto cleanup;
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnCreateOpTensorDescriptor(&op_desc));
  if (cudnnGetOpTensorDescriptor(op_desc, NULL, NULL, NULL) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetOpTensorDescriptor(op_desc, (cudnnOpTensorOp_t)77, CUDNN_DATA_FLOAT,
                                 CUDNN_NOT_PROPAGATE_NAN) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetOpTensorDescriptor(op_desc, CUDNN_OP_TENSOR_ADD, CUDNN_DATA_DOUBLE,
                                 CUDNN_NOT_PROPAGATE_NAN) != CUDNN_STATUS_NOT_SUPPORTED ||
      !make_tensor(&a_desc, kADims, kAStrides) ||
      !make_tensor(&b_desc, kBDims, kBStrides) ||
      !make_tensor(&c_desc, kADims, kCStrides))
    goto cleanup;

  for (size_t i = 0; i < kASize; ++i)
    host_a[i] = kGuard;
  for (size_t i = 0; i < kBSize; ++i)
    host_b[i] = kGuard;
  for (size_t i = 0; i < kCSize; ++i)
    host_c[i] = kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t index = offset4(kAStrides, n, c, h, w);
          host_a[index] = 1.0f + (float)(n * 12 + c * 6 + h * 3 + w) * 0.125f;
        }
  for (int c = 0; c < kC; ++c)
    for (int w = 0; w < kW; ++w)
      host_b[offset4(kBStrides, 0, c, 0, w)] = 0.5f + (float)(c * 3 + w) * 0.25f;

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(host_a)));
  CHECK_CUDA(cudaMalloc((void **)&device_b, sizeof(host_b)));
  CHECK_CUDA(cudaMalloc((void **)&device_c, sizeof(host_c)));
  CHECK_CUDA(cudaMemcpyAsync(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice, stream));

  for (size_t op_index = 0;
       op_index < sizeof(operations) / sizeof(operations[0]); ++op_index) {
    const cudnnOpTensorOp_t op = operations[op_index];
    CHECK_CUDNN(cudnnSetOpTensorDescriptor(op_desc, op, CUDNN_DATA_FLOAT,
                                           CUDNN_PROPAGATE_NAN));
    cudnnOpTensorOp_t got_op = (cudnnOpTensorOp_t)-1;
    cudnnDataType_t got_type = CUDNN_DATA_DOUBLE;
    cudnnNanPropagation_t got_nan = CUDNN_NOT_PROPAGATE_NAN;
    CHECK_CUDNN(cudnnGetOpTensorDescriptor(op_desc, &got_op, &got_type, &got_nan));
    if (got_op != op || got_type != CUDNN_DATA_FLOAT ||
        got_nan != CUDNN_PROPAGATE_NAN)
      goto cleanup;

    for (size_t i = 0; i < kCSize; ++i)
      host_c[i] = (i % 2 == 0) ? 0.75f : -0.5f;
    memcpy(expected_c, host_c, sizeof(host_c));
    for (int n = 0; n < kN; ++n)
      for (int c = 0; c < kC; ++c)
        for (int h = 0; h < kH; ++h)
          for (int w = 0; w < kW; ++w) {
            const size_t ai = offset4(kAStrides, n, c, h, w);
            const size_t bi = offset4(kBStrides, 0, c, 0, w);
            const size_t ci = offset4(kCStrides, n, c, h, w);
            const float left = alpha1 * host_a[ai];
            const float right = alpha2 * host_b[bi];
            expected_c[ci] = apply_op(op, left, right) + beta * host_c[ci];
          }
    CHECK_CUDA(cudaMemcpyAsync(device_c, host_c, sizeof(host_c), cudaMemcpyHostToDevice, stream));
    CHECK_CUDNN(cudnnOpTensor(handle, op_desc, &alpha1, a_desc, device_a,
                              &alpha2, b_desc, device_b, &beta, c_desc, device_c));
    CHECK_CUDA(cudaMemcpyAsync(actual_c, device_c, sizeof(actual_c), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < kCSize; ++i) {
      if (fabsf(actual_c[i] - expected_c[i]) > 1.0e-6f) {
        fprintf(stderr, "op %d mismatch at storage offset %zu: %.8g != %.8g\n",
                (int)op, i, actual_c[i], expected_c[i]);
        goto cleanup;
      }
    }
    printf("PASS cudnnOpTensor op=%d broadcast=1\n", (int)op);
  }
  passed = 1;

cleanup:
  if (device_c)
    cudaFree(device_c);
  if (device_b)
    cudaFree(device_b);
  if (device_a)
    cudaFree(device_a);
  if (stream)
    cudaStreamDestroy(stream);
  if (c_desc)
    cudnnDestroyTensorDescriptor(c_desc);
  if (b_desc)
    cudnnDestroyTensorDescriptor(b_desc);
  if (a_desc)
    cudnnDestroyTensorDescriptor(a_desc);
  if (op_desc)
    cudnnDestroyOpTensorDescriptor(op_desc);
  if (handle && cudnnDestroy(handle) != CUDNN_STATUS_SUCCESS)
    passed = 0;
  return passed ? 0 : 1;
}
