#include "cudnn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define REQUIRE(condition, message)                                             \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "FAIL: %s\n", message);                                  \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

#define REQUIRE_STATUS(expression, expected, message)                          \
  do {                                                                          \
    const cudnnStatus_t actual_status = (expression);                           \
    if (actual_status != (expected)) {                                          \
      fprintf(stderr, "FAIL: %s (status %d, expected %d)\n", message,          \
              (int)actual_status, (int)(expected));                             \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

static int verify_derived_descriptor(cudnnTensorDescriptor_t descriptor,
                                     cudnnDataType_t expected_type,
                                     int expected_rank,
                                     const int expected_dimensions[]) {
  cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
  int rank = 0;
  int dimensions[5] = {0};
  int strides[5] = {0};
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, 5, &data_type, &rank, dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS || data_type != expected_type ||
      rank != expected_rank) {
    fprintf(stderr, "FAIL: derived descriptor metadata (status %d, type %d, rank %d)\n",
            (int)status, (int)data_type, rank);
    return 1;
  }
  for (int axis = 0; axis < rank; ++axis) {
    if (dimensions[axis] != expected_dimensions[axis]) {
      fprintf(stderr, "FAIL: derived dimension %d is %d, expected %d\n", axis,
              dimensions[axis], expected_dimensions[axis]);
      return 1;
    }
  }
  return 0;
}

static int test_derive_norm_descriptor(void) {
  cudnnTensorDescriptor_t x_desc = NULL;
  cudnnTensorDescriptor_t scale_bias_desc = NULL;
  cudnnTensorDescriptor_t mean_var_desc = NULL;
  REQUIRE_STATUS(cudnnCreateTensorDescriptor(&x_desc), CUDNN_STATUS_SUCCESS,
                 "create norm input descriptor");
  REQUIRE_STATUS(cudnnCreateTensorDescriptor(&scale_bias_desc),
                 CUDNN_STATUS_SUCCESS, "create scale/bias descriptor");
  REQUIRE_STATUS(cudnnCreateTensorDescriptor(&mean_var_desc),
                 CUDNN_STATUS_SUCCESS, "create mean/variance descriptor");

  const int input4[] = {2, 3, 5, 7};
  REQUIRE_STATUS(cudnnSetTensorNdDescriptorEx(
                     x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 4, input4),
                 CUDNN_STATUS_SUCCESS, "configure rank-4 input");
  REQUIRE_STATUS(cudnnDeriveNormTensorDescriptor(
                     scale_bias_desc, mean_var_desc, x_desc,
                     CUDNN_NORM_PER_ACTIVATION, 1),
                 CUDNN_STATUS_SUCCESS, "derive rank-4 per-activation shape");
  const int activation4[] = {1, 3, 5, 7};
  REQUIRE(verify_derived_descriptor(scale_bias_desc, CUDNN_DATA_FLOAT, 4,
                                    activation4) == 0,
          "rank-4 per-activation dimensions");
  REQUIRE(verify_derived_descriptor(mean_var_desc, CUDNN_DATA_FLOAT, 4,
                                    activation4) == 0,
          "rank-4 mean/variance dimensions");

  REQUIRE_STATUS(cudnnDeriveNormTensorDescriptor(
                     scale_bias_desc, mean_var_desc, x_desc,
                     CUDNN_NORM_PER_CHANNEL, 1),
                 CUDNN_STATUS_SUCCESS, "derive rank-4 per-channel shape");
  const int channel4[] = {1, 3, 1, 1};
  REQUIRE(verify_derived_descriptor(scale_bias_desc, CUDNN_DATA_FLOAT, 4,
                                    channel4) == 0,
          "rank-4 per-channel dimensions");

  const int input5[] = {2, 3, 4, 5, 6};
  REQUIRE_STATUS(cudnnSetTensorNdDescriptorEx(
                     x_desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, 5, input5),
                 CUDNN_STATUS_SUCCESS, "configure rank-5 half input");
  REQUIRE_STATUS(cudnnDeriveNormTensorDescriptor(
                     scale_bias_desc, mean_var_desc, x_desc,
                     CUDNN_NORM_PER_ACTIVATION, 1),
                 CUDNN_STATUS_SUCCESS, "derive rank-5 per-activation shape");
  const int activation5[] = {1, 3, 4, 5, 6};
  REQUIRE(verify_derived_descriptor(scale_bias_desc, CUDNN_DATA_FLOAT, 5,
                                    activation5) == 0,
          "rank-5 per-activation dimensions and half promotion");
  REQUIRE_STATUS(cudnnDeriveNormTensorDescriptor(
                     scale_bias_desc, mean_var_desc, x_desc,
                     CUDNN_NORM_PER_CHANNEL, 1),
                 CUDNN_STATUS_SUCCESS, "derive rank-5 per-channel shape");
  const int channel5[] = {1, 3, 1, 1, 1};
  REQUIRE(verify_derived_descriptor(scale_bias_desc, CUDNN_DATA_FLOAT, 5,
                                    channel5) == 0,
          "rank-5 per-channel dimensions and half promotion");
  {
    cudnnDataType_t type = CUDNN_DATA_FLOAT;
    int rank = 0;
    int dimensions[5] = {0};
    int strides[5] = {0};
    REQUIRE_STATUS(cudnnGetTensorNdDescriptor(
                       scale_bias_desc, 5, &type, &rank, dimensions, strides),
                   CUDNN_STATUS_SUCCESS,
                   "query rank-5 channel-last strides");
    REQUIRE(strides[1] == 1, "preserve channel-last parameter layout");
  }
  REQUIRE_STATUS(cudnnDeriveNormTensorDescriptor(
                     scale_bias_desc, mean_var_desc, x_desc,
                     CUDNN_NORM_PER_CHANNEL, 2),
                 CUDNN_STATUS_BAD_PARAM, "reject unsupported group count");

  (void)cudnnDestroyTensorDescriptor(mean_var_desc);
  (void)cudnnDestroyTensorDescriptor(scale_bias_desc);
  (void)cudnnDestroyTensorDescriptor(x_desc);
  return 0;
}

static int test_transform_filter(void) {
  const int k = 2;
  const int c = 3;
  const int r = 2;
  const int s = 2;
  const size_t elements = (size_t)k * (size_t)c * (size_t)r * (size_t)s;
  const size_t bytes = elements * sizeof(float);
  float source[24];
  float initial_dest[24];
  float result[24] = {0};
  float expected[24] = {0};
  for (size_t index = 0; index < elements; ++index) {
    source[index] = (float)(index + 1);
    initial_dest[index] = -2.0f;
  }

  const float alpha = 0.5f;
  const float beta = 0.25f;
  for (int out = 0; out < k; ++out) {
    for (int row = 0; row < r; ++row) {
      for (int column = 0; column < s; ++column) {
        for (int channel = 0; channel < c; ++channel) {
          const size_t source_index =
              (((size_t)out * (size_t)c + (size_t)channel) * (size_t)r +
               (size_t)row) *
                  (size_t)s +
              (size_t)column;
          const size_t dest_index =
              (((size_t)out * (size_t)r + (size_t)row) * (size_t)s +
               (size_t)column) *
                  (size_t)c +
              (size_t)channel;
          expected[dest_index] = alpha * source[source_index] +
                                 beta * initial_dest[dest_index];
        }
      }
    }
  }

  cudnnHandle_t handle = NULL;
  cudnnFilterDescriptor_t src_filter_desc = NULL;
  cudnnFilterDescriptor_t dest_filter_desc = NULL;
  cudnnTensorTransformDescriptor_t transform_desc = NULL;
  float *device_src = NULL;
  float *device_dest = NULL;
  REQUIRE_STATUS(cudnnCreate(&handle), CUDNN_STATUS_SUCCESS,
                 "create cuDNN handle for filter regression");
  REQUIRE_STATUS(cudnnCreateFilterDescriptor(&src_filter_desc),
                 CUDNN_STATUS_SUCCESS, "create source filter descriptor");
  REQUIRE_STATUS(cudnnCreateFilterDescriptor(&dest_filter_desc),
                 CUDNN_STATUS_SUCCESS, "create destination filter descriptor");
  REQUIRE_STATUS(cudnnSetFilter4dDescriptor(
                     src_filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                     k, c, r, s),
                 CUDNN_STATUS_SUCCESS, "configure KCRS source filter");
  REQUIRE_STATUS(cudnnSetFilter4dDescriptor(
                     dest_filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC,
                     k, c, r, s),
                 CUDNN_STATUS_SUCCESS, "configure KRSC destination filter");
  REQUIRE_STATUS(cudnnCreateTensorTransformDescriptor(&transform_desc),
                 CUDNN_STATUS_SUCCESS, "create filter transform descriptor");
  const int32_t padding[4] = {0, 0, 0, 0};
  const uint32_t fold[2] = {0, 0};
  REQUIRE_STATUS(cudnnSetTensorTransformDescriptor(
                     transform_desc, 4, CUDNN_TENSOR_NHWC, padding, padding,
                     fold, CUDNN_TRANSFORM_FOLD),
                 CUDNN_STATUS_SUCCESS, "configure KCRS-to-KRSC transform");
  REQUIRE(cudaMalloc((void **)&device_src, bytes) == cudaSuccess,
          "allocate source device buffer");
  REQUIRE(cudaMalloc((void **)&device_dest, bytes) == cudaSuccess,
          "allocate destination device buffer");
  REQUIRE(cudaMemcpy(device_src, source, bytes, cudaMemcpyHostToDevice) ==
              cudaSuccess,
          "copy source filter to device");
  REQUIRE(cudaMemcpy(device_dest, initial_dest, bytes, cudaMemcpyHostToDevice) ==
              cudaSuccess,
          "initialize destination filter");
  REQUIRE_STATUS(cudnnTransformFilter(handle, transform_desc, &alpha,
                                      src_filter_desc, device_src, &beta,
                                      dest_filter_desc, device_dest),
                 CUDNN_STATUS_SUCCESS, "transform filter and blend alpha/beta");
  REQUIRE(cudaMemcpy(result, device_dest, bytes, cudaMemcpyDeviceToHost) ==
              cudaSuccess,
          "copy transformed filter to host");
  for (size_t index = 0; index < elements; ++index) {
    if (fabsf(result[index] - expected[index]) > 1.0e-6f) {
      fprintf(stderr, "FAIL: transformed filter element %zu is %.8g, expected %.8g\n",
              index, (double)result[index], (double)expected[index]);
      return 1;
    }
  }
  REQUIRE_STATUS(cudnnTransformFilter(handle, transform_desc, &alpha,
                                      src_filter_desc, device_src, &beta,
                                      dest_filter_desc, device_src),
                 CUDNN_STATUS_BAD_PARAM, "reject overlapping filter buffers");

  if (device_dest)
    (void)cudaFree(device_dest);
  if (device_src)
    (void)cudaFree(device_src);
  if (transform_desc)
    (void)cudnnDestroyTensorTransformDescriptor(transform_desc);
  if (dest_filter_desc)
    (void)cudnnDestroyFilterDescriptor(dest_filter_desc);
  if (src_filter_desc)
    (void)cudnnDestroyFilterDescriptor(src_filter_desc);
  if (handle)
    (void)cudnnDestroy(handle);
  return 0;
}

int main(void) {
  if (test_derive_norm_descriptor() != 0)
    return 1;
  if (test_transform_filter() != 0)
    return 1;
  puts("PASS: cuDNN norm derivation and filter transform regression");
  return 0;
}
