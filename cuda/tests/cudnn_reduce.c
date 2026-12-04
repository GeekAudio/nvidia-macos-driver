#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cudnn.h"
#include "cuda_runtime_api.h"

#define REQUIRE(condition, ...)                                                \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "FAIL: ");                                               \
      fprintf(stderr, __VA_ARGS__);                                            \
      fputc('\n', stderr);                                                     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(call)                                                      \
  do {                                                                         \
    const cudnnStatus_t status = (call);                                       \
    if (status != CUDNN_STATUS_SUCCESS) {                                      \
      fprintf(stderr, "%s:%d: %s returned %d (%s)\n", __FILE__, __LINE__,   \
              #call, (int)status, cudnnGetErrorString(status));                \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    const cudaError_t status = (call);                                         \
    if (status != cudaSuccess) {                                               \
      fprintf(stderr, "%s:%d: %s returned %d (%s)\n", __FILE__, __LINE__,   \
              #call, (int)status, cudaGetErrorString(status));                 \
      return 1;                                                                \
    }                                                                          \
  } while (0)

enum { INPUT_FLOATS = 80, OUTPUT_FLOATS = 14 };
enum { LOGICAL_OUTPUTS = 4 };

static const int kInputDimensions[4] = {2, 2, 3, 2};
static const int kInputStrides[4] = {48, 20, 5, 1};
static const int kOutputDimensions[4] = {2, 1, 1, 2};
static const int kOutputStrides[4] = {12, 4, 4, 1};

static size_t input_offset(int n, int c, int h, int w) {
  return (size_t)n * 48u + (size_t)c * 20u + (size_t)h * 5u + (size_t)w;
}

static size_t output_offset(int n, int w) {
  return (size_t)n * 12u + (size_t)w;
}

static float sample_value(int n, int c, int h, int w) {
  const int logical_index = ((n * 2 + c) * 3 + h) * 2 + w;
  return (float)(logical_index + 1) * 0.25f;
}

static void fill_input(float input[INPUT_FLOATS]) {
  for (int i = 0; i < INPUT_FLOATS; ++i)
    input[i] = -777.0f;
  for (int n = 0; n < 2; ++n)
    for (int c = 0; c < 2; ++c)
      for (int h = 0; h < 3; ++h)
        for (int w = 0; w < 2; ++w)
          input[input_offset(n, c, h, w)] = sample_value(n, c, h, w);
}

static float reference_reduce(cudnnReduceTensorOp_t operation, int n, int w,
                              float alpha, bool propagate_nan,
                              const float input[INPUT_FLOATS]) {
  /* NVIDIA's contract scales the completed reduction, not each input. */
  float value = 0.0f;
  uint32_t count = 0;
  switch (operation) {
  case CUDNN_REDUCE_TENSOR_MUL:
    value = 1.0f;
    break;
  case CUDNN_REDUCE_TENSOR_MIN:
    value = INFINITY;
    break;
  case CUDNN_REDUCE_TENSOR_MAX:
    value = -INFINITY;
    break;
  default:
    break;
  }
  for (int c = 0; c < 2; ++c) {
    for (int h = 0; h < 3; ++h) {
      const float source = input[input_offset(n, c, h, w)];
      const float input_value = source;
      const bool is_minmax = operation == CUDNN_REDUCE_TENSOR_MIN ||
                             operation == CUDNN_REDUCE_TENSOR_MAX;
      if (isnan(input_value) && is_minmax) {
        if (propagate_nan)
          return NAN;
        continue;
      }
      if (isnan(input_value) && operation == CUDNN_REDUCE_TENSOR_AMAX)
        return NAN;
      ++count;
      switch (operation) {
      case CUDNN_REDUCE_TENSOR_ADD:
      case CUDNN_REDUCE_TENSOR_AVG:
        value += input_value;
        break;
      case CUDNN_REDUCE_TENSOR_MUL:
        value *= input_value;
        break;
      case CUDNN_REDUCE_TENSOR_MIN:
        if (input_value < value)
          value = input_value;
        break;
      case CUDNN_REDUCE_TENSOR_MAX:
        if (input_value > value)
          value = input_value;
        break;
      case CUDNN_REDUCE_TENSOR_AMAX:
        if (fabsf(input_value) > value)
          value = fabsf(input_value);
        break;
      case CUDNN_REDUCE_TENSOR_NORM1:
        value += fabsf(input_value);
        break;
      case CUDNN_REDUCE_TENSOR_NORM2:
        value += input_value * input_value;
        break;
      default:
        break;
      }
    }
  }
  if (operation == CUDNN_REDUCE_TENSOR_AVG && count != 0)
    value /= (float)count;
  if (operation == CUDNN_REDUCE_TENSOR_NORM2)
    value = sqrtf(value);
  return alpha * value;
}

static uint32_t reference_reduce_index(cudnnReduceTensorOp_t operation, int n,
                                       int w, bool propagate_nan,
                                       const float input[INPUT_FLOATS]) {
  /* MIN/MAX indices identify extrema in unscaled A. */
  float best = operation == CUDNN_REDUCE_TENSOR_MIN ? INFINITY : -INFINITY;
  uint32_t best_index = UINT32_MAX;
  for (int c = 0; c < 2; ++c) {
    for (int h = 0; h < 3; ++h) {
      const uint32_t flat_index = (uint32_t)(c * 3 + h);
      const float value = input[input_offset(n, c, h, w)];
      if (isnan(value)) {
        if (propagate_nan)
          return flat_index;
        continue;
      }
      if (best_index == UINT32_MAX ||
          (operation == CUDNN_REDUCE_TENSOR_MIN && value < best) ||
          (operation == CUDNN_REDUCE_TENSOR_MAX && value > best)) {
        best = value;
        best_index = flat_index;
      }
    }
  }
  return best_index;
}

static bool close_enough(float actual, float expected) {
  const float scale = fmaxf(1.0f, fabsf(expected));
  return fabsf(actual - expected) <= 2.0e-6f * scale;
}

static int configure_reduce(cudnnReduceTensorDescriptor_t descriptor,
                            cudnnReduceTensorOp_t operation,
                            cudnnNanPropagation_t nan) {
  return cudnnSetReduceTensorDescriptor(
      descriptor, operation, CUDNN_DATA_FLOAT, nan,
      CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES);
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t input_desc = NULL;
  cudnnTensorDescriptor_t output_desc = NULL;
  cudnnReduceTensorDescriptor_t reduce_desc = NULL;
  float *device_input = NULL;
  float *device_output = NULL;
  uint32_t *device_indices = NULL;
  float host_input[INPUT_FLOATS];
  float host_output[OUTPUT_FLOATS];
  uint32_t host_indices[LOGICAL_OUTPUTS];
  const float alpha = 1.25f;
  const float beta = -0.5f;
  const float zero_beta = 0.0f;
  const cudnnReduceTensorOp_t operations[] = {
      CUDNN_REDUCE_TENSOR_ADD,  CUDNN_REDUCE_TENSOR_MUL,
      CUDNN_REDUCE_TENSOR_MIN,  CUDNN_REDUCE_TENSOR_MAX,
      CUDNN_REDUCE_TENSOR_AMAX, CUDNN_REDUCE_TENSOR_AVG,
      CUDNN_REDUCE_TENSOR_NORM1, CUDNN_REDUCE_TENSOR_NORM2};

  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&input_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&output_desc));
  CHECK_CUDNN(cudnnCreateReduceTensorDescriptor(&reduce_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(
      input_desc, CUDNN_DATA_FLOAT, 4, kInputDimensions, kInputStrides));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(
      output_desc, CUDNN_DATA_FLOAT, 4, kOutputDimensions, kOutputStrides));
  CHECK_CUDA(cudaMalloc((void **)&device_input, sizeof(host_input)));
  CHECK_CUDA(cudaMalloc((void **)&device_output, sizeof(host_output)));
  CHECK_CUDA(cudaMalloc((void **)&device_indices, sizeof(host_indices)));
  fill_input(host_input);

  for (size_t operation_index = 0;
       operation_index < sizeof(operations) / sizeof(operations[0]);
       ++operation_index) {
    const cudnnReduceTensorOp_t operation = operations[operation_index];
    CHECK_CUDNN(configure_reduce(reduce_desc, operation,
                                 CUDNN_NOT_PROPAGATE_NAN));
    size_t workspace_size = SIZE_MAX;
    size_t indices_size = SIZE_MAX;
    CHECK_CUDNN(cudnnGetReductionWorkspaceSize(
        handle, reduce_desc, input_desc, output_desc, &workspace_size));
    CHECK_CUDNN(cudnnGetReductionIndicesSize(
        handle, reduce_desc, input_desc, output_desc, &indices_size));
    REQUIRE(workspace_size == 0 && indices_size == 0,
            "op %d should require no temporary or indices storage",
            (int)operation);

    for (int i = 0; i < OUTPUT_FLOATS; ++i)
      host_output[i] = 913.0f;
    host_output[output_offset(0, 0)] = 0.5f;
    host_output[output_offset(0, 1)] = 0.75f;
    host_output[output_offset(1, 0)] = 1.0f;
    host_output[output_offset(1, 1)] = 1.25f;
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_output, host_output, sizeof(host_output),
                          cudaMemcpyHostToDevice));
    CHECK_CUDNN(cudnnReduceTensor(
        handle, reduce_desc, NULL, 0, NULL, 0, &alpha, input_desc,
        device_input, &beta, output_desc, device_output));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost));

    for (int n = 0; n < 2; ++n) {
      for (int w = 0; w < 2; ++w) {
        const size_t offset = output_offset(n, w);
        const float prior = 0.5f + 0.25f * (float)(n * 2 + w);
        const float reduced =
            reference_reduce(operation, n, w, alpha, false, host_input);
        const float expected = reduced + beta * prior;
        REQUIRE(close_enough(host_output[offset], expected),
                "op %d output (%d,%d): got %.9g, expected %.9g",
                (int)operation, n, w, host_output[offset], expected);
      }
    }
    for (int i = 0; i < OUTPUT_FLOATS; ++i) {
      const bool logical_output = i == 0 || i == 1 || i == 12 || i == 13;
      if (!logical_output)
        REQUIRE(host_output[i] == 913.0f,
                "op %d changed output padding at %d", (int)operation, i);
    }
  }

  const float negative_alpha = -0.75f;
  for (int operation_index = 0; operation_index < 2; ++operation_index) {
    const cudnnReduceTensorOp_t operation =
        operation_index == 0 ? CUDNN_REDUCE_TENSOR_MIN
                             : CUDNN_REDUCE_TENSOR_MAX;
    CHECK_CUDNN(configure_reduce(reduce_desc, operation,
                                 CUDNN_NOT_PROPAGATE_NAN));
    for (int i = 0; i < OUTPUT_FLOATS; ++i)
      host_output[i] = 0.0f;
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_output, host_output, sizeof(host_output),
                          cudaMemcpyHostToDevice));
    CHECK_CUDNN(cudnnReduceTensor(
        handle, reduce_desc, NULL, 0, NULL, 0, &negative_alpha, input_desc,
        device_input, &zero_beta, output_desc, device_output));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost));
    for (int n = 0; n < 2; ++n)
      for (int w = 0; w < 2; ++w)
        REQUIRE(close_enough(
                    host_output[output_offset(n, w)],
                    reference_reduce(operation, n, w, negative_alpha, false,
                                     host_input)),
                "op %d with negative alpha at (%d,%d) is incorrect",
                (int)operation, n, w);
  }

  CHECK_CUDNN(configure_reduce(reduce_desc, CUDNN_REDUCE_TENSOR_MAX,
                               CUDNN_PROPAGATE_NAN));
  host_input[input_offset(0, 1, 1, 0)] = NAN;
  for (int i = 0; i < OUTPUT_FLOATS; ++i)
    host_output[i] = 0.0f;
  CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(device_output, host_output, sizeof(host_output),
                        cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnReduceTensor(
      handle, reduce_desc, NULL, 0, NULL, 0, &alpha, input_desc, device_input,
      &zero_beta, output_desc, device_output));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                        cudaMemcpyDeviceToHost));
  REQUIRE(isnan(host_output[output_offset(0, 0)]),
          "PROPAGATE_NAN must produce NaN for an affected output");
  REQUIRE(close_enough(host_output[output_offset(0, 1)],
                       reference_reduce(CUDNN_REDUCE_TENSOR_MAX, 0, 1,
                                        alpha, true, host_input)),
          "NaN in one reduction must not affect another output");

  CHECK_CUDNN(configure_reduce(reduce_desc, CUDNN_REDUCE_TENSOR_MAX,
                               CUDNN_NOT_PROPAGATE_NAN));
  for (int i = 0; i < OUTPUT_FLOATS; ++i)
    host_output[i] = 0.0f;
  CHECK_CUDA(cudaMemcpy(device_output, host_output, sizeof(host_output),
                        cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnReduceTensor(
      handle, reduce_desc, NULL, 0, NULL, 0, &alpha, input_desc, device_input,
      &zero_beta, output_desc, device_output));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                        cudaMemcpyDeviceToHost));
  REQUIRE(close_enough(
              host_output[output_offset(0, 0)],
              reference_reduce(CUDNN_REDUCE_TENSOR_MAX, 0, 0, alpha, false,
                               host_input)),
          "NOT_PROPAGATE_NAN must ignore NaN input values");

  CHECK_CUDNN(configure_reduce(reduce_desc, CUDNN_REDUCE_TENSOR_ADD,
                               CUDNN_NOT_PROPAGATE_NAN));
  for (int i = 0; i < OUTPUT_FLOATS; ++i)
    host_output[i] = 0.0f;
  CHECK_CUDA(cudaMemcpy(device_output, host_output, sizeof(host_output),
                        cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnReduceTensor(
      handle, reduce_desc, NULL, 0, NULL, 0, &alpha, input_desc, device_input,
      &zero_beta, output_desc, device_output));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                        cudaMemcpyDeviceToHost));
  REQUIRE(isnan(host_output[output_offset(0, 0)]),
          "nanOpt must not suppress NaNs for ADD");

  CHECK_CUDNN(cudnnSetReduceTensorDescriptor(
      reduce_desc, CUDNN_REDUCE_TENSOR_MIN, CUDNN_DATA_FLOAT,
      CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_FLATTENED_INDICES,
      CUDNN_32BIT_INDICES));
  size_t workspace_size = SIZE_MAX;
  size_t indices_size = SIZE_MAX;
  CHECK_CUDNN(cudnnGetReductionWorkspaceSize(
      handle, reduce_desc, input_desc, output_desc, &workspace_size));
  CHECK_CUDNN(cudnnGetReductionIndicesSize(
      handle, reduce_desc, input_desc, output_desc, &indices_size));
  REQUIRE(workspace_size == 0 && indices_size == sizeof(host_indices),
          "MIN indices should need 4 bytes per logical output; workspace=%zu indices=%zu",
          workspace_size, indices_size);

  fill_input(host_input);
  /* Equal extrema across two reduced axes verify flattened, first-wins ties. */
  host_input[input_offset(0, 0, 0, 0)] = -9.0f;
  host_input[input_offset(0, 1, 0, 0)] = -9.0f;
  host_input[input_offset(1, 0, 2, 1)] = 100.0f;
  host_input[input_offset(1, 1, 2, 1)] = 100.0f;
  for (int operation_index = 0; operation_index < 2; ++operation_index) {
    const cudnnReduceTensorOp_t operation =
        operation_index == 0 ? CUDNN_REDUCE_TENSOR_MIN
                             : CUDNN_REDUCE_TENSOR_MAX;
    CHECK_CUDNN(cudnnSetReduceTensorDescriptor(
        reduce_desc, operation, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_FLATTENED_INDICES, CUDNN_32BIT_INDICES));
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(device_output, 0, sizeof(host_output)));
    CHECK_CUDA(cudaMemset(device_indices, 0xff, sizeof(host_indices)));
    CHECK_CUDNN(cudnnReduceTensor(
        handle, reduce_desc, device_indices, sizeof(host_indices), NULL, 0,
        &negative_alpha, input_desc, device_input, &zero_beta, output_desc,
        device_output));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_indices, device_indices, sizeof(host_indices),
                          cudaMemcpyDeviceToHost));
    for (int n = 0; n < 2; ++n) {
      for (int w = 0; w < 2; ++w) {
        const size_t logical_index = (size_t)n * 2u + (size_t)w;
        const size_t offset = output_offset(n, w);
        const uint32_t expected_index =
            reference_reduce_index(operation, n, w, false, host_input);
        const float expected_value =
            reference_reduce(operation, n, w, negative_alpha, false,
                             host_input);
        REQUIRE(host_indices[logical_index] == expected_index,
                "op %d index (%d,%d): got %u, expected %u", (int)operation,
                n, w, host_indices[logical_index], expected_index);
        REQUIRE(close_enough(host_output[offset], expected_value),
                "op %d indexed output (%d,%d): got %.9g, expected %.9g",
                (int)operation, n, w, host_output[offset], expected_value);
      }
    }
    if (operation == CUDNN_REDUCE_TENSOR_MIN) {
      REQUIRE(host_indices[0] == 0,
              "MIN tie must select the first reduced flat index, got %u",
              host_indices[0]);
    } else {
      REQUIRE(host_indices[3] == 2,
              "MAX tie over C/H axes must flatten to index 2, got %u",
              host_indices[3]);
    }
  }

  CHECK_CUDNN(cudnnSetReduceTensorDescriptor(
      reduce_desc, CUDNN_REDUCE_TENSOR_MAX, CUDNN_DATA_FLOAT,
      CUDNN_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_FLATTENED_INDICES,
      CUDNN_32BIT_INDICES));
  fill_input(host_input);
  host_input[input_offset(0, 0, 1, 0)] = NAN;
  host_input[input_offset(0, 1, 1, 0)] = NAN;
  CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(device_output, 0, sizeof(host_output)));
  CHECK_CUDNN(cudnnReduceTensor(
      handle, reduce_desc, device_indices, sizeof(host_indices), NULL, 0,
      &alpha, input_desc, device_input, &zero_beta, output_desc, device_output));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(host_indices, device_indices, sizeof(host_indices),
                        cudaMemcpyDeviceToHost));
  REQUIRE(isnan(host_output[output_offset(0, 0)]) && host_indices[0] == 1,
          "PROPAGATE_NAN should output NaN and the first NaN flat index");

  CHECK_CUDNN(cudnnSetReduceTensorDescriptor(
      reduce_desc, CUDNN_REDUCE_TENSOR_MIN, CUDNN_DATA_FLOAT,
      CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_FLATTENED_INDICES,
      CUDNN_32BIT_INDICES));
  fill_input(host_input);
  host_input[input_offset(0, 0, 0, 0)] = NAN;
  CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(device_output, 0, sizeof(host_output)));
  CHECK_CUDNN(cudnnReduceTensor(
      handle, reduce_desc, device_indices, sizeof(host_indices), NULL, 0,
      &alpha, input_desc, device_input, &zero_beta, output_desc, device_output));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(host_indices, device_indices, sizeof(host_indices),
                        cudaMemcpyDeviceToHost));
  REQUIRE(host_indices[0] == reference_reduce_index(
                                 CUDNN_REDUCE_TENSOR_MIN, 0, 0, false,
                                 host_input),
          "NOT_PROPAGATE_NAN should return the winning non-NaN flat index");

  const cudnnStatus_t short_indices_status = cudnnReduceTensor(
      handle, reduce_desc, device_indices, sizeof(host_indices) - 1u, NULL, 0,
      &alpha, input_desc, device_input, &zero_beta, output_desc, device_output);
  REQUIRE(short_indices_status == CUDNN_STATUS_INVALID_VALUE,
          "undersized indices buffer should return INVALID_VALUE, got %d",
          (int)short_indices_status);
  const cudnnStatus_t null_indices_status = cudnnReduceTensor(
      handle, reduce_desc, NULL, sizeof(host_indices), NULL, 0, &alpha,
      input_desc, device_input, &zero_beta, output_desc, device_output);
  REQUIRE(null_indices_status == CUDNN_STATUS_BAD_PARAM_NULL_POINTER,
          "null indices buffer should return BAD_PARAM_NULL_POINTER, got %d",
          (int)null_indices_status);

  const cudnnIndicesType_t unsupported_index_types[] = {
      CUDNN_8BIT_INDICES, CUDNN_16BIT_INDICES, CUDNN_64BIT_INDICES};
  for (size_t index = 0;
       index < sizeof(unsupported_index_types) /
                   sizeof(unsupported_index_types[0]);
       ++index) {
    const cudnnStatus_t unsupported_width_status = cudnnSetReduceTensorDescriptor(
        reduce_desc, CUDNN_REDUCE_TENSOR_MIN, CUDNN_DATA_FLOAT,
        CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_FLATTENED_INDICES,
        unsupported_index_types[index]);
    REQUIRE(unsupported_width_status == CUDNN_STATUS_NOT_SUPPORTED,
            "index type %d should return NOT_SUPPORTED, got %d",
            (int)unsupported_index_types[index], (int)unsupported_width_status);
  }
  CHECK_CUDNN(cudnnSetReduceTensorDescriptor(
      reduce_desc, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT,
      CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_FLATTENED_INDICES,
      CUDNN_32BIT_INDICES));
  const cudnnStatus_t non_minmax_query_status = cudnnGetReductionIndicesSize(
      handle, reduce_desc, input_desc, output_desc, &indices_size);
  REQUIRE(non_minmax_query_status == CUDNN_STATUS_NOT_SUPPORTED,
          "indices for ADD should return NOT_SUPPORTED, got %d",
          (int)non_minmax_query_status);
  const cudnnStatus_t non_minmax_reduce_status = cudnnReduceTensor(
      handle, reduce_desc, device_indices, sizeof(host_indices), NULL, 0,
      &alpha, input_desc, device_input, &zero_beta, output_desc, device_output);
  REQUIRE(non_minmax_reduce_status == CUDNN_STATUS_NOT_SUPPORTED,
          "indices for ADD should return NOT_SUPPORTED, got %d",
          (int)non_minmax_reduce_status);

  CHECK_CUDNN(configure_reduce(reduce_desc, CUDNN_REDUCE_TENSOR_MIN,
                               CUDNN_NOT_PROPAGATE_NAN));
  const cudnnStatus_t no_indices_status = cudnnGetReductionIndicesSize(
      handle, reduce_desc, input_desc, output_desc, &indices_size);
  REQUIRE(no_indices_status == CUDNN_STATUS_SUCCESS && indices_size == 0,
          "NO_INDICES should require zero index bytes");

  cudnnReduceTensorOp_t got_operation;
  cudnnDataType_t got_compute_type;
  cudnnNanPropagation_t got_nan;
  cudnnReduceTensorIndices_t got_indices;
  cudnnIndicesType_t got_indices_type;
  CHECK_CUDNN(cudnnGetReduceTensorDescriptor(
      reduce_desc, &got_operation, &got_compute_type, &got_nan, &got_indices,
      &got_indices_type));
  REQUIRE(got_operation == CUDNN_REDUCE_TENSOR_MIN &&
              got_compute_type == CUDNN_DATA_FLOAT &&
              got_nan == CUDNN_NOT_PROPAGATE_NAN &&
              got_indices == CUDNN_REDUCE_TENSOR_NO_INDICES &&
              got_indices_type == CUDNN_32BIT_INDICES,
          "failed unsupported Set must preserve the initialized descriptor");
  const cudnnStatus_t mul_no_zeros_status = configure_reduce(
      reduce_desc, CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS,
      CUDNN_NOT_PROPAGATE_NAN);
  REQUIRE(mul_no_zeros_status == CUDNN_STATUS_NOT_SUPPORTED,
          "MUL_NO_ZEROS should be explicitly unsupported, got %d",
          (int)mul_no_zeros_status);

  CHECK_CUDA(cudaFree(device_indices));
  CHECK_CUDA(cudaFree(device_output));
  CHECK_CUDA(cudaFree(device_input));
  CHECK_CUDNN(cudnnDestroyReduceTensorDescriptor(reduce_desc));
  CHECK_CUDNN(cudnnDestroyTensorDescriptor(output_desc));
  CHECK_CUDNN(cudnnDestroyTensorDescriptor(input_desc));
  CHECK_CUDNN(cudnnDestroy(handle));
  puts("cuDNN FP32 reduce passed: ops, strided axes, alpha/beta, NaNs, padding, sizes, flattened indices");
  return 0;
}
