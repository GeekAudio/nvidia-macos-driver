#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  kInputElements = 18,
  kOutputElements = 5,
  kIndexElements = 4,
  kGuard = 0x5a5a5a5a
};

static int fail_status(const char *operation, int status) {
  fprintf(stderr, "%s failed with status %d\n", operation, status);
  return 1;
}

#define CUDA_CHECK(expression)                                                \
  do {                                                                        \
    const cudaError_t check_status = (expression);                            \
    if (check_status != cudaSuccess) {                                        \
      result = fail_status(#expression, (int)check_status);                   \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

#define CUDNN_CHECK(expression)                                               \
  do {                                                                        \
    const cudnnStatus_t check_status = (expression);                          \
    if (check_status != CUDNN_STATUS_SUCCESS) {                               \
      result = fail_status(#expression, (int)check_status);                   \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

static size_t element_size(cudnnDataType_t type) {
  return type == CUDNN_DATA_HALF ? sizeof(uint16_t) : sizeof(float);
}

static uint16_t float_to_half(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exponent = (bits >> 23) & 0xffu;
  uint32_t mantissa = bits & 0x7fffffu;

  if (exponent == 0xffu)
    return (uint16_t)(sign | 0x7c00u | (mantissa ? 0x0200u : 0u));
  const int half_exponent = (int)exponent - 127 + 15;
  if (half_exponent >= 31)
    return (uint16_t)(sign | 0x7c00u);
  if (half_exponent <= 0) {
    if (half_exponent < -10)
      return (uint16_t)sign;
    mantissa |= 0x800000u;
    const unsigned shift = (unsigned)(14 - half_exponent);
    uint32_t rounded = mantissa >> shift;
    const uint32_t remainder = mantissa & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (remainder > halfway ||
        (remainder == halfway && (rounded & 1u)))
      ++rounded;
    return (uint16_t)(sign | rounded);
  }

  uint32_t rounded = mantissa >> 13;
  const uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) {
    ++rounded;
    if (rounded == 0x400u) {
      rounded = 0;
      if (half_exponent + 1 >= 31)
        return (uint16_t)(sign | 0x7c00u);
      return (uint16_t)(sign | ((uint32_t)(half_exponent + 1) << 10));
    }
  }
  return (uint16_t)(sign | ((uint32_t)half_exponent << 10) | rounded);
}

static float half_to_float(uint16_t value) {
  const uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
  uint32_t exponent = (value >> 10) & 0x1fu;
  uint32_t mantissa = value & 0x03ffu;
  uint32_t bits;

  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((mantissa & 0x0400u) == 0) {
        mantissa <<= 1;
        ++shift;
      }
      mantissa &= 0x03ffu;
      exponent = (uint32_t)(127 - 15 - shift + 1);
      bits = sign | (exponent << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    exponent = exponent - 15 + 127;
    bits = sign | (exponent << 23) | (mantissa << 13);
  }

  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

static void store_value(void *buffer, cudnnDataType_t type, size_t index,
                        float value) {
  if (type == CUDNN_DATA_HALF)
    ((uint16_t *)buffer)[index] = float_to_half(value);
  else
    ((float *)buffer)[index] = value;
}

static float load_value(const void *buffer, cudnnDataType_t type, size_t index) {
  if (type == CUDNN_DATA_HALF)
    return half_to_float(((const uint16_t *)buffer)[index]);
  return ((const float *)buffer)[index];
}

static int output_matches(const void *output, cudnnDataType_t type,
                          float first, float second) {
  /* C has physical strides [4, 2, 2, 1]; values land at 0 and 2. */
  const size_t active[] = {0, 2};
  const float expected[] = {first, second};
  for (size_t index = 0; index < 2; ++index) {
    const float actual = load_value(output, type, active[index]);
    if (actual != expected[index]) {
      fprintf(stderr, "output[%zu] is %.9g, expected %.9g\n", active[index],
              actual, expected[index]);
      return 0;
    }
    if (type == CUDNN_DATA_HALF &&
        ((const uint16_t *)output)[active[index]] !=
            float_to_half(expected[index]))
      return 0;
  }
  return 1;
}

static int run_case(cudnnDataType_t input_type, cudnnDataType_t output_type,
                    cudnnReduceTensorOp_t operation, int use_indices,
                    float alpha, int beta_zero, const char *name) {
  static const int input_dimensions[4] = {1, 2, 2, 3};
  static const int input_strides[4] = {16, 7, 3, 1};
  static const int output_dimensions[4] = {1, 2, 1, 1};
  static const int output_strides[4] = {4, 2, 2, 1};
  static const float first_channel[6] = {1, 2, 3, 4, 5, 6};
  static const float second_channel[6] = {-1, -2, -3, -4, -5, -6};

  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t input_desc = NULL;
  cudnnTensorDescriptor_t output_desc = NULL;
  cudnnReduceTensorDescriptor_t reduce_desc = NULL;
  void *device_input = NULL;
  void *device_output = NULL;
  uint32_t *device_indices = NULL;
  int result = 1;
  const size_t input_bytes = element_size(input_type);
  const size_t output_bytes = element_size(output_type);
  unsigned char input[kInputElements * sizeof(float)];
  unsigned char input_original[kInputElements * sizeof(float)];
  unsigned char output[kOutputElements * sizeof(float)];
  unsigned char output_original[kOutputElements * sizeof(float)];
  uint32_t indices[kIndexElements] = {kGuard, 0u, 0u, kGuard};
  size_t workspace_size = SIZE_MAX;
  size_t indices_size = SIZE_MAX;
  const float beta = beta_zero ? 0.0f : 0.25f;
  const float prior_term = beta_zero ? 0.0f : beta * 2.0f;
  float expected_first = 0.0f;
  float expected_second = 0.0f;

  memset(input, 0xa5, sizeof(input));
  memset(output, 0x5a, sizeof(output));
  for (size_t index = 0; index < kInputElements; ++index)
    store_value(input, input_type, index, -91.25f);
  for (size_t index = 0; index < kOutputElements; ++index)
    store_value(output, output_type, index, 1234.0f);
  for (size_t index = 0; index < 6; ++index) {
    store_value(input, input_type, index + 1, first_channel[index]);
    store_value(input, input_type, index + 8, second_channel[index]);
  }
  store_value(output, output_type, 1, beta_zero ? NAN : 2.0f);
  store_value(output, output_type, 3, beta_zero ? NAN : 2.0f);
  memcpy(input_original, input, sizeof(input));
  memcpy(output_original, output, sizeof(output));

  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaMalloc(&device_input, sizeof(input)));
  CUDA_CHECK(cudaMalloc(&device_output, sizeof(output)));
  CUDA_CHECK(cudaMemcpy(device_input, input, sizeof(input),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_output, output, sizeof(output),
                        cudaMemcpyHostToDevice));
  if (use_indices) {
    CUDA_CHECK(cudaMalloc((void **)&device_indices, sizeof(indices)));
    CUDA_CHECK(cudaMemcpy(device_indices, indices, sizeof(indices),
                          cudaMemcpyHostToDevice));
  }

  CUDNN_CHECK(cudnnCreate(&handle));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&input_desc));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&output_desc));
  CUDNN_CHECK(cudnnCreateReduceTensorDescriptor(&reduce_desc));
  CUDNN_CHECK(cudnnSetTensor4dDescriptorEx(
      input_desc, input_type, input_dimensions[0], input_dimensions[1],
      input_dimensions[2], input_dimensions[3], input_strides[0],
      input_strides[1], input_strides[2], input_strides[3]));
  CUDNN_CHECK(cudnnSetTensor4dDescriptorEx(
      output_desc, output_type, output_dimensions[0], output_dimensions[1],
      output_dimensions[2], output_dimensions[3], output_strides[0],
      output_strides[1], output_strides[2], output_strides[3]));
  CUDNN_CHECK(cudnnSetReduceTensorDescriptor(
      reduce_desc, operation, CUDNN_DATA_FLOAT, CUDNN_PROPAGATE_NAN,
      use_indices ? CUDNN_REDUCE_TENSOR_FLATTENED_INDICES
                  : CUDNN_REDUCE_TENSOR_NO_INDICES,
      CUDNN_32BIT_INDICES));
  CUDNN_CHECK(cudnnGetReductionWorkspaceSize(handle, reduce_desc, input_desc,
                                             output_desc, &workspace_size));
  CUDNN_CHECK(cudnnGetReductionIndicesSize(handle, reduce_desc, input_desc,
                                            output_desc, &indices_size));
  if (workspace_size != 0 || indices_size != (use_indices ? 8u : 0u)) {
    fprintf(stderr, "%s sizes: workspace=%zu indices=%zu\n", name,
            workspace_size, indices_size);
    goto cleanup;
  }

  CUDNN_CHECK(cudnnReduceTensor(
      handle, reduce_desc,
      use_indices ? device_indices + 1 : NULL, indices_size, NULL,
      workspace_size, &alpha, input_desc,
      (const unsigned char *)device_input + input_bytes, &beta, output_desc,
      (unsigned char *)device_output + output_bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(output, device_output, sizeof(output),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(input, device_input, sizeof(input),
                        cudaMemcpyDeviceToHost));
  if (use_indices)
    CUDA_CHECK(cudaMemcpy(indices, device_indices, sizeof(indices),
                          cudaMemcpyDeviceToHost));

  switch (operation) {
  case CUDNN_REDUCE_TENSOR_ADD:
    expected_first = alpha * 21.0f + prior_term;
    expected_second = alpha * -21.0f + prior_term;
    break;
  case CUDNN_REDUCE_TENSOR_AVG:
    expected_first = alpha * 3.5f + prior_term;
    expected_second = alpha * -3.5f + prior_term;
    break;
  case CUDNN_REDUCE_TENSOR_MAX:
    expected_first = alpha * 6.0f + prior_term;
    expected_second = alpha * -1.0f + prior_term;
    break;
  case CUDNN_REDUCE_TENSOR_MIN:
    expected_first = alpha * 1.0f + prior_term;
    expected_second = alpha * -6.0f + prior_term;
    break;
  default:
    fprintf(stderr, "%s has no fixture expectation\n", name);
    goto cleanup;
  }
  if (!output_matches((const unsigned char *)output + output_bytes,
                      output_type, expected_first, expected_second))
    goto cleanup;
  for (size_t byte = 0; byte < sizeof(output); ++byte) {
    const int is_first_output = byte >= output_bytes &&
                                byte < 2 * output_bytes;
    const int is_second_output = byte >= 3 * output_bytes &&
                                 byte < 4 * output_bytes;
    if (!is_first_output && !is_second_output &&
        output[byte] != output_original[byte]) {
      fprintf(stderr, "%s output guard/padding byte %zu changed\n", name,
              byte);
      goto cleanup;
    }
  }
  if (memcmp(input, input_original, sizeof(input)) != 0) {
    fprintf(stderr, "%s input or input guards changed\n", name);
    goto cleanup;
  }
  if (use_indices) {
    const uint32_t expected[] = {
        kGuard,
        operation == CUDNN_REDUCE_TENSOR_MAX ? 5u : 0u,
        operation == CUDNN_REDUCE_TENSOR_MAX ? 0u : 5u,
        kGuard};
    if (memcmp(indices, expected, sizeof(indices)) != 0) {
      fprintf(stderr, "%s indices or index guards differ\n", name);
      goto cleanup;
    }
  }
  printf("PASS %s: %.1f, %.1f; workspace=%zu; indices=%zu\n", name,
         expected_first, expected_second, workspace_size, indices_size);
  result = 0;

cleanup:
  if (reduce_desc)
    (void)cudnnDestroyReduceTensorDescriptor(reduce_desc);
  if (input_desc)
    (void)cudnnDestroyTensorDescriptor(input_desc);
  if (output_desc)
    (void)cudnnDestroyTensorDescriptor(output_desc);
  if (handle)
    (void)cudnnDestroy(handle);
  if (device_indices)
    (void)cudaFree(device_indices);
  if (device_output)
    (void)cudaFree(device_output);
  if (device_input)
    (void)cudaFree(device_input);
  return result;
}

int main(void) {
  if (run_case(CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
               CUDNN_REDUCE_TENSOR_ADD, 0, 0.5f, 1,
               "float-to-float-add"))
    return 1;
  if (run_case(CUDNN_DATA_HALF, CUDNN_DATA_FLOAT,
               CUDNN_REDUCE_TENSOR_ADD, 0, 0.5f, 1, "half-to-float-add"))
    return 1;
  if (run_case(CUDNN_DATA_HALF, CUDNN_DATA_FLOAT,
               CUDNN_REDUCE_TENSOR_AVG, 0, 0.5f, 0,
               "half-to-float-average"))
    return 1;
  if (run_case(CUDNN_DATA_HALF, CUDNN_DATA_HALF,
               CUDNN_REDUCE_TENSOR_MAX, 1, 0.5f, 0,
               "half-to-half-max-indices"))
    return 1;
  if (run_case(CUDNN_DATA_FLOAT, CUDNN_DATA_HALF,
               CUDNN_REDUCE_TENSOR_MIN, 1, 0.5f, 0,
               "float-to-half-min-indices"))
    return 1;
  if (run_case(CUDNN_DATA_HALF, CUDNN_DATA_FLOAT,
               CUDNN_REDUCE_TENSOR_MIN, 1, -0.5f, 1,
               "half-to-float-min-negative-alpha-indices"))
    return 1;
  if (run_case(CUDNN_DATA_FLOAT, CUDNN_DATA_HALF,
               CUDNN_REDUCE_TENSOR_MAX, 1, -0.5f, 1,
               "float-to-half-max-negative-alpha-indices"))
    return 1;
  return 0;
}
