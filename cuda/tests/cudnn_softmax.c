#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_test_float16.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CUDNN_STATUS_SUCCESS == 0, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_BAD_PARAM == 2000, "cuDNN 9 status ABI");
_Static_assert(CUDNN_SOFTMAX_FAST == 0 && CUDNN_SOFTMAX_ACCURATE == 1 &&
                   CUDNN_SOFTMAX_LOG == 2,
               "cuDNN softmax algorithm ABI");
_Static_assert(CUDNN_SOFTMAX_MODE_INSTANCE == 0 &&
                   CUDNN_SOFTMAX_MODE_CHANNEL == 1,
               "cuDNN softmax mode ABI");

enum {
  kN = 2,
  kC = 3,
  kH = 2,
  kW = 2,
  kElements = kN * kC * kH * kW,
  kGuardElements = 4
};

static const float kGuard = 918273.5f;

typedef struct GuardedFloats {
  float *storage;
  float *data;
  float *host_storage;
  size_t count;
} GuardedFloats;

#define CHECK_CUDA(expression)                                                \
  do {                                                                        \
    cudaError_t status_ = (expression);                                       \
    if (status_ != cudaSuccess) {                                             \
      fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__,    \
              #expression, cudaGetErrorString(status_), (int)status_);        \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

#define CHECK_CUDNN(expression)                                               \
  do {                                                                        \
    cudnnStatus_t status_ = (expression);                                     \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__,    \
              #expression, cudnnGetErrorString(status_), (int)status_);       \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

static size_t group_count(cudnnSoftmaxMode_t mode) {
  return mode == CUDNN_SOFTMAX_MODE_CHANNEL ? (size_t)kN * kH * kW : kN;
}

static size_t group_size(cudnnSoftmaxMode_t mode) {
  return mode == CUDNN_SOFTMAX_MODE_CHANNEL ? kC : (size_t)kC * kH * kW;
}

static size_t group_index(cudnnSoftmaxMode_t mode, size_t group,
                          size_t element) {
  if (mode == CUDNN_SOFTMAX_MODE_CHANNEL) {
    const size_t spatial = group % (kH * kW);
    const size_t batch = group / (kH * kW);
    return (batch * kC + element) * (kH * kW) + spatial;
  }
  return group * group_size(mode) + element;
}

static void cpu_softmax(cudnnSoftmaxMode_t mode,
                        cudnnSoftmaxAlgorithm_t algorithm, float alpha,
                        float beta, const float *x, const float *old_y,
                        float *expected) {
  const size_t groups = group_count(mode);
  const size_t elements_per_group = group_size(mode);

  for (size_t group = 0; group < groups; ++group) {
    double maximum = -INFINITY;
    for (size_t element = 0; element < elements_per_group; ++element) {
      const size_t index = group_index(mode, group, element);
      if ((double)x[index] > maximum)
        maximum = x[index];
    }

    double denominator = 0.0;
    for (size_t element = 0; element < elements_per_group; ++element) {
      const size_t index = group_index(mode, group, element);
      denominator += exp((double)x[index] - maximum);
    }
    const double log_denominator = log(denominator);

    for (size_t element = 0; element < elements_per_group; ++element) {
      const size_t index = group_index(mode, group, element);
      const double shifted = (double)x[index] - maximum;
      const double operation = algorithm == CUDNN_SOFTMAX_LOG
                                   ? shifted - log_denominator
                                   : exp(shifted) / denominator;
      const double previous = beta == 0.0f ? 0.0 : (double)beta * old_y[index];
      expected[index] = (float)((double)alpha * operation + previous);
    }
  }
}

static void cpu_softmax_backward(cudnnSoftmaxMode_t mode,
                                 cudnnSoftmaxAlgorithm_t algorithm,
                                 float alpha, float beta, const float *y,
                                 const float *dy, const float *old_dx,
                                 float *expected) {
  const size_t groups = group_count(mode);
  const size_t elements_per_group = group_size(mode);

  for (size_t group = 0; group < groups; ++group) {
    double reduction = 0.0;
    for (size_t element = 0; element < elements_per_group; ++element) {
      const size_t index = group_index(mode, group, element);
      reduction += algorithm == CUDNN_SOFTMAX_LOG
                       ? (double)dy[index]
                       : (double)y[index] * dy[index];
    }

    for (size_t element = 0; element < elements_per_group; ++element) {
      const size_t index = group_index(mode, group, element);
      const double derivative = algorithm == CUDNN_SOFTMAX_LOG
                                    ? (double)dy[index] -
                                          exp((double)y[index]) * reduction
                                    : (double)y[index] *
                                          ((double)dy[index] - reduction);
      const double previous = beta == 0.0f ? 0.0 : (double)beta * old_dx[index];
      expected[index] = (float)((double)alpha * derivative + previous);
    }
  }
}

static int guarded_create(GuardedFloats *buffer, const float *values,
                          size_t count) {
  const size_t storage_count = count + 2u * kGuardElements;
  memset(buffer, 0, sizeof(*buffer));
  buffer->count = count;
  buffer->host_storage = (float *)malloc(storage_count * sizeof(float));
  if (!buffer->host_storage)
    return 0;
  for (size_t index = 0; index < kGuardElements; ++index) {
    buffer->host_storage[index] = kGuard;
    buffer->host_storage[kGuardElements + count + index] = kGuard;
  }
  memcpy(buffer->host_storage + kGuardElements, values,
         count * sizeof(float));
  if (cudaMalloc((void **)&buffer->storage, storage_count * sizeof(float)) !=
      cudaSuccess)
    return 0;
  buffer->data = buffer->storage + kGuardElements;
  return cudaMemcpy(buffer->storage, buffer->host_storage,
                    storage_count * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static int guarded_read(GuardedFloats *buffer) {
  return cudaMemcpy(buffer->host_storage, buffer->storage,
                    (buffer->count + 2u * kGuardElements) * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

static void guarded_destroy(GuardedFloats *buffer) {
  if (buffer->storage)
    (void)cudaFree(buffer->storage);
  free(buffer->host_storage);
  memset(buffer, 0, sizeof(*buffer));
}

static int guarded_check(const GuardedFloats *buffer, const char *name) {
  for (size_t index = 0; index < kGuardElements; ++index) {
    if (buffer->host_storage[index] != kGuard ||
        buffer->host_storage[kGuardElements + buffer->count + index] !=
            kGuard) {
      fprintf(stderr, "%s guard changed at boundary index %zu\n", name,
              index);
      return 0;
    }
  }
  return 1;
}

static int values_unchanged(const GuardedFloats *buffer, const float *expected,
                            const char *name) {
  if (memcmp(buffer->host_storage + kGuardElements, expected,
             buffer->count * sizeof(float)) == 0)
    return 1;
  fprintf(stderr, "%s input changed\n", name);
  return 0;
}

static int compare_values(const float *actual, const float *expected,
                          size_t count, const char *name) {
  const float absolute_tolerance = 2.0e-7f;
  const float relative_tolerance = 2.0e-6f;
  float maximum_error = 0.0f;
  for (size_t index = 0; index < count; ++index) {
    const float error = fabsf(actual[index] - expected[index]);
    const float tolerance = absolute_tolerance +
                            relative_tolerance * fabsf(expected[index]);
    if (!isfinite(expected[index]) || !isfinite(actual[index]) ||
        error > tolerance) {
      fprintf(stderr,
              "%s mismatch at %zu: expected %.9g, got %.9g, error %.3g "
              "(limit %.3g)\n",
              name, index, expected[index], actual[index], error, tolerance);
      return 0;
    }
    if (error > maximum_error)
      maximum_error = error;
  }
  printf("  %s PASS max_abs_error=%.9g\n", name, maximum_error);
  return 1;
}

static int check_forward_case(cudnnHandle_t handle,
                              cudnnTensorDescriptor_t descriptor,
                              cudaStream_t stream, cudnnSoftmaxMode_t mode,
                              cudnnSoftmaxAlgorithm_t algorithm, float alpha,
                              float beta, const float *x_values,
                              const float *initial_y, int in_place,
                              const char *name) {
  GuardedFloats x = {0}, y = {0};
  float expected[kElements];
  int passed = 0;
  const float *old_y = in_place ? x_values : initial_y;
  cpu_softmax(mode, algorithm, alpha, beta, x_values, old_y, expected);

  if (!guarded_create(&x, x_values, kElements)) {
    fprintf(stderr, "%s: could not allocate guarded input\n", name);
    goto cleanup;
  }
  if (!in_place && !guarded_create(&y, initial_y, kElements)) {
    fprintf(stderr, "%s: could not allocate guarded output\n", name);
    goto cleanup;
  }

  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnSoftmaxForward(
      handle, algorithm, mode, &alpha, descriptor, x.data, &beta, descriptor,
      in_place ? x.data : y.data));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&x) || (!in_place && !guarded_read(&y))) {
    fprintf(stderr, "%s: readback failed\n", name);
    goto cleanup;
  }
  if (!guarded_check(&x, "softmax x") ||
      (!in_place &&
       (!guarded_check(&y, "softmax y") ||
        !values_unchanged(&x, x_values, "softmax x"))))
    goto cleanup;
  if (!compare_values((in_place ? x.host_storage : y.host_storage) +
                          kGuardElements,
                      expected, kElements, name))
    goto cleanup;

  passed = 1;
cleanup:
  guarded_destroy(&y);
  guarded_destroy(&x);
  return passed;
}

static int check_backward_case(cudnnHandle_t handle,
                               cudnnTensorDescriptor_t descriptor,
                               cudaStream_t stream, cudnnSoftmaxMode_t mode,
                               cudnnSoftmaxAlgorithm_t algorithm, float alpha,
                               float beta, const float *y_values,
                               const float *dy_values,
                               const float *initial_dx, int in_place,
                               const char *name) {
  GuardedFloats y = {0}, dy = {0}, dx = {0};
  float expected[kElements];
  int passed = 0;
  const float *old_dx = in_place ? dy_values : initial_dx;
  cpu_softmax_backward(mode, algorithm, alpha, beta, y_values, dy_values,
                       old_dx, expected);

  if (!guarded_create(&y, y_values, kElements) ||
      !guarded_create(&dy, dy_values, kElements)) {
    fprintf(stderr, "%s: could not allocate guarded inputs\n", name);
    goto cleanup;
  }
  if (!in_place && !guarded_create(&dx, initial_dx, kElements)) {
    fprintf(stderr, "%s: could not allocate guarded output\n", name);
    goto cleanup;
  }

  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnSoftmaxBackward(
      handle, algorithm, mode, &alpha, descriptor, y.data, descriptor,
      dy.data, &beta, descriptor, in_place ? dy.data : dx.data));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&y) || !guarded_read(&dy) ||
      (!in_place && !guarded_read(&dx))) {
    fprintf(stderr, "%s: readback failed\n", name);
    goto cleanup;
  }
  if (!guarded_check(&y, "softmax backward y") ||
      !guarded_check(&dy, in_place ? "softmax in-place dx/dy"
                                   : "softmax backward dy") ||
      !values_unchanged(&y, y_values, "softmax backward y") ||
      (!in_place &&
       (!guarded_check(&dx, "softmax backward dx") ||
        !values_unchanged(&dy, dy_values, "softmax backward dy"))))
    goto cleanup;
  if (!compare_values((in_place ? dy.host_storage : dx.host_storage) +
                          kGuardElements,
                      expected, kElements, name))
    goto cleanup;

  passed = 1;
cleanup:
  guarded_destroy(&dx);
  guarded_destroy(&dy);
  guarded_destroy(&y);
  return passed;
}

static int check_stream_chain(cudnnHandle_t handle,
                              cudnnTensorDescriptor_t descriptor,
                              cudaStream_t producer, cudaStream_t consumer,
                              cudaEvent_t dependency,
                              cudnnSoftmaxMode_t mode, const float *x_values,
                              const float *dy_values,
                              const float *initial_dx, const char *name) {
  GuardedFloats x = {0}, y = {0}, dy = {0}, dx = {0};
  float expected_y[kElements], expected_dx[kElements];
  const float alpha = 0.7f;
  const float beta = -0.25f;
  const float forward_alpha = 1.0f;
  const float forward_beta = 0.0f;
  int passed = 0;

  cpu_softmax(mode, CUDNN_SOFTMAX_ACCURATE, forward_alpha, forward_beta, x_values,
              x_values, expected_y);
  cpu_softmax_backward(mode, CUDNN_SOFTMAX_ACCURATE, alpha, beta, expected_y,
                       dy_values, initial_dx, expected_dx);
  if (!guarded_create(&x, x_values, kElements) ||
      !guarded_create(&y, initial_dx, kElements) ||
      !guarded_create(&dy, dy_values, kElements) ||
      !guarded_create(&dx, initial_dx, kElements)) {
    fprintf(stderr, "%s: could not allocate guarded buffers\n", name);
    goto cleanup;
  }

  CHECK_CUDNN(cudnnSetStream(handle, producer));
  CHECK_CUDNN(cudnnSoftmaxForward(handle, CUDNN_SOFTMAX_ACCURATE, mode,
                                  &forward_alpha, descriptor, x.data,
                                  &forward_beta, descriptor, y.data));
  CHECK_CUDA(cudaEventRecord(dependency, producer));
  CHECK_CUDA(cudaStreamWaitEvent(consumer, dependency, 0));
  CHECK_CUDNN(cudnnSetStream(handle, consumer));
  CHECK_CUDNN(cudnnSoftmaxBackward(handle, CUDNN_SOFTMAX_ACCURATE, mode,
                                   &alpha, descriptor, y.data, descriptor,
                                   dy.data, &beta, descriptor, dx.data));
  CHECK_CUDA(cudaEventRecord(dependency, consumer));
  CHECK_CUDA(cudaEventSynchronize(dependency));
  if (!guarded_read(&x) || !guarded_read(&y) || !guarded_read(&dy) ||
      !guarded_read(&dx)) {
    fprintf(stderr, "%s: readback failed\n", name);
    goto cleanup;
  }
  if (!guarded_check(&x, "stream-chain x") ||
      !guarded_check(&y, "stream-chain y") ||
      !guarded_check(&dy, "stream-chain dy") ||
      !guarded_check(&dx, "stream-chain dx") ||
      !values_unchanged(&x, x_values, "stream-chain x") ||
      !values_unchanged(&dy, dy_values, "stream-chain dy") ||
      !compare_values(y.host_storage + kGuardElements, expected_y, kElements,
                      "stream-chain forward") ||
      !compare_values(dx.host_storage + kGuardElements, expected_dx, kElements,
                      name))
    goto cleanup;

  passed = 1;
cleanup:
  guarded_destroy(&dx);
  guarded_destroy(&dy);
  guarded_destroy(&y);
  guarded_destroy(&x);
  return passed;
}

static int check_invalid_enums(cudnnHandle_t handle,
                               cudnnTensorDescriptor_t descriptor,
                               cudaStream_t stream,
                               cudnnSoftmaxMode_t valid_mode,
                               const float *x_values,
                               const float *initial_y) {
  GuardedFloats x = {0}, y = {0};
  const float alpha = 1.0f, beta = 0.0f;
  int passed = 0;
  if (!guarded_create(&x, x_values, kElements) ||
      !guarded_create(&y, initial_y, kElements)) {
    fprintf(stderr, "invalid-enum case: could not allocate guarded buffers\n");
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  {
    cudnnStatus_t status = cudnnSoftmaxForward(
        handle, CUDNN_SOFTMAX_ACCURATE, (cudnnSoftmaxMode_t)99, &alpha,
        descriptor, x.data, &beta, descriptor, y.data);
    if (status != CUDNN_STATUS_BAD_PARAM) {
      fprintf(stderr, "invalid softmax mode returned %s (%d), expected BAD_PARAM\n",
              cudnnGetErrorString(status), (int)status);
      goto cleanup;
    }
  }
  {
    cudnnStatus_t status = cudnnSoftmaxForward(
        handle, (cudnnSoftmaxAlgorithm_t)99, valid_mode, &alpha, descriptor,
        x.data, &beta, descriptor, y.data);
    if (status != CUDNN_STATUS_BAD_PARAM) {
      fprintf(stderr,
              "invalid softmax algorithm returned %s (%d), expected BAD_PARAM\n",
              cudnnGetErrorString(status), (int)status);
      goto cleanup;
    }
  }
  {
    cudnnStatus_t status = cudnnSoftmaxForward(
        handle, CUDNN_SOFTMAX_ACCURATE, valid_mode, &alpha, descriptor,
        x.data, &beta, descriptor, x.data + 1);
    if (status != CUDNN_STATUS_BAD_PARAM) {
      fprintf(stderr,
              "partial input/output overlap returned %s (%d), expected "
              "BAD_PARAM\n",
              cudnnGetErrorString(status), (int)status);
      goto cleanup;
    }
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&x) || !guarded_read(&y) ||
      !guarded_check(&x, "invalid-enum x") ||
      !guarded_check(&y, "invalid-enum y") ||
      !values_unchanged(&x, x_values, "invalid-enum x") ||
      !values_unchanged(&y, initial_y, "invalid-enum y"))
    goto cleanup;
  puts("  invalid mode/algo and partial overlap PASS (BAD_PARAM, no writes)");
  passed = 1;
cleanup:
  guarded_destroy(&y);
  guarded_destroy(&x);
  return passed;
}

static void cpu_flat_softmax(size_t count, const float *x, float *expected) {
  double maximum = -INFINITY;
  for (size_t index = 0; index < count; ++index)
    if ((double)x[index] > maximum)
      maximum = x[index];
  double denominator = 0.0;
  for (size_t index = 0; index < count; ++index)
    denominator += exp((double)x[index] - maximum);
  for (size_t index = 0; index < count; ++index)
    expected[index] = (float)(exp((double)x[index] - maximum) / denominator);
}

static void cpu_flat_backward(size_t count, const float *y, const float *dy,
                              float alpha, float beta, const float *old_dx,
                              float *expected) {
  double reduction = 0.0;
  for (size_t index = 0; index < count; ++index)
    reduction += (double)y[index] * dy[index];
  for (size_t index = 0; index < count; ++index) {
    const double previous = beta == 0.0f ? 0.0 : (double)beta * old_dx[index];
    expected[index] =
        (float)((double)alpha * y[index] * ((double)dy[index] - reduction) +
                previous);
  }
}

static int check_large_reduction(cudnnHandle_t handle, cudaStream_t stream) {
  enum { kLargeN = 1, kLargeC = 3, kLargeH = 7, kLargeW = 13 };
  const size_t count = (size_t)kLargeN * kLargeC * kLargeH * kLargeW;
  cudnnTensorDescriptor_t descriptor = NULL;
  GuardedFloats x = {0}, y = {0}, dy = {0}, dx = {0};
  float *x_values = NULL, *nan_y = NULL, *dy_values = NULL;
  float *initial_dx = NULL, *expected_y = NULL, *expected_dx = NULL;
  int passed = 0;

  x_values = (float *)malloc(count * sizeof(float));
  nan_y = (float *)malloc(count * sizeof(float));
  dy_values = (float *)malloc(count * sizeof(float));
  initial_dx = (float *)malloc(count * sizeof(float));
  expected_y = (float *)malloc(count * sizeof(float));
  expected_dx = (float *)malloc(count * sizeof(float));
  if (!x_values || !nan_y || !dy_values || !initial_dx || !expected_y ||
      !expected_dx) {
    fprintf(stderr, "273-element reduction: host allocation failed\n");
    goto cleanup;
  }
  for (size_t index = 0; index < count; ++index) {
    x_values[index] =
        (float)((int)((index * 17u + 3u) % 19u) - 9) * 12.0f +
        (float)(index % 7u) * 0.03125f;
    nan_y[index] = NAN;
    dy_values[index] = (float)((int)((index * 11u + 5u) % 17u) - 8) * 0.125f;
    initial_dx[index] =
        (float)((int)((index * 7u + 2u) % 13u) - 6) * 0.0625f;
  }
  cpu_flat_softmax(count, x_values, expected_y);
  cpu_flat_backward(count, expected_y, dy_values, 0.8f, 0.2f, initial_dx,
                    expected_dx);

  CHECK_CUDNN(cudnnCreateTensorDescriptor(&descriptor));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, kLargeN, kLargeC,
                                         kLargeH, kLargeW));
  if (!guarded_create(&x, x_values, count) ||
      !guarded_create(&y, nan_y, count) ||
      !guarded_create(&dy, dy_values, count) ||
      !guarded_create(&dx, initial_dx, count)) {
    fprintf(stderr, "273-element reduction: device allocation failed\n");
    goto cleanup;
  }

  {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDNN(cudnnSoftmaxForward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_INSTANCE, &alpha,
        descriptor, x.data, &beta, descriptor, y.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&x) || !guarded_read(&y) ||
      !guarded_check(&x, "273-element input") ||
      !guarded_check(&y, "273-element output") ||
      !values_unchanged(&x, x_values, "273-element input") ||
      !compare_values(y.host_storage + kGuardElements, expected_y, count,
                      "273-element INSTANCE forward"))
    goto cleanup;

  {
    const float alpha = 0.8f, beta = 0.2f;
    CHECK_CUDNN(cudnnSoftmaxBackward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_INSTANCE, &alpha,
        descriptor, y.data, descriptor, dy.data, &beta, descriptor, dx.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&dy) || !guarded_read(&dx) ||
      !guarded_check(&dy, "273-element dY") ||
      !guarded_check(&dx, "273-element dX") ||
      !values_unchanged(&dy, dy_values, "273-element dY") ||
      !compare_values(dx.host_storage + kGuardElements, expected_dx, count,
                      "273-element INSTANCE backward"))
    goto cleanup;

  printf("PASS non-multiple reduction size %zu (>256)\n", count);
  passed = 1;
cleanup:
  guarded_destroy(&dx);
  guarded_destroy(&dy);
  guarded_destroy(&y);
  guarded_destroy(&x);
  free(expected_dx);
  free(expected_y);
  free(initial_dx);
  free(dy_values);
  free(nan_y);
  free(x_values);
  if (descriptor)
    (void)cudnnDestroyTensorDescriptor(descriptor);
  return passed;
}

static int check_destroyed_stream_rebind(cudnnHandle_t handle,
                                         cudnnTensorDescriptor_t descriptor,
                                         const float *x_values,
                                         const float *initial_y) {
  cudaStream_t old_stream = NULL, new_stream = NULL;
  GuardedFloats x = {0}, y = {0};
  float expected[kElements];
  int passed = 0;
  const float alpha = 1.0f, beta = 0.0f;

  cpu_softmax(CUDNN_SOFTMAX_MODE_CHANNEL, CUDNN_SOFTMAX_ACCURATE, alpha, beta,
              x_values, initial_y, expected);
  if (!guarded_create(&x, x_values, kElements) ||
      !guarded_create(&y, initial_y, kElements)) {
    fprintf(stderr, "stream rebind: guarded allocation failed\n");
    goto cleanup;
  }
  CHECK_CUDA(cudaStreamCreateWithFlags(&old_stream, cudaStreamNonBlocking));
  CHECK_CUDNN(cudnnSetStream(handle, old_stream));
  CHECK_CUDA(cudaStreamSynchronize(old_stream));
  CHECK_CUDA(cudaStreamDestroy(old_stream));
  old_stream = NULL;

  CHECK_CUDA(cudaStreamCreateWithFlags(&new_stream, cudaStreamNonBlocking));
  CHECK_CUDNN(cudnnSetStream(handle, new_stream));
  CHECK_CUDNN(cudnnSoftmaxForward(handle, CUDNN_SOFTMAX_ACCURATE,
                                  CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
                                  descriptor, x.data, &beta, descriptor,
                                  y.data));
  CHECK_CUDA(cudaStreamSynchronize(new_stream));
  if (!guarded_read(&x) || !guarded_read(&y) ||
      !guarded_check(&x, "stream-rebind x") ||
      !guarded_check(&y, "stream-rebind y") ||
      !values_unchanged(&x, x_values, "stream-rebind x") ||
      !compare_values(y.host_storage + kGuardElements, expected, kElements,
                      "same-handle new-stream softmax"))
    goto cleanup;

  puts("PASS destroy old stream, bind new stream, reuse same cuDNN handle");
  passed = 1;
cleanup:
  if (new_stream)
    (void)cudaStreamDestroy(new_stream);
  if (old_stream)
    (void)cudaStreamDestroy(old_stream);
  guarded_destroy(&y);
  guarded_destroy(&x);
  return passed;
}

static size_t nhwc_offset(int n, int c, int h, int w, const int stride[4]) {
  return (size_t)n * (size_t)stride[0] + (size_t)c * (size_t)stride[1] +
         (size_t)h * (size_t)stride[2] + (size_t)w * (size_t)stride[3];
}

static size_t nhwc_group_index(cudnnSoftmaxMode_t mode, size_t group,
                               size_t element, const int stride[4]) {
  enum { kLayoutN = 2, kLayoutC = 3, kLayoutH = 2, kLayoutW = 3 };
  int n, c, h, w;
  if (mode == CUDNN_SOFTMAX_MODE_CHANNEL) {
    const size_t spatial = group % (kLayoutH * kLayoutW);
    n = (int)(group / (kLayoutH * kLayoutW));
    c = (int)element;
    h = (int)(spatial / kLayoutW);
    w = (int)(spatial % kLayoutW);
  } else {
    const size_t spatial_count = kLayoutH * kLayoutW;
    n = (int)group;
    c = (int)(element / spatial_count);
    h = (int)((element % spatial_count) / kLayoutW);
    w = (int)(element % kLayoutW);
  }
  return nhwc_offset(n, c, h, w, stride);
}

static size_t nhwc_group_count(cudnnSoftmaxMode_t mode) {
  return mode == CUDNN_SOFTMAX_MODE_CHANNEL ? 2u * 2u * 3u : 2u;
}

static size_t nhwc_group_size(cudnnSoftmaxMode_t mode) {
  return mode == CUDNN_SOFTMAX_MODE_CHANNEL ? 3u : 3u * 2u * 3u;
}

static void cpu_nhwc_forward(cudnnSoftmaxMode_t mode, float alpha, float beta,
                             const int stride[4], const float *x,
                             const float *old_y, float *expected,
                             size_t storage_count) {
  memcpy(expected, old_y, storage_count * sizeof(float));
  const size_t groups = nhwc_group_count(mode);
  const size_t group_elements = nhwc_group_size(mode);
  for (size_t group = 0; group < groups; ++group) {
    double maximum = -INFINITY;
    for (size_t element = 0; element < group_elements; ++element) {
      const size_t index = nhwc_group_index(mode, group, element, stride);
      if ((double)x[index] > maximum)
        maximum = x[index];
    }
    double denominator = 0.0;
    for (size_t element = 0; element < group_elements; ++element) {
      const size_t index = nhwc_group_index(mode, group, element, stride);
      denominator += exp((double)x[index] - maximum);
    }
    for (size_t element = 0; element < group_elements; ++element) {
      const size_t index = nhwc_group_index(mode, group, element, stride);
      const double previous = beta == 0.0f ? 0.0 : (double)beta * old_y[index];
      expected[index] = (float)((double)alpha *
                                    (exp((double)x[index] - maximum) /
                                     denominator) +
                                previous);
    }
  }
}

static void cpu_nhwc_backward(cudnnSoftmaxMode_t mode, float alpha, float beta,
                              const int stride[4], const float *y,
                              const float *dy, const float *old_dx,
                              float *expected, size_t storage_count) {
  memcpy(expected, old_dx, storage_count * sizeof(float));
  const size_t groups = nhwc_group_count(mode);
  const size_t group_elements = nhwc_group_size(mode);
  for (size_t group = 0; group < groups; ++group) {
    double reduction = 0.0;
    for (size_t element = 0; element < group_elements; ++element) {
      const size_t index = nhwc_group_index(mode, group, element, stride);
      reduction += (double)y[index] * dy[index];
    }
    for (size_t element = 0; element < group_elements; ++element) {
      const size_t index = nhwc_group_index(mode, group, element, stride);
      const double previous = beta == 0.0f ? 0.0 : (double)beta * old_dx[index];
      expected[index] =
          (float)((double)alpha * y[index] * ((double)dy[index] - reduction) +
                  previous);
    }
  }
}

static int check_nhwc_layout(cudnnHandle_t handle, cudaStream_t stream,
                             const int stride[4], size_t storage_count,
                             int use_nhwc_4d_descriptor,
                             const char *layout_name) {
  enum { kLayoutN = 2, kLayoutC = 3, kLayoutH = 2, kLayoutW = 3 };
  float *x_values = NULL, *y_initial = NULL, *dy_values = NULL;
  float *dx_initial = NULL, *expected_y = NULL, *expected_dx = NULL;
  float *actual_y = NULL;
  cudnnTensorDescriptor_t descriptor = NULL;
  GuardedFloats x = {0}, y = {0}, dy = {0}, dx = {0};
  int passed = 0;

  x_values = (float *)malloc(storage_count * sizeof(float));
  y_initial = (float *)malloc(storage_count * sizeof(float));
  dy_values = (float *)malloc(storage_count * sizeof(float));
  dx_initial = (float *)malloc(storage_count * sizeof(float));
  expected_y = (float *)malloc(storage_count * sizeof(float));
  expected_dx = (float *)malloc(storage_count * sizeof(float));
  actual_y = (float *)malloc(storage_count * sizeof(float));
  if (!x_values || !y_initial || !dy_values || !dx_initial || !expected_y ||
      !expected_dx || !actual_y) {
    fprintf(stderr, "%s layout: host allocation failed\n", layout_name);
    goto cleanup;
  }
  for (size_t index = 0; index < storage_count; ++index) {
    x_values[index] = -777.0f;
    y_initial[index] = 0.3125f;
    dy_values[index] = -888.0f;
    dx_initial[index] = -0.1875f;
  }
  for (int n = 0; n < kLayoutN; ++n) {
    for (int c = 0; c < kLayoutC; ++c) {
      for (int h = 0; h < kLayoutH; ++h) {
        for (int w = 0; w < kLayoutW; ++w) {
          const size_t index = nhwc_offset(n, c, h, w, stride);
          const int pattern = (n * 7 + c * 5 + h * 3 + w * 2) % 11 - 5;
          x_values[index] = (float)pattern * 11.0f + (float)(c + w) * 0.0625f;
          dy_values[index] =
              (float)((n * 13 + c * 7 + h * 5 + w * 3) % 13 - 6) * 0.25f;
        }
      }
    }
  }

  CHECK_CUDNN(cudnnCreateTensorDescriptor(&descriptor));
  if (use_nhwc_4d_descriptor) {
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NHWC,
                                           CUDNN_DATA_FLOAT, kLayoutN,
                                           kLayoutC, kLayoutH, kLayoutW));
  } else {
    CHECK_CUDNN(cudnnSetTensor4dDescriptorEx(
        descriptor, CUDNN_DATA_FLOAT, kLayoutN, kLayoutC, kLayoutH, kLayoutW,
        stride[0], stride[1], stride[2], stride[3]));
  }
  {
    size_t descriptor_bytes = 0;
    if (cudnnGetTensorSizeInBytes(descriptor, &descriptor_bytes) !=
            CUDNN_STATUS_SUCCESS ||
        descriptor_bytes != storage_count * sizeof(float)) {
      fprintf(stderr,
              "%s layout: tensor span is %zu bytes, expected %zu bytes\n",
              layout_name, descriptor_bytes, storage_count * sizeof(float));
      goto cleanup;
    }
  }
  if (!guarded_create(&x, x_values, storage_count) ||
      !guarded_create(&y, y_initial, storage_count) ||
      !guarded_create(&dy, dy_values, storage_count) ||
      !guarded_create(&dx, dx_initial, storage_count)) {
    fprintf(stderr, "%s layout: device allocation failed\n", layout_name);
    goto cleanup;
  }

  const cudnnSoftmaxMode_t modes[2] = {CUDNN_SOFTMAX_MODE_CHANNEL,
                                       CUDNN_SOFTMAX_MODE_INSTANCE};
  for (size_t mode_index = 0; mode_index < 2; ++mode_index) {
    const cudnnSoftmaxMode_t mode = modes[mode_index];
    if (mode_index != 0) {
      memcpy(y.host_storage + kGuardElements, y_initial,
             storage_count * sizeof(float));
      if (cudaMemcpy(y.storage, y.host_storage,
                     (storage_count + 2u * kGuardElements) * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "%s layout: could not reset output for INSTANCE\n",
                layout_name);
        goto cleanup;
      }
      memcpy(dx.host_storage + kGuardElements, dx_initial,
             storage_count * sizeof(float));
      if (cudaMemcpy(dx.storage, dx.host_storage,
                     (storage_count + 2u * kGuardElements) * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "%s layout: could not reset dX for INSTANCE\n",
                layout_name);
        goto cleanup;
      }
    }
    const char *mode_name = mode == CUDNN_SOFTMAX_MODE_CHANNEL ? "CHANNEL"
                                                                : "INSTANCE";
    char label[128];
    cpu_nhwc_forward(mode, 0.75f, 0.25f, stride, x_values, y_initial,
                     expected_y, storage_count);
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    {
      const float alpha = 0.75f, beta = 0.25f;
      CHECK_CUDNN(cudnnSoftmaxForward(handle, CUDNN_SOFTMAX_ACCURATE, mode,
                                      &alpha, descriptor, x.data, &beta,
                                      descriptor, y.data));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!guarded_read(&x) || !guarded_read(&y) ||
        !guarded_check(&x, "NHWC input") ||
        !guarded_check(&y, "NHWC output") ||
        !values_unchanged(&x, x_values, "NHWC input"))
      goto cleanup;
    snprintf(label, sizeof(label), "%s %s forward", layout_name, mode_name);
    if (!compare_values(y.host_storage + kGuardElements, expected_y,
                        storage_count, label))
      goto cleanup;
    memcpy(actual_y, y.host_storage + kGuardElements,
           storage_count * sizeof(float));

    cpu_nhwc_backward(mode, 0.65f, -0.2f, stride, actual_y, dy_values, dx_initial,
                      expected_dx, storage_count);
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    {
      const float alpha = 0.65f, beta = -0.2f;
      CHECK_CUDNN(cudnnSoftmaxBackward(
          handle, CUDNN_SOFTMAX_ACCURATE, mode, &alpha, descriptor, y.data,
          descriptor, dy.data, &beta, descriptor, dx.data));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!guarded_read(&y) || !guarded_read(&dy) || !guarded_read(&dx) ||
        !guarded_check(&y, "NHWC backward y") ||
        !guarded_check(&dy, "NHWC backward dy") ||
        !guarded_check(&dx, "NHWC backward dx") ||
        !values_unchanged(&y, actual_y, "NHWC backward y") ||
        !values_unchanged(&dy, dy_values, "NHWC backward dy"))
      goto cleanup;
    snprintf(label, sizeof(label), "%s %s backward", layout_name, mode_name);
    if (!compare_values(dx.host_storage + kGuardElements, expected_dx,
                        storage_count, label))
      goto cleanup;
  }

  printf("PASS %s forward/backward stride addressing\n", layout_name);
  passed = 1;
cleanup:
  guarded_destroy(&dx);
  guarded_destroy(&dy);
  guarded_destroy(&y);
  guarded_destroy(&x);
  if (descriptor)
    (void)cudnnDestroyTensorDescriptor(descriptor);
  free(expected_dx);
  free(expected_y);
  free(actual_y);
  free(dx_initial);
  free(dy_values);
  free(y_initial);
  free(x_values);
  return passed;
}

static int check_tensor_size_queries(void) {
  cudnnTensorDescriptor_t descriptor = NULL;
  cudnnTensorDescriptor_t stale_descriptor = NULL;
  const size_t sentinel = (size_t)0x5a5a5a5au;
  size_t bytes = sentinel;
  cudnnStatus_t status;
  int passed = 0;

  status = cudnnCreateTensorDescriptor(&descriptor);
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "tensor-size: create failed: %s (%d)\n",
            cudnnGetErrorString(status), (int)status);
    goto cleanup;
  }
  status = cudnnGetTensorSizeInBytes(descriptor, &bytes);
  if (status != CUDNN_STATUS_BAD_PARAM || bytes != sentinel) {
    fprintf(stderr,
            "tensor-size: unconfigured descriptor returned %d and %zu\n",
            (int)status, bytes);
    goto cleanup;
  }
  if (cudnnGetTensorSizeInBytes(descriptor, NULL) != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "tensor-size: null output pointer was not rejected\n");
    goto cleanup;
  }

  status = cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NCHW,
                                      CUDNN_DATA_FLOAT, 2, 3, 2, 3);
  if (status != CUDNN_STATUS_SUCCESS ||
      cudnnGetTensorSizeInBytes(descriptor, &bytes) != CUDNN_STATUS_SUCCESS ||
      bytes != 36u * sizeof(float)) {
    fprintf(stderr, "tensor-size: contiguous NCHW span mismatch (%zu bytes)\n",
            bytes);
    goto cleanup;
  }

  status = cudnnSetTensor4dDescriptorEx(
      descriptor, CUDNN_DATA_FLOAT, 2, 3, 2, 3, 18, 1, 9, 3);
  if (status != CUDNN_STATUS_SUCCESS ||
      cudnnGetTensorSizeInBytes(descriptor, &bytes) != CUDNN_STATUS_SUCCESS ||
      bytes != 36u * sizeof(float)) {
    fprintf(stderr, "tensor-size: tight NHWC span mismatch (%zu bytes)\n",
            bytes);
    goto cleanup;
  }

  status = cudnnSetTensor4dDescriptorEx(
      descriptor, CUDNN_DATA_FLOAT, 2, 3, 2, 3, 23, 1, 9, 3);
  if (status != CUDNN_STATUS_SUCCESS ||
      cudnnGetTensorSizeInBytes(descriptor, &bytes) != CUDNN_STATUS_SUCCESS ||
      bytes != 41u * sizeof(float)) {
    fprintf(stderr, "tensor-size: padded NHWC span mismatch (%zu bytes)\n",
            bytes);
    goto cleanup;
  }

  status = cudnnSetTensor4dDescriptorEx(
      descriptor, CUDNN_DATA_FLOAT, 2, 3, 2, 3, -1, 1, 9, 3);
  if (status != CUDNN_STATUS_BAD_PARAM ||
      cudnnGetTensorSizeInBytes(descriptor, &bytes) != CUDNN_STATUS_SUCCESS ||
      bytes != 41u * sizeof(float)) {
    fprintf(stderr,
            "tensor-size: negative-stride failure changed prior descriptor\n");
    goto cleanup;
  }

  status = cudnnSetTensor4dDescriptorEx(
      descriptor, CUDNN_DATA_FLOAT, 2, 1, 2, 1, INT_MAX, 0, 1, 0);
  if (status != CUDNN_STATUS_NOT_SUPPORTED ||
      cudnnGetTensorSizeInBytes(descriptor, &bytes) != CUDNN_STATUS_SUCCESS ||
      bytes != 41u * sizeof(float)) {
    fprintf(stderr,
            "tensor-size: >2-Giga-element span was not rejected atomically\n");
    goto cleanup;
  }

  stale_descriptor = descriptor;
  status = cudnnDestroyTensorDescriptor(descriptor);
  descriptor = NULL;
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "tensor-size: destroy failed: %s (%d)\n",
            cudnnGetErrorString(status), (int)status);
    goto cleanup;
  }
  bytes = sentinel;
  if (cudnnGetTensorSizeInBytes(stale_descriptor, &bytes) !=
          CUDNN_STATUS_BAD_PARAM ||
      bytes != sentinel) {
    fprintf(stderr, "tensor-size: destroyed descriptor was not rejected\n");
    goto cleanup;
  }
  puts("PASS tensor size: contiguous, tight/padded strides, errors, lifecycle");
  passed = 1;
cleanup:
  if (descriptor)
    (void)cudnnDestroyTensorDescriptor(descriptor);
  return passed;
}

static int run_mode(cudnnHandle_t handle, cudnnTensorDescriptor_t descriptor,
                    cudaStream_t producer, cudaStream_t consumer,
                    cudaEvent_t dependency, cudnnSoftmaxMode_t mode,
                    const float *x, const float *moderate_x,
                    const float *dy, const float *initial_y,
                    const float *initial_dx, const float *nan_y,
                    const float *nan_dx) {
  float expected_y[kElements];
  float expected_log_y[kElements];
  char label[128];
  const char *mode_name = mode == CUDNN_SOFTMAX_MODE_CHANNEL ? "CHANNEL"
                                                              : "INSTANCE";

  snprintf(label, sizeof(label), "%s event-linked forward/backward", mode_name);
  if (!check_stream_chain(handle, descriptor, producer, consumer, dependency,
                          mode, x, dy, initial_dx, label))
    return 0;

  if (!check_forward_case(handle, descriptor, producer, mode,
                          CUDNN_SOFTMAX_ACCURATE, 0.75f, -0.25f, x, initial_y,
                          0, "accurate forward alpha/beta accumulation") ||
      !check_forward_case(handle, descriptor, producer, mode,
                          CUDNN_SOFTMAX_ACCURATE, 0.0f, 1.0f, x, initial_y, 0,
                          "accurate forward alpha zero") ||
      !check_forward_case(handle, descriptor, producer, mode,
                          CUDNN_SOFTMAX_ACCURATE, 1.0f, 0.0f, x, nan_y, 0,
                          "accurate forward beta zero ignores NaN destination") ||
      !check_forward_case(handle, descriptor, producer, mode,
                          CUDNN_SOFTMAX_ACCURATE, 1.0f, 0.0f, x, x, 1,
                          "accurate forward in-place beta zero"))
    return 0;

  cpu_softmax(mode, CUDNN_SOFTMAX_ACCURATE, 1.0f, 0.0f, x, x, expected_y);
  if (!check_backward_case(handle, descriptor, producer, mode,
                           CUDNN_SOFTMAX_ACCURATE, 0.65f, -0.3f, expected_y,
                           dy, initial_dx, 0,
                           "accurate backward alpha/beta accumulation") ||
      !check_backward_case(handle, descriptor, producer, mode,
                           CUDNN_SOFTMAX_ACCURATE, 0.0f, 1.0f, expected_y,
                           dy, initial_dx, 0,
                           "accurate backward alpha zero") ||
      !check_backward_case(handle, descriptor, producer, mode,
                           CUDNN_SOFTMAX_ACCURATE, 0.8f, 0.0f, expected_y,
                           dy, nan_dx, 0,
                           "accurate backward beta zero ignores NaN destination") ||
      !check_backward_case(handle, descriptor, producer, mode,
                           CUDNN_SOFTMAX_ACCURATE, 0.7f, 0.25f, expected_y,
                           dy, initial_dx, 1,
                           "accurate backward in-place dy equals dx"))
    return 0;

  if (!check_forward_case(handle, descriptor, producer, mode, CUDNN_SOFTMAX_LOG,
                          1.0f, 0.0f, x, x, 0, "log-softmax forward"))
    return 0;
  cpu_softmax(mode, CUDNN_SOFTMAX_LOG, 1.0f, 0.0f, x, x, expected_log_y);
  if (!check_backward_case(handle, descriptor, producer, mode,
                           CUDNN_SOFTMAX_LOG, 0.6f, -0.2f, expected_log_y, dy,
                           initial_dx, 0, "log-softmax backward"))
    return 0;

  if (!check_forward_case(handle, descriptor, producer, mode, CUDNN_SOFTMAX_FAST,
                          1.0f, 0.0f, moderate_x, moderate_x, 0,
                          "fast softmax forward"))
    return 0;
  cpu_softmax(mode, CUDNN_SOFTMAX_FAST, 1.0f, 0.0f, moderate_x, moderate_x,
              expected_y);
  if (!check_backward_case(handle, descriptor, producer, mode,
                           CUDNN_SOFTMAX_FAST, 0.8f, 0.1f, expected_y, dy,
                           initial_dx, 0, "fast softmax backward"))
    return 0;

  if (mode == CUDNN_SOFTMAX_MODE_CHANNEL &&
      !check_invalid_enums(handle, descriptor, producer, mode, x, initial_y))
    return 0;
  return 1;
}

enum {
  kLowXCount = 24,
  kLowYCount = 35,
  kLowDyCount = 34,
  kLowDxCount = 36
};

static const int kLowXStrides[4] = {12, 4, 2, 1};
static const int kLowYStrides[4] = {20, 1, 9, 3};
static const int kLowDyStrides[4] = {18, 6, 2, 1};
static const int kLowDxStrides[4] = {21, 1, 9, 3};

static size_t low_offset4d(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] +
         (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] +
         (size_t)w * (size_t)strides[3];
}

typedef struct Guarded16 {
  uint16_t *storage;
  uint16_t *data;
  uint16_t *host_storage;
  size_t count;
  cudnnDataType_t type;
  uint16_t guard;
} Guarded16;

static int guarded16_create(Guarded16 *buffer, cudnnDataType_t type,
                            const float *values, size_t count) {
  const size_t storage_count = count + 2u * kGuardElements;
  memset(buffer, 0, sizeof(*buffer));
  buffer->count = count;
  buffer->type = type;
  buffer->guard = cudnn_test_encode16(type, 37.125f);
  buffer->host_storage = (uint16_t *)malloc(storage_count * sizeof(uint16_t));
  if (!buffer->host_storage)
    return 0;
  for (size_t i = 0; i < kGuardElements; ++i) {
    buffer->host_storage[i] = buffer->guard;
    buffer->host_storage[kGuardElements + count + i] = buffer->guard;
  }
  for (size_t i = 0; i < count; ++i)
    buffer->host_storage[kGuardElements + i] =
        cudnn_test_encode16(type, values[i]);
  if (cudaMalloc((void **)&buffer->storage,
                 storage_count * sizeof(uint16_t)) != cudaSuccess)
    return 0;
  buffer->data = buffer->storage + kGuardElements;
  return cudaMemcpy(buffer->storage, buffer->host_storage,
                    storage_count * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static int guarded16_upload(Guarded16 *buffer, const float *values) {
  const size_t storage_count = buffer->count + 2u * kGuardElements;
  for (size_t i = 0; i < buffer->count; ++i)
    buffer->host_storage[kGuardElements + i] =
        cudnn_test_encode16(buffer->type, values[i]);
  return cudaMemcpy(buffer->storage, buffer->host_storage,
                    storage_count * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static int guarded16_read(Guarded16 *buffer) {
  const size_t storage_count = buffer->count + 2u * kGuardElements;
  return cudaMemcpy(buffer->host_storage, buffer->storage,
                    storage_count * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
         cudaSuccess;
}

static void guarded16_destroy(Guarded16 *buffer) {
  if (buffer->storage)
    (void)cudaFree(buffer->storage);
  free(buffer->host_storage);
  memset(buffer, 0, sizeof(*buffer));
}

static int guarded16_check(const Guarded16 *buffer, const char *name) {
  for (size_t i = 0; i < kGuardElements; ++i) {
    if (buffer->host_storage[i] != buffer->guard ||
        buffer->host_storage[kGuardElements + buffer->count + i] !=
            buffer->guard) {
      fprintf(stderr, "%s 16-bit guard changed at %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static int guarded16_matches(const Guarded16 *buffer, const float *values,
                             const char *name) {
  for (size_t i = 0; i < buffer->count; ++i) {
    if (buffer->host_storage[kGuardElements + i] !=
        cudnn_test_encode16(buffer->type, values[i])) {
      fprintf(stderr, "%s 16-bit input changed at physical index %zu\n",
              name, i);
      return 0;
    }
  }
  return 1;
}

static float guarded16_value(const Guarded16 *buffer, size_t physical_index) {
  return cudnn_test_decode16(
      buffer->type, buffer->host_storage[kGuardElements + physical_index]);
}

static void low_fill_layout(cudnnDataType_t type, float *storage,
                            size_t storage_count, const int strides[4],
                            const float logical[kElements],
                            float padding_value) {
  for (size_t i = 0; i < storage_count; ++i)
    storage[i] = cudnn_test_decode16(type,
                                     cudnn_test_encode16(type, padding_value));
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t logical_index = (size_t)(((n * kC + c) * kH + h) * kW + w);
          const size_t physical_index = low_offset4d(strides, n, c, h, w);
          storage[physical_index] = cudnn_test_decode16(
              type, cudnn_test_encode16(type, logical[logical_index]));
        }
}

static void low_group_coords(cudnnSoftmaxMode_t mode, size_t group,
                             size_t item, int *n, int *c, int *h, int *w) {
  if (mode == CUDNN_SOFTMAX_MODE_INSTANCE) {
    *n = (int)group;
    *c = (int)(item / (kH * kW));
    *h = (int)((item % (kH * kW)) / kW);
    *w = (int)(item % kW);
  } else {
    const size_t spatial = group % (kH * kW);
    *n = (int)(group / (kH * kW));
    *c = (int)item;
    *h = (int)(spatial / kW);
    *w = (int)(spatial % kW);
  }
}

static size_t low_group_count(cudnnSoftmaxMode_t mode) {
  return mode == CUDNN_SOFTMAX_MODE_INSTANCE ? kN : (size_t)kN * kH * kW;
}

static size_t low_group_size(cudnnSoftmaxMode_t mode) {
  return mode == CUDNN_SOFTMAX_MODE_INSTANCE ? (size_t)kC * kH * kW : kC;
}

static void low_cpu_forward(cudnnDataType_t type, cudnnSoftmaxMode_t mode,
                            cudnnSoftmaxAlgorithm_t algorithm, float alpha,
                            float beta, const float *x, const int x_strides[4],
                            const float *old_y, const int y_strides[4],
                            float *expected) {
  for (size_t group = 0; group < low_group_count(mode); ++group) {
    double maximum = -INFINITY;
    const size_t elements = low_group_size(mode);
    for (size_t item = 0; item < elements; ++item) {
      int n, c, h, w;
      low_group_coords(mode, group, item, &n, &c, &h, &w);
      const double value = x[low_offset4d(x_strides, n, c, h, w)];
      if (value > maximum)
        maximum = value;
    }
    double denominator = 0.0;
    for (size_t item = 0; item < elements; ++item) {
      int n, c, h, w;
      low_group_coords(mode, group, item, &n, &c, &h, &w);
      const double value = x[low_offset4d(x_strides, n, c, h, w)];
      denominator += exp(value - maximum);
    }
    const double log_denominator = log(denominator);
    for (size_t item = 0; item < elements; ++item) {
      int n, c, h, w;
      low_group_coords(mode, group, item, &n, &c, &h, &w);
      const size_t x_offset = low_offset4d(x_strides, n, c, h, w);
      const size_t y_offset = low_offset4d(y_strides, n, c, h, w);
      const double shifted = (double)x[x_offset] - maximum;
      const double result = algorithm == CUDNN_SOFTMAX_LOG
                                ? shifted - log_denominator
                                : exp(shifted) / denominator;
      const double previous = beta == 0.0f ? 0.0 : (double)beta * old_y[y_offset];
      expected[y_offset] = cudnn_test_decode16(
          type, cudnn_test_encode16(type, (float)(alpha * result + previous)));
    }
  }
}

static void low_cpu_backward(cudnnDataType_t type, cudnnSoftmaxMode_t mode,
                             cudnnSoftmaxAlgorithm_t algorithm, float alpha,
                             float beta, const float *y, const int y_strides[4],
                             const float *dy, const int dy_strides[4],
                             const float *old_dx, const int dx_strides[4],
                             float *expected) {
  for (size_t group = 0; group < low_group_count(mode); ++group) {
    const size_t elements = low_group_size(mode);
    double reduction = 0.0;
    for (size_t item = 0; item < elements; ++item) {
      int n, c, h, w;
      low_group_coords(mode, group, item, &n, &c, &h, &w);
      const double y_value = y[low_offset4d(y_strides, n, c, h, w)];
      const double dy_value = dy[low_offset4d(dy_strides, n, c, h, w)];
      reduction += algorithm == CUDNN_SOFTMAX_LOG ? dy_value : y_value * dy_value;
    }
    for (size_t item = 0; item < elements; ++item) {
      int n, c, h, w;
      low_group_coords(mode, group, item, &n, &c, &h, &w);
      const size_t y_offset = low_offset4d(y_strides, n, c, h, w);
      const size_t dy_offset = low_offset4d(dy_strides, n, c, h, w);
      const size_t dx_offset = low_offset4d(dx_strides, n, c, h, w);
      const double y_value = y[y_offset];
      const double dy_value = dy[dy_offset];
      const double result = algorithm == CUDNN_SOFTMAX_LOG
                                ? dy_value - exp(y_value) * reduction
                                : y_value * (dy_value - reduction);
      const double previous = beta == 0.0f ? 0.0 : (double)beta * old_dx[dx_offset];
      expected[dx_offset] = cudnn_test_decode16(
          type, cudnn_test_encode16(type, (float)(alpha * result + previous)));
    }
  }
}

static int low_compare_logical(const Guarded16 *actual, const int strides[4],
                               const float *expected, const char *name) {
  const float tolerance = actual->type == CUDNN_DATA_HALF ? 0.0035f : 0.02f;
  float maximum_error = 0.0f;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = low_offset4d(strides, n, c, h, w);
          const float value = guarded16_value(actual, offset);
          const float reference = expected[offset];
          if (!isfinite(value) || !isfinite(reference) ||
              fabsf(value - reference) > tolerance) {
            fprintf(stderr,
                    "%s mismatch at NCHW (%d,%d,%d,%d): expected %.9g, got "
                    "%.9g (limit %.4g)\n",
                    name, n, c, h, w, reference, value, tolerance);
            return 0;
          }
          const float error = fabsf(value - reference);
          if (error > maximum_error)
            maximum_error = error;
        }
  printf("  %s PASS max_abs_error=%.9g\n", name, maximum_error);
  return 1;
}

static cudnnStatus_t low_make_tensor(cudnnTensorDescriptor_t *descriptor,
                                    cudnnDataType_t type,
                                    const int strides[4]) {
  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return cudnnSetTensor4dDescriptorEx(*descriptor, type, kN, kC, kH, kW,
                                      strides[0], strides[1], strides[2],
                                      strides[3]);
}

static int check_low_precision_softmax(cudnnHandle_t handle,
                                       cudaStream_t stream,
                                       cudnnDataType_t type) {
  cudnnTensorDescriptor_t xd = NULL, yd = NULL, dyd = NULL, dxd = NULL;
  Guarded16 x = {0}, y = {0}, dy = {0}, dx = {0};
  float x_logical[kElements], dy_logical[kElements];
  float y_logical[kElements], dx_logical[kElements];
  float x_storage[kLowXCount], y_storage[kLowYCount];
  float dy_storage[kLowDyCount], dx_storage[kLowDxCount];
  float nan_y_storage[kLowYCount], nan_dx_storage[kLowDxCount];
  float expected_y[kLowYCount], expected_dx[kLowDxCount];
  float y_decoded[kLowYCount];
  uint16_t y_snapshot[kLowYCount];
  const char *type_name = type == CUDNN_DATA_HALF ? "FP16" : "BF16";
  int passed = 0;

  for (size_t i = 0; i < kElements; ++i) {
    x_logical[i] = (float)((int)((i * 7u + 3u) % 13u) - 6) * 0.3125f;
    dy_logical[i] = (float)((int)((i * 11u + 1u) % 15u) - 7) * 0.1875f;
    y_logical[i] = (float)((int)((i * 5u + 2u) % 9u) - 4) * 0.125f;
    dx_logical[i] = (float)((int)((i * 3u + 1u) % 11u) - 5) * 0.125f;
  }
  low_fill_layout(type, x_storage, kLowXCount, kLowXStrides, x_logical, -17.25f);
  low_fill_layout(type, y_storage, kLowYCount, kLowYStrides, y_logical, -19.25f);
  low_fill_layout(type, dy_storage, kLowDyCount, kLowDyStrides, dy_logical,
                  -21.25f);
  low_fill_layout(type, dx_storage, kLowDxCount, kLowDxStrides, dx_logical,
                  -23.25f);
  for (size_t i = 0; i < kLowYCount; ++i)
    nan_y_storage[i] = NAN;
  for (size_t i = 0; i < kLowDxCount; ++i)
    nan_dx_storage[i] = NAN;

  CHECK_CUDNN(low_make_tensor(&xd, type, kLowXStrides));
  CHECK_CUDNN(low_make_tensor(&yd, type, kLowYStrides));
  CHECK_CUDNN(low_make_tensor(&dyd, type, kLowDyStrides));
  CHECK_CUDNN(low_make_tensor(&dxd, type, kLowDxStrides));
  if (!guarded16_create(&x, type, x_storage, kLowXCount) ||
      !guarded16_create(&y, type, y_storage, kLowYCount) ||
      !guarded16_create(&dy, type, dy_storage, kLowDyCount) ||
      !guarded16_create(&dx, type, dx_storage, kLowDxCount)) {
    fprintf(stderr, "%s softmax device allocation failed\n", type_name);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetStream(handle, stream));

  const cudnnSoftmaxAlgorithm_t algorithms[] = {
      CUDNN_SOFTMAX_FAST, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_LOG};
  const cudnnSoftmaxMode_t modes[] = {
      CUDNN_SOFTMAX_MODE_CHANNEL, CUDNN_SOFTMAX_MODE_INSTANCE};
  char label[128];
  for (size_t ai = 0; ai < sizeof(algorithms) / sizeof(algorithms[0]); ++ai) {
    for (size_t mi = 0; mi < sizeof(modes) / sizeof(modes[0]); ++mi) {
      const cudnnSoftmaxAlgorithm_t algorithm = algorithms[ai];
      const cudnnSoftmaxMode_t mode = modes[mi];
      const float alpha = 0.75f, beta = -0.25f;
      if (!guarded16_upload(&y, y_storage) ||
          !guarded16_upload(&dx, dx_storage))
        goto cleanup;
      low_cpu_forward(type, mode, algorithm, alpha, beta, x_storage,
                      kLowXStrides, y_storage, kLowYStrides, expected_y);
      CHECK_CUDNN(cudnnSoftmaxForward(handle, algorithm, mode, &alpha, xd,
                                      x.data, &beta, yd, y.data));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      if (!guarded16_read(&x) || !guarded16_read(&y) ||
          !guarded16_check(&x, "low precision softmax x") ||
          !guarded16_check(&y, "low precision softmax y") ||
          !guarded16_matches(&x, x_storage, "low precision softmax x") ||
          !low_compare_logical(&y, kLowYStrides, expected_y, "softmax forward"))
        goto cleanup;
      for (size_t i = 0; i < kLowYCount; ++i)
        y_decoded[i] = guarded16_value(&y, i);
      memcpy(y_snapshot, y.host_storage + kGuardElements,
             kLowYCount * sizeof(uint16_t));

      low_cpu_backward(type, mode, algorithm, 0.65f, -0.2f, y_decoded,
                       kLowYStrides, dy_storage, kLowDyStrides, dx_storage,
                       kLowDxStrides, expected_dx);
      if (!guarded16_upload(&dx, dx_storage))
        goto cleanup;
      {
        const float backward_alpha = 0.65f, backward_beta = -0.2f;
        CHECK_CUDNN(cudnnSoftmaxBackward(
            handle, algorithm, mode, &backward_alpha, yd, y.data, dyd, dy.data,
            &backward_beta, dxd, dx.data));
      }
      CHECK_CUDA(cudaStreamSynchronize(stream));
      if (!guarded16_read(&y) || !guarded16_read(&dy) || !guarded16_read(&dx) ||
          !guarded16_check(&y, "low precision backward y") ||
          !guarded16_check(&dy, "low precision backward dy") ||
          !guarded16_check(&dx, "low precision backward dx") ||
          memcmp(y.host_storage + kGuardElements, y_snapshot,
                 kLowYCount * sizeof(uint16_t)) != 0 ||
          !guarded16_matches(&dy, dy_storage, "low precision backward dy") ||
          !low_compare_logical(&dx, kLowDxStrides, expected_dx,
                               "softmax backward"))
        goto cleanup;
      snprintf(label, sizeof(label), "%s algorithm=%d mode=%d forward/backward",
               type_name, (int)algorithm, (int)mode);
      puts(label);
    }
  }

  /* beta=0 must ignore NaN values in the prior output and gradient. */
  if (!guarded16_upload(&y, nan_y_storage))
    goto cleanup;
  {
    const float alpha = 1.0f, beta = 0.0f;
    low_cpu_forward(type, CUDNN_SOFTMAX_MODE_CHANNEL, CUDNN_SOFTMAX_ACCURATE,
                    alpha, beta, x_storage, kLowXStrides, nan_y_storage,
                    kLowYStrides, expected_y);
    CHECK_CUDNN(cudnnSoftmaxForward(handle, CUDNN_SOFTMAX_ACCURATE,
                                    CUDNN_SOFTMAX_MODE_CHANNEL, &alpha, xd,
                                    x.data, &beta, yd, y.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded16_read(&y) ||
      !low_compare_logical(&y, kLowYStrides, expected_y,
                           "softmax beta=0 ignores NaN y"))
    goto cleanup;
  for (size_t i = 0; i < kLowYCount; ++i)
    y_decoded[i] = guarded16_value(&y, i);
  if (!guarded16_upload(&dx, nan_dx_storage))
    goto cleanup;
  {
    const float alpha = 1.0f, beta = 0.0f;
    low_cpu_backward(type, CUDNN_SOFTMAX_MODE_CHANNEL,
                     CUDNN_SOFTMAX_ACCURATE, alpha, beta, y_decoded,
                     kLowYStrides, dy_storage, kLowDyStrides, nan_dx_storage,
                     kLowDxStrides, expected_dx);
    CHECK_CUDNN(cudnnSoftmaxBackward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        yd, y.data, dyd, dy.data, &beta, dxd, dx.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded16_read(&dx) ||
      !low_compare_logical(&dx, kLowDxStrides, expected_dx,
                           "softmax backward beta=0 ignores NaN dx"))
    goto cleanup;

  /* Exact x=y and dy=dx aliases remain valid for 16-bit storage. */
  if (!guarded16_upload(&x, x_storage))
    goto cleanup;
  low_cpu_forward(type, CUDNN_SOFTMAX_MODE_CHANNEL, CUDNN_SOFTMAX_ACCURATE,
                  1.0f, 0.0f, x_storage, kLowXStrides, x_storage,
                  kLowXStrides, expected_y);
  {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnSoftmaxForward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        xd, x.data, &beta, xd, x.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded16_read(&x) ||
      !low_compare_logical(&x, kLowXStrides, expected_y,
                           "softmax forward exact in-place"))
    goto cleanup;

  if (!guarded16_upload(&x, x_storage) ||
      !guarded16_upload(&y, y_storage))
    goto cleanup;
  {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnSoftmaxForward(handle, CUDNN_SOFTMAX_ACCURATE,
                                    CUDNN_SOFTMAX_MODE_CHANNEL, &alpha, xd,
                                    x.data, &beta, yd, y.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded16_read(&y))
    goto cleanup;
  for (size_t i = 0; i < kLowYCount; ++i)
    y_decoded[i] = guarded16_value(&y, i);
  low_cpu_backward(type, CUDNN_SOFTMAX_MODE_CHANNEL, CUDNN_SOFTMAX_ACCURATE,
                   0.7f, 0.2f, y_decoded, kLowYStrides, dy_storage,
                   kLowDyStrides, dy_storage, kLowDyStrides, expected_dx);
  if (!guarded16_upload(&dy, dy_storage))
    goto cleanup;
  {
    const float alpha = 0.7f, beta = 0.2f;
    CHECK_CUDNN(cudnnSoftmaxBackward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        yd, y.data, dyd, dy.data, &beta, dyd, dy.data));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded16_read(&dy) ||
      !low_compare_logical(&dy, kLowDyStrides, expected_dx,
                           "softmax backward exact dy=dx"))
    goto cleanup;

  {
    const float alpha = 1.0f, beta = 0.0f;
    const cudnnStatus_t status = cudnnSoftmaxForward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        xd, (const void *)((const char *)x.data + 1), &beta, yd, y.data);
    if (status != CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER) {
      fprintf(stderr, "%s misaligned input returned %s (%d)\n", type_name,
              cudnnGetErrorString(status), (int)status);
      goto cleanup;
    }
  }
  {
    const float alpha = 1.0f, beta = 0.0f;
    const cudnnStatus_t status = cudnnSoftmaxBackward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        yd, y.data, dyd, dy.data, &beta, dyd,
        (void *)((char *)dy.data + sizeof(uint16_t)));
    if (status != CUDNN_STATUS_BAD_PARAM) {
      fprintf(stderr, "%s partial dy/dx overlap returned %s (%d)\n", type_name,
              cudnnGetErrorString(status), (int)status);
      goto cleanup;
    }
  }
  printf("PASS cuDNN %s softmax types, independent strides, aliases and NaN "
         "beta-zero behavior\n", type_name);
  passed = 1;
cleanup:
  guarded16_destroy(&dx);
  guarded16_destroy(&dy);
  guarded16_destroy(&y);
  guarded16_destroy(&x);
  if (dxd) (void)cudnnDestroyTensorDescriptor(dxd);
  if (dyd) (void)cudnnDestroyTensorDescriptor(dyd);
  if (yd) (void)cudnnDestroyTensorDescriptor(yd);
  if (xd) (void)cudnnDestroyTensorDescriptor(xd);
  return passed;
}

static int check_low_precision_softmax_rounding(cudnnHandle_t handle,
                                                cudaStream_t stream,
                                                cudnnDataType_t type) {
  cudnnTensorDescriptor_t descriptor = NULL;
  Guarded16 x = {0}, y = {0}, dy = {0}, dx = {0};
  const int strides[4] = {2, 1, 1, 1};
  const float zeros[2] = {0.0f, 0.0f};
  const float half_y[2] = {0.5f, 0.5f};
  const float dy_values[2] = {1.0f, -1.0f};
  const float nan_values[2] = {NAN, NAN};
  const float midpoint[2] = {
      type == CUDNN_DATA_HALF ? 1.00048828125f : 1.00390625f,
      type == CUDNN_DATA_HALF ? 1.00146484375f : 1.01171875f};
  const uint16_t even_result[2] = {
      type == CUDNN_DATA_HALF ? 0x3c00u : 0x3f80u,
      type == CUDNN_DATA_HALF ? 0x3c02u : 0x3f82u};
  int passed = 0;
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&descriptor));
  CHECK_CUDNN(cudnnSetTensor4dDescriptorEx(descriptor, type, 1, 2, 1, 1,
                                           strides[0], strides[1], strides[2],
                                           strides[3]));
  if (!guarded16_create(&x, type, zeros, 2) ||
      !guarded16_create(&y, type, nan_values, 2) ||
      !guarded16_create(&dy, type, dy_values, 2) ||
      !guarded16_create(&dx, type, nan_values, 2))
    goto cleanup;
  CHECK_CUDNN(cudnnSetStream(handle, stream));

  for (size_t i = 0; i < 2; ++i) {
    const float alpha = 2.0f * midpoint[i];
    const float beta = 0.0f;
    CHECK_CUDNN(cudnnSoftmaxForward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        descriptor, x.data, &beta, descriptor, y.data));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!guarded16_read(&y) ||
        y.host_storage[kGuardElements] != even_result[i] ||
        y.host_storage[kGuardElements + 1] != even_result[i]) {
      fprintf(stderr, "16-bit softmax forward ties-to-even case %zu failed\n", i);
      goto cleanup;
    }

    if (!guarded16_upload(&y, half_y) ||
        !guarded16_upload(&dx, nan_values))
      goto cleanup;
    CHECK_CUDNN(cudnnSoftmaxBackward(
        handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
        descriptor, y.data, descriptor, dy.data, &beta, descriptor, dx.data));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!guarded16_read(&dx) ||
        dx.host_storage[kGuardElements] != even_result[i] ||
        dx.host_storage[kGuardElements + 1] != (uint16_t)(even_result[i] | 0x8000u)) {
      fprintf(stderr, "16-bit softmax backward ties-to-even case %zu failed\n", i);
      goto cleanup;
    }
  }
  printf("PASS cuDNN %s softmax forward/backward ties-to-even conversion\n",
         type == CUDNN_DATA_HALF ? "FP16" : "BF16");
  passed = 1;
cleanup:
  guarded16_destroy(&dx);
  guarded16_destroy(&dy);
  guarded16_destroy(&y);
  guarded16_destroy(&x);
  if (descriptor) (void)cudnnDestroyTensorDescriptor(descriptor);
  return passed;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t descriptor = NULL;
  cudaStream_t producer = NULL, consumer = NULL;
  cudaEvent_t dependency = NULL;
  float x[kElements], moderate_x[kElements], dy[kElements];
  float initial_y[kElements], initial_dx[kElements];
  float nan_y[kElements], nan_dx[kElements];
  const int nhwc_strides[4] = {18, 1, 9, 3};
  const int padded_nhwc_strides[4] = {23, 1, 9, 3};
  int passed = 0;

  for (size_t index = 0; index < kElements; ++index) {
    const int broad = (int)((index * 37u + 11u) % 9u) - 4;
    const int detail = (int)((index * 13u + 2u) % 7u) - 3;
    const int medium = (int)((index * 19u + 5u) % 9u) - 4;
    x[index] = (float)broad * 27.0f + (float)detail * 0.03125f;
    moderate_x[index] = (float)medium * 0.5f + (float)detail * 0.03125f;
    dy[index] = (float)((int)((index * 11u + 3u) % 13u) - 6) * 0.375f;
    initial_y[index] = (float)((int)((index * 7u + 1u) % 11u) - 5) * 0.125f;
    initial_dx[index] = (float)((int)((index * 5u + 4u) % 13u) - 6) * 0.1875f;
    nan_y[index] = NAN;
    nan_dx[index] = NAN;
  }
  {
    int positive = 0, negative = 0;
    for (size_t index = 0; index < kElements; ++index) {
      positive |= dy[index] > 0.0f;
      negative |= dy[index] < 0.0f;
    }
    if (!positive || !negative) {
      fprintf(stderr, "test dY must contain both positive and negative values\n");
      goto cleanup;
    }
  }

  CHECK_CUDNN(cudnnCreate(&handle));
  if (!check_tensor_size_queries())
    goto cleanup;
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&descriptor));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, kN, kC, kH, kW));
  CHECK_CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
  CHECK_CUDA(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
  CHECK_CUDA(cudaEventCreateWithFlags(&dependency, cudaEventDisableTiming));

  if (!run_mode(handle, descriptor, producer, consumer, dependency,
                CUDNN_SOFTMAX_MODE_CHANNEL, x, moderate_x, dy, initial_y,
                initial_dx, nan_y, nan_dx) ||
      !run_mode(handle, descriptor, producer, consumer, dependency,
                CUDNN_SOFTMAX_MODE_INSTANCE, x, moderate_x, dy, initial_y,
                initial_dx, nan_y, nan_dx) ||
      !check_destroyed_stream_rebind(handle, descriptor, x, initial_y))
    goto cleanup;
  if (!check_large_reduction(handle, producer) ||
      !check_nhwc_layout(handle, producer, nhwc_strides, 36, 1,
                         "NHWC descriptor") ||
      !check_nhwc_layout(handle, producer, padded_nhwc_strides, 41, 0,
                         "padded NHWC strides"))
    goto cleanup;

  if (!check_low_precision_softmax(handle, producer, CUDNN_DATA_HALF) ||
      !check_low_precision_softmax_rounding(handle, producer,
                                            CUDNN_DATA_HALF) ||
      !check_low_precision_softmax(handle, producer, CUDNN_DATA_BFLOAT16) ||
      !check_low_precision_softmax_rounding(handle, producer,
                                            CUDNN_DATA_BFLOAT16))
    goto cleanup;

  puts("PASS cuDNN public softmax forward/backward: FP32 NCHW/NHWC and padded "
       "strides, FP16/BF16 independent strides, CHANNEL/INSTANCE, "
       "FAST/ACCURATE/LOG, FP32 accumulation, ties-to-even storage, guards, "
       "in-place, alpha/beta and event-linked streams");
  passed = 1;
cleanup:
  if (dependency)
    (void)cudaEventDestroy(dependency);
  if (consumer)
    (void)cudaStreamDestroy(consumer);
  if (producer)
    (void)cudaStreamDestroy(producer);
  if (descriptor)
    (void)cudnnDestroyTensorDescriptor(descriptor);
  if (handle)
    (void)cudnnDestroy(handle);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
