#include <cuda_runtime_api.h>
#include <cudnn.h>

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

  puts("PASS cuDNN public softmax forward/backward: FP32 NCHW/NHWC and padded "
       "strides, CHANNEL/INSTANCE, FAST/ACCURATE/LOG, double CPU oracle, "
       "guards, in-place, alpha/beta and event-linked streams");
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
