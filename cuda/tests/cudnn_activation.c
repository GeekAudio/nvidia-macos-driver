#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { kN = 1, kC = 2, kH = 2, kW = 3, kElements = kN * kC * kH * kW };
enum { kGuardCount = 1 };

static const float kGuard = 937421.25f;
static const int kNchwStrides[4] = {kC * kH * kW, kH * kW, kW, 1};
static const int kNhwcStrides[4] = {kH * kW * kC, 1, kW * kC, kC};

typedef struct DeviceTensor {
  float *device;
  float storage[kElements + 2 * kGuardCount];
} DeviceTensor;

#define CHECK_CUDA(expression)                                               \
  do {                                                                       \
    cudaError_t status_ = (expression);                                      \
    if (status_ != cudaSuccess) {                                            \
      fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__,  \
              #expression, cudaGetErrorString(status_), (int)status_);       \
      goto cleanup;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_CUDNN(expression)                                              \
  do {                                                                       \
    cudnnStatus_t status_ = (expression);                                    \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                   \
      fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__,  \
              #expression, cudnnGetErrorString(status_), (int)status_);      \
      goto cleanup;                                                          \
    }                                                                        \
  } while (0)

static size_t offset4d(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] + (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] + (size_t)w * (size_t)strides[3];
}

static void fill_tensor(DeviceTensor *tensor, const float *logical,
                        const int strides[4]) {
  tensor->storage[0] = kGuard;
  tensor->storage[kElements + 1] = kGuard;
  for (size_t index = 0; index < kElements; ++index)
    tensor->storage[kGuardCount + index] = -777.0f;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          size_t logical_index = (size_t)(((n * kC + c) * kH + h) * kW + w);
          size_t physical_index = offset4d(strides, n, c, h, w);
          tensor->storage[kGuardCount + physical_index] = logical[logical_index];
        }
}

static int allocate_tensor(DeviceTensor *tensor) {
  return cudaMalloc((void **)&tensor->device, sizeof(tensor->storage)) ==
             cudaSuccess &&
         cudaMemcpy(tensor->device, tensor->storage, sizeof(tensor->storage),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

static int read_tensor(DeviceTensor *tensor) {
  return cudaMemcpy(tensor->storage, tensor->device, sizeof(tensor->storage),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

static int check_guards(const DeviceTensor *tensor, const char *name) {
  if (tensor->storage[0] != kGuard || tensor->storage[kElements + 1] != kGuard) {
    fprintf(stderr, "%s: allocation guard changed\n", name);
    return 0;
  }
  return 1;
}

static void set_reference_layout(float storage[kElements + 2 * kGuardCount],
                                 const float logical[kElements],
                                 const int strides[4]) {
  storage[0] = kGuard;
  storage[kElements + 1] = kGuard;
  for (size_t index = 0; index < kElements; ++index)
    storage[kGuardCount + index] = -777.0f;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          size_t logical_index = (size_t)(((n * kC + c) * kH + h) * kW + w);
          size_t physical_index = offset4d(strides, n, c, h, w);
          storage[kGuardCount + physical_index] = logical[logical_index];
        }
}

static int compare_tensor(const DeviceTensor *actual,
                          const float expected[kElements],
                          const int strides[4], const char *name) {
  double maximum_error = 0.0;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          size_t logical_index = (size_t)(((n * kC + c) * kH + h) * kW + w);
          size_t physical_index = offset4d(strides, n, c, h, w);
          float value = actual->storage[kGuardCount + physical_index];
          float reference = expected[logical_index];
          if (isnan(reference) ? !isnan(value) : isnan(value)) {
            fprintf(stderr, "%s: NaN mismatch at %zu: %g vs %g\n", name,
                    logical_index, value, reference);
            return 0;
          }
          if (!isnan(reference)) {
            double error = fabs((double)value - reference);
            if (error > maximum_error)
              maximum_error = error;
            if (error > 1.0e-6) {
              fprintf(stderr, "%s: mismatch at %zu: %.9g vs %.9g\n", name,
                      logical_index, value, reference);
              return 0;
            }
          }
        }
  printf("PASS %s max_abs_error=%.9g\n", name, maximum_error);
  return 1;
}

static void relu_forward_reference(float result[kElements], const float *x,
                                   const float *old_y, float alpha, float beta,
                                   int propagate_nan) {
  for (size_t index = 0; index < kElements; ++index) {
    float activated;
    if (isnan(x[index]))
      activated = propagate_nan ? x[index] : 0.0f;
    else
      activated = x[index] > 0.0f ? x[index] : 0.0f;
    result[index] = alpha * activated +
                    (beta == 0.0f ? 0.0f : beta * old_y[index]);
  }
}

static void relu_backward_reference(float result[kElements], const float *x,
                                    const float *dy, const float *old_dx,
                                    float alpha, float beta,
                                    int propagate_nan) {
  for (size_t index = 0; index < kElements; ++index) {
    float gradient;
    if (isnan(x[index]))
      gradient = propagate_nan ? x[index] : 0.0f;
    else
      gradient = x[index] > 0.0f ? dy[index] : 0.0f;
    result[index] = alpha * gradient +
                    (beta == 0.0f ? 0.0f : beta * old_dx[index]);
  }
}

static cudnnStatus_t make_tensor(cudnnTensorDescriptor_t *descriptor,
                                 const int strides[4]) {
  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return cudnnSetTensor4dDescriptorEx(*descriptor, CUDNN_DATA_FLOAT, kN, kC,
                                      kH, kW, strides[0], strides[1],
                                      strides[2], strides[3]);
}

static int check_descriptor_lifecycle(void) {
  cudnnActivationDescriptor_t descriptor = NULL;
  cudnnActivationMode_t mode = CUDNN_ACTIVATION_TANH;
  cudnnNanPropagation_t nan_option = CUDNN_PROPAGATE_NAN;
  double coef = 9.0;
  int passed = 0;

  if (cudnnCreateActivationDescriptor(&descriptor) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudnnGetActivationDescriptor(descriptor, &mode, &nan_option, &coef) !=
          CUDNN_STATUS_BAD_PARAM ||
      mode != CUDNN_ACTIVATION_TANH || nan_option != CUDNN_PROPAGATE_NAN ||
      coef != 9.0)
    goto cleanup;
  if (cudnnSetActivationDescriptor(descriptor, (cudnnActivationMode_t)77,
                                   CUDNN_NOT_PROPAGATE_NAN, 0.0) !=
      CUDNN_STATUS_BAD_PARAM)
    goto cleanup;
  if (cudnnSetActivationDescriptor(descriptor, CUDNN_ACTIVATION_RELU,
                                   CUDNN_NOT_PROPAGATE_NAN, 0.0) !=
      CUDNN_STATUS_SUCCESS ||
      cudnnSetActivationDescriptor(descriptor, (cudnnActivationMode_t)77,
                                   CUDNN_PROPAGATE_NAN, 12.0) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnGetActivationDescriptor(descriptor, &mode, &nan_option, &coef) !=
          CUDNN_STATUS_SUCCESS ||
      mode != CUDNN_ACTIVATION_RELU ||
      nan_option != CUDNN_NOT_PROPAGATE_NAN || coef != 0.0)
    goto cleanup;
  double swish_beta = 0.0;
  const double precise_beta = 1.0 + 0x1p-40;
  if (cudnnGetActivationDescriptorSwishBeta(descriptor, &swish_beta) !=
          CUDNN_STATUS_SUCCESS || swish_beta != 1.0 ||
      cudnnSetActivationDescriptorSwishBeta(descriptor, precise_beta) !=
          CUDNN_STATUS_SUCCESS ||
      cudnnSetActivationDescriptor(descriptor, CUDNN_ACTIVATION_SWISH,
                                   CUDNN_PROPAGATE_NAN, 99.0) != CUDNN_STATUS_SUCCESS ||
      cudnnGetActivationDescriptorSwishBeta(descriptor, &swish_beta) !=
          CUDNN_STATUS_SUCCESS || swish_beta != precise_beta ||
      cudnnGetActivationDescriptorSwishBeta(descriptor, NULL) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetActivationDescriptorSwishBeta(NULL, 0.0) != CUDNN_STATUS_BAD_PARAM)
    goto cleanup;
  if (cudnnDestroyActivationDescriptor(descriptor) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudnnDestroyActivationDescriptor(descriptor) != CUDNN_STATUS_BAD_PARAM)
    goto cleanup;
  descriptor = NULL;
  puts("PASS activation descriptor lifecycle and invalid enum handling");
  passed = 1;
cleanup:
  if (descriptor)
    (void)cudnnDestroyActivationDescriptor(descriptor);
  if (!passed)
    fprintf(stderr, "activation descriptor lifecycle check failed\n");
  return passed;
}

// Use host libm in double precision. Gradients below are central differences
// of this forward-only reference, sampled away from piecewise boundaries.
static double reference_activation(cudnnActivationMode_t mode, double x,
                                   double parameter) {
  switch (mode) {
  case CUDNN_ACTIVATION_SIGMOID: return 1.0 / (1.0 + exp(-x));
  case CUDNN_ACTIVATION_TANH: return tanh(x);
  case CUDNN_ACTIVATION_CLIPPED_RELU: return fmin(fmax(x, 0.0), parameter);
  case CUDNN_ACTIVATION_ELU: return x >= 0.0 ? x : parameter * expm1(x);
  case CUDNN_ACTIVATION_SWISH: return x / (1.0 + exp(-parameter * x));
  default: return NAN;
  }
}

static int upload_tensor(DeviceTensor *tensor, const float *values,
                         const int strides[4]) {
  fill_tensor(tensor, values, strides);
  return cudaMemcpy(tensor->device, tensor->storage, sizeof(tensor->storage),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

static int check_activation_modes(
    cudnnHandle_t handle, cudnnActivationDescriptor_t activation,
    cudaStream_t stream, cudnnTensorDescriptor_t nchw, cudnnTensorDescriptor_t nhwc,
    DeviceTensor *x, DeviceTensor *y, DeviceTensor *dy, DeviceTensor *dx) {
  const struct {
    cudnnActivationMode_t mode;
    double parameter;
    const char *name;
  } cases[] = {
      {CUDNN_ACTIVATION_SIGMOID, 0, "sigmoid"}, {CUDNN_ACTIVATION_TANH, 0, "tanh"},
      {CUDNN_ACTIVATION_CLIPPED_RELU, 2, "clipped ReLU"},
      {CUDNN_ACTIVATION_ELU, 1.75, "ELU"},
      {CUDNN_ACTIVATION_SWISH, 1, "Swish default"},
      {CUDNN_ACTIVATION_SWISH, 0, "Swish beta=0"},
      {CUDNN_ACTIVATION_SWISH, 1.5, "Swish beta=1.5"},
      {CUDNN_ACTIVATION_SWISH, -0.75, "Swish beta=-0.75"}};
  const float input[kElements] = {-80, -3, -1, -0.25f, -1e-4f, 0.125f,
                                   0.5f, 1.125f, 1.75f, 2.5f, 4, 80};
  const float grad[kElements] = {1, -1.5f, 0.25f, 2, -0.5f, 0.75f,
                                  -2.5f, 1.25f, 3, -2, 0.5f, 2};
  const float one = 1, zero = 0, alpha = -0.75f, beta = 0.25f;
  float old[kElements], previous[kElements], expected[kElements];
  const double step = 1e-6;
  char label[100];
  for (int i = 0; i < kElements; ++i) {
    old[i] = (i - 5) * 0.125f;
    previous[i] = NAN;
  }
  if (!upload_tensor(x, input, kNchwStrides) || !upload_tensor(dy, grad, kNchwStrides))
    return 0;
  for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k) {
    const cudnnActivationMode_t mode = cases[k].mode;
    const double parameter = cases[k].parameter;
    CHECK_CUDNN(cudnnSetActivationDescriptor(activation, mode, CUDNN_PROPAGATE_NAN,
                                             mode == CUDNN_ACTIVATION_SWISH ? 99 : parameter));
    if (mode == CUDNN_ACTIVATION_SWISH && parameter != 1)
      CHECK_CUDNN(cudnnSetActivationDescriptorSwishBeta(activation, parameter));
    if (!upload_tensor(y, previous, kNhwcStrides) || !upload_tensor(dx, old, kNhwcStrides))
      return 0;
    CHECK_CUDNN(cudnnActivationForward(handle, activation, &one, nchw, x->device + kGuardCount,
                                       &zero, nhwc, y->device + kGuardCount));
    CHECK_CUDNN(cudnnActivationBackward(handle, activation, &alpha, nhwc, y->device + kGuardCount,
                                        nchw, dy->device + kGuardCount, nchw, x->device + kGuardCount,
                                        &beta, nhwc, dx->device + kGuardCount));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!read_tensor(y) || !read_tensor(dx) || !check_guards(y, "y") || !check_guards(dx, "dx"))
      return 0;
    for (int i = 0; i < kElements; ++i)
      expected[i] = (float)reference_activation(mode, input[i], parameter);
    snprintf(label, sizeof(label), "%s forward", cases[k].name);
    if (!compare_tensor(y, expected, kNhwcStrides, label))
      return 0;
    for (int i = 0; i < kElements; ++i) {
      double upper = reference_activation(mode, input[i] + step, parameter);
      double lower = reference_activation(mode, input[i] - step, parameter);
      expected[i] = (float)(alpha * grad[i] * (upper - lower) / (2 * step) + beta * old[i]);
    }
    snprintf(label, sizeof(label), "%s backward finite differences", cases[k].name);
    if (!compare_tensor(dx, expected, kNhwcStrides, label))
      return 0;
  }
  return read_tensor(x) && check_guards(x, "x") &&
         compare_tensor(x, input, kNchwStrides, "preserved x") &&
         read_tensor(dy) && check_guards(dy, "dy") &&
         compare_tensor(dy, grad, kNchwStrides, "preserved dy");
cleanup:
  return 0;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dy_desc = NULL,
                          dx_desc = NULL;
  cudaStream_t stream = NULL;
  DeviceTensor x_device = {0}, y_device = {0}, dy_device = {0},
               dx_device = {0};
  float x[kElements] = {-3.0f, -1.0f, -0.0f, 0.0f, 0.25f, 2.0f,
                        -4.0f, 1.5f, -0.5f, 0.75f, NAN, 3.0f};
  float old_y[kElements] = {0.2f, -0.3f, 1.0f, -1.0f, 0.25f, 2.0f,
                            -0.4f, 0.5f, -0.7f, 0.8f, 0.9f, -1.1f};
  float dy[kElements] = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 2.5f,
                         -0.75f, 1.25f, -3.0f, 4.0f, 1.5f, -0.5f};
  float old_dx[kElements] = {-0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f,
                             -0.8f, 0.9f, -1.0f, 1.1f, -1.2f, 1.3f};
  float expected[kElements];
  float nan_destination[kElements];
  float alias_before[kElements + 2 * kGuardCount];
  float unsupported_before[kElements + 2 * kGuardCount];
  float alpha = -0.65f, beta = 0.25f;
  int passed = 0;

  if (!check_descriptor_lifecycle())
    goto cleanup;
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnCreateActivationDescriptor(&activation));
  CHECK_CUDNN(cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_RELU,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
  CHECK_CUDNN(make_tensor(&x_desc, kNchwStrides));
  CHECK_CUDNN(make_tensor(&y_desc, kNhwcStrides));
  CHECK_CUDNN(make_tensor(&dy_desc, kNchwStrides));
  CHECK_CUDNN(make_tensor(&dx_desc, kNhwcStrides));
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK_CUDNN(cudnnSetStream(handle, stream));

  fill_tensor(&x_device, x, kNchwStrides);
  fill_tensor(&y_device, old_y, kNhwcStrides);
  fill_tensor(&dy_device, dy, kNchwStrides);
  fill_tensor(&dx_device, old_dx, kNhwcStrides);
  if (!allocate_tensor(&x_device) || !allocate_tensor(&y_device) ||
      !allocate_tensor(&dy_device) || !allocate_tensor(&dx_device)) {
    fprintf(stderr, "activation: device allocation failed\n");
    goto cleanup;
  }

  relu_forward_reference(expected, x, old_y, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationForward(handle, activation, &alpha, x_desc,
                                     x_device.device + kGuardCount, &beta,
                                     y_desc, y_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&x_device) || !read_tensor(&y_device) ||
      !check_guards(&x_device, "forward input") ||
      !check_guards(&y_device, "forward output") ||
      !compare_tensor(&y_device, expected, kNhwcStrides,
                      "ReLU forward NHWC alpha/beta"))
    goto cleanup;

  for (size_t index = 0; index < kElements; ++index)
    nan_destination[index] = NAN;
  set_reference_layout(y_device.storage, nan_destination, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(y_device.device, y_device.storage,
                       sizeof(y_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.75f;
  beta = 0.0f;
  relu_forward_reference(expected, x, nan_destination, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationForward(handle, activation, &alpha, x_desc,
                                     x_device.device + kGuardCount, &beta,
                                     x_desc, y_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&y_device) || !check_guards(&y_device, "beta-zero output") ||
      !compare_tensor(&y_device, expected, kNchwStrides,
                      "ReLU beta=0 ignores NaN destination and handles +/-0"))
    goto cleanup;
  if (y_device.storage[kGuardCount + 2] != 0.0f ||
      y_device.storage[kGuardCount + 3] != 0.0f ||
      signbit(y_device.storage[kGuardCount + 2]) ||
      signbit(y_device.storage[kGuardCount + 3])) {
    fprintf(stderr, "ReLU did not normalize negative/positive zero to +0\n");
    goto cleanup;
  }

  fill_tensor(&x_device, x, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(x_device.device, x_device.storage,
                       sizeof(x_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.5f;
  beta = 0.25f;
  relu_forward_reference(expected, x, x, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationForward(
      handle, activation, &alpha, x_desc, x_device.device + kGuardCount,
      &beta, x_desc, x_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&x_device) || !check_guards(&x_device, "in-place forward") ||
      !compare_tensor(&x_device, expected, kNchwStrides,
                      "ReLU forward exact in-place"))
    goto cleanup;
  fill_tensor(&x_device, x, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(x_device.device, x_device.storage,
                       sizeof(x_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.75f;
  beta = 0.0f;
  relu_forward_reference(expected, x, x, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationForward(
      handle, activation, &alpha, x_desc, x_device.device + kGuardCount,
      &beta, x_desc, x_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&x_device) || !check_guards(&x_device, "beta-zero in-place") ||
      !compare_tensor(&x_device, expected, kNchwStrides,
                      "ReLU in-place beta=0 ignores NaN destination"))
    goto cleanup;
  if (isnan(x_device.storage[kGuardCount + 10]) ||
      x_device.storage[kGuardCount + 2] != 0.0f ||
      x_device.storage[kGuardCount + 3] != 0.0f ||
      signbit(x_device.storage[kGuardCount + 2]) ||
      signbit(x_device.storage[kGuardCount + 3])) {
    fprintf(stderr, "ReLU in-place beta-zero result has wrong NaN or zero\n");
    goto cleanup;
  }

  fill_tensor(&x_device, x, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(x_device.device, x_device.storage,
                       sizeof(x_device.storage), cudaMemcpyHostToDevice));

  fill_tensor(&dx_device, old_dx, kNhwcStrides);
  CHECK_CUDA(cudaMemcpy(dx_device.device, dx_device.storage,
                       sizeof(dx_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.5f;
  beta = -0.25f;
  relu_backward_reference(expected, x, dy, old_dx, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y_device.device + kGuardCount,
      dy_desc, dy_device.device + kGuardCount, x_desc,
      x_device.device + kGuardCount, &beta, dx_desc,
      dx_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&dy_device) || !read_tensor(&x_device) ||
      !read_tensor(&dx_device) || !check_guards(&dx_device, "backward output") ||
      !compare_tensor(&dx_device, expected, kNhwcStrides,
                      "ReLU backward mask alpha/beta"))
    goto cleanup;

  fill_tensor(&dy_device, dy, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(dy_device.device, dy_device.storage,
                       sizeof(dy_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.5f;
  beta = 0.25f;
  relu_backward_reference(expected, x, dy, dy, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y_device.device + kGuardCount,
      dy_desc, dy_device.device + kGuardCount, x_desc,
      x_device.device + kGuardCount, &beta, dy_desc,
      dy_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&dy_device) || !check_guards(&dy_device, "in-place backward") ||
      !compare_tensor(&dy_device, expected, kNchwStrides,
                      "ReLU backward exact in-place dy=dx"))
    goto cleanup;

  float dy_with_nan[kElements];
  memcpy(dy_with_nan, dy, sizeof(dy_with_nan));
  dy_with_nan[0] = NAN;
  fill_tensor(&dy_device, dy_with_nan, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(dy_device.device, dy_device.storage,
                       sizeof(dy_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.75f;
  beta = 0.0f;
  relu_backward_reference(expected, x, dy_with_nan, dy_with_nan, alpha, beta,
                           0);
  CHECK_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y_device.device + kGuardCount,
      dy_desc, dy_device.device + kGuardCount, x_desc,
      x_device.device + kGuardCount, &beta, dy_desc,
      dy_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&dy_device) ||
      !check_guards(&dy_device, "beta-zero in-place backward") ||
      !compare_tensor(&dy_device, expected, kNchwStrides,
                      "ReLU backward in-place beta=0 ignores NaN target"))
    goto cleanup;

  fill_tensor(&dx_device, nan_destination, kNhwcStrides);
  fill_tensor(&dy_device, dy, kNchwStrides);
  CHECK_CUDA(cudaMemcpy(dx_device.device, dx_device.storage,
                       sizeof(dx_device.storage), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dy_device.device, dy_device.storage,
                       sizeof(dy_device.storage), cudaMemcpyHostToDevice));
  alpha = 0.75f;
  beta = 0.0f;
  relu_backward_reference(expected, x, dy, nan_destination, alpha, beta, 0);
  CHECK_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y_device.device + kGuardCount,
      dy_desc, dy_device.device + kGuardCount, x_desc,
      x_device.device + kGuardCount, &beta, dx_desc,
      dx_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&dx_device) ||
      !compare_tensor(&dx_device, expected, kNhwcStrides,
                      "ReLU backward beta=0 ignores NaN destination"))
    goto cleanup;
  size_t checked_zero_count = 0;
  size_t negative_zero_count = 0;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          size_t logical_index = (size_t)(((n * kC + c) * kH + h) * kW + w);
          if (x[logical_index] != 0.0f)
            continue;
          size_t output_offset = offset4d(kNhwcStrides, n, c, h, w);
          float output_value = dx_device.storage[kGuardCount + output_offset];
          ++checked_zero_count;
          negative_zero_count += signbit(x[logical_index]) != 0;
          if (output_value != 0.0f || signbit(output_value)) {
            fprintf(stderr,
                    "ReLU backward zero mask mismatch at logical index %zu: "
                    "%a (input %a)\n",
                    logical_index, output_value, x[logical_index]);
            goto cleanup;
          }
        }
  if (checked_zero_count != 2 || negative_zero_count != 1) {
    fprintf(stderr,
            "activation test fixture expected one -0 and one +0 input\n");
    goto cleanup;
  }

  CHECK_CUDNN(cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_RELU,
                                           CUDNN_PROPAGATE_NAN, 0.0));
  alpha = 1.0f;
  beta = 0.0f;
  relu_forward_reference(expected, x, nan_destination, alpha, beta, 1);
  CHECK_CUDNN(cudnnActivationForward(handle, activation, &alpha, x_desc,
                                     x_device.device + kGuardCount, &beta,
                                     y_desc, y_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&y_device) ||
      !compare_tensor(&y_device, expected, kNhwcStrides,
                      "ReLU forward propagates NaN"))
    goto cleanup;

  relu_backward_reference(expected, x, dy, nan_destination, alpha, beta, 1);
  CHECK_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y_device.device + kGuardCount,
      dy_desc, dy_device.device + kGuardCount, x_desc,
      x_device.device + kGuardCount, &beta, dx_desc,
      dx_device.device + kGuardCount));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!read_tensor(&dx_device) ||
      !compare_tensor(&dx_device, expected, kNhwcStrides,
                      "ReLU backward propagates NaN"))
    goto cleanup;

  if (!read_tensor(&x_device))
    goto cleanup;
  memcpy(alias_before, x_device.storage, sizeof(alias_before));
  if (cudnnActivationForward(handle, activation, &alpha, x_desc,
                             x_device.device + kGuardCount, &beta, y_desc,
                             x_device.device + kGuardCount) !=
          CUDNN_STATUS_BAD_PARAM ||
      !read_tensor(&x_device) ||
      memcmp(alias_before, x_device.storage, sizeof(alias_before)) != 0) {
    fprintf(stderr, "activation: mismatched in-place descriptors wrote input\n");
    goto cleanup;
  }

  if (cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_IDENTITY,
                                   CUDNN_NOT_PROPAGATE_NAN, 0.0) !=
      CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "activation: could not set standalone IDENTITY mode\n");
    goto cleanup;
  }
  memcpy(unsupported_before, y_device.storage, sizeof(unsupported_before));
  alpha = 1.0f;
  beta = 0.0f;
  if (cudnnActivationForward(handle, activation, &alpha, x_desc,
                             x_device.device + kGuardCount, &beta, y_desc,
                             y_device.device + kGuardCount) !=
      CUDNN_STATUS_NOT_SUPPORTED ||
      !read_tensor(&y_device) ||
      memcmp(unsupported_before, y_device.storage,
             sizeof(unsupported_before)) != 0) {
    fprintf(stderr, "activation: unsupported mode wrote output or wrong status\n");
    goto cleanup;
  }

  puts("PASS cuDNN FP32 ReLU activation: descriptor, NHWC/NCHW strides, "
       "alpha/beta, mask, NaN policies, +/-0, beta-zero NaN target, guards");
  if (!check_activation_modes(handle, activation, stream, x_desc, y_desc,
                              &x_device, &y_device, &dy_device, &dx_device))
    goto cleanup;
  passed = 1;
cleanup:
  if (dx_device.device)
    (void)cudaFree(dx_device.device);
  if (dy_device.device)
    (void)cudaFree(dy_device.device);
  if (y_device.device)
    (void)cudaFree(y_device.device);
  if (x_device.device)
    (void)cudaFree(x_device.device);
  if (stream)
    (void)cudaStreamDestroy(stream);
  if (dx_desc)
    (void)cudnnDestroyTensorDescriptor(dx_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (activation)
    (void)cudnnDestroyActivationDescriptor(activation);
  if (handle)
    (void)cudnnDestroy(handle);
  return passed ? 0 : 1;
}
