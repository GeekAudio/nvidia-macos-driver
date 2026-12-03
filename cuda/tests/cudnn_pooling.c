#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_test_float16.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CUDNN_STATUS_SUCCESS == 0, "cuDNN status ABI");
_Static_assert(CUDNN_POOLING_MAX == 0 &&
                   CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING == 1 &&
                   CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING == 2 &&
                   CUDNN_POOLING_MAX_DETERMINISTIC == 3,
               "cuDNN 9.28.1 pooling mode ABI");
_Static_assert(CUDNN_NOT_PROPAGATE_NAN == 0 && CUDNN_PROPAGATE_NAN == 1,
               "cuDNN NaN propagation ABI");

enum { kGuardElements = 4 };

static const float kGuard = 918273.5f;
static const float kHole = -765432.25f;

typedef struct TensorSpec {
  int n, c, h, w;
  int n_stride, c_stride, h_stride, w_stride;
  int nhwc_strided;
} TensorSpec;

typedef struct GuardedTensor {
  float *host;
  float *initial;
  float *allocation;
  float *data;
  size_t span;
} GuardedTensor;

typedef struct PoolCase {
  const char *name;
  cudnnPoolingMode_t mode;
  cudnnNanPropagation_t nan_option;
  TensorSpec x;
  int window_h, window_w;
  int pad_h, pad_w;
  int stride_h, stride_w;
  float alpha_forward, beta_forward;
  float alpha_backward, beta_backward;
  int nan_initial_y, nan_initial_dx;
  int backward_without_xy;
} PoolCase;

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

static size_t tensor_span(const TensorSpec *spec) {
  const size_t last = (size_t)(spec->n - 1) * (size_t)spec->n_stride +
                      (size_t)(spec->c - 1) * (size_t)spec->c_stride +
                      (size_t)(spec->h - 1) * (size_t)spec->h_stride +
                      (size_t)(spec->w - 1) * (size_t)spec->w_stride;
  return last + 1;
}

static size_t tensor_offset(const TensorSpec *spec, int n, int c, int h,
                            int w) {
  return (size_t)n * (size_t)spec->n_stride +
         (size_t)c * (size_t)spec->c_stride +
         (size_t)h * (size_t)spec->h_stride +
         (size_t)w * (size_t)spec->w_stride;
}

static TensorSpec make_nchw(int n, int c, int h, int w) {
  TensorSpec spec;
  spec.n = n;
  spec.c = c;
  spec.h = h;
  spec.w = w;
  spec.w_stride = 1;
  spec.h_stride = w;
  spec.c_stride = h * w;
  spec.n_stride = c * h * w;
  spec.nhwc_strided = 0;
  return spec;
}

static TensorSpec make_padded_nhwc(int n, int c, int h, int w) {
  TensorSpec spec;
  spec.n = n;
  spec.c = c;
  spec.h = h;
  spec.w = w;
  spec.c_stride = 1;
  spec.w_stride = c + 1;
  spec.h_stride = w * spec.w_stride + 2;
  spec.n_stride = h * spec.h_stride + 3;
  spec.nhwc_strided = 1;
  return spec;
}

static TensorSpec with_spatial_size(const TensorSpec *source, int h, int w) {
  return source->nhwc_strided ? make_padded_nhwc(source->n, source->c, h, w)
                              : make_nchw(source->n, source->c, h, w);
}

static float test_value(int n, int c, int h, int w) {
  const int detail = (n * 7 + c * 5 + h * 3 + w * 2) % 7;
  return (float)n * 8.0f + (float)c * 2.0f + (float)h * 0.5f +
         (float)w * 0.25f + (float)detail * 0.03125f;
}

static float gradient_value(int n, int c, int h, int w) {
  const int value = (n * 7 + c * 5 + h * 3 + w * 2) % 17 - 8;
  return (float)value * 0.125f;
}

static float destination_value(size_t index, int salt) {
  const int value = (int)((index * 7u + (unsigned int)salt) % 19u) - 9;
  return (float)value * 0.0625f;
}

static void fill_source(float *values, const TensorSpec *spec, int gradients) {
  const size_t span = tensor_span(spec);
  for (size_t i = 0; i < span; ++i)
    values[i] = kHole;
  for (int n = 0; n < spec->n; ++n) {
    for (int c = 0; c < spec->c; ++c) {
      for (int h = 0; h < spec->h; ++h) {
        for (int w = 0; w < spec->w; ++w) {
          const size_t index = tensor_offset(spec, n, c, h, w);
          values[index] = gradients ? gradient_value(n, c, h, w)
                                   : test_value(n, c, h, w);
        }
      }
    }
  }
}

static void fill_destination(float *values, const TensorSpec *spec, int salt,
                             int use_nan) {
  const size_t span = tensor_span(spec);
  for (size_t i = 0; i < span; ++i)
    values[i] = kHole;
  for (int n = 0; n < spec->n; ++n) {
    for (int c = 0; c < spec->c; ++c) {
      for (int h = 0; h < spec->h; ++h) {
        for (int w = 0; w < spec->w; ++w) {
          const size_t index = tensor_offset(spec, n, c, h, w);
          values[index] = use_nan ? NAN : destination_value(index, salt);
        }
      }
    }
  }
}

static int guarded_create(GuardedTensor *tensor, const float *initial,
                          const TensorSpec *spec) {
  const size_t total = tensor_span(spec) + 2u * kGuardElements;
  memset(tensor, 0, sizeof(*tensor));
  tensor->span = tensor_span(spec);
  tensor->host = (float *)malloc(total * sizeof(float));
  tensor->initial = (float *)malloc(tensor->span * sizeof(float));
  if (!tensor->host || !tensor->initial)
    return 0;
  for (size_t i = 0; i < kGuardElements; ++i) {
    tensor->host[i] = kGuard;
    tensor->host[kGuardElements + tensor->span + i] = kGuard;
  }
  memcpy(tensor->initial, initial, tensor->span * sizeof(float));
  memcpy(tensor->host + kGuardElements, initial, tensor->span * sizeof(float));
  if (cudaMalloc((void **)&tensor->allocation, total * sizeof(float)) !=
      cudaSuccess)
    return 0;
  tensor->data = tensor->allocation + kGuardElements;
  return cudaMemcpy(tensor->allocation, tensor->host,
                    total * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static int guarded_read(GuardedTensor *tensor) {
  return cudaMemcpy(tensor->host, tensor->allocation,
                    (tensor->span + 2u * kGuardElements) * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

static void guarded_destroy(GuardedTensor *tensor) {
  if (tensor->allocation)
    (void)cudaFree(tensor->allocation);
  free(tensor->initial);
  free(tensor->host);
  memset(tensor, 0, sizeof(*tensor));
}

static int guarded_check(const GuardedTensor *tensor, const char *name) {
  for (size_t i = 0; i < kGuardElements; ++i) {
    if (tensor->host[i] != kGuard ||
        tensor->host[kGuardElements + tensor->span + i] != kGuard) {
      fprintf(stderr, "%s guard changed at boundary %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static int unchanged(const GuardedTensor *tensor, const char *name) {
  if (memcmp(tensor->host + kGuardElements, tensor->initial,
             tensor->span * sizeof(float)) == 0)
    return 1;
  fprintf(stderr, "%s was modified\n", name);
  return 0;
}

static int compare_span(const GuardedTensor *actual, const float *expected,
                        const char *name) {
  const float absolute_tolerance = 3.0e-6f;
  const float relative_tolerance = 3.0e-6f;
  float maximum_error = 0.0f;
  size_t compared = 0;
  for (size_t i = 0; i < actual->span; ++i) {
    const float got = actual->host[kGuardElements + i];
    const float want = expected[i];
    if (isnan(want)) {
      if (!isnan(got)) {
        fprintf(stderr, "%s[%zu]: expected NaN, got %.9g\n", name, i, got);
        return 0;
      }
      ++compared;
      continue;
    }
    const float error = fabsf(got - want);
    const float tolerance = absolute_tolerance +
                            relative_tolerance * fabsf(want);
    if (!isfinite(got) || !isfinite(want) || error > tolerance) {
      fprintf(stderr,
              "%s[%zu]: expected %.9g, got %.9g, error %.3g (limit %.3g)\n",
              name, i, want, got, error, tolerance);
      return 0;
    }
    if (error > maximum_error)
      maximum_error = error;
    ++compared;
  }
  printf("  %s PASS elements=%zu max_abs_error=%.9g\n", name, compared,
         maximum_error);
  return 1;
}

static cudnnStatus_t make_typed_descriptor(const TensorSpec *spec, cudnnDataType_t type,
                                           cudnnTensorDescriptor_t *desc) {
  cudnnStatus_t status = cudnnCreateTensorDescriptor(desc);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (spec->nhwc_strided) {
    return cudnnSetTensor4dDescriptorEx(
        *desc, type, spec->n, spec->c, spec->h, spec->w,
        spec->n_stride, spec->c_stride, spec->h_stride, spec->w_stride);
  }
  return cudnnSetTensor4dDescriptor(*desc, CUDNN_TENSOR_NCHW,
                                    type, spec->n, spec->c,
                                    spec->h, spec->w);
}

static cudnnStatus_t make_tensor_descriptor(const TensorSpec *spec,
                                            cudnnTensorDescriptor_t *desc) {
  return make_typed_descriptor(spec, CUDNN_DATA_FLOAT, desc);
}

static int make_pool_descriptor(cudnnPoolingDescriptor_t *desc,
                                const PoolCase *test) {
  cudnnPoolingMode_t mode;
  cudnnNanPropagation_t nan_option;
  int window_h, window_w, pad_h, pad_w, stride_h, stride_w;
  if (cudnnCreatePoolingDescriptor(desc) != CUDNN_STATUS_SUCCESS ||
      cudnnSetPooling2dDescriptor(*desc, test->mode, test->nan_option,
                                  test->window_h, test->window_w,
                                  test->pad_h, test->pad_w,
                                  test->stride_h, test->stride_w) !=
          CUDNN_STATUS_SUCCESS ||
      cudnnGetPooling2dDescriptor(*desc, &mode, &nan_option,
                                  &window_h, &window_w, &pad_h, &pad_w,
                                  &stride_h, &stride_w) != CUDNN_STATUS_SUCCESS)
    return 0;
  if (mode != test->mode || nan_option != test->nan_option ||
      window_h != test->window_h || window_w != test->window_w ||
      pad_h != test->pad_h || pad_w != test->pad_w ||
      stride_h != test->stride_h || stride_w != test->stride_w) {
    fprintf(stderr, "%s: pooling descriptor round-trip mismatch\n", test->name);
    return 0;
  }
  return 1;
}

static int pooling_output_dimension(int input, int padding, int window,
                                    int stride) {
  return 1 + (input + 2 * padding - window) / stride;
}

static int is_average(cudnnPoolingMode_t mode) {
  return mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ||
         mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
}

static void reference_forward(const PoolCase *test, const TensorSpec *y_spec,
                              const float *x, const float *initial_y,
                              float *expected) {
  for (size_t i = 0; i < tensor_span(y_spec); ++i)
    expected[i] = kHole;

  for (int n = 0; n < y_spec->n; ++n) {
    for (int c = 0; c < y_spec->c; ++c) {
      for (int oy = 0; oy < y_spec->h; ++oy) {
        for (int ox = 0; ox < y_spec->w; ++ox) {
          double sum = 0.0;
          double maximum = -INFINITY;
          int valid_count = 0;
          int saw_nan = 0;
          for (int ky = 0; ky < test->window_h; ++ky) {
            const int iy = oy * test->stride_h - test->pad_h + ky;
            if (iy < 0 || iy >= test->x.h)
              continue;
            for (int kx = 0; kx < test->window_w; ++kx) {
              const int ix = ox * test->stride_w - test->pad_w + kx;
              if (ix < 0 || ix >= test->x.w)
                continue;
              const double value =
                  (double)x[tensor_offset(&test->x, n, c, iy, ix)];
              ++valid_count;
              if (isnan(value)) {
                saw_nan = 1;
                continue;
              }
              sum += value;
              if (value > maximum)
                maximum = value;
            }
          }
          double pooled;
          if (is_average(test->mode)) {
            const int divisor =
                test->mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING
                    ? test->window_h * test->window_w
                    : valid_count;
            pooled = sum / (double)divisor;
          } else if (saw_nan &&
                     test->nan_option == CUDNN_PROPAGATE_NAN) {
            pooled = NAN;
          } else {
            pooled = maximum;
          }
          const size_t out_index = tensor_offset(y_spec, n, c, oy, ox);
          double result = (double)test->alpha_forward * pooled;
          if (test->beta_forward != 0.0f)
            result += (double)test->beta_forward *
                      (double)initial_y[out_index];
          expected[out_index] = (float)result;
        }
      }
    }
  }
}

static int reference_backward(const PoolCase *test, const TensorSpec *y_spec,
                              const float *x, const float *dy,
                              const float *initial_dx, float *expected) {
  const size_t x_span = tensor_span(&test->x);
  double *accumulator = (double *)calloc(x_span, sizeof(double));
  if (!accumulator)
    return 0;
  for (size_t i = 0; i < x_span; ++i)
    expected[i] = kHole;

  for (int n = 0; n < y_spec->n; ++n) {
    for (int c = 0; c < y_spec->c; ++c) {
      for (int oy = 0; oy < y_spec->h; ++oy) {
        for (int ox = 0; ox < y_spec->w; ++ox) {
          const size_t y_index = tensor_offset(y_spec, n, c, oy, ox);
          int valid_count = 0;
          double maximum = -INFINITY;
          size_t maximum_index = SIZE_MAX;
          for (int ky = 0; ky < test->window_h; ++ky) {
            const int iy = oy * test->stride_h - test->pad_h + ky;
            if (iy < 0 || iy >= test->x.h)
              continue;
            for (int kx = 0; kx < test->window_w; ++kx) {
              const int ix = ox * test->stride_w - test->pad_w + kx;
              if (ix < 0 || ix >= test->x.w)
                continue;
              const size_t input_index = tensor_offset(&test->x, n, c, iy, ix);
              ++valid_count;
              if (!is_average(test->mode)) {
                const double value = (double)x[input_index];
                if (!isnan(value) && value > maximum) {
                  maximum = value;
                  maximum_index = input_index;
                }
              }
            }
          }

          if (is_average(test->mode)) {
            const int divisor =
                test->mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING
                    ? test->window_h * test->window_w
                    : valid_count;
            const double contribution = (double)dy[y_index] / (double)divisor;
            for (int ky = 0; ky < test->window_h; ++ky) {
              const int iy = oy * test->stride_h - test->pad_h + ky;
              if (iy < 0 || iy >= test->x.h)
                continue;
              for (int kx = 0; kx < test->window_w; ++kx) {
                const int ix = ox * test->stride_w - test->pad_w + kx;
                if (ix >= 0 && ix < test->x.w) {
                  const size_t index = tensor_offset(&test->x, n, c, iy, ix);
                  accumulator[index] += contribution;
                }
              }
            }
          } else if (maximum_index != SIZE_MAX) {
            /* Test inputs have unique maxima, so no tie rule is assumed. */
            accumulator[maximum_index] += (double)dy[y_index];
          }
        }
      }
    }
  }

  for (int n = 0; n < test->x.n; ++n) {
    for (int c = 0; c < test->x.c; ++c) {
      for (int h = 0; h < test->x.h; ++h) {
        for (int w = 0; w < test->x.w; ++w) {
          const size_t index = tensor_offset(&test->x, n, c, h, w);
          double result = (double)test->alpha_backward * accumulator[index];
          if (test->beta_backward != 0.0f)
            result += (double)test->beta_backward *
                      (double)initial_dx[index];
          expected[index] = (float)result;
        }
      }
    }
  }
  free(accumulator);
  return 1;
}

static int run_case(cudnnHandle_t handle, cudaStream_t producer,
                    cudaStream_t consumer, cudaEvent_t dependency,
                    const PoolCase *test) {
  cudnnPoolingDescriptor_t pool = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  cudnnTensorDescriptor_t dy_desc = NULL, dx_desc = NULL;
  GuardedTensor x = {0}, y = {0}, dy = {0}, dx = {0};
  float *x_values = NULL, *y_initial = NULL, *y_expected = NULL;
  float *dy_values = NULL, *dx_initial = NULL, *dx_expected = NULL;
  TensorSpec y_spec;
  int output_n = 0, output_c = 0, output_h = 0, output_w = 0;
  int passed = 0;
  const int expected_h = pooling_output_dimension(
      test->x.h, test->pad_h, test->window_h, test->stride_h);
  const int expected_w = pooling_output_dimension(
      test->x.w, test->pad_w, test->window_w, test->stride_w);
  y_spec = with_spatial_size(&test->x, expected_h, expected_w);

  if (!make_pool_descriptor(&pool, test)) {
    fprintf(stderr, "%s: pooling descriptor create/set/get failed\n", test->name);
    goto cleanup;
  }
  CHECK_CUDNN(make_tensor_descriptor(&test->x, &x_desc));
  CHECK_CUDNN(cudnnGetPooling2dForwardOutputDim(
      pool, x_desc, &output_n, &output_c, &output_h, &output_w));
  if (output_n != test->x.n || output_c != test->x.c ||
      output_h != expected_h || output_w != expected_w) {
    fprintf(stderr,
            "%s: output dimensions got %d,%d,%d,%d expected %d,%d,%d,%d\n",
            test->name, output_n, output_c, output_h, output_w,
            test->x.n, test->x.c, expected_h, expected_w);
    goto cleanup;
  }

  CHECK_CUDNN(make_tensor_descriptor(&y_spec, &y_desc));
  CHECK_CUDNN(make_tensor_descriptor(&y_spec, &dy_desc));
  CHECK_CUDNN(make_tensor_descriptor(&test->x, &dx_desc));

  x_values = (float *)malloc(tensor_span(&test->x) * sizeof(float));
  y_initial = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  y_expected = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  dy_values = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  dx_initial = (float *)malloc(tensor_span(&test->x) * sizeof(float));
  dx_expected = (float *)malloc(tensor_span(&test->x) * sizeof(float));
  if (!x_values || !y_initial || !y_expected || !dy_values || !dx_initial ||
      !dx_expected) {
    fprintf(stderr, "%s: host allocation failed\n", test->name);
    goto cleanup;
  }
  fill_source(x_values, &test->x, 0);
  fill_destination(y_initial, &y_spec, 3, test->nan_initial_y);
  fill_source(dy_values, &y_spec, 1);
  fill_destination(dx_initial, &test->x, 11, test->nan_initial_dx);
  reference_forward(test, &y_spec, x_values, y_initial, y_expected);
  if (!reference_backward(test, &y_spec, x_values, dy_values, dx_initial,
                          dx_expected)) {
    fprintf(stderr, "%s: CPU backward reference allocation failed\n",
            test->name);
    goto cleanup;
  }

  if (!guarded_create(&x, x_values, &test->x) ||
      !guarded_create(&y, y_initial, &y_spec) ||
      !guarded_create(&dy, dy_values, &y_spec) ||
      !guarded_create(&dx, dx_initial, &test->x)) {
    fprintf(stderr, "%s: guarded GPU allocation failed\n", test->name);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetStream(handle, producer));
  CHECK_CUDNN(cudnnPoolingForward(handle, pool, &test->alpha_forward,
                                  x_desc, x.data, &test->beta_forward,
                                  y_desc, y.data));
  CHECK_CUDA(cudaEventRecord(dependency, producer));
  CHECK_CUDA(cudaStreamWaitEvent(consumer, dependency, 0));
  CHECK_CUDNN(cudnnSetStream(handle, consumer));
  CHECK_CUDNN(cudnnPoolingBackward(
      handle, pool, &test->alpha_backward,
      test->backward_without_xy ? NULL : y_desc,
      test->backward_without_xy ? NULL : y.data,
      dy_desc, dy.data,
      test->backward_without_xy ? NULL : x_desc,
      test->backward_without_xy ? NULL : x.data,
      &test->beta_backward, dx_desc, dx.data));
  CHECK_CUDA(cudaStreamSynchronize(consumer));

  if (!guarded_read(&x) || !guarded_read(&y) || !guarded_read(&dy) ||
      !guarded_read(&dx)) {
    fprintf(stderr, "%s: device readback failed\n", test->name);
    goto cleanup;
  }
  if (!guarded_check(&x, "pooling x") || !guarded_check(&y, "pooling y") ||
      !guarded_check(&dy, "pooling dy") || !guarded_check(&dx, "pooling dx") ||
      !unchanged(&x, "pooling x") || !unchanged(&dy, "pooling dy") ||
      !compare_span(&y, y_expected, "pooling forward") ||
      !compare_span(&dx, dx_expected, "pooling backward"))
    goto cleanup;
  printf("PASS %s: mode=%d layout=%s out=[%d,%d,%d,%d]\n", test->name,
         (int)test->mode, test->x.nhwc_strided ? "padded NHWC" : "NCHW",
         output_n, output_c, output_h, output_w);
  passed = 1;

cleanup:
  guarded_destroy(&dx);
  guarded_destroy(&dy);
  guarded_destroy(&y);
  guarded_destroy(&x);
  free(dx_expected);
  free(dx_initial);
  free(dy_values);
  free(y_expected);
  free(y_initial);
  free(x_values);
  if (dx_desc)
    (void)cudnnDestroyTensorDescriptor(dx_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (pool)
    (void)cudnnDestroyPoolingDescriptor(pool);
  return passed;
}

static int run_16bit_case(cudnnHandle_t handle, cudaStream_t producer,
                          cudaStream_t consumer, cudaEvent_t dependency,
                          cudnnDataType_t type, cudnnPoolingMode_t mode) {
  enum { X, Y, DY, DX, Tensors, MaxSpan = 128 };
  const bool exclude = mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
  const PoolCase test = {
      .name = "16-bit padded NHWC pooling",
      .mode = mode, .nan_option = CUDNN_PROPAGATE_NAN,
      .x = make_padded_nhwc(1, 2, 4, 5),
      .window_h = 2, .window_w = 2, .pad_h = 1, .stride_h = 1, .stride_w = 1,
      .alpha_forward = 1.25f, .beta_forward = exclude ? 0.0f : 0.25f,
      .alpha_backward = 0.75f, .beta_backward = exclude ? 0.0f : -0.5f
  };
  const TensorSpec out = with_spatial_size(&test.x, 5, 4);
  const TensorSpec *specs[Tensors] = {&test.x, &out, &out, &test.x};
  const uint16_t guard = UINT16_C(0x35a5);
  cudnnPoolingDescriptor_t pool = NULL;
  cudnnTensorDescriptor_t descriptors[Tensors] = {0}, wrong = NULL;
  uint16_t *device[Tensors] = {0};
  float source[Tensors][MaxSpan], expected_y[MaxSpan], expected_dx[MaxSpan];
  uint16_t packed[Tensors][MaxSpan + 2], actual[MaxSpan + 2];
  size_t spans[Tensors];
  int passed = 0;
  if (!make_pool_descriptor(&pool, &test))
    goto cleanup;

  fill_source(source[X], &test.x, 0);
  fill_source(source[DY], &out, 1);
  fill_destination(source[Y], &out, 3, exclude);
  fill_destination(source[DX], &test.x, 11, exclude);
  for (size_t i = 0; i < Tensors; ++i) {
    spans[i] = tensor_span(specs[i]);
    if (spans[i] > MaxSpan)
      goto cleanup;
    CHECK_CUDNN(make_typed_descriptor(specs[i], type, &descriptors[i]));
    size_t tensor_bytes = 0;
    CHECK_CUDNN(cudnnGetTensorSizeInBytes(descriptors[i], &tensor_bytes));
    if (tensor_bytes != spans[i] * sizeof(uint16_t))
      goto cleanup;
    packed[i][0] = packed[i][spans[i] + 1] = guard;
    for (size_t j = 0; j < spans[i]; ++j) {
      packed[i][j + 1] = cudnn_test_encode16(type, source[i][j]);
      source[i][j] = cudnn_test_decode16(type, packed[i][j + 1]);
    }
    const size_t bytes = (spans[i] + 2) * sizeof(uint16_t);
    CHECK_CUDA(cudaMalloc((void **)&device[i], bytes));
    CHECK_CUDA(cudaMemcpy(device[i], packed[i], bytes, cudaMemcpyHostToDevice));
  }
  reference_forward(&test, &out, source[X], source[Y], expected_y);
  if (!reference_backward(&test, &out, source[X], source[DY], source[DX], expected_dx))
    goto cleanup;

  CHECK_CUDNN(cudnnSetStream(handle, producer));
  if (type == CUDNN_DATA_BFLOAT16 && mode == CUDNN_POOLING_MAX) {
    CHECK_CUDNN(make_typed_descriptor(&out, CUDNN_DATA_HALF, &wrong));
    if (cudnnPoolingForward(handle, pool, &test.alpha_forward, descriptors[X], device[X] + 1,
                            &test.beta_forward, wrong, device[Y] + 1) !=
        CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH)
      goto cleanup;
    const size_t bytes = (spans[Y] + 2) * sizeof(uint16_t);
    CHECK_CUDA(cudaMemcpy(actual, device[Y], bytes, cudaMemcpyDeviceToHost));
    if (memcmp(actual, packed[Y], bytes) != 0)
      goto cleanup;
  }
  CHECK_CUDNN(cudnnPoolingForward(handle, pool, &test.alpha_forward, descriptors[X], device[X] + 1,
                                  &test.beta_forward, descriptors[Y], device[Y] + 1));
  CHECK_CUDA(cudaEventRecord(dependency, producer));
  CHECK_CUDA(cudaStreamWaitEvent(consumer, dependency, 0));
  CHECK_CUDNN(cudnnSetStream(handle, consumer));
  CHECK_CUDNN(cudnnPoolingBackward(handle, pool, &test.alpha_backward,
                                    exclude ? NULL : descriptors[Y], exclude ? NULL : device[Y] + 1,
                                    descriptors[DY], device[DY] + 1,
                                    exclude ? NULL : descriptors[X], exclude ? NULL : device[X] + 1,
                                    &test.beta_backward, descriptors[DX], device[DX] + 1));
  CHECK_CUDA(cudaStreamSynchronize(consumer));

  for (size_t i = 0; i < Tensors; ++i) {
    const size_t bytes = (spans[i] + 2) * sizeof(uint16_t);
    CHECK_CUDA(cudaMemcpy(actual, device[i], bytes, cudaMemcpyDeviceToHost));
    const float *expected = i == Y ? expected_y : i == DX ? expected_dx : NULL;
    if (!expected) {
      if (memcmp(actual, packed[i], bytes) != 0)
        goto cleanup;
      continue;
    }
    if (actual[0] != guard || actual[spans[i] + 1] != guard)
      goto cleanup;
    for (size_t j = 0; j < spans[i]; ++j) {
      uint16_t want = cudnn_test_encode16(type, expected[j]);
      if (actual[j + 1] != want) {
        fprintf(stderr, "16-bit pooling buffer %zu offset %zu got %04x, expected %04x\n",
                i, j, actual[j + 1], want);
        goto cleanup;
      }
    }
  }
  printf("PASS cuDNN legacy %s pooling mode %d, 80 guarded forward and gradient values\n",
         type == CUDNN_DATA_HALF ? "FP16" : "BF16", mode);
  passed = 1;
cleanup:
  if (!passed)
    fprintf(stderr, "16-bit legacy pooling failed for data type %d and mode %d\n", type, mode);
  if (wrong)
    (void)cudnnDestroyTensorDescriptor(wrong);
  for (size_t i = 0; i < Tensors; ++i) {
    (void)cudaFree(device[i]);
    if (descriptors[i])
      (void)cudnnDestroyTensorDescriptor(descriptors[i]);
  }
  if (pool)
    (void)cudnnDestroyPoolingDescriptor(pool);
  return passed;
}

static int check_16bit_rounding(cudnnHandle_t handle, cudaStream_t stream,
                                cudnnDataType_t type) {
  const uint16_t unit = type == CUDNN_DATA_HALF ? UINT16_C(0x3c00) : UINT16_C(0x3f80);
  const uint16_t source[] = {unit, unit + 1, unit + 1, unit + 2, 2, 0};
  const uint16_t expected[] = {unit, unit + 2, 1};
  uint16_t actual[3];
  uint16_t *x = NULL, *y = NULL;
  cudnnPoolingDescriptor_t pool = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  const TensorSpec x_spec = make_nchw(1, 1, 1, 6), y_spec = make_nchw(1, 1, 1, 3);
  const float alpha = 1.0f, beta = 0.0f;
  int passed = 0;
  CHECK_CUDNN(make_typed_descriptor(&x_spec, type, &x_desc));
  CHECK_CUDNN(make_typed_descriptor(&y_spec, type, &y_desc));
  CHECK_CUDNN(cudnnCreatePoolingDescriptor(&pool));
  CHECK_CUDNN(cudnnSetPooling2dDescriptor(pool, CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
                                         CUDNN_PROPAGATE_NAN, 1, 2, 0, 0, 1, 2));
  CHECK_CUDA(cudaMalloc((void **)&x, sizeof(source)));
  CHECK_CUDA(cudaMalloc((void **)&y, sizeof(actual)));
  CHECK_CUDA(cudaMemcpy(x, source, sizeof(source), cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnPoolingForward(handle, pool, &alpha, x_desc, x, &beta, y_desc, y));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaMemcpy(actual, y, sizeof(actual), cudaMemcpyDeviceToHost));
  if (memcmp(actual, expected, sizeof(actual)) != 0) {
    fprintf(stderr, "Pooling rounding for type %d got %04x %04x %04x, expected %04x %04x %04x\n",
            type, actual[0], actual[1], actual[2], expected[0], expected[1], expected[2]);
    goto cleanup;
  }
  printf("PASS cuDNN legacy %s pooling ties-to-even and minimum subnormal\n",
         type == CUDNN_DATA_HALF ? "FP16" : "BF16");
  passed = 1;
cleanup:
  (void)cudaFree(x);
  (void)cudaFree(y);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (pool)
    (void)cudnnDestroyPoolingDescriptor(pool);
  return passed;
}

static int run_nan_case(cudnnHandle_t handle, cudaStream_t stream,
                        cudnnPoolingMode_t mode,
                        cudnnNanPropagation_t nan_option,
                        const char *name) {
  const TensorSpec x_spec = make_nchw(1, 1, 3, 4);
  const TensorSpec y_spec = make_nchw(1, 1, 2, 3);
  PoolCase test = {0};
  cudnnPoolingDescriptor_t pool = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  GuardedTensor x = {0}, y = {0};
  float *x_values = NULL, *y_initial = NULL, *y_expected = NULL;
  int passed = 0;
  test.name = name;
  test.mode = mode;
  test.nan_option = nan_option;
  test.x = x_spec;
  test.window_h = 2;
  test.window_w = 2;
  test.stride_h = 1;
  test.stride_w = 1;
  test.alpha_forward = 1.0f;
  test.beta_forward = 0.0f;

  if (!make_pool_descriptor(&pool, &test)) {
    fprintf(stderr, "%s: descriptor create/set/get failed\n", name);
    goto cleanup;
  }
  CHECK_CUDNN(make_tensor_descriptor(&x_spec, &x_desc));
  CHECK_CUDNN(make_tensor_descriptor(&y_spec, &y_desc));
  x_values = (float *)malloc(tensor_span(&x_spec) * sizeof(float));
  y_initial = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  y_expected = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  if (!x_values || !y_initial || !y_expected) {
    fprintf(stderr, "%s: host allocation failed\n", name);
    goto cleanup;
  }
  fill_source(x_values, &x_spec, 0);
  x_values[tensor_offset(&x_spec, 0, 0, 1, 1)] = NAN;
  fill_destination(y_initial, &y_spec, 5, 0);
  reference_forward(&test, &y_spec, x_values, y_initial, y_expected);
  if (!guarded_create(&x, x_values, &x_spec) ||
      !guarded_create(&y, y_initial, &y_spec)) {
    fprintf(stderr, "%s: guarded GPU allocation failed\n", name);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnPoolingForward(handle, pool, &test.alpha_forward,
                                  x_desc, x.data, &test.beta_forward,
                                  y_desc, y.data));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&x) || !guarded_read(&y) ||
      !guarded_check(&x, "pooling NaN x") ||
      !guarded_check(&y, "pooling NaN y") || !unchanged(&x, "pooling NaN x"))
    goto cleanup;

  for (int oy = 0; oy < y_spec.h; ++oy) {
    for (int ox = 0; ox < y_spec.w; ++ox) {
      int has_nan = 0;
      for (int ky = 0; ky < test.window_h; ++ky) {
        for (int kx = 0; kx < test.window_w; ++kx) {
          const int iy = oy + ky;
          const int ix = ox + kx;
          has_nan |= isnan(x_values[tensor_offset(&x_spec, 0, 0, iy, ix)]);
        }
      }
      const size_t index = tensor_offset(&y_spec, 0, 0, oy, ox);
      const float got = y.host[kGuardElements + index];
      if (has_nan && nan_option == CUDNN_PROPAGATE_NAN) {
        if (!isnan(got)) {
          fprintf(stderr, "%s: expected NaN at output %d,%d, got %.9g\n",
                  name, oy, ox, got);
          goto cleanup;
        }
      } else if (has_nan && nan_option == CUDNN_NOT_PROPAGATE_NAN) {
        if (!isfinite(got)) {
          fprintf(stderr, "%s: NOT_PROPAGATE returned nonfinite at %d,%d\n",
                  name, oy, ox);
          goto cleanup;
        }
      } else {
        const float want = y_expected[index];
        const float tolerance = 3.0e-6f + 3.0e-6f * fabsf(want);
        if (!isfinite(got) || fabsf(got - want) > tolerance) {
          fprintf(stderr,
                  "%s[%d,%d]: expected %.9g, got %.9g (limit %.3g)\n",
                  name, oy, ox, want, got, tolerance);
          goto cleanup;
        }
      }
    }
  }
  printf("PASS %s: NaN option=%d\n", name, (int)nan_option);
  passed = 1;

cleanup:
  guarded_destroy(&y);
  guarded_destroy(&x);
  free(y_expected);
  free(y_initial);
  free(x_values);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (pool)
    (void)cudnnDestroyPoolingDescriptor(pool);
  return passed;
}

static int check_failed_calls_leave_output_untouched(
    cudnnHandle_t handle, cudaStream_t stream) {
  const TensorSpec x_spec = make_nchw(1, 1, 3, 4);
  const TensorSpec y_spec = make_nchw(1, 1, 2, 3);
  const TensorSpec bad_y_spec = make_nchw(2, 1, 2, 3);
  const TensorSpec bad_dx_spec = make_nchw(1, 1, 4, 4);
  const PoolCase test = {"negative shape", CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
                         CUDNN_NOT_PROPAGATE_NAN, x_spec, 2, 2, 0, 0, 1, 1,
                         1.0f, 0.0f, 1.0f, 0.0f, 0, 0, 0};
  cudnnPoolingDescriptor_t pool = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dy_desc = NULL;
  cudnnTensorDescriptor_t bad_y_desc = NULL, bad_dx_desc = NULL;
  GuardedTensor x = {0}, ybad = {0}, dx_bad = {0};
  float *x_values = NULL, *y_values = NULL, *dy_values = NULL;
  float *dx_values = NULL;
  int passed = 0;

  if (!make_pool_descriptor(&pool, &test)) {
    fprintf(stderr, "negative shape: descriptor create/set/get failed\n");
    goto cleanup;
  }
  CHECK_CUDNN(make_tensor_descriptor(&x_spec, &x_desc));
  CHECK_CUDNN(make_tensor_descriptor(&y_spec, &y_desc));
  CHECK_CUDNN(make_tensor_descriptor(&y_spec, &dy_desc));
  CHECK_CUDNN(make_tensor_descriptor(&bad_y_spec, &bad_y_desc));
  CHECK_CUDNN(make_tensor_descriptor(&bad_dx_spec, &bad_dx_desc));
  x_values = (float *)malloc(tensor_span(&x_spec) * sizeof(float));
  y_values = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  dy_values = (float *)malloc(tensor_span(&y_spec) * sizeof(float));
  dx_values = (float *)malloc(tensor_span(&bad_dx_spec) * sizeof(float));
  if (!x_values || !y_values || !dy_values || !dx_values) {
    fprintf(stderr, "negative shape: host allocation failed\n");
    goto cleanup;
  }
  fill_source(x_values, &x_spec, 0);
  fill_source(y_values, &y_spec, 0);
  fill_source(dy_values, &y_spec, 1);
  fill_destination(dx_values, &bad_dx_spec, 9, 0);
  if (!guarded_create(&x, x_values, &x_spec) ||
      !guarded_create(&ybad, y_values, &bad_y_spec) ||
      !guarded_create(&dx_bad, dx_values, &bad_dx_spec)) {
    fprintf(stderr, "negative shape: guarded allocation failed\n");
    goto cleanup;
  }

  CHECK_CUDNN(cudnnSetStream(handle, stream));
  {
    const float alpha = 1.0f, beta = 0.0f;
    cudnnStatus_t status = cudnnPoolingForward(handle, pool, &alpha, x_desc,
                                               x.data, &beta, bad_y_desc,
                                               ybad.data);
    if (status == CUDNN_STATUS_SUCCESS) {
      fprintf(stderr, "negative forward shape unexpectedly succeeded\n");
      goto cleanup;
    }
    printf("PASS negative forward shape status=%d\n", (int)status);
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!guarded_read(&ybad) || !guarded_check(&ybad, "bad pooling y"))
    goto cleanup;
  if (memcmp(ybad.host + kGuardElements, ybad.initial,
             ybad.span * sizeof(float)) != 0) {
    fprintf(stderr, "failed forward call modified destination\n");
    goto cleanup;
  }

  /* Backward rejects dx with a shape different from x before writing it. */
  {
    GuardedTensor y = {0}, dy = {0};
    int local_ok = 0;
    const float alpha = 1.0f, beta = 0.0f;
    if (!guarded_create(&y, y_values, &y_spec) ||
        !guarded_create(&dy, dy_values, &y_spec)) {
      fprintf(stderr, "negative backward: guarded allocation failed\n");
      guarded_destroy(&dy);
      guarded_destroy(&y);
      goto cleanup;
    }
    cudnnStatus_t status = cudnnPoolingBackward(
        handle, pool, &alpha, y_desc, y.data, dy_desc, dy.data,
        x_desc, x.data, &beta, bad_dx_desc, dx_bad.data);
    if (status == CUDNN_STATUS_SUCCESS) {
      fprintf(stderr, "negative backward dx shape unexpectedly succeeded\n");
    } else if (cudaStreamSynchronize(stream) != cudaSuccess ||
               !guarded_read(&dx_bad) ||
               !guarded_check(&dx_bad, "bad pooling dx") ||
               memcmp(dx_bad.host + kGuardElements, dx_bad.initial,
                      dx_bad.span * sizeof(float)) != 0) {
      fprintf(stderr, "failed backward call modified destination\n");
    } else {
      printf("PASS negative backward dx shape status=%d no-write\n",
             (int)status);
      local_ok = 1;
    }
    guarded_destroy(&dy);
    guarded_destroy(&y);
    if (!local_ok)
      goto cleanup;
  }
  passed = 1;

cleanup:
  guarded_destroy(&dx_bad);
  guarded_destroy(&ybad);
  guarded_destroy(&x);
  free(dx_values);
  free(dy_values);
  free(y_values);
  free(x_values);
  if (bad_dx_desc)
    (void)cudnnDestroyTensorDescriptor(bad_dx_desc);
  if (bad_y_desc)
    (void)cudnnDestroyTensorDescriptor(bad_y_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (pool)
    (void)cudnnDestroyPoolingDescriptor(pool);
  return passed;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudaStream_t producer = NULL, consumer = NULL, serial = NULL;
  cudaEvent_t dependency = NULL;
  int passed = 0;
  const TensorSpec nchw = make_nchw(2, 2, 4, 5);
  const TensorSpec nhwc = make_padded_nhwc(2, 3, 4, 5);
  const TensorSpec cropped_nhwc = make_padded_nhwc(1, 2, 7, 12);
  const PoolCase cases[] = {
      {"NCHW max overlap", CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN,
       nchw, 3, 3, 1, 1, 1, 1, 0.75f, -0.25f, 0.8f, 0.125f, 0, 0, 0},
      {"NCHW average include overlap", CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
       CUDNN_NOT_PROPAGATE_NAN, nchw, 3, 3, 1, 1, 1, 1,
       0.75f, 0.25f, 0.6f, -0.125f, 0, 0, 0},
      {"NCHW average exclude overlap and beta zero", CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
       CUDNN_NOT_PROPAGATE_NAN, nchw, 3, 3, 1, 1, 1, 1,
       0.5f, 0.0f, 0.7f, 0.0f, 1, 1, 1},
      {"NCHW deterministic max overlap", CUDNN_POOLING_MAX_DETERMINISTIC,
       CUDNN_NOT_PROPAGATE_NAN, nchw, 3, 3, 1, 1, 1, 1,
       1.0f, 0.25f, 0.5f, 0.125f, 0, 0, 0},
      {"padded NHWC max overlap", CUDNN_POOLING_MAX,
       CUDNN_NOT_PROPAGATE_NAN, nhwc, 3, 3, 1, 1, 1, 1,
       0.8f, -0.125f, 0.75f, 0.25f, 0, 0, 0},
      {"padded NHWC average include zero scales", CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
       CUDNN_NOT_PROPAGATE_NAN, nhwc, 3, 3, 1, 1, 1, 1,
       0.0f, 0.0f, 0.0f, 0.0f, 1, 1, 1},
      {"padded NHWC average exclude overlap", CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
       CUDNN_NOT_PROPAGATE_NAN, nhwc, 3, 3, 1, 1, 1, 1,
       0.625f, -0.25f, 0.875f, 0.125f, 0, 0, 1},
      {"padded NHWC stride-2 negative-padding crop", CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
       CUDNN_NOT_PROPAGATE_NAN, cropped_nhwc, 6, 7, -1, -1, 2, 2,
       0.75f, 0.25f, 0.875f, -0.125f, 0, 0, 0},
  };

  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
  CHECK_CUDA(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
  CHECK_CUDA(cudaStreamCreateWithFlags(&serial, cudaStreamNonBlocking));
  CHECK_CUDA(cudaEventCreateWithFlags(&dependency, cudaEventDisableTiming));

  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    if (!run_case(handle, producer, consumer, dependency, &cases[i]))
      goto cleanup;
  }
  const cudnnDataType_t small_types[] = {CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16};
  for (size_t i = 0; i < sizeof(small_types) / sizeof(small_types[0]); ++i) {
    const cudnnDataType_t type = small_types[i];
    if (!run_16bit_case(handle, producer, consumer, dependency, type, CUDNN_POOLING_MAX) ||
        !run_16bit_case(handle, producer, consumer, dependency, type,
                        CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING) ||
        !run_16bit_case(handle, producer, consumer, dependency, type,
                        CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING) ||
        !check_16bit_rounding(handle, serial, type))
      goto cleanup;
  }
  if (!run_nan_case(handle, serial, CUDNN_POOLING_MAX, CUDNN_PROPAGATE_NAN,
                    "max pooling PROPAGATE_NAN") ||
      !run_nan_case(handle, serial, CUDNN_POOLING_MAX,
                    CUDNN_NOT_PROPAGATE_NAN,
                    "max pooling NOT_PROPAGATE_NAN") ||
      !check_failed_calls_leave_output_untouched(handle, serial))
    goto cleanup;

  puts("PASS cuDNN legacy 2D pooling forward/backward: MAX, deterministic MAX, "
       "average include/exclude padding, overlap, stride-2 negative-padding "
       "crop, padded NHWC strides, CPU "
       "reference, alpha/beta, NaN/zero, failure no-write, output dimensions, "
       "and event-ordered streams");
  passed = 1;

cleanup:
  if (dependency)
    (void)cudaEventDestroy(dependency);
  if (serial)
    (void)cudaStreamDestroy(serial);
  if (consumer)
    (void)cudaStreamDestroy(consumer);
  if (producer)
    (void)cudaStreamDestroy(producer);
  if (handle)
    (void)cudnnDestroy(handle);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
