#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_TRY(call)                                                         \
  do {                                                                         \
    cudaError_t status_ = (call);                                               \
    if (status_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__,     \
              #call, cudaGetErrorString(status_), (int)status_);                 \
      goto cleanup;                                                             \
    }                                                                           \
  } while (0)

#define CUDNN_TRY(call)                                                       \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s:%d: %s failed: cuDNN status %d\n", __FILE__,       \
              __LINE__, #call, (int)status_);                                   \
      goto cleanup;                                                             \
    }                                                                           \
  } while (0)

enum { kGuardBytes = 32 };
static const float kInputGuard = 12345.25f;
static const float kWeightGuard = -23456.5f;
static const float kGradientGuard = 34567.75f;
static const unsigned char kWorkspaceGuard = 0xa7;

typedef struct {
  size_t elements;
  float *initial;
  float *host;
  float *allocation;
  float *data;
} GuardedFloats;

typedef struct {
  size_t bytes;
  unsigned char *host;
  unsigned char *allocation;
  unsigned char *data;
} GuardedBytes;

typedef struct {
  const char *name;
  int n;
  int c;
  int h;
  int w;
  int k;
  int r;
  int s;
  int groups;
  int pad_h;
  int pad_w;
  int stride_h;
  int stride_w;
  int dilation_h;
  int dilation_w;
  cudnnConvolutionMode_t mode;
  float alpha_dx;
  float beta_dx;
  float alpha_dw;
  float beta_dw;
} ConvCase;

static size_t tensor_elements(int n, int c, int h, int w)
{
  return (size_t)n * (size_t)c * (size_t)h * (size_t)w;
}

static size_t filter_elements(int k, int c, int r, int s)
{
  return (size_t)k * (size_t)c * (size_t)r * (size_t)s;
}

static int output_dimension(int input, int pad, int filter, int dilation,
                            int stride)
{
  const int effective = dilation * (filter - 1) + 1;
  return (input + 2 * pad - effective) / stride + 1;
}

static float deterministic_value(size_t index, unsigned int multiplier,
                                 unsigned int modulus, int center,
                                 float scale)
{
  const int value = (int)((index * multiplier + 7u) % modulus) - center;
  return (float)value * scale;
}

static int make_guarded_floats(GuardedFloats *buffer, size_t elements,
                               const float *values, float guard)
{
  const size_t total = elements + 2;
  buffer->elements = elements;
  buffer->initial = NULL;
  buffer->host = NULL;
  buffer->allocation = NULL;
  buffer->data = NULL;

  buffer->initial = (float *)malloc(elements * sizeof(float));
  buffer->host = (float *)malloc(total * sizeof(float));
  if (!buffer->initial || !buffer->host)
    return 0;
  memcpy(buffer->initial, values, elements * sizeof(float));
  buffer->host[0] = guard;
  memcpy(buffer->host + 1, values, elements * sizeof(float));
  buffer->host[total - 1] = guard;

  if (cudaMalloc((void **)&buffer->allocation, total * sizeof(float)) !=
      cudaSuccess)
    return 0;
  buffer->data = buffer->allocation + 1;
  return cudaMemcpy(buffer->allocation, buffer->host,
                    total * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static void release_guarded_floats(GuardedFloats *buffer)
{
  if (buffer->allocation)
    (void)cudaFree(buffer->allocation);
  free(buffer->host);
  free(buffer->initial);
  memset(buffer, 0, sizeof(*buffer));
}

static int read_guarded_floats(GuardedFloats *buffer)
{
  const size_t total = buffer->elements + 2;
  return cudaMemcpy(buffer->host, buffer->allocation,
                    total * sizeof(float), cudaMemcpyDeviceToHost) ==
         cudaSuccess;
}

static int check_float_guards(const GuardedFloats *buffer, float expected,
                              const char *name)
{
  if (buffer->host[0] != expected ||
      buffer->host[buffer->elements + 1] != expected) {
    fprintf(stderr, "%s guard corruption: before=%g after=%g expected=%g\n",
            name, buffer->host[0], buffer->host[buffer->elements + 1],
            expected);
    return 0;
  }
  return 1;
}

static int compare_values(const float *actual, const float *expected,
                          size_t count, const char *name)
{
  const float absolute_tolerance = 2.0e-4f;
  const float relative_tolerance = 2.0e-4f;
  float maximum_absolute_error = 0.0f;
  size_t maximum_error_index = 0;

  for (size_t index = 0; index < count; ++index) {
    const float difference = fabsf(actual[index] - expected[index]);
    const float tolerance = absolute_tolerance +
                            relative_tolerance * fabsf(expected[index]);
    if (!isfinite(actual[index]) || difference > tolerance) {
      fprintf(stderr,
              "%s mismatch at %zu: expected %.9g, got %.9g, tolerance %.3g\n",
              name, index, expected[index], actual[index], tolerance);
      return 0;
    }
    if (difference > maximum_absolute_error) {
      maximum_absolute_error = difference;
      maximum_error_index = index;
    }
  }

  printf("  %s PASS max_abs_error=%.9g at %zu\n", name,
         maximum_absolute_error, maximum_error_index);
  return 1;
}

static void reference_backward(const ConvCase *test, int out_h, int out_w,
                               const float *x, const float *w, const float *dy,
                               float *dx_sum, float *dw_sum)
{
  const int channels_per_group = test->c / test->groups;
  const int outputs_per_group = test->k / test->groups;

  for (int n = 0; n < test->n; ++n) {
    for (int output_channel = 0; output_channel < test->k; ++output_channel) {
      const int group = output_channel / outputs_per_group;
      for (int oy = 0; oy < out_h; ++oy) {
        for (int ox = 0; ox < out_w; ++ox) {
          const size_t dy_index =
              ((size_t)n * test->k + output_channel) * out_h * out_w +
              (size_t)oy * out_w + ox;
          const float gradient = dy[dy_index];

          for (int input_channel_group = 0;
               input_channel_group < channels_per_group;
               ++input_channel_group) {
            const int input_channel = group * channels_per_group +
                                      input_channel_group;
            for (int ky = 0; ky < test->r; ++ky) {
              const int iy = oy * test->stride_h - test->pad_h +
                             ky * test->dilation_h;
              if (iy < 0 || iy >= test->h)
                continue;
              for (int kx = 0; kx < test->s; ++kx) {
                const int ix = ox * test->stride_w - test->pad_w +
                               kx * test->dilation_w;
                if (ix < 0 || ix >= test->w)
                  continue;

                const int filter_y =
                    test->mode == CUDNN_CONVOLUTION ? test->r - 1 - ky : ky;
                const int filter_x =
                    test->mode == CUDNN_CONVOLUTION ? test->s - 1 - kx : kx;
                const size_t x_index =
                    ((size_t)n * test->c + input_channel) * test->h * test->w +
                    (size_t)iy * test->w + ix;
                const size_t filter_index =
                    ((size_t)output_channel * channels_per_group +
                     input_channel_group) * test->r * test->s +
                    (size_t)filter_y * test->s + filter_x;
                dx_sum[x_index] += gradient * w[filter_index];
                dw_sum[filter_index] += gradient * x[x_index];
              }
            }
          }
        }
      }
    }
  }
}

static int expected_outputs_match(const ConvCase *test, const float *dx_initial,
                                  const float *dw_initial, const float *dx_sum,
                                  const float *dw_sum, float *dx_expected,
                                  float *dw_expected, size_t dx_count,
                                  size_t dw_count)
{
  for (size_t index = 0; index < dx_count; ++index) {
    dx_expected[index] = test->beta_dx == 0.0f
                             ? test->alpha_dx * dx_sum[index]
                             : test->alpha_dx * dx_sum[index] +
                                   test->beta_dx * dx_initial[index];
  }
  for (size_t index = 0; index < dw_count; ++index) {
    dw_expected[index] = test->beta_dw == 0.0f
                             ? test->alpha_dw * dw_sum[index]
                             : test->alpha_dw * dw_sum[index] +
                                   test->beta_dw * dw_initial[index];
  }
  return 1;
}

static int check_source_unchanged(const GuardedFloats *buffer,
                                  const char *name)
{
  for (size_t index = 0; index < buffer->elements; ++index) {
    if (buffer->host[index + 1] != buffer->initial[index]) {
      fprintf(stderr, "%s input changed at %zu\n", name, index);
      return 0;
    }
  }
  return 1;
}

static int run_case(cudnnHandle_t handle, const ConvCase *test)
{
  int success = 0;
  const int out_h = output_dimension(test->h, test->pad_h, test->r,
                                     test->dilation_h, test->stride_h);
  const int out_w = output_dimension(test->w, test->pad_w, test->s,
                                     test->dilation_w, test->stride_w);
  const size_t x_count = tensor_elements(test->n, test->c, test->h, test->w);
  const size_t dy_count = tensor_elements(test->n, test->k, out_h, out_w);
  const size_t filter_count = filter_elements(test->k, test->c / test->groups,
                                              test->r, test->s);
  const size_t dx_count = x_count;
  const size_t dw_count = filter_count;
  float *x_values = NULL;
  float *w_values = NULL;
  float *dy_values = NULL;
  float *dx_initial = NULL;
  float *dw_initial = NULL;
  float *dx_sum = NULL;
  float *dw_sum = NULL;
  float *dx_expected = NULL;
  float *dw_expected = NULL;
  GuardedFloats x_device = {0}, w_device = {0}, dy_device = {0};
  GuardedFloats dx_device = {0}, dw_device = {0};
  GuardedBytes workspace = {0};
  cudnnTensorDescriptor_t x_desc = NULL, dy_desc = NULL, dx_desc = NULL;
  cudnnTensorDescriptor_t wrong_dy_desc = NULL;
  cudnnFilterDescriptor_t w_desc = NULL, dw_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  size_t dx_workspace_size = SIZE_MAX;
  size_t dw_workspace_size = SIZE_MAX;
  cudnnConvolutionBwdDataAlgo_t dx_algorithm =
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  cudnnConvolutionBwdFilterAlgo_t dw_algorithm =
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;

  if (out_h <= 0 || out_w <= 0 || test->c % test->groups != 0 ||
      test->k % test->groups != 0) {
    fprintf(stderr, "%s invalid test geometry\n", test->name);
    goto cleanup;
  }

  x_values = (float *)malloc(x_count * sizeof(float));
  w_values = (float *)malloc(filter_count * sizeof(float));
  dy_values = (float *)malloc(dy_count * sizeof(float));
  dx_initial = (float *)malloc(dx_count * sizeof(float));
  dw_initial = (float *)malloc(dw_count * sizeof(float));
  dx_sum = (float *)calloc(dx_count, sizeof(float));
  dw_sum = (float *)calloc(dw_count, sizeof(float));
  dx_expected = (float *)malloc(dx_count * sizeof(float));
  dw_expected = (float *)malloc(dw_count * sizeof(float));
  if (!x_values || !w_values || !dy_values || !dx_initial || !dw_initial ||
      !dx_sum || !dw_sum || !dx_expected || !dw_expected) {
    fprintf(stderr, "%s host allocation failed\n", test->name);
    goto cleanup;
  }

  for (size_t i = 0; i < x_count; ++i)
    x_values[i] = deterministic_value(i, 17u, 31u, 15, 0.03125f);
  for (size_t i = 0; i < filter_count; ++i)
    w_values[i] = deterministic_value(i, 11u, 23u, 11, 0.0625f);
  for (size_t i = 0; i < dy_count; ++i)
    dy_values[i] = deterministic_value(i, 13u, 29u, 14, 0.125f);
  for (size_t i = 0; i < dx_count; ++i)
    dx_initial[i] = test->beta_dx == 0.0f
                        ? NAN
                        : deterministic_value(i, 7u, 19u, 9, 0.25f);
  for (size_t i = 0; i < dw_count; ++i)
    dw_initial[i] = test->beta_dw == 0.0f
                        ? NAN
                        : deterministic_value(i, 5u, 17u, 8, 0.125f);

  reference_backward(test, out_h, out_w, x_values, w_values, dy_values,
                     dx_sum, dw_sum);
  expected_outputs_match(test, dx_initial, dw_initial, dx_sum, dw_sum,
                         dx_expected, dw_expected, dx_count, dw_count);

  if (!make_guarded_floats(&x_device, x_count, x_values, kInputGuard) ||
      !make_guarded_floats(&w_device, filter_count, w_values, kWeightGuard) ||
      !make_guarded_floats(&dy_device, dy_count, dy_values, kGradientGuard) ||
      !make_guarded_floats(&dx_device, dx_count, dx_initial, kGradientGuard) ||
      !make_guarded_floats(&dw_device, dw_count, dw_initial, kGradientGuard)) {
    fprintf(stderr, "%s device allocation or upload failed\n", test->name);
    goto cleanup;
  }

  CUDNN_TRY(cudnnCreateTensorDescriptor(&x_desc));
  CUDNN_TRY(cudnnCreateTensorDescriptor(&dy_desc));
  CUDNN_TRY(cudnnCreateTensorDescriptor(&dx_desc));
  CUDNN_TRY(cudnnCreateTensorDescriptor(&wrong_dy_desc));
  CUDNN_TRY(cudnnCreateFilterDescriptor(&w_desc));
  CUDNN_TRY(cudnnCreateFilterDescriptor(&dw_desc));
  CUDNN_TRY(cudnnCreateConvolutionDescriptor(&conv_desc));
  CUDNN_TRY(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
                                       CUDNN_DATA_FLOAT, test->n, test->c,
                                       test->h, test->w));
  CUDNN_TRY(cudnnSetTensor4dDescriptor(dy_desc, CUDNN_TENSOR_NCHW,
                                       CUDNN_DATA_FLOAT, test->n, test->k,
                                       out_h, out_w));
  CUDNN_TRY(cudnnSetTensor4dDescriptor(dx_desc, CUDNN_TENSOR_NCHW,
                                       CUDNN_DATA_FLOAT, test->n, test->c,
                                       test->h, test->w));
  CUDNN_TRY(cudnnSetTensor4dDescriptor(wrong_dy_desc, CUDNN_TENSOR_NCHW,
                                       CUDNN_DATA_FLOAT, test->n, test->k,
                                       out_h, out_w + 1));
  CUDNN_TRY(cudnnSetFilter4dDescriptor(w_desc, CUDNN_DATA_FLOAT,
                                       CUDNN_TENSOR_NCHW, test->k,
                                       test->c / test->groups, test->r,
                                       test->s));
  CUDNN_TRY(cudnnSetFilter4dDescriptor(dw_desc, CUDNN_DATA_FLOAT,
                                       CUDNN_TENSOR_NCHW, test->k,
                                       test->c / test->groups, test->r,
                                       test->s));
  CUDNN_TRY(cudnnSetConvolution2dDescriptor(
      conv_desc, test->pad_h, test->pad_w, test->stride_h, test->stride_w,
      test->dilation_h, test->dilation_w, test->mode, CUDNN_DATA_FLOAT));
  CUDNN_TRY(cudnnSetConvolutionGroupCount(conv_desc, test->groups));

  /* The workspace queries are part of the public legacy API contract. */
  CUDNN_TRY(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, w_desc, dy_desc, conv_desc, dx_desc, dx_algorithm,
      &dx_workspace_size));
  CUDNN_TRY(cudnnGetConvolutionBackwardFilterWorkspaceSize(
      handle, x_desc, dy_desc, conv_desc, dw_desc, dw_algorithm,
      &dw_workspace_size));
  if (dx_workspace_size != 0 || dw_workspace_size != 0) {
    fprintf(stderr,
            "%s expected zero-workspace algorithm 1, got dx=%zu dw=%zu\n",
            test->name, dx_workspace_size, dw_workspace_size);
    goto cleanup;
  }

  if (cudnnGetConvolutionBackwardDataWorkspaceSize(
          handle, w_desc, dy_desc, conv_desc, dx_desc,
          CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT, &dx_workspace_size) ==
      CUDNN_STATUS_SUCCESS ||
      cudnnGetConvolutionBackwardFilterWorkspaceSize(
          handle, x_desc, dy_desc, conv_desc, dw_desc,
          CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT, &dw_workspace_size) ==
          CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s accepted an unsupported FFT algorithm\n", test->name);
    goto cleanup;
  }

  if (cudnnGetConvolutionBackwardDataWorkspaceSize(
          handle, w_desc, wrong_dy_desc, conv_desc, dx_desc, dx_algorithm,
          &dx_workspace_size) == CUDNN_STATUS_SUCCESS ||
      cudnnGetConvolutionBackwardFilterWorkspaceSize(
          handle, x_desc, wrong_dy_desc, conv_desc, dw_desc, dw_algorithm,
          &dw_workspace_size) == CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s accepted a mismatched dy shape\n", test->name);
    goto cleanup;
  }

  workspace.bytes = 2u * (size_t)kGuardBytes;
  workspace.host = (unsigned char *)malloc(workspace.bytes);
  if (!workspace.host) {
    fprintf(stderr, "%s workspace host allocation failed\n", test->name);
    goto cleanup;
  }
  memset(workspace.host, kWorkspaceGuard, workspace.bytes);
  CUDA_TRY(cudaMalloc((void **)&workspace.allocation, workspace.bytes));
  workspace.data = workspace.allocation + kGuardBytes;
  CUDA_TRY(cudaMemcpy(workspace.allocation, workspace.host, workspace.bytes,
                      cudaMemcpyHostToDevice));

  const float beta_dx = test->beta_dx;
  const float beta_dw = test->beta_dw;
  CUDNN_TRY(cudnnConvolutionBackwardData(
      handle, &test->alpha_dx, w_desc, w_device.data, dy_desc, dy_device.data,
      conv_desc, dx_algorithm, workspace.data, dx_workspace_size, &beta_dx,
      dx_desc, dx_device.data));
  CUDNN_TRY(cudnnConvolutionBackwardFilter(
      handle, &test->alpha_dw, x_desc, x_device.data, dy_desc, dy_device.data,
      conv_desc, dw_algorithm, workspace.data, dw_workspace_size, &beta_dw,
      dw_desc, dw_device.data));
  CUDA_TRY(cudaDeviceSynchronize());

  if (!read_guarded_floats(&x_device) || !read_guarded_floats(&w_device) ||
      !read_guarded_floats(&dy_device) || !read_guarded_floats(&dx_device) ||
      !read_guarded_floats(&dw_device)) {
    fprintf(stderr, "%s device readback failed\n", test->name);
    goto cleanup;
  }
  if (!check_float_guards(&x_device, kInputGuard, "x") ||
      !check_float_guards(&w_device, kWeightGuard, "w") ||
      !check_float_guards(&dy_device, kGradientGuard, "dy") ||
      !check_float_guards(&dx_device, kGradientGuard, "dx") ||
      !check_float_guards(&dw_device, kGradientGuard, "dw") ||
      !check_source_unchanged(&x_device, "x") ||
      !check_source_unchanged(&w_device, "w") ||
      !check_source_unchanged(&dy_device, "dy") ||
      !compare_values(dx_device.host + 1, dx_expected, dx_count, "dX") ||
      !compare_values(dw_device.host + 1, dw_expected, dw_count, "dW"))
    goto cleanup;

  if (!workspace.host ||
      cudaMemcpy(workspace.host, workspace.allocation, workspace.bytes,
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    fprintf(stderr, "%s workspace readback failed\n", test->name);
    goto cleanup;
  }
  for (size_t index = 0; index < workspace.bytes; ++index) {
    if (workspace.host[index] != kWorkspaceGuard) {
      fprintf(stderr, "%s workspace guard corruption at %zu\n", test->name,
              index);
      goto cleanup;
    }
  }

  printf("PASS %s N=%d C=%d K=%d groups=%d input=%dx%d filter=%dx%d "
         "output=%dx%d mode=%s stride=%dx%d pad=%dx%d dilation=%dx%d\n",
         test->name, test->n, test->c, test->k, test->groups, test->h, test->w,
         test->r, test->s, out_h, out_w,
         test->mode == CUDNN_CONVOLUTION ? "convolution-flipped"
                                         : "cross-correlation",
         test->stride_h, test->stride_w, test->pad_h, test->pad_w,
         test->dilation_h, test->dilation_w);
  success = 1;

cleanup:
  if (workspace.allocation)
    (void)cudaFree(workspace.allocation);
  free(workspace.host);
  release_guarded_floats(&dw_device);
  release_guarded_floats(&dx_device);
  release_guarded_floats(&dy_device);
  release_guarded_floats(&w_device);
  release_guarded_floats(&x_device);
  if (conv_desc)
    (void)cudnnDestroyConvolutionDescriptor(conv_desc);
  if (dw_desc)
    (void)cudnnDestroyFilterDescriptor(dw_desc);
  if (w_desc)
    (void)cudnnDestroyFilterDescriptor(w_desc);
  if (wrong_dy_desc)
    (void)cudnnDestroyTensorDescriptor(wrong_dy_desc);
  if (dx_desc)
    (void)cudnnDestroyTensorDescriptor(dx_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  free(dw_expected);
  free(dx_expected);
  free(dw_sum);
  free(dx_sum);
  free(dw_initial);
  free(dx_initial);
  free(dy_values);
  free(w_values);
  free(x_values);
  return success;
}

/* Reuse one handle and one device weight across forward and gradient updates.
 * Fit y = 3*x with a 1x1 convolution. For these inputs the squared-error
 * gradient is 10*(weight - 3), so each update halves the weight error. */
static int train_one_filter(cudnnHandle_t handle)
{
  const float input[] = {-2, -1, 1, 2};
  const float one = 1, zero = 0, step = -0.05f;
  float values[4], weight = 0, loss = 0, previous_loss = INFINITY;
  float *x = NULL, *y = NULL, *w = NULL;
  cudnnTensorDescriptor_t tensor = NULL;
  cudnnFilterDescriptor_t filter = NULL;
  cudnnConvolutionDescriptor_t conv = NULL;
  int success = 0;

  CUDNN_TRY(cudnnCreateTensorDescriptor(&tensor));
  CUDNN_TRY(cudnnCreateFilterDescriptor(&filter));
  CUDNN_TRY(cudnnCreateConvolutionDescriptor(&conv));
  CUDNN_TRY(cudnnSetTensor4dDescriptor(tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, 2, 2));
  CUDNN_TRY(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, 1, 1, 1, 1));
  CUDNN_TRY(cudnnSetConvolution2dDescriptor(conv, 0, 0, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDA_TRY(cudaMalloc((void **)&x, sizeof(input)));
  CUDA_TRY(cudaMalloc((void **)&y, sizeof(values)));
  CUDA_TRY(cudaMalloc((void **)&w, sizeof(weight)));
  CUDA_TRY(cudaMemcpy(x, input, sizeof(input), cudaMemcpyHostToDevice));
  CUDA_TRY(cudaMemcpy(w, &weight, sizeof(weight), cudaMemcpyHostToDevice));

  for (int iteration = 0; iteration <= 32; ++iteration) {
    CUDNN_TRY(cudnnConvolutionForward(handle, &one, tensor, x, filter, w, conv,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &zero, tensor, y));
    CUDA_TRY(cudaMemcpy(values, y, sizeof(values), cudaMemcpyDeviceToHost));
    loss = 0;
    int exact_predictions = 0;
    for (size_t i = 0; i < sizeof(input) / sizeof(input[0]); ++i) {
      values[i] -= 3 * input[i];
      if (values[i] == 0.0f) ++exact_predictions;
      loss += 0.5f * values[i] * values[i];
    }
    if (!isfinite(loss) || loss >= previous_loss ||
        (iteration <= 5 && loss != ldexpf(45.0f, -2 * iteration))) {
      fprintf(stderr, "unexpected loss at update %d: %a (previous %a)\n",
              iteration, loss, previous_loss);
      goto cleanup;
    }
    CUDA_TRY(cudaMemcpy(&weight, w, sizeof(weight), cudaMemcpyDeviceToHost));
    if (iteration == 0 || iteration == 5 || iteration >= 22)
      printf("training update %d: loss=%.12g weight=%.9g exact_predictions=%d/4\n",
             iteration, loss, weight, exact_predictions);
    if (loss == 0.0f && exact_predictions == 4 && weight == 3.0f) {
      printf("PASS 1x1 convolution training reached exact zero after %d updates (loss=%a, weight=%a)\n",
             iteration, loss, weight);
      success = 1;
      break;
    }
    if (iteration == 32) break;
    previous_loss = loss;
    CUDA_TRY(cudaMemcpy(y, values, sizeof(values), cudaMemcpyHostToDevice));
    CUDNN_TRY(cudnnConvolutionBackwardFilter(handle, &step, tensor, x, tensor, y, conv,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, NULL, 0, &one, filter, w));
  }
  if (!success) fprintf(stderr, "exact zero not reached: loss=%a weight=%a\n", loss, weight);

cleanup:
  if (w) (void)cudaFree(w);
  if (y) (void)cudaFree(y);
  if (x) (void)cudaFree(x);
  if (conv) (void)cudnnDestroyConvolutionDescriptor(conv);
  if (filter) (void)cudnnDestroyFilterDescriptor(filter);
  if (tensor) (void)cudnnDestroyTensorDescriptor(tensor);
  return success;
}

/* Capture the error calculation and both gradients. The error and weight
 * update stay on the GPU. Host readback checks each replay against FP32 SGD. */
static int train_one_filter_in_graph(cudnnHandle_t handle)
{
  const float input[] = {-2, -1, 1, 2};
  const float negative_target[] = {6, 3, -3, -6};
  const float sentinel[] = {17, 17, 17, 17};
  float one = 1, zero = 0, step = -0.05f;
  float error[4], dx[4], weight = 0, expected_weight = 0;
  float *x = NULL, *target = NULL, *dy = NULL, *dx_device = NULL, *w = NULL;
  cudnnTensorDescriptor_t tensor = NULL;
  cudnnFilterDescriptor_t filter = NULL;
  cudnnConvolutionDescriptor_t conv = NULL;
  cudaStream_t origin = NULL, branch = NULL;
  cudaEvent_t error_ready = NULL, dx_ready = NULL;
  cudaGraph_t graph = NULL;
  cudaGraphExec_t executable = NULL;
  int capture_active = 0;
  int success = 0;

  CUDNN_TRY(cudnnCreateTensorDescriptor(&tensor));
  CUDNN_TRY(cudnnCreateFilterDescriptor(&filter));
  CUDNN_TRY(cudnnCreateConvolutionDescriptor(&conv));
  CUDNN_TRY(cudnnSetTensor4dDescriptor(tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, 2, 2));
  CUDNN_TRY(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, 1, 1, 1, 1));
  CUDNN_TRY(cudnnSetConvolution2dDescriptor(conv, 0, 0, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDA_TRY(cudaMalloc((void **)&x, sizeof(input)));
  CUDA_TRY(cudaMalloc((void **)&target, sizeof(negative_target)));
  CUDA_TRY(cudaMalloc((void **)&dy, sizeof(error)));
  CUDA_TRY(cudaMalloc((void **)&dx_device, sizeof(dx)));
  CUDA_TRY(cudaMalloc((void **)&w, sizeof(weight)));
  CUDA_TRY(cudaMemcpy(x, input, sizeof(input), cudaMemcpyHostToDevice));
  CUDA_TRY(cudaMemcpy(target, negative_target, sizeof(negative_target), cudaMemcpyHostToDevice));
  CUDA_TRY(cudaMemcpy(dy, sentinel, sizeof(sentinel), cudaMemcpyHostToDevice));
  CUDA_TRY(cudaMemset(w, 0, sizeof(weight)));
  CUDA_TRY(cudaStreamCreateWithFlags(&origin, cudaStreamNonBlocking));
  CUDA_TRY(cudaStreamCreateWithFlags(&branch, cudaStreamNonBlocking));
  CUDA_TRY(cudaEventCreateWithFlags(&error_ready, cudaEventDisableTiming));
  CUDA_TRY(cudaEventCreateWithFlags(&dx_ready, cudaEventDisableTiming));

  CUDNN_TRY(cudnnSetStream(handle, origin));
  CUDA_TRY(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal));
  capture_active = 1;
  CUDA_TRY(cudaMemcpyAsync(dy, target, sizeof(error), cudaMemcpyDeviceToDevice, origin));
  CUDNN_TRY(cudnnConvolutionForward(handle, &one, tensor, x, filter, w, conv,
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &one, tensor, dy));
  CUDA_TRY(cudaEventRecord(error_ready, origin));
  CUDA_TRY(cudaStreamWaitEvent(branch, error_ready, 0));
  CUDNN_TRY(cudnnSetStream(handle, branch));
  CUDNN_TRY(cudnnConvolutionBackwardData(handle, &one, filter, w, tensor, dy, conv,
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, NULL, 0, &zero, tensor, dx_device));
  CUDA_TRY(cudaEventRecord(dx_ready, branch));
  CUDA_TRY(cudaStreamWaitEvent(origin, dx_ready, 0));
  CUDNN_TRY(cudnnSetStream(handle, origin));
  CUDNN_TRY(cudnnConvolutionBackwardFilter(handle, &step, tensor, x, tensor, dy, conv,
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, NULL, 0, &one, filter, w));
  cudaError_t ended = cudaStreamEndCapture(origin, &graph);
  capture_active = 0;
  CUDA_TRY(ended);

  cudaGraphNode_t nodes[4];
  size_t node_count = 0, kernels = 0, copies = 0;
  CUDA_TRY(cudaGraphGetNodes(graph, NULL, &node_count));
  if (node_count != sizeof(nodes) / sizeof(nodes[0])) {
    fprintf(stderr, "training capture has %zu nodes, expected four\n", node_count);
    goto cleanup;
  }
  CUDA_TRY(cudaGraphGetNodes(graph, nodes, &node_count));
  for (size_t i = 0; i < node_count; ++i) {
    enum cudaGraphNodeType type;
    CUDA_TRY(cudaGraphNodeGetType(nodes[i], &type));
    kernels += type == cudaGraphNodeTypeKernel;
    copies += type == cudaGraphNodeTypeMemcpy;
  }
  CUDA_TRY(cudaMemcpy(error, dy, sizeof(error), cudaMemcpyDeviceToHost));
  CUDA_TRY(cudaMemcpy(&weight, w, sizeof(weight), cudaMemcpyDeviceToHost));
  if (kernels != 3 || copies != 1 || memcmp(error, sentinel, sizeof(error)) || weight != 0.0f) {
    fprintf(stderr, "training capture changed output or recorded unexpected nodes\n");
    goto cleanup;
  }

  CUDA_TRY(cudaGraphInstantiateWithFlags(&executable, graph, 0));
  CUDA_TRY(cudaGraphDestroy(graph));
  graph = NULL;
  float previous_loss = INFINITY;
  for (int updates = 0; updates <= 32; ++updates) {
    CUDA_TRY(cudaGraphLaunch(executable, origin));
    CUDA_TRY(cudaStreamSynchronize(origin));
    CUDA_TRY(cudaMemcpy(error, dy, sizeof(error), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(dx, dx_device, sizeof(dx), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&weight, w, sizeof(weight), cudaMemcpyDeviceToHost));
    float gradient = 0.0f, loss = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
      const float expected_error = fmaf(expected_weight, input[i], negative_target[i]);
      if (error[i] != expected_error || dx[i] != expected_weight * expected_error) {
        fprintf(stderr, "graph training update %d element %zu: error %a, dX %a\n",
                updates, i, error[i], dx[i]);
        goto cleanup;
      }
      gradient = fmaf(input[i], expected_error, gradient);
      loss += 0.5f * error[i] * error[i];
    }
    expected_weight = fmaf(1.0f, expected_weight, step * gradient);
    if (!isfinite(loss) || loss >= previous_loss || weight != expected_weight) {
      fprintf(stderr, "unmatched graph training update %d: loss %a, weight %a, reference %a\n",
              updates, loss, weight, expected_weight);
      goto cleanup;
    }
    if (loss == 0.0f && weight == 3.0f) {
      printf("PASS cuDNN convolution in CUDA Graph: exact zero loss after %d updates, "
             "%d replays on two streams, weight=%a\n", updates, updates + 1, weight);
      success = 1;
      break;
    }
    previous_loss = loss;
  }
  if (!success)
    fprintf(stderr, "captured convolution training did not reach an exact zero loss\n");

cleanup:
  if (capture_active) (void)cudaStreamEndCapture(origin, &graph);
  if (executable) (void)cudaGraphExecDestroy(executable);
  if (graph) (void)cudaGraphDestroy(graph);
  if (origin) (void)cudnnSetStream(handle, NULL);
  if (dx_ready) (void)cudaEventDestroy(dx_ready);
  if (error_ready) (void)cudaEventDestroy(error_ready);
  if (branch) (void)cudaStreamDestroy(branch);
  if (origin) (void)cudaStreamDestroy(origin);
  if (w) (void)cudaFree(w);
  if (dx_device) (void)cudaFree(dx_device);
  if (dy) (void)cudaFree(dy);
  if (target) (void)cudaFree(target);
  if (x) (void)cudaFree(x);
  if (conv) (void)cudnnDestroyConvolutionDescriptor(conv);
  if (filter) (void)cudnnDestroyFilterDescriptor(filter);
  if (tensor) (void)cudnnDestroyTensorDescriptor(tensor);
  return success;
}

int main(void)
{
  static const ConvCase cases[] = {
      {"grouped-batch2-cross-correlation",
       2, 4, 6, 7, 4, 3, 2, 2, 1, 0, 2, 1, 1, 2,
       CUDNN_CROSS_CORRELATION, 0.75f, 0.25f, -0.5f, 0.3f},
      {"convolution-flip-dilation-beta-zero",
       1, 2, 5, 6, 2, 2, 3, 1, 1, 1, 1, 2, 2, 1,
       CUDNN_CONVOLUTION, 1.25f, 0.0f, 0.6f, 0.0f},
  };
  int success = 0;
  cudnnHandle_t handle = NULL;

  CUDA_TRY(cudaSetDevice(0));
  CUDNN_TRY(cudnnCreate(&handle));
  if (!train_one_filter_in_graph(handle))
    goto cleanup;
  for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
    if (!run_case(handle, &cases[index]))
      goto cleanup;
  }
  if (!train_one_filter(handle))
    goto cleanup;

  printf("PASS cuDNN backward-data and backward-filter CPU-reference suite\n");
  success = 1;

cleanup:
  if (handle)
    (void)cudnnDestroy(handle);
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
