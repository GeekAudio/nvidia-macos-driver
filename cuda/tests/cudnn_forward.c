#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CUDNN_STATUS_SUCCESS == 0, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_NOT_INITIALIZED == 1001, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_BAD_PARAM == 2000, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_INVALID_VALUE == 2001, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_NOT_SUPPORTED == 3000, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_ARCH_MISMATCH == 3007, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_INTERNAL_ERROR == 4000, "cuDNN 9 status ABI");
_Static_assert(CUDNN_STATUS_EXECUTION_FAILED == 5000, "cuDNN 9 status ABI");
_Static_assert(CUDNN_DATA_FAST_FLOAT_FOR_FP8 == 14, "cuDNN 9 data type ABI");
_Static_assert(CUDNN_DATA_FP8_E5M3 == 23, "cuDNN 9 data type ABI");

typedef struct ConvCase {
  int n;
  int c;
  int h;
  int w;
  int k;
  int r;
  int s;
  int pad_h;
  int pad_w;
  int stride_h;
  int stride_w;
  int dilation_h;
  int dilation_w;
  int groups;
  cudnnConvolutionMode_t mode;
  float alpha;
  float beta;
} ConvCase;

#define CHECK_CUDA(expression)                                                 \
  do {                                                                         \
    cudaError_t result_ = (expression);                                        \
    if (result_ != cudaSuccess) {                                              \
      fprintf(stderr, "%s failed: %s (%d)\n", #expression,                     \
              cudaGetErrorString(result_), (int)result_);                      \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expression)                                                \
  do {                                                                         \
    cudnnStatus_t result_ = (expression);                                      \
    if (result_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s (%d)\n", #expression,                     \
              cudnnGetErrorString(result_), (int)result_);                     \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static size_t tensor_elements(int n, int c, int h, int w) {
  return (size_t)n * (size_t)c * (size_t)h * (size_t)w;
}

static float input_value(size_t index) {
  return (float)((int)((index * 17u + 3u) % 29u) - 14) * 0.0625f;
}

static float filter_value(size_t index) {
  return (float)((int)((index * 11u + 5u) % 23u) - 9) * 0.03125f;
}

static float output_value(size_t index) {
  return (float)((int)((index * 7u + 1u) % 13u) - 6) * 0.125f;
}

static int output_size(int input, int pad, int filter, int dilation,
                       int stride) {
  const int numerator = input + 2 * pad - dilation * (filter - 1) - 1;
  return numerator < 0 ? 0 : numerator / stride + 1;
}

static void cpu_convolution(const ConvCase *test, int out_h, int out_w,
                            const float *x, const float *filter,
                            const float *initial_y, float *expected) {
  const int channels_per_group = test->c / test->groups;
  const int filters_per_group = test->k / test->groups;

  for (int batch = 0; batch < test->n; ++batch) {
    for (int out_channel = 0; out_channel < test->k; ++out_channel) {
      const int group = out_channel / filters_per_group;
      for (int oy = 0; oy < out_h; ++oy) {
        for (int ox = 0; ox < out_w; ++ox) {
          float sum = 0.0f;
          for (int in_group_channel = 0; in_group_channel < channels_per_group;
               ++in_group_channel) {
            const int in_channel =
                group * channels_per_group + in_group_channel;
            for (int fy = 0; fy < test->r; ++fy) {
              const int filter_y =
                  test->mode == CUDNN_CONVOLUTION ? test->r - 1 - fy : fy;
              const int iy = oy * test->stride_h - test->pad_h +
                             filter_y * test->dilation_h;
              if (iy < 0 || iy >= test->h)
                continue;
              for (int fx = 0; fx < test->s; ++fx) {
                const int filter_x =
                    test->mode == CUDNN_CONVOLUTION ? test->s - 1 - fx : fx;
                const int ix = ox * test->stride_w - test->pad_w +
                               filter_x * test->dilation_w;
                if (ix < 0 || ix >= test->w)
                  continue;
                const size_t input_index =
                    ((size_t)batch * (size_t)test->c + (size_t)in_channel) *
                        (size_t)test->h * (size_t)test->w +
                    (size_t)iy * (size_t)test->w + (size_t)ix;
                const size_t filter_index =
                    ((size_t)out_channel * (size_t)channels_per_group +
                     (size_t)in_group_channel) *
                        (size_t)test->r * (size_t)test->s +
                    (size_t)fy * (size_t)test->s + (size_t)fx;
                sum += x[input_index] * filter[filter_index];
              }
            }
          }
          const size_t output_index =
              ((size_t)batch * (size_t)test->k + (size_t)out_channel) *
                  (size_t)out_h * (size_t)out_w +
              (size_t)oy * (size_t)out_w + (size_t)ox;
          expected[output_index] =
              test->alpha * sum + test->beta * initial_y[output_index];
        }
      }
    }
  }
}

static int run_case(cudnnHandle_t handle, const ConvCase *test,
                    const char *label) {
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  cudnnFilterDescriptor_t filter_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  float *host_x = NULL, *host_filter = NULL, *host_initial_y = NULL,
        *host_expected = NULL;
  float *host_x_guarded = NULL, *host_filter_guarded = NULL,
        *host_y_guarded = NULL;
  float *host_x_result_guarded = NULL, *host_filter_result_guarded = NULL;
  float *host_result_guarded = NULL;
  float *device_x_storage = NULL, *device_filter_storage = NULL,
        *device_y_storage = NULL;
  float *device_x = NULL, *device_filter = NULL, *device_y = NULL;
  void *device_workspace = NULL;
  int out_n = 0, out_k = 0, out_h = 0, out_w = 0;
  size_t x_count = tensor_elements(test->n, test->c, test->h, test->w);
  size_t filter_count = (size_t)test->k * (size_t)(test->c / test->groups) *
                        (size_t)test->r * (size_t)test->s;
  size_t y_count = 0;
  int passed = 0;

  CHECK_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&filter_desc));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, test->n, test->c,
                                         test->h, test->w));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(
      filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, test->k,
      test->c / test->groups, test->r, test->s));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
      conv_desc, test->pad_h, test->pad_w, test->stride_h, test->stride_w,
      test->dilation_h, test->dilation_w, test->mode, CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv_desc, test->groups));
  CHECK_CUDNN(cudnnGetConvolutionGroupCount(conv_desc, &out_n));
  if (out_n != test->groups) {
    fprintf(stderr, "%s: group descriptor returned %d, expected %d\n", label,
            out_n, test->groups);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnGetConvolution2dForwardOutputDim(
      conv_desc, x_desc, filter_desc, &out_n, &out_k, &out_h, &out_w));
  if (out_n != test->n || out_k != test->k ||
      out_h != output_size(test->h, test->pad_h, test->r, test->dilation_h,
                           test->stride_h) ||
      out_w != output_size(test->w, test->pad_w, test->s, test->dilation_w,
                           test->stride_w)) {
    fprintf(stderr, "%s: unexpected output dimensions [%d,%d,%d,%d]\n", label,
            out_n, out_k, out_h, out_w);
    goto cleanup;
  }
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(
      y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, out_n, out_k, out_h, out_w));
  {
    cudnnDataType_t actual_type;
    int input_n, input_c, input_h, input_w;
    int stride_n = 0, stride_c = 0, stride_h = 0, stride_w = 0;
    CHECK_CUDNN(cudnnGetTensor4dDescriptor(
        x_desc, &actual_type, &input_n, &input_c, &input_h, &input_w, &stride_n,
        &stride_c, &stride_h, &stride_w));
    if (actual_type != CUDNN_DATA_FLOAT || input_n != test->n ||
        input_c != test->c || input_h != test->h || input_w != test->w ||
        stride_w != 1 || stride_h != test->w || stride_c != test->h * test->w ||
        stride_n != test->c * test->h * test->w) {
      fprintf(stderr,
              "%s: tensor descriptor getter returned incorrect "
              "dimensions/strides\n",
              label);
      goto cleanup;
    }
  }
  CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(
      handle, x_desc, filter_desc, conv_desc, y_desc,
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, &y_count));
  if (y_count != 0) {
    fprintf(stderr, "%s: implicit GEMM reported non-zero workspace\n", label);
    goto cleanup;
  }

  y_count = tensor_elements(test->n, test->k, out_h, out_w);
  host_x = malloc(x_count * sizeof(*host_x));
  host_filter = malloc(filter_count * sizeof(*host_filter));
  host_initial_y = malloc(y_count * sizeof(*host_initial_y));
  host_expected = malloc(y_count * sizeof(*host_expected));
  if (!host_x || !host_filter || !host_initial_y || !host_expected) {
    fprintf(stderr, "%s: host allocation failed\n", label);
    goto cleanup;
  }
  for (size_t i = 0; i < x_count; ++i)
    host_x[i] = input_value(i);
  for (size_t i = 0; i < filter_count; ++i)
    host_filter[i] = filter_value(i);
  for (size_t i = 0; i < y_count; ++i)
    host_initial_y[i] = output_value(i);
  cpu_convolution(test, out_h, out_w, host_x, host_filter, host_initial_y,
                  host_expected);

  CHECK_CUDA(
      cudaMalloc((void **)&device_x_storage, (x_count + 2) * sizeof(float)));
  CHECK_CUDA(cudaMalloc((void **)&device_filter_storage,
                        (filter_count + 2) * sizeof(float)));
  CHECK_CUDA(
      cudaMalloc((void **)&device_y_storage, (y_count + 2) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&device_workspace, 16 * sizeof(float)));
  device_x = device_x_storage + 1;
  device_filter = device_filter_storage + 1;
  device_y = device_y_storage + 1;
  {
    const float guard = -12345.25f;
    host_x_guarded = malloc((x_count + 2) * sizeof(float));
    host_filter_guarded = malloc((filter_count + 2) * sizeof(float));
    host_y_guarded = malloc((y_count + 2) * sizeof(float));
    if (!host_x_guarded || !host_filter_guarded || !host_y_guarded) {
      fprintf(stderr, "%s: guarded host allocation failed\n", label);
      goto cleanup;
    }
    host_x_guarded[0] = host_x_guarded[x_count + 1] = guard;
    host_filter_guarded[0] = host_filter_guarded[filter_count + 1] = guard;
    host_y_guarded[0] = host_y_guarded[y_count + 1] = guard;
    memcpy(host_x_guarded + 1, host_x, x_count * sizeof(float));
    memcpy(host_filter_guarded + 1, host_filter, filter_count * sizeof(float));
    memcpy(host_y_guarded + 1, host_initial_y, y_count * sizeof(float));
    CHECK_CUDA(cudaMemcpy(device_x_storage, host_x_guarded,
                          (x_count + 2) * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_filter_storage, host_filter_guarded,
                          (filter_count + 2) * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_y_storage, host_y_guarded,
                          (y_count + 2) * sizeof(float),
                          cudaMemcpyHostToDevice));
    free(host_x_guarded);
    host_x_guarded = NULL;
    free(host_filter_guarded);
    host_filter_guarded = NULL;
    free(host_y_guarded);
    host_y_guarded = NULL;
  }
  CHECK_CUDNN(cudnnConvolutionForward(
      handle, &test->alpha, x_desc, device_x, filter_desc, device_filter,
      conv_desc, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, device_workspace,
      16 * sizeof(float), &test->beta, y_desc, device_y));
  {
    const float guard = -12345.25f;
    host_x_result_guarded = malloc((x_count + 2) * sizeof(float));
    host_filter_result_guarded = malloc((filter_count + 2) * sizeof(float));
    host_result_guarded = malloc((y_count + 2) * sizeof(float));
    if (!host_x_result_guarded || !host_filter_result_guarded ||
        !host_result_guarded) {
      fprintf(stderr, "%s: result allocation failed\n", label);
      goto cleanup;
    }
    CHECK_CUDA(cudaMemcpy(host_x_result_guarded, device_x_storage,
                          (x_count + 2) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_filter_result_guarded, device_filter_storage,
                          (filter_count + 2) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_result_guarded, device_y_storage,
                          (y_count + 2) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    if (host_x_result_guarded[0] != guard ||
        host_x_result_guarded[x_count + 1] != guard ||
        memcmp(host_x_result_guarded + 1, host_x, x_count * sizeof(float)) !=
            0) {
      fprintf(stderr, "%s: convolution modified input data or an input guard\n",
              label);
      goto cleanup;
    }
    if (host_filter_result_guarded[0] != guard ||
        host_filter_result_guarded[filter_count + 1] != guard ||
        memcmp(host_filter_result_guarded + 1, host_filter,
               filter_count * sizeof(float)) != 0) {
      fprintf(stderr,
              "%s: convolution modified filter data or a filter guard\n",
              label);
      goto cleanup;
    }
    if (host_result_guarded[0] != guard ||
        host_result_guarded[y_count + 1] != guard) {
      fprintf(stderr, "%s: convolution modified an output guard\n", label);
      goto cleanup;
    }
    for (size_t i = 0; i < y_count; ++i) {
      const float actual = host_result_guarded[i + 1];
      const float expected = host_expected[i];
      const float absolute_error = fabsf(actual - expected);
      const float tolerance = 3.0e-5f + 3.0e-5f * fabsf(expected);
      if (!isfinite(actual) || absolute_error > tolerance) {
        fprintf(stderr,
                "%s: y[%zu] expected %.9g, got %.9g (abs error %.3g, tolerance "
                "%.3g)\n",
                label, i, expected, actual, absolute_error, tolerance);
        goto cleanup;
      }
    }
  }
  printf("PASS %s: output=%dx%dx%dx%d groups=%d mode=%d alpha=%.3g beta=%.3g\n",
         label, test->n, test->k, out_h, out_w, test->groups, (int)test->mode,
         test->alpha, test->beta);
  passed = 1;

cleanup:
  if (device_workspace)
    cudaFree(device_workspace);
  if (device_y_storage)
    cudaFree(device_y_storage);
  if (device_filter_storage)
    cudaFree(device_filter_storage);
  if (device_x_storage)
    cudaFree(device_x_storage);
  free(host_result_guarded);
  free(host_filter_result_guarded);
  free(host_x_result_guarded);
  free(host_y_guarded);
  free(host_filter_guarded);
  free(host_x_guarded);
  free(host_expected);
  free(host_initial_y);
  free(host_filter);
  free(host_x);
  if (conv_desc)
    cudnnDestroyConvolutionDescriptor(conv_desc);
  if (filter_desc)
    cudnnDestroyFilterDescriptor(filter_desc);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    cudnnDestroyTensorDescriptor(x_desc);
  return passed;
}

static int check_rejections(cudnnHandle_t handle) {
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  cudnnFilterDescriptor_t filter_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  float alpha = 1.0f, beta = 0.0f;
  float *device_x = NULL, *device_filter = NULL, *device_y = NULL;
  int passed = 0;

  if (cudnnCreateTensorDescriptor(&x_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateTensorDescriptor(&y_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateFilterDescriptor(&filter_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateConvolutionDescriptor(&conv_desc) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_DOUBLE,
                                 1, 1, 3, 3) != CUDNN_STATUS_NOT_SUPPORTED) {
    fprintf(stderr,
            "DOUBLE tensor descriptor was not rejected as unsupported\n");
    goto cleanup;
  }
  if (cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,
                                 1, 3, 3) != CUDNN_STATUS_SUCCESS ||
      cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,
                                 1, 3, 3) != CUDNN_STATUS_SUCCESS ||
      cudnnSetFilter4dDescriptor(filter_desc, CUDNN_DATA_FLOAT,
                                 CUDNN_TENSOR_NCHW, 1, 1, 1,
                                 1) != CUDNN_STATUS_SUCCESS ||
      cudnnSetConvolution2dDescriptor(
          conv_desc, 0, 0, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
          CUDNN_DATA_FLOAT) != CUDNN_STATUS_SUCCESS ||
      cudnnSetConvolutionGroupCount(conv_desc, 1) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudaMalloc((void **)&device_x, 9 * sizeof(float)) != cudaSuccess ||
      cudaMalloc((void **)&device_filter, sizeof(float)) != cudaSuccess ||
      cudaMalloc((void **)&device_y, 9 * sizeof(float)) != cudaSuccess)
    goto cleanup;
  if (cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,
                                 1, 2, 3) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudnnConvolutionForward(
          handle, &alpha, x_desc, device_x, filter_desc, device_filter,
          conv_desc, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &beta,
          y_desc, device_y) != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "mismatched output dimensions were not rejected\n");
    goto cleanup;
  }
  /* With matching descriptors, every tensor claims nine floats. The final
   * call passes an allocation that is one float too small and must fail
   * before submitting any GPU work. */
  if (cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,
                                 1, 3, 3) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudaFree(device_y) != cudaSuccess)
    goto cleanup;
  device_y = NULL;
  if (cudaMalloc((void **)&device_y, 8 * sizeof(float)) != cudaSuccess)
    goto cleanup;
  if (cudnnConvolutionForward(
          handle, &alpha, x_desc, device_x, filter_desc, device_filter,
          conv_desc, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &beta,
          y_desc, device_y) != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "undersized output allocation was not rejected\n");
    goto cleanup;
  }
  if (cudaFree(device_y) != cudaSuccess)
    goto cleanup;
  device_y = NULL;
  if (cudaMalloc((void **)&device_y, 9 * sizeof(float)) != cudaSuccess)
    goto cleanup;
  if (cudnnConvolutionForward(handle, &alpha, x_desc, device_x, filter_desc,
                              device_filter, conv_desc,
                              CUDNN_CONVOLUTION_FWD_ALGO_FFT, NULL, 0, &beta,
                              y_desc, device_y) != CUDNN_STATUS_NOT_SUPPORTED) {
    fprintf(stderr, "unsupported FFT algorithm was not rejected\n");
    goto cleanup;
  }
  puts("PASS cuDNN rejects unsupported dtype, mismatched dimensions, "
       "undersized allocation, and unimplemented algorithm");
  passed = 1;
cleanup:
  if (device_y)
    cudaFree(device_y);
  if (device_filter)
    cudaFree(device_filter);
  if (device_x)
    cudaFree(device_x);
  if (conv_desc)
    cudnnDestroyConvolutionDescriptor(conv_desc);
  if (filter_desc)
    cudnnDestroyFilterDescriptor(filter_desc);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    cudnnDestroyTensorDescriptor(x_desc);
  return passed;
}

int main(void) {
  const ConvCase cases[] = {{1, 4, 5, 6, 6, 2, 3, 1, 1, 2, 2, 2, 1, 2,
                             CUDNN_CROSS_CORRELATION, 1.25f, -0.5f},
                            {1, 4, 5, 6, 6, 2, 3, 1, 1, 2, 2, 2, 1, 2,
                             CUDNN_CONVOLUTION, -0.75f, 0.25f},
                            {2, 4, 6, 7, 3, 3, 2, 0, 1, 1, 2, 1, 2, 1,
                             CUDNN_CROSS_CORRELATION, 0.5f, 0.0f}};
  const char *labels[] = {
      "grouped_cross_correlation_stride_dilation_alpha_beta",
      "grouped_convolution_filter_flip_alpha_beta",
      "ungrouped_batched_non_square_zero_beta"};
  cudnnHandle_t handle = NULL;
  int status = EXIT_FAILURE;

  CHECK_CUDNN(cudnnCreate(&handle));
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
    if (!run_case(handle, &cases[i], labels[i]))
      goto cleanup;
  if (!check_rejections(handle))
    goto cleanup;
  CHECK_CUDA(cudaDeviceSynchronize());
  status = EXIT_SUCCESS;
cleanup:
  if (handle)
    cudnnDestroy(handle);
  return status;
}
