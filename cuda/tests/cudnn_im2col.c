#include <cuda_runtime_api.h>
#include <cudnn.h>

#include "cudnn_test_float16.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* NVIDIA's published convolution GEMM mapping gives rows q+Q*(p+P*n) and
 * columns s+S*(r+R*c). The CPU direct-convolution oracle checks that mapping;
 * vendor-library bit-for-bit parity has not been measured in this fixture. */
typedef cudnnStatus_t(CUDNNWINAPI *CudnnIm2ColABI)(
    cudnnHandle_t, const cudnnTensorDescriptor_t, const void *,
    const cudnnFilterDescriptor_t, const cudnnConvolutionDescriptor_t,
    void *);
static CudnnIm2ColABI const kIm2ColABI = cudnnIm2Col;

enum {
  kN = 2,
  kC = 2,
  kH = 5,
  kW = 7,
  kFH = 2,
  kFW = 3,
  kOH = 3,
  kOW = 4,
  kRows = kN * kOH * kOW,
  kColumns = kC * kFH * kFW,
  kOutputElements = kRows * kColumns,
  kInputCapacity = 240,
  kOutputTail = 7,
  kGuard = 4
};

static const int kDimensions[4] = {kN, kC, kH, kW};
static const int kStrides[4] = {128, 56, 9, 1};
static const float kCanary = -8191.375f;

typedef struct GuardedBuffer {
  float *device_allocation;
  float *device_data;
  float *host_allocation;
  size_t data_elements;
} GuardedBuffer;

typedef struct GuardedBuffer16 {
  uint16_t *device_allocation;
  uint16_t *device_data;
  uint16_t *host_allocation;
  size_t data_elements;
} GuardedBuffer16;

#define CHECK(condition, message)                                              \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "FAIL: %s (line %d)\n", message, __LINE__);             \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDA(expression)                                                 \
  do {                                                                         \
    cudaError_t result_ = (expression);                                        \
    if (result_ != cudaSuccess) {                                              \
      fprintf(stderr, "%s failed: %s (%d)\n", #expression,                    \
              cudaGetErrorString(result_), (int)result_);                      \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expression)                                                \
  do {                                                                         \
    cudnnStatus_t result_ = (expression);                                      \
    if (result_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s (%d)\n", #expression,                    \
              cudnnGetErrorString(result_), (int)result_);                     \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static size_t source_offset(int n, int c, int h, int w) {
  return (size_t)n * (size_t)kStrides[0] +
         (size_t)c * (size_t)kStrides[1] +
         (size_t)h * (size_t)kStrides[2] + (size_t)w;
}

static size_t output_offset(int n, int h, int w, int c, int fh, int fw) {
  const size_t row = ((size_t)n * kOH + (size_t)h) * kOW + (size_t)w;
  const size_t column = ((size_t)c * kFH + (size_t)fh) * kFW + (size_t)fw;
  return row * kColumns + column;
}

static float input_value(int n, int c, int h, int w) {
  const int pattern = (n * 17 + c * 11 + h * 5 + w * 3) % 41 - 20;
  return (float)pattern * 0.25f;
}

static float filter_value(int k, int c, int fh, int fw) {
  const int pattern = (k * 13 + c * 7 + fh * 3 + fw * 5) % 23 - 11;
  return (float)pattern * 0.125f;
}

static int buffer_create(GuardedBuffer *buffer, size_t data_elements) {
  const size_t total = data_elements + 2u * kGuard;
  memset(buffer, 0, sizeof(*buffer));
  buffer->data_elements = data_elements;
  buffer->host_allocation = (float *)malloc(total * sizeof(float));
  if (!buffer->host_allocation)
    return 0;
  for (size_t i = 0; i < total; ++i)
    buffer->host_allocation[i] = kCanary;
  if (cudaMalloc((void **)&buffer->device_allocation,
                 total * sizeof(float)) != cudaSuccess)
    return 0;
  buffer->device_data = buffer->device_allocation + kGuard;
  return cudaMemcpy(buffer->device_allocation, buffer->host_allocation,
                    total * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static void buffer_destroy(GuardedBuffer *buffer) {
  if (buffer->device_allocation)
    (void)cudaFree(buffer->device_allocation);
  free(buffer->host_allocation);
  memset(buffer, 0, sizeof(*buffer));
}

static size_t buffer_total_elements(const GuardedBuffer *buffer) {
  return buffer->data_elements + 2u * kGuard;
}

static void buffer_reset(GuardedBuffer *buffer) {
  for (size_t i = 0; i < buffer_total_elements(buffer); ++i)
    buffer->host_allocation[i] = kCanary;
}

static int buffer_upload(GuardedBuffer *buffer) {
  return cudaMemcpy(buffer->device_allocation, buffer->host_allocation,
                    buffer_total_elements(buffer) * sizeof(float),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

static int buffer_read(GuardedBuffer *buffer) {
  return cudaMemcpy(buffer->host_allocation, buffer->device_allocation,
                    buffer_total_elements(buffer) * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

static int buffer_guards_match(const GuardedBuffer *buffer,
                               const char *label) {
  const size_t trailing = kGuard + buffer->data_elements;
  for (size_t i = 0; i < kGuard; ++i) {
    if (buffer->host_allocation[i] != kCanary ||
        buffer->host_allocation[trailing + i] != kCanary) {
      fprintf(stderr, "%s outer guard changed at %zu\n", label, i);
      return 0;
    }
  }
  return 1;
}

static int fill_source(GuardedBuffer *source) {
  buffer_reset(source);
  float *data = source->host_allocation + kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w)
          data[source_offset(n, c, h, w)] = input_value(n, c, h, w);
  return buffer_upload(source);
}

static int source_is_unchanged(const GuardedBuffer *source) {
  const float *data = source->host_allocation + kGuard;
  bool occupied[kInputCapacity] = {false};
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = source_offset(n, c, h, w);
          occupied[offset] = true;
          if (data[offset] != input_value(n, c, h, w)) {
            fprintf(stderr, "source changed at logical offset %zu\n", offset);
            return 0;
          }
        }
  for (size_t i = 0; i < kInputCapacity; ++i) {
    if (!occupied[i] && data[i] != kCanary) {
      fprintf(stderr, "source stride gap/tail changed at offset %zu\n", i);
      return 0;
    }
  }
  return buffer_guards_match(source, "source");
}

static void cpu_im2col(const GuardedBuffer *source, int convolution_mode,
                       float output[kOutputElements]) {
  const float *data = source->host_allocation + kGuard;
  for (int n = 0; n < kN; ++n)
    for (int oh = 0; oh < kOH; ++oh)
      for (int ow = 0; ow < kOW; ++ow)
        for (int c = 0; c < kC; ++c)
          for (int fh = 0; fh < kFH; ++fh)
            for (int fw = 0; fw < kFW; ++fw) {
              const int sample_fh = convolution_mode ? kFH - 1 - fh : fh;
              const int sample_fw = convolution_mode ? kFW - 1 - fw : fw;
              const int ih = oh * 2 - 1 + sample_fh * 2;
              const int iw = ow * 2 - 1 + sample_fw;
              float value = 0.0f;
              if (ih >= 0 && ih < kH && iw >= 0 && iw < kW)
                value = data[source_offset(n, c, ih, iw)];
              output[output_offset(n, oh, ow, c, fh, fw)] = value;
            }
}

static void cpu_packed_gemm(const float columns[kOutputElements],
                            float result[kN * 3 * kOH * kOW]) {
  const int output_channels = 3;
  for (int n = 0; n < kN; ++n)
    for (int k = 0; k < output_channels; ++k)
      for (int oh = 0; oh < kOH; ++oh)
        for (int ow = 0; ow < kOW; ++ow) {
          const size_t row = ((size_t)n * kOH + (size_t)oh) * kOW +
                             (size_t)ow;
          float sum = 0.0f;
          for (int c = 0; c < kC; ++c)
            for (int fh = 0; fh < kFH; ++fh)
              for (int fw = 0; fw < kFW; ++fw) {
                const int column = (c * kFH + fh) * kFW + fw;
                sum += columns[row * kColumns + (size_t)column] *
                       filter_value(k, c, fh, fw);
              }
          result[((size_t)n * output_channels + (size_t)k) * kOH * kOW +
                 (size_t)oh * kOW + (size_t)ow] = sum;
        }
}

static void cpu_direct_convolution(
    const GuardedBuffer *source, int convolution_mode,
    float result[kN * 3 * kOH * kOW]) {
  const float *data = source->host_allocation + kGuard;
  const int output_channels = 3;
  for (int n = 0; n < kN; ++n)
    for (int k = 0; k < output_channels; ++k)
      for (int oh = 0; oh < kOH; ++oh)
        for (int ow = 0; ow < kOW; ++ow) {
          float sum = 0.0f;
          for (int c = 0; c < kC; ++c)
            for (int fh = 0; fh < kFH; ++fh)
              for (int fw = 0; fw < kFW; ++fw) {
                const int sample_fh = convolution_mode ? kFH - 1 - fh : fh;
                const int sample_fw = convolution_mode ? kFW - 1 - fw : fw;
                const int ih = oh * 2 - 1 + sample_fh * 2;
                const int iw = ow * 2 - 1 + sample_fw;
                if (ih >= 0 && ih < kH && iw >= 0 && iw < kW)
                  sum += data[source_offset(n, c, ih, iw)] *
                         filter_value(k, c, fh, fw);
              }
          result[((size_t)n * output_channels + (size_t)k) * kOH * kOW +
                 (size_t)oh * kOW + (size_t)ow] = sum;
        }
}

static int check_columns(const GuardedBuffer *columns,
                         const float reference[kOutputElements]) {
  const float *actual = columns->host_allocation + kGuard;
  for (size_t i = 0; i < kOutputElements; ++i) {
    if (actual[i] != reference[i]) {
      fprintf(stderr,
              "im2col differs at packed element %zu: expected %.9g got %.9g\n",
              i, (double)reference[i], (double)actual[i]);
      return 0;
    }
  }
  for (size_t i = kOutputElements; i < columns->data_elements; ++i) {
    if (actual[i] != kCanary) {
      fprintf(stderr, "output tail canary changed at %zu\n", i);
      return 0;
    }
  }
  return buffer_guards_match(columns, "column buffer");
}

static int check_gemm_against_direct(const GuardedBuffer *source,
                                     const GuardedBuffer *columns,
                                     int convolution_mode) {
  float packed_gemm[kN * 3 * kOH * kOW];
  float direct[kN * 3 * kOH * kOW];
  cpu_packed_gemm(columns->host_allocation + kGuard, packed_gemm);
  cpu_direct_convolution(source, convolution_mode, direct);
  for (size_t i = 0; i < sizeof(direct) / sizeof(direct[0]); ++i) {
    if (fabsf(packed_gemm[i] - direct[i]) > 2.0e-5f) {
      fprintf(stderr,
              "packed OIHW GEMM/direct convolution differ at %zu: "
              "%.9g vs %.9g\n",
              i, (double)packed_gemm[i], (double)direct[i]);
      return 0;
    }
  }
  return 1;
}

static int check_all_canary(const GuardedBuffer *buffer, const char *label) {
  for (size_t i = 0; i < buffer_total_elements(buffer); ++i) {
    if (buffer->host_allocation[i] != kCanary) {
      fprintf(stderr, "%s unexpectedly changed element %zu\n", label, i);
      return 0;
    }
  }
  return 1;
}

static const uint16_t kCanary16 = UINT16_C(0x7bcd);

static int buffer16_create(GuardedBuffer16 *buffer, size_t data_elements) {
  const size_t total = data_elements + 2u * kGuard;
  memset(buffer, 0, sizeof(*buffer));
  buffer->data_elements = data_elements;
  buffer->host_allocation = (uint16_t *)malloc(total * sizeof(uint16_t));
  if (!buffer->host_allocation)
    return 0;
  for (size_t i = 0; i < total; ++i)
    buffer->host_allocation[i] = kCanary16;
  if (cudaMalloc((void **)&buffer->device_allocation,
                 total * sizeof(uint16_t)) != cudaSuccess)
    return 0;
  buffer->device_data = buffer->device_allocation + kGuard;
  return cudaMemcpy(buffer->device_allocation, buffer->host_allocation,
                    total * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static void buffer16_destroy(GuardedBuffer16 *buffer) {
  if (buffer->device_allocation)
    (void)cudaFree(buffer->device_allocation);
  free(buffer->host_allocation);
  memset(buffer, 0, sizeof(*buffer));
}

static size_t buffer16_total_elements(const GuardedBuffer16 *buffer) {
  return buffer->data_elements + 2u * kGuard;
}

static void buffer16_reset(GuardedBuffer16 *buffer) {
  for (size_t i = 0; i < buffer16_total_elements(buffer); ++i)
    buffer->host_allocation[i] = kCanary16;
}

static int buffer16_upload(const GuardedBuffer16 *buffer) {
  return cudaMemcpy(buffer->device_allocation, buffer->host_allocation,
                    buffer16_total_elements(buffer) * sizeof(uint16_t),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

static int buffer16_read(GuardedBuffer16 *buffer) {
  return cudaMemcpy(buffer->host_allocation, buffer->device_allocation,
                    buffer16_total_elements(buffer) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

static int buffer16_guards_match(const GuardedBuffer16 *buffer,
                                 const char *label) {
  const size_t trailing = kGuard + buffer->data_elements;
  for (size_t i = 0; i < kGuard; ++i) {
    if (buffer->host_allocation[i] != kCanary16 ||
        buffer->host_allocation[trailing + i] != kCanary16) {
      fprintf(stderr, "%s outer guard changed at %zu\n", label, i);
      return 0;
    }
  }
  return 1;
}

static int fill_source16(GuardedBuffer16 *source, cudnnDataType_t type) {
  buffer16_reset(source);
  uint16_t *data = source->host_allocation + kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w)
          data[source_offset(n, c, h, w)] =
              cudnn_test_encode16(type, input_value(n, c, h, w));
  return buffer16_upload(source);
}

static int source16_is_unchanged(const GuardedBuffer16 *source,
                                 cudnnDataType_t type) {
  const uint16_t *data = source->host_allocation + kGuard;
  bool occupied[kInputCapacity] = {false};
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = source_offset(n, c, h, w);
          occupied[offset] = true;
          const uint16_t expected =
              cudnn_test_encode16(type, input_value(n, c, h, w));
          if (data[offset] != expected) {
            fprintf(stderr, "typed source changed at logical offset %zu\n",
                    offset);
            return 0;
          }
        }
  for (size_t i = 0; i < kInputCapacity; ++i) {
    if (!occupied[i] && data[i] != kCanary16) {
      fprintf(stderr, "typed source stride gap/tail changed at offset %zu\n",
              i);
      return 0;
    }
  }
  return buffer16_guards_match(source, "typed source");
}

static void cpu_im2col16(const GuardedBuffer16 *source, cudnnDataType_t type,
                         int convolution_mode,
                         float output[kOutputElements]) {
  const uint16_t *data = source->host_allocation + kGuard;
  for (int n = 0; n < kN; ++n)
    for (int oh = 0; oh < kOH; ++oh)
      for (int ow = 0; ow < kOW; ++ow)
        for (int c = 0; c < kC; ++c)
          for (int fh = 0; fh < kFH; ++fh)
            for (int fw = 0; fw < kFW; ++fw) {
              const int sample_fh = convolution_mode ? kFH - 1 - fh : fh;
              const int sample_fw = convolution_mode ? kFW - 1 - fw : fw;
              const int ih = oh * 2 - 1 + sample_fh * 2;
              const int iw = ow * 2 - 1 + sample_fw;
              float value = 0.0f;
              if (ih >= 0 && ih < kH && iw >= 0 && iw < kW) {
                value = cudnn_test_decode16(
                    type, data[source_offset(n, c, ih, iw)]);
              }
              output[output_offset(n, oh, ow, c, fh, fw)] = value;
            }
}

static int check_columns16(const GuardedBuffer16 *columns,
                           const float reference[kOutputElements],
                           cudnnDataType_t type) {
  const float tolerance = type == CUDNN_DATA_HALF ? 0.001f : 0.02f;
  const uint16_t *actual = columns->host_allocation + kGuard;
  for (size_t i = 0; i < kOutputElements; ++i) {
    const float value = cudnn_test_decode16(type, actual[i]);
    if (fabsf(value - reference[i]) > tolerance) {
      fprintf(stderr,
              "typed im2col differs at packed element %zu: expected %.9g "
              "got %.9g\n",
              i, (double)reference[i], (double)value);
      return 0;
    }
  }
  for (size_t i = kOutputElements; i < columns->data_elements; ++i) {
    if (actual[i] != kCanary16) {
      fprintf(stderr, "typed output tail canary changed at %zu\n", i);
      return 0;
    }
  }
  return buffer16_guards_match(columns, "typed column buffer");
}

static int run_im2col_storage_case(cudnnHandle_t handle, cudaStream_t stream,
                                   cudnnDataType_t type) {
  cudnnTensorDescriptor_t x_desc = NULL;
  cudnnFilterDescriptor_t w_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  cudaGraph_t graph = NULL;
  cudaGraphExec_t graph_exec = NULL;
  GuardedBuffer16 source = {0};
  GuardedBuffer16 columns = {0};
  float reference[kOutputElements];
  int passed = 0;
  const char *name = type == CUDNN_DATA_HALF ? "FP16" : "BF16";

  CHECK_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&w_desc));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, 4, kDimensions,
                                         kStrides));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(w_desc, type, CUDNN_TENSOR_NCHW, 3,
                                         kC, kFH, kFW));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
      conv_desc, 1, 1, 2, 2, 2, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv_desc, 1));
  CHECK(buffer16_create(&source, kInputCapacity), "allocate typed source");
  CHECK(buffer16_create(&columns, kOutputElements + kOutputTail),
        "allocate typed im2col output");
  CHECK(fill_source16(&source, type), "upload typed source with stride gaps");

  const cudnnConvolutionMode_t modes[2] = {
      CUDNN_CROSS_CORRELATION, CUDNN_CONVOLUTION};
  const char *mode_names[2] = {"cross-correlation", "convolution"};
  for (size_t mode_index = 0; mode_index < 2; ++mode_index) {
    const int convolution_mode = modes[mode_index] == CUDNN_CONVOLUTION;
    CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
        conv_desc, 1, 1, 2, 2, 2, 1, modes[mode_index], CUDNN_DATA_FLOAT));
    buffer16_reset(&columns);
    CHECK(buffer16_upload(&columns), "upload typed output canaries");
    CHECK_CUDNN(cudnnIm2Col(handle, x_desc, source.device_data, w_desc,
                            conv_desc, columns.device_data));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK(buffer16_read(&source), "read typed source after im2col");
    CHECK(buffer16_read(&columns), "read typed im2col output");
    cpu_im2col16(&source, type, convolution_mode, reference);
    CHECK(check_columns16(&columns, reference, type),
          "typed packed im2col CPU reference");
    CHECK(source16_is_unchanged(&source, type),
          "typed source and stride gaps preserved");
    fprintf(stdout, "PASS: rank-4 NCHW %s %s im2col\n", name,
            mode_names[mode_index]);
  }

  buffer16_reset(&columns);
  CHECK(buffer16_upload(&columns), "upload typed canaries before graph capture");
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CHECK_CUDNN(cudnnIm2Col(handle, x_desc, source.device_data, w_desc,
                          conv_desc, columns.device_data));
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  CHECK(buffer16_read(&columns), "read typed output after capture");
  CHECK(buffer16_guards_match(&columns, "typed capture output"),
        "typed capture leaves guards intact");
  for (size_t i = 0; i < columns.data_elements + 2u * kGuard; ++i)
    CHECK(columns.host_allocation[i] == kCanary16,
          "typed capture defers writing");
  CHECK_CUDA(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
  CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK(buffer16_read(&columns), "read typed output after graph replay");
  cpu_im2col16(&source, type, true, reference);
  CHECK(check_columns16(&columns, reference, type),
        "typed graph replay matches CPU im2col");
  fprintf(stdout, "PASS: cudnnIm2Col %s CUDA Graph capture and replay\n", name);
  passed = 1;

cleanup:
  if (stream)
    (void)cudaStreamSynchronize(stream);
  if (graph_exec)
    (void)cudaGraphExecDestroy(graph_exec);
  if (graph)
    (void)cudaGraphDestroy(graph);
  if (conv_desc)
    (void)cudnnDestroyConvolutionDescriptor(conv_desc);
  if (w_desc)
    (void)cudnnDestroyFilterDescriptor(w_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  buffer16_destroy(&columns);
  buffer16_destroy(&source);
  if (passed)
    fprintf(stdout, "PASS: cudnnIm2Col %s storage regression\n", name);
  return passed;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL;
  cudaGraph_t graph = NULL;
  cudaGraphExec_t graph_exec = NULL;
  cudnnTensorDescriptor_t x_desc = NULL;
  cudnnFilterDescriptor_t w_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  GuardedBuffer source = {0};
  GuardedBuffer columns = {0};
  float reference[kOutputElements];
  int output_n = 0, output_k = 0, output_h = 0, output_w = 0;
  int passed = 0;

  CHECK(kIm2ColABI != NULL, "cudnnIm2Col exported ABI binding");
  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&w_desc));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(x_desc, CUDNN_DATA_FLOAT, 4,
                                         kDimensions, kStrides));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(w_desc, CUDNN_DATA_FLOAT,
                                         CUDNN_TENSOR_NCHW, 3, kC, kFH,
                                         kFW));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
      conv_desc, 1, 1, 2, 2, 2, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv_desc, 1));
  CHECK_CUDNN(cudnnGetConvolution2dForwardOutputDim(
      conv_desc, x_desc, w_desc, &output_n, &output_k, &output_h, &output_w));
  CHECK(output_n == kN && output_k == 3 && output_h == kOH &&
            output_w == kOW,
        "fixture has the expected rectangular output dimensions");

  CHECK(buffer_create(&source, kInputCapacity), "allocate guarded source");
  CHECK(buffer_create(&columns, kOutputElements + kOutputTail),
        "allocate guarded im2col output");
  CHECK(fill_source(&source), "upload source with stride gaps");

  const cudnnConvolutionMode_t modes[2] = {
      CUDNN_CROSS_CORRELATION, CUDNN_CONVOLUTION};
  const char *mode_names[2] = {"cross-correlation", "convolution"};
  for (size_t mode_index = 0; mode_index < 2; ++mode_index) {
    const int convolution_mode = modes[mode_index] == CUDNN_CONVOLUTION;
    CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
        conv_desc, 1, 1, 2, 2, 2, 1, modes[mode_index], CUDNN_DATA_FLOAT));
    buffer_reset(&columns);
    CHECK(buffer_upload(&columns), "upload output canaries");
    CHECK_CUDNN(cudnnIm2Col(handle, x_desc, source.device_data, w_desc,
                            conv_desc, columns.device_data));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK(buffer_read(&source), "read source after im2col");
    CHECK(buffer_read(&columns), "read im2col output");
    cpu_im2col(&source, convolution_mode, reference);
    CHECK(check_columns(&columns, reference), "packed im2col CPU reference");
    CHECK(source_is_unchanged(&source), "source and stride gaps preserved");
    CHECK(check_gemm_against_direct(&source, &columns, convolution_mode),
          "packed OIHW GEMM agrees with direct convolution");
    fprintf(stdout, "PASS: rank-4 NCHW %s im2col\n", mode_names[mode_index]);
  }

  buffer_reset(&columns);
  CHECK(buffer_upload(&columns), "upload canaries before graph capture");
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CHECK_CUDNN(cudnnIm2Col(handle, x_desc, source.device_data, w_desc,
                          conv_desc, columns.device_data));
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  CHECK(buffer_read(&columns), "read output after capture");
  CHECK(check_all_canary(&columns, "capture output"), "capture defers writing");
  CHECK_CUDA(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
  CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK(buffer_read(&columns), "read output after graph replay");
  CHECK(check_columns(&columns, reference), "graph replay matches CPU im2col");
  puts("PASS: cudnnIm2Col CUDA Graph capture and replay");

  CHECK(run_im2col_storage_case(handle, stream, CUDNN_DATA_HALF),
        "FP16 im2col storage regression");
  CHECK(run_im2col_storage_case(handle, stream, CUDNN_DATA_BFLOAT16),
        "BF16 im2col storage regression");

  /* Officially unsupported groups must fail before touching col_buffer. */
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv_desc, 2));
  buffer_reset(&columns);
  CHECK(buffer_upload(&columns), "upload canaries before unsupported group");
  cudnnStatus_t rejected = cudnnIm2Col(handle, x_desc, source.device_data,
                                       w_desc, conv_desc, columns.device_data);
  CHECK(rejected == CUDNN_STATUS_NOT_SUPPORTED,
        "groupCount > 1 returns NOT_SUPPORTED");
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK(buffer_read(&source), "read source after unsupported group");
  CHECK(buffer_read(&columns), "read rejected output");
  CHECK(check_all_canary(&columns, "group-rejected output"),
        "unsupported group leaves output untouched");
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv_desc, 1));

  /* Pointer validation rejects misalignment and overlap before launching. */
  buffer_reset(&columns);
  CHECK(buffer_upload(&columns), "upload canaries before misaligned output");
  rejected = cudnnIm2Col(handle, x_desc, source.device_data, w_desc, conv_desc,
                         (uint8_t *)columns.device_data + 1u);
  CHECK(rejected == CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER,
        "misaligned output is rejected");
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK(buffer_read(&source), "read source after misaligned output");
  CHECK(buffer_read(&columns), "read misalignment-rejected output");
  CHECK(check_all_canary(&columns, "misaligned output"),
        "misaligned output remains untouched");

  float *short_output = columns.device_allocation +
      buffer_total_elements(&columns) - kOutputElements + 1u;
  rejected = cudnnIm2Col(handle, x_desc, source.device_data, w_desc, conv_desc,
                         short_output);
  CHECK(rejected == CUDNN_STATUS_BAD_PARAM, "undersized device span is rejected");
  CHECK(buffer_read(&columns), "read output after rejected device span");
  CHECK(check_all_canary(&columns, "undersized output"),
        "undersized output remains untouched");

  rejected = cudnnIm2Col(handle, x_desc, source.device_data, w_desc, conv_desc,
                         source.device_data);
  CHECK(rejected == CUDNN_STATUS_BAD_PARAM, "overlapping output is rejected");
  CHECK(buffer_read(&source), "read source after overlap rejection");
  CHECK(source_is_unchanged(&source), "overlap rejection leaves source intact");

  passed = 1;

cleanup:
  if (stream)
    (void)cudaStreamSynchronize(stream);
  if (graph_exec)
    (void)cudaGraphExecDestroy(graph_exec);
  if (graph)
    (void)cudaGraphDestroy(graph);
  if (conv_desc)
    (void)cudnnDestroyConvolutionDescriptor(conv_desc);
  if (w_desc)
    (void)cudnnDestroyFilterDescriptor(w_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (handle)
    (void)cudnnDestroy(handle);
  if (stream)
    (void)cudaStreamDestroy(stream);
  buffer_destroy(&columns);
  buffer_destroy(&source);
  if (passed) {
    puts("PASS: cudnnIm2Col FP32 rank-4 GPU regression");
    return 0;
  }
  return 1;
}
