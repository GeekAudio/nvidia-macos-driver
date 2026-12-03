#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "kernels/cudnn/dropout_f32_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CUDNN_STATUS_SUCCESS == 0, "cuDNN status ABI");
_Static_assert(CUDNN_STATUS_INVALID_VALUE == 2001, "cuDNN status ABI");

enum {
  kN = 4,
  kC = 3,
  kH = 7,
  kW = 9,
  kElements = kN * kC * kH * kW,
  kGuardFloats = 8,
  kReserveGuardBytes = 16,
  kStateGuardBytes = 8
};

static const int kDimensions[4] = {kN, kC, kH, kW};
static const int kXStrides[4] = {256, 80, 10, 1};
static const int kYStrides[4] = {320, 96, 12, 1};
static const float kGuardValue = -991.25f;
static const uint8_t kByteGuard = 0xa7;

typedef struct GuardedTensor {
  float *device_storage;
  float *device_data;
  float *host_storage;
  size_t span_elements;
} GuardedTensor;

typedef struct GuardedBytes {
  uint8_t *device_storage;
  uint8_t *device_data;
  uint8_t *host_storage;
  size_t size;
  size_t guard_bytes;
} GuardedBytes;

static int check_cuda(cudaError_t result, const char *operation) {
  if (result == cudaSuccess)
    return 1;
  fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(result));
  return 0;
}

static int check_cudnn(cudnnStatus_t result, const char *operation) {
  if (result == CUDNN_STATUS_SUCCESS)
    return 1;
  fprintf(stderr, "%s failed: %d (%s)\n", operation, (int)result,
          cudnnGetErrorString(result));
  return 0;
}

static size_t tensor_span_elements(const int dimensions[4],
                                   const int strides[4]) {
  size_t last = 0;
  for (size_t axis = 0; axis < 4; ++axis)
    last += (size_t)(dimensions[axis] - 1) * (size_t)strides[axis];
  return last + 1;
}

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] +
         (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] + (size_t)w * (size_t)strides[3];
}

static int guarded_tensor_create(GuardedTensor *tensor, size_t span_elements) {
  memset(tensor, 0, sizeof(*tensor));
  tensor->span_elements = span_elements;
  const size_t total = span_elements + 2u * kGuardFloats;
  tensor->host_storage = (float *)malloc(total * sizeof(float));
  if (!tensor->host_storage)
    return 0;
  for (size_t index = 0; index < total; ++index)
    tensor->host_storage[index] = kGuardValue;
  if (!check_cuda(cudaMalloc((void **)&tensor->device_storage,
                             total * sizeof(float)),
                  "cudaMalloc tensor"))
    return 0;
  tensor->device_data = tensor->device_storage + kGuardFloats;
  return check_cuda(cudaMemcpy(tensor->device_storage, tensor->host_storage,
                               total * sizeof(float), cudaMemcpyHostToDevice),
                    "cudaMemcpy tensor upload");
}

static int guarded_tensor_upload(GuardedTensor *tensor) {
  const size_t total = tensor->span_elements + 2u * kGuardFloats;
  return check_cuda(cudaMemcpy(tensor->device_storage, tensor->host_storage,
                               total * sizeof(float), cudaMemcpyHostToDevice),
                    "cudaMemcpy tensor upload");
}

static int guarded_tensor_read(GuardedTensor *tensor) {
  const size_t total = tensor->span_elements + 2u * kGuardFloats;
  return check_cuda(cudaMemcpy(tensor->host_storage, tensor->device_storage,
                               total * sizeof(float), cudaMemcpyDeviceToHost),
                    "cudaMemcpy tensor read");
}

static void guarded_tensor_destroy(GuardedTensor *tensor) {
  if (tensor->device_storage)
    (void)cudaFree(tensor->device_storage);
  free(tensor->host_storage);
  memset(tensor, 0, sizeof(*tensor));
}

static int guarded_bytes_create(GuardedBytes *buffer, size_t size,
                                size_t guard_bytes) {
  memset(buffer, 0, sizeof(*buffer));
  buffer->size = size;
  buffer->guard_bytes = guard_bytes;
  const size_t total = size + 2u * guard_bytes;
  buffer->host_storage = (uint8_t *)malloc(total);
  if (!buffer->host_storage)
    return 0;
  memset(buffer->host_storage, kByteGuard, total);
  if (!check_cuda(cudaMalloc((void **)&buffer->device_storage, total),
                  "cudaMalloc byte buffer"))
    return 0;
  buffer->device_data = buffer->device_storage + guard_bytes;
  return check_cuda(cudaMemcpy(buffer->device_storage, buffer->host_storage,
                               total, cudaMemcpyHostToDevice),
                    "cudaMemcpy byte buffer upload");
}

static int guarded_bytes_read(GuardedBytes *buffer) {
  const size_t total = buffer->size + 2u * buffer->guard_bytes;
  return check_cuda(cudaMemcpy(buffer->host_storage, buffer->device_storage,
                               total, cudaMemcpyDeviceToHost),
                    "cudaMemcpy byte buffer read");
}

static void guarded_bytes_destroy(GuardedBytes *buffer) {
  if (buffer->device_storage)
    (void)cudaFree(buffer->device_storage);
  free(buffer->host_storage);
  memset(buffer, 0, sizeof(*buffer));
}

static int make_tensor(cudnnTensorDescriptor_t *descriptor,
                       const int strides[4]) {
  if (!check_cudnn(cudnnCreateTensorDescriptor(descriptor),
                   "cudnnCreateTensorDescriptor"))
    return 0;
  return check_cudnn(cudnnSetTensorNdDescriptor(
                         *descriptor, CUDNN_DATA_FLOAT, 4, kDimensions, strides),
                     "cudnnSetTensorNdDescriptor");
}

static int tensor_guards_unchanged(const GuardedTensor *tensor,
                                   const char *name) {
  for (size_t index = 0; index < kGuardFloats; ++index) {
    if (tensor->host_storage[index] != kGuardValue ||
        tensor->host_storage[kGuardFloats + tensor->span_elements + index] !=
            kGuardValue) {
      fprintf(stderr, "%s outer guard changed at %zu\n", name, index);
      return 0;
    }
  }
  return 1;
}

static int reserve_guards_unchanged(const GuardedBytes *buffer,
                                    const char *name) {
  const size_t total = buffer->size + 2u * buffer->guard_bytes;
  for (size_t index = 0; index < buffer->guard_bytes; ++index) {
    if (buffer->host_storage[index] != kByteGuard ||
        buffer->host_storage[buffer->guard_bytes + buffer->size + index] !=
            kByteGuard) {
      fprintf(stderr, "%s guard changed at %zu (total %zu)\n", name, index,
              total);
      return 0;
    }
  }
  return 1;
}

static int tensor_untouched(const GuardedTensor *tensor, const char *name) {
  const size_t total = tensor->span_elements + 2u * kGuardFloats;
  for (size_t index = 0; index < total; ++index) {
    if (tensor->host_storage[index] != kGuardValue) {
      fprintf(stderr, "%s changed before accepted forward at %zu\n", name,
              index);
      return 0;
    }
  }
  return 1;
}

static int active_bytes_unchanged(const GuardedBytes *buffer, uint8_t value,
                                  const char *name) {
  for (size_t index = 0; index < buffer->size; ++index) {
    if (buffer->host_storage[buffer->guard_bytes + index] != value) {
      fprintf(stderr, "%s changed before accepted forward at %zu\n", name,
              index);
      return 0;
    }
  }
  return reserve_guards_unchanged(buffer, name);
}

static int logical_output_matches(const GuardedTensor *input,
                                  const GuardedTensor *output,
                                  const int input_strides[4],
                                  const int output_strides[4],
                                  const uint8_t *mask, float scale,
                                  const char *name) {
  const float *x = input->host_storage + kGuardFloats;
  const float *y = output->host_storage + kGuardFloats;
  uint8_t *visited = (uint8_t *)calloc(output->span_elements, sizeof(uint8_t));
  if (!visited) {
    fprintf(stderr, "%s could not allocate padding mask\n", name);
    return 0;
  }
  size_t linear = 0;
  size_t dropped = 0;
  for (int n = 0; n < kN; ++n) {
    for (int c = 0; c < kC; ++c) {
      for (int h = 0; h < kH; ++h) {
        for (int w = 0; w < kW; ++w, ++linear) {
          const size_t x_offset = offset4(input_strides, n, c, h, w);
          const size_t y_offset = offset4(output_strides, n, c, h, w);
          visited[y_offset] = 1u;
          const int keep = mask[linear] != 0;
          dropped += !keep;
          const float expected = keep ? x[x_offset] * scale : 0.0f;
          if (fabsf(y[y_offset] - expected) > 1.0e-6f) {
            fprintf(stderr, "%s value mismatch at %zu: %.9g != %.9g\n", name,
                    linear, y[y_offset], expected);
            free(visited);
            return 0;
          }
        }
      }
    }
  }
  if (dropped > kElements / 2 || dropped < kElements / 7) {
    fprintf(stderr, "%s dropout count out of range: %zu / %d\n", name,
            dropped, kElements);
    free(visited);
    return 0;
  }
  for (size_t index = 0; index < output->span_elements; ++index) {
    if (!visited[index] && y[index] != kGuardValue) {
      fprintf(stderr, "%s tensor padding changed at physical element %zu\n",
              name, index);
      free(visited);
      return 0;
    }
  }
  free(visited);
  return tensor_guards_unchanged(output, name);
}

static int backward_matches(const GuardedTensor *dy, const GuardedTensor *dx,
                            const int strides[4], const uint8_t *mask,
                            float scale) {
  const float *input = dy->host_storage + kGuardFloats;
  const float *output = dx->host_storage + kGuardFloats;
  size_t linear = 0;
  for (int n = 0; n < kN; ++n) {
    for (int c = 0; c < kC; ++c) {
      for (int h = 0; h < kH; ++h) {
        for (int w = 0; w < kW; ++w, ++linear) {
          const size_t offset = offset4(strides, n, c, h, w);
          const float expected = mask[linear] ? input[offset] * scale : 0.0f;
          if (fabsf(output[offset] - expected) > 1.0e-6f) {
            fprintf(stderr, "backward mismatch at %zu: %.9g != %.9g\n", linear,
                    output[offset], expected);
            return 0;
          }
        }
      }
    }
  }
  return tensor_guards_unchanged(dx, "dx");
}

static int run_dropout_suite(void) {
  int passed = 0;
  cudnnHandle_t handle = NULL;
  cudnnDropoutDescriptor_t descriptor = NULL;
  cudnnDropoutDescriptor_t restored_descriptor = NULL;
  cudnnDropoutDescriptor_t no_state_descriptor = NULL;
  cudnnTensorDescriptor_t x_desc = NULL;
  cudnnTensorDescriptor_t y_desc = NULL;
  cudaStream_t stream_a = NULL;
  cudaStream_t stream_b = NULL;
  GuardedTensor x = {0}, y_first = {0}, y_second = {0}, y_restored = {0};
  GuardedTensor dy = {0}, dx = {0};
  GuardedBytes states_a = {0}, states_b = {0};
  GuardedBytes reserve_first = {0}, reserve_second = {0};
  GuardedBytes reserve_restored = {0};

  const size_t x_span = tensor_span_elements(kDimensions, kXStrides);
  const size_t y_span = tensor_span_elements(kDimensions, kYStrides);
  const size_t reserve_size =
      NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES + (size_t)kElements;
  const uint64_t seed = UINT64_C(0x1020304050607080);
  const float dropout = 0.35f;

  if (!check_cuda(cudaSetDevice(0), "cudaSetDevice") ||
      !check_cuda(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking),
                  "cudaStreamCreate stream A") ||
      !check_cuda(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking),
                  "cudaStreamCreate stream B") ||
      !check_cudnn(cudnnCreate(&handle), "cudnnCreate") ||
      !check_cudnn(cudnnCreateDropoutDescriptor(&descriptor),
                   "cudnnCreateDropoutDescriptor") ||
      !check_cudnn(cudnnCreateDropoutDescriptor(&restored_descriptor),
                   "cudnnCreateDropoutDescriptor restored") ||
      !check_cudnn(cudnnCreateDropoutDescriptor(&no_state_descriptor),
                   "cudnnCreateDropoutDescriptor no-state") ||
      !make_tensor(&x_desc, kXStrides) || !make_tensor(&y_desc, kYStrides) ||
      !guarded_tensor_create(&x, x_span) ||
      !guarded_tensor_create(&y_first, y_span) ||
      !guarded_tensor_create(&y_second, y_span) ||
      !guarded_tensor_create(&y_restored, y_span) ||
      !guarded_tensor_create(&dy, y_span) || !guarded_tensor_create(&dx, y_span) ||
      !guarded_bytes_create(&states_a, NVK_CUDNN_DROPOUT_STATE_BYTES,
                            kStateGuardBytes) ||
      !guarded_bytes_create(&states_b, NVK_CUDNN_DROPOUT_STATE_BYTES,
                            kStateGuardBytes) ||
      !guarded_bytes_create(&reserve_first, reserve_size, kReserveGuardBytes) ||
      !guarded_bytes_create(&reserve_second, reserve_size, kReserveGuardBytes) ||
      !guarded_bytes_create(&reserve_restored, reserve_size,
                            kReserveGuardBytes))
    goto cleanup;

  for (int n = 0; n < kN; ++n) {
    for (int c = 0; c < kC; ++c) {
      for (int h = 0; h < kH; ++h) {
        for (int w = 0; w < kW; ++w) {
          const size_t xi = offset4(kXStrides, n, c, h, w);
          const size_t yi = offset4(kYStrides, n, c, h, w);
          x.host_storage[kGuardFloats + xi] =
              0.125f * (float)(1 + n * 53 + c * 17 + h * 5 + w);
          dy.host_storage[kGuardFloats + yi] =
              -0.25f * (float)(1 + n * 31 + c * 13 + h * 3 + w);
        }
      }
    }
  }
  if (!guarded_tensor_upload(&x) || !guarded_tensor_upload(&dy))
    goto cleanup;

  size_t queried_states = 0;
  size_t queried_reserve = 0;
  if (!check_cudnn(cudnnDropoutGetStatesSize(handle, &queried_states),
                   "cudnnDropoutGetStatesSize") ||
      !check_cudnn(cudnnDropoutGetReserveSpaceSize(x_desc, &queried_reserve),
                   "cudnnDropoutGetReserveSpaceSize") ||
      queried_states != NVK_CUDNN_DROPOUT_STATE_BYTES ||
      queried_reserve != reserve_size) {
    fprintf(stderr, "dropout size query mismatch: states=%zu reserve=%zu\n",
            queried_states, queried_reserve);
    goto cleanup;
  }
  if (cudnnSetDropoutDescriptor(descriptor, handle, 1.0f, states_a.device_data,
                                states_a.size, seed) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetDropoutDescriptor(descriptor, handle, dropout, states_a.device_data,
                                NVK_CUDNN_DROPOUT_STATE_BYTES - 1u, seed) !=
          CUDNN_STATUS_INVALID_VALUE) {
    fprintf(stderr, "dropout invalid probability/state size was accepted\n");
    goto cleanup;
  }
  if (!check_cudnn(cudnnSetDropoutDescriptor(descriptor, handle, dropout,
                                             states_a.device_data,
                                             states_a.size, seed),
                   "cudnnSetDropoutDescriptor") ||
      !check_cudnn(cudnnSetStream(handle, stream_a), "cudnnSetStream A") ||
      cudnnDropoutForward(handle, descriptor, x_desc, x.device_data, y_desc,
                          y_first.device_data, reserve_first.device_data,
                          reserve_size - 1u) != CUDNN_STATUS_BAD_PARAM ||
      !check_cuda(cudaStreamBeginCapture(stream_a,
                                         cudaStreamCaptureModeThreadLocal),
                  "cudaStreamBeginCapture dropout"))
    goto cleanup;

  if (cudnnDropoutForward(handle, descriptor, x_desc, x.device_data, y_desc,
                          y_first.device_data, reserve_first.device_data,
                          reserve_size) != CUDNN_STATUS_NOT_SUPPORTED) {
    fprintf(stderr, "dropout forward was accepted during graph capture\n");
    goto cleanup;
  }
  enum cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  cudaGraph_t capture_graph = NULL;
  size_t capture_node_count = SIZE_MAX;
  if (!check_cuda(cudaStreamIsCapturing(stream_a, &capture_status),
                  "cudaStreamIsCapturing dropout") ||
      capture_status != cudaStreamCaptureStatusActive ||
      !check_cuda(cudaStreamEndCapture(stream_a, &capture_graph),
                  "cudaStreamEndCapture dropout") ||
      !capture_graph ||
      !check_cuda(cudaGraphGetNodes(capture_graph, NULL, &capture_node_count),
                  "cudaGraphGetNodes dropout") ||
      capture_node_count != 0) {
    fprintf(stderr, "dropout capture rejection changed output/reserve data\n");
    if (capture_graph)
      (void)cudaGraphDestroy(capture_graph);
    goto cleanup;
  }
  if (!check_cuda(cudaGraphDestroy(capture_graph), "cudaGraphDestroy dropout"))
    goto cleanup;
  capture_graph = NULL;
  if (!guarded_tensor_read(&y_first) || !guarded_bytes_read(&reserve_first) ||
      !guarded_bytes_read(&states_a) ||
      !tensor_untouched(&y_first, "dropout output") ||
      !active_bytes_unchanged(&reserve_first, kByteGuard, "dropout reserve")) {
    fprintf(stderr, "dropout capture rejection changed output/reserve data\n");
    goto cleanup;
  }
  const nvk_cudnn_dropout_state *uncaptured_state =
      (const nvk_cudnn_dropout_state *)(states_a.host_storage + kStateGuardBytes);
  if (uncaptured_state->seed != seed || uncaptured_state->counter != 0 ||
      !reserve_guards_unchanged(&states_a, "uncaptured state")) {
    fprintf(stderr, "dropout capture rejection advanced RNG state\n");
    goto cleanup;
  }
  if (!check_cudnn(cudnnDropoutForward(handle, descriptor, x_desc, x.device_data,
                                       y_desc, y_first.device_data,
                                       reserve_first.device_data, reserve_size),
                   "cudnnDropoutForward first"))
    goto cleanup;

  if (!check_cuda(cudaStreamSynchronize(stream_a), "cudaStreamSynchronize A") ||
      !guarded_tensor_read(&y_first) || !guarded_bytes_read(&reserve_first) ||
      !guarded_bytes_read(&states_a))
    goto cleanup;
  const uint8_t *first_reserve = reserve_first.host_storage + kReserveGuardBytes;
  const nvk_cudnn_dropout_reserve_header *first_header =
      (const nvk_cudnn_dropout_reserve_header *)first_reserve;
  const uint8_t *first_mask =
      first_reserve + NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES;
  const nvk_cudnn_dropout_state *first_state =
      (const nvk_cudnn_dropout_state *)(states_a.host_storage + kStateGuardBytes);
  if (first_header->magic != NVK_CUDNN_DROPOUT_RESERVE_MAGIC ||
      first_header->count != kElements || first_header->version != 1u ||
      first_state->magic != NVK_CUDNN_DROPOUT_STATE_MAGIC ||
      first_state->version != NVK_CUDNN_DROPOUT_STATE_VERSION ||
      first_state->seed != seed || first_state->counter != kElements ||
      fabsf(first_header->scale - 1.0f / (1.0f - dropout)) > 1.0e-6f ||
      !logical_output_matches(&x, &y_first, kXStrides, kYStrides, first_mask,
                              1.0f / (1.0f - dropout), "forward first") ||
      !reserve_guards_unchanged(&reserve_first, "reserve first") ||
      !reserve_guards_unchanged(&states_a, "states first") ||
      !reserve_guards_unchanged(&states_b, "state snapshot"))
    goto cleanup;
  if (!check_cuda(cudaMemcpy(states_b.device_data, states_a.device_data,
                             states_a.size, cudaMemcpyDeviceToDevice),
                  "save persistent dropout state"))
    goto cleanup;

  if (!check_cudnn(cudnnSetStream(handle, stream_b), "cudnnSetStream B") ||
      !check_cudnn(cudnnDropoutForward(handle, descriptor, x_desc, x.device_data,
                                       y_desc, y_second.device_data,
                                       reserve_second.device_data, reserve_size),
                   "cudnnDropoutForward second"))
    goto cleanup;
  if (!check_cuda(cudaStreamSynchronize(stream_b), "cudaStreamSynchronize B") ||
      !guarded_tensor_read(&y_second) || !guarded_bytes_read(&reserve_second) ||
      !guarded_bytes_read(&states_a))
    goto cleanup;
  const uint8_t *second_reserve =
      reserve_second.host_storage + kReserveGuardBytes;
  const uint8_t *second_mask =
      second_reserve + NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES;
  const nvk_cudnn_dropout_state *second_state =
      (const nvk_cudnn_dropout_state *)(states_a.host_storage + kStateGuardBytes);
  if (!logical_output_matches(&x, &y_second, kXStrides, kYStrides,
                              second_mask, 1.0f / (1.0f - dropout),
                              "forward second") ||
      second_state->counter != 2u * kElements ||
      !reserve_guards_unchanged(&reserve_second, "reserve second") ||
      !reserve_guards_unchanged(&states_a, "states second"))
    goto cleanup;
  if (memcmp(first_mask, second_mask, kElements) == 0) {
    fprintf(stderr, "forward did not advance the dropout RNG sequence\n");
    goto cleanup;
  }

  if (!check_cudnn(cudnnRestoreDropoutDescriptor(
                       restored_descriptor, handle, dropout, states_b.device_data,
                       states_b.size, seed + 123u),
                   "cudnnRestoreDropoutDescriptor"))
    goto cleanup;
  float restored_dropout = -1.0f;
  void *restored_states = NULL;
  unsigned long long restored_seed = 0;
  if (!check_cudnn(cudnnGetDropoutDescriptor(restored_descriptor, handle,
                                              &restored_dropout,
                                              &restored_states, &restored_seed),
                   "cudnnGetDropoutDescriptor") ||
      restored_dropout != dropout || restored_states != states_b.device_data ||
      restored_seed != seed) {
    fprintf(stderr, "restore did not preserve the saved seed/state\n");
    goto cleanup;
  }
  if (!check_cudnn(cudnnDropoutForward(handle, restored_descriptor, x_desc,
                                       x.device_data, y_desc,
                                       y_restored.device_data,
                                       reserve_restored.device_data,
                                       reserve_size),
                   "cudnnDropoutForward restored") ||
      !check_cuda(cudaStreamSynchronize(stream_b),
                  "cudaStreamSynchronize restored") ||
      !guarded_tensor_read(&y_restored) ||
      !guarded_bytes_read(&reserve_restored) ||
      !guarded_bytes_read(&states_b))
    goto cleanup;
  const uint8_t *restored_mask = reserve_restored.host_storage +
                                 kReserveGuardBytes +
                                 NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES;
  if (memcmp(second_mask, restored_mask, kElements) != 0 ||
      !logical_output_matches(&x, &y_restored, kXStrides, kYStrides,
                              restored_mask, 1.0f / (1.0f - dropout),
                              "forward restored") ||
      !reserve_guards_unchanged(&reserve_restored, "reserve restored") ||
      !reserve_guards_unchanged(&states_b, "restored states")) {
    fprintf(stderr, "restore did not continue the saved RNG sequence\n");
    goto cleanup;
  }
  const nvk_cudnn_dropout_state *restored_state =
      (const nvk_cudnn_dropout_state *)(states_b.host_storage +
                                        kStateGuardBytes);
  if (restored_state->seed != seed || restored_state->counter != 2u * kElements) {
    fprintf(stderr, "restored dropout state did not persist the next counter\n");
    goto cleanup;
  }

  if (!check_cudnn(cudnnDropoutBackward(handle, restored_descriptor, y_desc,
                                        dy.device_data, y_desc, dx.device_data,
                                        reserve_restored.device_data,
                                        reserve_size),
                   "cudnnDropoutBackward") ||
      !check_cuda(cudaStreamSynchronize(stream_b),
                  "cudaStreamSynchronize backward") ||
      !guarded_tensor_read(&dx) ||
      !backward_matches(&dy, &dx, kYStrides, restored_mask,
                        1.0f / (1.0f - dropout)))
    goto cleanup;

  if (!check_cudnn(cudnnSetDropoutDescriptor(descriptor, handle, 0.0f,
                                             NULL, 0, seed + 123u),
                   "cudnnSetDropoutDescriptor p=0") ||
      !check_cudnn(cudnnGetDropoutDescriptor(descriptor, handle,
                                              &restored_dropout,
                                              &restored_states, &restored_seed),
                   "cudnnGetDropoutDescriptor after NULL states") ||
      restored_dropout != 0.0f || restored_states != states_a.device_data ||
      restored_seed != seed ||
      !check_cudnn(cudnnDropoutForward(handle, descriptor, x_desc, x.device_data,
                                       y_desc, y_first.device_data,
                                       reserve_first.device_data, reserve_size),
                   "cudnnDropoutForward p=0") ||
      !check_cuda(cudaStreamSynchronize(stream_b), "cudaStreamSynchronize p=0") ||
      !guarded_tensor_read(&y_first) || !guarded_bytes_read(&reserve_first))
    goto cleanup;
  const uint8_t *zero_reserve = reserve_first.host_storage + kReserveGuardBytes;
  const nvk_cudnn_dropout_reserve_header *zero_header =
      (const nvk_cudnn_dropout_reserve_header *)zero_reserve;
  const uint8_t *zero_mask =
      zero_reserve + NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES;
  const float *x_values = x.host_storage + kGuardFloats;
  const float *y_values = y_first.host_storage + kGuardFloats;
  for (int n = 0; n < kN; ++n) {
    for (int c = 0; c < kC; ++c) {
      for (int h = 0; h < kH; ++h) {
        for (int w = 0; w < kW; ++w) {
          if (zero_mask[(size_t)(((n * kC + c) * kH + h) * kW + w)] != 1u ||
              y_values[offset4(kYStrides, n, c, h, w)] !=
                  x_values[offset4(kXStrides, n, c, h, w)]) {
            fprintf(stderr, "p=0 dropout changed data or mask\n");
            goto cleanup;
          }
        }
      }
    }
  }
  if (zero_header->scale != 1.0f ||
      !tensor_guards_unchanged(&y_first, "forward p=0") ||
      !reserve_guards_unchanged(&reserve_first, "reserve p=0"))
    goto cleanup;
  if (!guarded_bytes_read(&states_a))
    goto cleanup;
  const nvk_cudnn_dropout_state *zero_state =
      (const nvk_cudnn_dropout_state *)(states_a.host_storage + kStateGuardBytes);
  if (zero_state->seed != seed || zero_state->counter != 3u * kElements ||
      !reserve_guards_unchanged(&states_a, "states after NULL update")) {
    fprintf(stderr, "NULL-state update replaced or reset RNG state\n");
    goto cleanup;
  }

  if (!check_cudnn(cudnnSetDropoutDescriptor(no_state_descriptor, handle,
                                             dropout, NULL, 0, seed),
                   "cudnnSetDropoutDescriptor without states") ||
      !check_cudnn(cudnnGetDropoutDescriptor(no_state_descriptor, handle,
                                              &restored_dropout,
                                              &restored_states, &restored_seed),
                   "cudnnGetDropoutDescriptor without states") ||
      restored_states != NULL || restored_dropout != dropout ||
      cudnnDropoutForward(handle, no_state_descriptor, x_desc, x.device_data, y_desc,
                          y_first.device_data, reserve_first.device_data,
                          reserve_size) != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "dropout without states was not rejected\n");
    goto cleanup;
  }

  passed = 1;
  printf("cuDNN FP32 dropout passed: %d elements, stream switch, restore, guards, forward/backward\n",
         kElements);

cleanup:
  if (descriptor && !check_cudnn(cudnnDestroyDropoutDescriptor(descriptor),
                                 "cudnnDestroyDropoutDescriptor"))
    passed = 0;
  if (restored_descriptor &&
      !check_cudnn(cudnnDestroyDropoutDescriptor(restored_descriptor),
                   "cudnnDestroyDropoutDescriptor restored"))
    passed = 0;
  if (no_state_descriptor &&
      !check_cudnn(cudnnDestroyDropoutDescriptor(no_state_descriptor),
                   "cudnnDestroyDropoutDescriptor no-state"))
    passed = 0;
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (handle)
    (void)cudnnDestroy(handle);
  if (stream_a)
    (void)cudaStreamDestroy(stream_a);
  if (stream_b)
    (void)cudaStreamDestroy(stream_b);
  guarded_tensor_destroy(&x);
  guarded_tensor_destroy(&y_first);
  guarded_tensor_destroy(&y_second);
  guarded_tensor_destroy(&y_restored);
  guarded_tensor_destroy(&dy);
  guarded_tensor_destroy(&dx);
  guarded_bytes_destroy(&states_a);
  guarded_bytes_destroy(&states_b);
  guarded_bytes_destroy(&reserve_first);
  guarded_bytes_destroy(&reserve_second);
  guarded_bytes_destroy(&reserve_restored);
  return passed;
}

int main(void) {
  if (!run_dropout_suite())
    return 1;
  return 0;
}
