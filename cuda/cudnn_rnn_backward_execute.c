#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/rnn_lstm_backward_f32_abi.h"
#include "cudnn_rnn_tanh_training_internal.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_RNN_BWD_KERNEL_ENV \
  "NVK_CUDNN_RNN_LSTM_BACKWARD_F32_CUBIN"
#define NVK_CUDNN_RNN_BWD_MAX_ELEMENTS UINT64_C(0x80000000)

typedef struct rnn_bwd_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction init;
  CUfunction gate;
  CUfunction recurrent;
  CUfunction input;
  CUfunction finish;
  CUfunction wgrad;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct rnn_bwd_module_cache *next;
} rnn_bwd_module_cache;

typedef struct rnn_bwd_descriptor_info {
  cudnnRNNAlgo_t algo;
  cudnnRNNMode_t cell_mode;
  cudnnRNNBiasMode_t bias_mode;
  cudnnDirectionMode_t direction_mode;
  cudnnRNNInputMode_t input_mode;
  cudnnDataType_t data_type;
  cudnnDataType_t math_precision;
  cudnnMathType_t math_type;
  int32_t input_size;
  int32_t hidden_size;
  int32_t projection_size;
  int32_t num_layers;
  cudnnDropoutDescriptor_t dropout_desc;
  uint32_t aux_flags;
  cudnnRNNClipMode_t clip_mode;
  double left_clip;
  double right_clip;
} rnn_bwd_descriptor_info;

typedef struct rnn_bwd_data_info {
  cudnnDataType_t data_type;
  cudnnRNNDataLayout_t layout;
  int max_sequence_length;
  int batch_size;
  int vector_size;
  int *sequence_lengths;
  float padding_fill;
} rnn_bwd_data_info;

typedef struct rnn_bwd_state_info {
  uint32_t batch_stride;
  uint32_t hidden_stride;
  size_t span_bytes;
} rnn_bwd_state_info;

static pthread_mutex_t g_rnn_bwd_module_lock = PTHREAD_MUTEX_INITIALIZER;
static rnn_bwd_module_cache *g_rnn_bwd_modules;

static cudnnStatus_t rnn_bwd_record(cudnnStatus_t status,
                                    const char *operation) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static cudnnStatus_t rnn_bwd_map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CUDNN_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CUDNN_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_IMAGE:
  case CUDA_ERROR_INVALID_PTX:
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  case CUDA_ERROR_FILE_NOT_FOUND:
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND:
    return CUDNN_STATUS_BAD_PARAM;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

static bool rnn_bwd_checked_mul_u64(uint64_t left, uint64_t right,
                                    uint64_t *result) {
  if (!result || (right && left > UINT64_MAX / right))
    return false;
  *result = left * right;
  return true;
}

static cudnnStatus_t rnn_bwd_get_stream(cudnnHandle_t handle,
                                        cudaStream_t *stream) {
  if (!stream)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  return cudnnGetStream(handle, stream);
}

static cudnnStatus_t rnn_bwd_validate_configuration(
    cudnnRNNDescriptor_t descriptor, rnn_bwd_descriptor_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(info, 0, sizeof(*info));
  cudnnStatus_t status = cudnnGetRNNDescriptor_v8(
      descriptor, &info->algo, &info->cell_mode, &info->bias_mode,
      &info->direction_mode, &info->input_mode, &info->data_type,
      &info->math_precision, &info->math_type, &info->input_size,
      &info->hidden_size, &info->projection_size, &info->num_layers,
      &info->dropout_desc, &info->aux_flags);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnRNNGetClip_v9(descriptor, &info->clip_mode, &info->left_clip,
                              &info->right_clip);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  if (info->algo != CUDNN_RNN_ALGO_STANDARD ||
      (info->cell_mode != CUDNN_LSTM && info->cell_mode != CUDNN_RNN_TANH) ||
      info->bias_mode != CUDNN_RNN_DOUBLE_BIAS ||
      info->direction_mode != CUDNN_UNIDIRECTIONAL ||
      info->input_mode != CUDNN_LINEAR_INPUT ||
      info->data_type != CUDNN_DATA_FLOAT ||
      info->math_precision != CUDNN_DATA_FLOAT ||
      (info->math_type != CUDNN_DEFAULT_MATH &&
       info->math_type != CUDNN_FMA_MATH) ||
      info->input_size <= 0 || info->hidden_size <= 0 ||
      (info->projection_size != 0 &&
       info->projection_size != info->hidden_size) ||
      info->num_layers != 1 || !info->dropout_desc ||
      info->aux_flags != CUDNN_RNN_PADDED_IO_ENABLED ||
      info->clip_mode != CUDNN_RNN_CLIP_NONE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_get_data_info(cudnnRNNDataDescriptor_t descriptor,
                                           rnn_bwd_data_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(info, 0, sizeof(*info));
  cudnnStatus_t status = cudnnGetRNNDataDescriptor(
      descriptor, &info->data_type, &info->layout,
      &info->max_sequence_length, &info->batch_size, &info->vector_size, 0,
      NULL, &info->padding_fill);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (info->batch_size <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  info->sequence_lengths =
      (int *)calloc((size_t)info->batch_size, sizeof(*info->sequence_lengths));
  if (!info->sequence_lengths)
    return CUDNN_STATUS_ALLOC_FAILED;
  status = cudnnGetRNNDataDescriptor(
      descriptor, &info->data_type, &info->layout,
      &info->max_sequence_length, &info->batch_size, &info->vector_size,
      info->batch_size, info->sequence_lengths, &info->padding_fill);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(info->sequence_lengths);
    info->sequence_lengths = NULL;
  }
  return status;
}

static void rnn_bwd_free_data_info(rnn_bwd_data_info *info) {
  if (!info)
    return;
  free(info->sequence_lengths);
  info->sequence_lengths = NULL;
}

static cudnnStatus_t rnn_bwd_validate_data_pair(
    const rnn_bwd_descriptor_info *rnn, const rnn_bwd_data_info *x,
    const rnn_bwd_data_info *y, const int32_t *device_sequence_lengths) {
  if (!rnn || !x || !y)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (x->data_type != CUDNN_DATA_FLOAT || y->data_type != CUDNN_DATA_FLOAT ||
      x->layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      y->layout != x->layout ||
      x->max_sequence_length != y->max_sequence_length ||
      x->batch_size != y->batch_size || x->vector_size != rnn->input_size ||
      y->vector_size != rnn->hidden_size || x->max_sequence_length <= 0 ||
      x->max_sequence_length > 65535)
    return CUDNN_STATUS_NOT_SUPPORTED;
  for (int batch = 0; batch < x->batch_size; ++batch) {
    if (x->sequence_lengths[batch] != y->sequence_lengths[batch])
      return CUDNN_STATUS_BAD_PARAM;
    if (rnn->cell_mode != CUDNN_RNN_TANH && !device_sequence_lengths &&
        x->sequence_lengths[batch] != x->max_sequence_length)
      return CUDNN_STATUS_BAD_PARAM;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_read_state_info(cudnnTensorDescriptor_t descriptor,
                                            int batch_size, int hidden_size,
                                            rnn_bwd_state_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  int rank = 0;
  int dimensions[5] = {0};
  int strides[5] = {0};
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, 5, &data_type, &rank, dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (rank != 3 || dimensions[0] != 1 || dimensions[1] != batch_size ||
      dimensions[2] != hidden_size)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (strides[1] <= 0 || strides[2] <= 0 ||
      (uint64_t)(uint32_t)strides[1] <
          (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] + 1u)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  const uint64_t span_elements =
      (uint64_t)(uint32_t)(batch_size - 1) * (uint32_t)strides[1] +
      (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] + 1u;
  if (span_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      span_elements > SIZE_MAX / sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  info->batch_stride = (uint32_t)strides[1];
  info->hidden_stride = (uint32_t)strides[2];
  info->span_bytes = (size_t)span_elements * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_validate_device_pointer(const void *pointer,
                                                      size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool rnn_bwd_overlap(const void *left, size_t left_size,
                            const void *right, size_t right_size) {
  return left && right && left_size && right_size &&
         nvk_cudnn_pooling_internal_ranges_overlap(left, left_size, right,
                                                   right_size);
}

static bool rnn_bwd_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_RNN_BWD_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnRNNBackwardData_v8, &info) == 0 ||
      !info.dli_fname)
    return false;
  char library_path[PATH_MAX];
  const size_t library_length = strlen(info.dli_fname);
  if (library_length >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, library_length + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin",
      "../../kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin",
      "kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t rnn_bwd_validate_kernel_abi(CUfunction function,
                                                 size_t expected_size) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  CUresult result =
      nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);
  if (parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != expected_size)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static void rnn_bwd_discard_destroyed_contexts(void) {
  rnn_bwd_module_cache **link = &g_rnn_bwd_modules;
  while (*link) {
    rnn_bwd_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
      continue;
    }
    link = &entry->next;
  }
}

static cudnnStatus_t rnn_bwd_ensure_kernels(rnn_bwd_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);

  pthread_mutex_lock(&g_rnn_bwd_module_lock);
  rnn_bwd_discard_destroyed_contexts();
  for (rnn_bwd_module_cache *entry = g_rnn_bwd_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_rnn_bwd_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!rnn_bwd_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  rnn_bwd_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->init, entry->module,
                                 NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_INIT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->gate, entry->module,
                                 NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_GATE);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->recurrent, entry->module,
        NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_RECURRENT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->input, entry->module,
                                 NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_INPUT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->finish, entry->module,
        NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_FINISH);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->wgrad, entry->module,
        NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_WGRAD);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return rnn_bwd_map_driver_error(result);
  }

  cudnnStatus_t status = rnn_bwd_validate_kernel_abi(
      entry->init, sizeof(nvk_cudnn_rnn_lstm_backward_init_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->gate, sizeof(nvk_cudnn_rnn_lstm_backward_gate_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->recurrent,
        sizeof(nvk_cudnn_rnn_lstm_backward_recurrent_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->input, sizeof(nvk_cudnn_rnn_lstm_backward_input_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->finish,
        sizeof(nvk_cudnn_rnn_lstm_backward_finish_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->wgrad, sizeof(nvk_cudnn_rnn_lstm_backward_wgrad_f32_params));
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return status;
  }

  CUdevice device = 0;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : rnn_bwd_map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_rnn_bwd_modules;
  g_rnn_bwd_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_rnn_bwd_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_launch(rnn_bwd_module_cache *cache,
                                    CUfunction function,
                                    const void *parameters,
                                    uint64_t work_items, CUstream stream) {
  if (!cache || !function || !parameters || !work_items)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks =
      (work_items + NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE;
  if (!blocks || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)parameters};
  return rnn_bwd_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE, 1, 1, 0, stream, arguments,
      NULL));
}

static cudnnStatus_t rnn_bwd_validate_common(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t *device_sequence_lengths,
    cudnnRNNDataDescriptor_t x_desc, cudnnRNNDataDescriptor_t y_desc,
    rnn_bwd_descriptor_info *rnn, rnn_bwd_data_info *x,
    rnn_bwd_data_info *y, cudaStream_t *stream, bool *x_ready,
    bool *y_ready) {
  cudnnStatus_t status = rnn_bwd_get_stream(handle, stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_bwd_validate_configuration(rnn_desc, rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_bwd_get_data_info(x_desc, x);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *x_ready = true;
  status = rnn_bwd_get_data_info(y_desc, y);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *y_ready = true;
  return rnn_bwd_validate_data_pair(rnn, x, y, device_sequence_lengths);
}

static cudnnStatus_t rnn_bwd_sizes(
    const rnn_bwd_descriptor_info *rnn, const rnn_bwd_data_info *x,
    size_t *weight_space_bytes, size_t *reserve_space_bytes,
    size_t *workspace_bytes, uint64_t *input_elements,
    uint64_t *output_elements, uint64_t *state_elements) {
  if (!rnn || !x || !weight_space_bytes || !reserve_space_bytes ||
      !workspace_bytes || !input_elements || !output_elements ||
      !state_elements)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *weight_space_bytes = 0;
  const uint64_t t = (uint32_t)x->max_sequence_length;
  const uint64_t b = (uint32_t)x->batch_size;
  const uint64_t i = (uint32_t)rnn->input_size;
  const uint64_t h = (uint32_t)rnn->hidden_size;
  uint64_t matrix_ih = 0;
  uint64_t matrix_hh = 0;
  uint64_t weight_count = 0;
  uint64_t sequence_count = 0;
  if (!rnn_bwd_checked_mul_u64(h, i, &matrix_ih) ||
      !rnn_bwd_checked_mul_u64(h, h, &matrix_hh) ||
      !rnn_bwd_checked_mul_u64(matrix_ih, 4u, &matrix_ih) ||
      !rnn_bwd_checked_mul_u64(matrix_hh, 4u, &matrix_hh) ||
      !rnn_bwd_checked_mul_u64(h, 8u, &weight_count) ||
      matrix_ih > UINT64_MAX - matrix_hh ||
      matrix_ih + matrix_hh > UINT64_MAX - weight_count ||
      !rnn_bwd_checked_mul_u64(t, b, &sequence_count) ||
      !rnn_bwd_checked_mul_u64(sequence_count, i, input_elements) ||
      !rnn_bwd_checked_mul_u64(sequence_count, h, output_elements) ||
      !rnn_bwd_checked_mul_u64(b, h, state_elements))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  weight_count += matrix_ih + matrix_hh;
  if (weight_count > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      *input_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      *output_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      *state_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      weight_count > SIZE_MAX / sizeof(float) ||
      *input_elements > SIZE_MAX / sizeof(float) ||
      *output_elements > SIZE_MAX / sizeof(float) ||
      *state_elements > SIZE_MAX / sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *weight_space_bytes = (size_t)weight_count * sizeof(float);
  nvk_cudnn_rnn_lstm_training_workspace_v1 workspace_layout;
  if (nvk_cudnn_rnn_lstm_training_workspace_layout(
          (uint32_t)x->batch_size, (uint32_t)rnn->hidden_size,
          &workspace_layout) != 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *workspace_bytes = (size_t)workspace_layout.total_bytes;
  nvk_cudnn_rnn_lstm_training_reserve_v1 layout;
  if (nvk_cudnn_rnn_lstm_training_reserve_layout(
          (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
          (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size,
          &layout) != 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *reserve_space_bytes = (size_t)layout.total_bytes;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnRNNBackwardData_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t device_sequence_lengths[], cudnnRNNDataDescriptor_t y_desc,
    const void *y_pointer, const void *dy_pointer,
    cudnnRNNDataDescriptor_t x_desc, void *dx_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    const void *dhy_pointer, void *dhx_pointer,
    cudnnTensorDescriptor_t c_desc, const void *cx_pointer,
    const void *dcy_pointer, void *dcx_pointer, size_t weight_space_size,
    const void *weight_space, size_t work_space_size, void *work_space,
    size_t reserve_space_size, void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  rnn_bwd_descriptor_info rnn;
  rnn_bwd_data_info x;
  rnn_bwd_data_info y;
  rnn_bwd_state_info h_state;
  rnn_bwd_state_info c_state;
  rnn_bwd_module_cache *kernels = NULL;
  size_t required_weight_bytes = 0;
  size_t required_reserve_bytes = 0;
  size_t required_workspace_bytes = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  cudaStream_t stream = NULL;
  bool x_ready = false;
  bool y_ready = false;
  memset(&x, 0, sizeof(x));
  memset(&y, 0, sizeof(y));

  status = rnn_bwd_validate_common(
      handle, rnn_desc, device_sequence_lengths, x_desc, y_desc, &rnn, &x, &y,
      &stream, &x_ready, &y_ready);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rnn.cell_mode == CUDNN_RNN_TANH) {
    status = nvk_cudnn_rnn_tanh_backward_data_v8(
        handle, rnn_desc, device_sequence_lengths, y_desc, y_pointer,
        dy_pointer, x_desc, dx_pointer, h_desc, hx_pointer, dhy_pointer,
        dhx_pointer, c_desc, cx_pointer, dcy_pointer, dcx_pointer,
        weight_space_size, weight_space, work_space_size, work_space,
        reserve_space_size, reserve_space);
    goto done;
  }
  status = rnn_bwd_read_state_info(h_desc, x.batch_size, rnn.hidden_size,
                                  &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_read_state_info(c_desc, x.batch_size, rnn.hidden_size,
                                  &c_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_sizes(&rnn, &x, &required_weight_bytes,
                         &required_reserve_bytes, &required_workspace_bytes,
                         &input_elements, &output_elements, &state_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_bytes ||
      reserve_space_size < required_reserve_bytes ||
      work_space_size < required_workspace_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!y_pointer || !dx_pointer || !weight_space || !work_space ||
      !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  const size_t input_bytes = (size_t)input_elements * sizeof(float);
  const size_t output_bytes = (size_t)output_elements * sizeof(float);
  status = rnn_bwd_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (dy_pointer) {
    status = rnn_bwd_validate_device_pointer(dy_pointer, output_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = rnn_bwd_validate_device_pointer(dx_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(weight_space,
                                            required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(work_space,
                                            required_workspace_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(reserve_space,
                                            required_reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_bwd_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhy_pointer) {
    status = rnn_bwd_validate_device_pointer(dhy_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhx_pointer) {
    status = rnn_bwd_validate_device_pointer(dhx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (cx_pointer) {
    status = rnn_bwd_validate_device_pointer(cx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dcy_pointer) {
    status = rnn_bwd_validate_device_pointer(dcy_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dcx_pointer) {
    status = rnn_bwd_validate_device_pointer(dcx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths &
         (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths,
        (size_t)x.batch_size * sizeof(int32_t));
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  if (rnn_bwd_overlap(dx_pointer, input_bytes, dy_pointer, output_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, y_pointer, output_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, work_space,
                      required_workspace_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(work_space, required_workspace_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(work_space, required_workspace_bytes, weight_space,
                      required_weight_bytes) ||
      rnn_bwd_overlap(reserve_space, required_reserve_bytes, weight_space,
                      required_weight_bytes) ||
      rnn_bwd_overlap(dhx_pointer, h_state.span_bytes, dcx_pointer,
                      c_state.span_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = rnn_bwd_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  const uint64_t batch_hidden = state_elements;
  nvk_cudnn_rnn_lstm_training_workspace_v1 workspace_layout;
  if (nvk_cudnn_rnn_lstm_training_workspace_layout(
          (uint32_t)x.batch_size, (uint32_t)rnn.hidden_size,
          &workspace_layout) != 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  float *const dh0 = (float *)((uint8_t *)work_space +
                               workspace_layout.dh_initial_offset);
  float *const dh1 = (float *)((uint8_t *)work_space +
                               workspace_layout.dh_previous_offset);
  float *const dc0 = (float *)((uint8_t *)work_space +
                               workspace_layout.dc_initial_offset);
  float *const dc1 = (float *)((uint8_t *)work_space +
                               workspace_layout.dc_previous_offset);
  nvk_cudnn_rnn_lstm_backward_init_f32_params init = {
      (uint64_t)(uintptr_t)dhy_pointer,
      (uint64_t)(uintptr_t)dcy_pointer,
      (uint64_t)(uintptr_t)dh0,
      (uint64_t)(uintptr_t)dc0,
      (uint32_t)x.batch_size,
      (uint32_t)rnn.hidden_size,
      h_state.batch_stride,
      h_state.hidden_stride,
      c_state.batch_stride,
      c_state.hidden_stride};
  status = rnn_bwd_launch(kernels, kernels->init, &init, batch_hidden,
                          (CUstream)stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  float *dh_carry = dh0;
  float *dh_previous = dh1;
  float *dc_carry = dc0;
  float *dc_previous = dc1;
  for (int32_t reverse = x.max_sequence_length; reverse > 0; --reverse) {
    const uint32_t time = (uint32_t)(reverse - 1);
    nvk_cudnn_rnn_lstm_backward_gate_f32_params gate = {
        (uint64_t)(uintptr_t)reserve_space,
        (uint64_t)(uintptr_t)dy_pointer,
        (uint64_t)(uintptr_t)dh_carry,
        (uint64_t)(uintptr_t)dc_carry,
        (uint64_t)(uintptr_t)dc_previous,
        (uint64_t)(uintptr_t)cx_pointer,
        (uint64_t)(uintptr_t)device_sequence_lengths,
        time,
        (uint32_t)x.max_sequence_length,
        (uint32_t)x.batch_size,
        (uint32_t)rnn.input_size,
        (uint32_t)rnn.hidden_size,
        0,
        c_state.batch_stride,
        c_state.hidden_stride};
    status = rnn_bwd_launch(kernels, kernels->gate, &gate, batch_hidden,
                            (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    nvk_cudnn_rnn_lstm_backward_recurrent_f32_params recurrent = {
        (uint64_t)(uintptr_t)reserve_space,
        (uint64_t)(uintptr_t)weight_space,
        (uint64_t)(uintptr_t)dh_carry,
        (uint64_t)(uintptr_t)dh_previous,
        (uint64_t)(uintptr_t)device_sequence_lengths,
        time,
        (uint32_t)x.max_sequence_length,
        (uint32_t)x.batch_size,
        (uint32_t)rnn.input_size,
        (uint32_t)rnn.hidden_size};
    status = rnn_bwd_launch(kernels, kernels->recurrent, &recurrent,
                            batch_hidden, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    nvk_cudnn_rnn_lstm_backward_input_f32_params input = {
        (uint64_t)(uintptr_t)reserve_space,
        (uint64_t)(uintptr_t)weight_space,
        (uint64_t)(uintptr_t)dx_pointer,
        (uint64_t)(uintptr_t)device_sequence_lengths,
        time,
        (uint32_t)x.max_sequence_length,
        (uint32_t)x.batch_size,
        (uint32_t)rnn.input_size,
        (uint32_t)rnn.hidden_size};
    status = rnn_bwd_launch(kernels, kernels->input, &input,
                            (uint64_t)x.batch_size *
                                (uint32_t)rnn.input_size,
                            (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    float *swap = dh_carry;
    dh_carry = dh_previous;
    dh_previous = swap;
    swap = dc_carry;
    dc_carry = dc_previous;
    dc_previous = swap;
  }

  nvk_cudnn_rnn_lstm_backward_finish_f32_params finish = {
      (uint64_t)(uintptr_t)reserve_space,
      (uint64_t)(uintptr_t)dh_carry,
      (uint64_t)(uintptr_t)dc_carry,
      (uint64_t)(uintptr_t)dhx_pointer,
      (uint64_t)(uintptr_t)dcx_pointer,
      (uint32_t)x.batch_size,
      (uint32_t)rnn.hidden_size,
      h_state.batch_stride,
      h_state.hidden_stride,
      c_state.batch_stride,
      c_state.hidden_stride,
      0};
  status = rnn_bwd_launch(kernels, kernels->finish, &finish, batch_hidden,
                          (CUstream)stream);

done:
  if (x_ready)
    rnn_bwd_free_data_info(&x);
  if (y_ready)
    rnn_bwd_free_data_info(&y);
  return rnn_bwd_record(status, "cudnnRNNBackwardData_v8");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnRNNBackwardWeights_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    cudnnWgradMode_t add_grad, const int32_t device_sequence_lengths[],
    cudnnRNNDataDescriptor_t x_desc, const void *x_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    cudnnRNNDataDescriptor_t y_desc, const void *y_pointer,
    size_t weight_space_size, void *dweight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  rnn_bwd_descriptor_info rnn;
  rnn_bwd_data_info x;
  rnn_bwd_data_info y;
  rnn_bwd_state_info h_state;
  rnn_bwd_module_cache *kernels = NULL;
  size_t required_weight_bytes = 0;
  size_t required_reserve_bytes = 0;
  size_t required_workspace_bytes = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  cudaStream_t stream = NULL;
  bool x_ready = false;
  bool y_ready = false;
  memset(&x, 0, sizeof(x));
  memset(&y, 0, sizeof(y));

  if (add_grad != CUDNN_WGRAD_MODE_ADD && add_grad != CUDNN_WGRAD_MODE_SET) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = rnn_bwd_validate_common(
      handle, rnn_desc, device_sequence_lengths, x_desc, y_desc, &rnn, &x, &y,
      &stream, &x_ready, &y_ready);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rnn.cell_mode == CUDNN_RNN_TANH) {
    status = nvk_cudnn_rnn_tanh_backward_weights_v8(
        handle, rnn_desc, add_grad, device_sequence_lengths, x_desc,
        x_pointer, h_desc, hx_pointer, y_desc, y_pointer,
        weight_space_size, dweight_space, work_space_size, work_space,
        reserve_space_size, reserve_space);
    goto done;
  }
  status = rnn_bwd_read_state_info(h_desc, x.batch_size, rnn.hidden_size,
                                  &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_sizes(&rnn, &x, &required_weight_bytes,
                         &required_reserve_bytes, &required_workspace_bytes,
                         &input_elements, &output_elements, &state_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_bytes ||
      reserve_space_size < required_reserve_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!x_pointer || !y_pointer || !dweight_space || !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  const size_t input_bytes = (size_t)input_elements * sizeof(float);
  const size_t output_bytes = (size_t)output_elements * sizeof(float);
  status = rnn_bwd_validate_device_pointer(x_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(dweight_space,
                                            required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(reserve_space,
                                            required_reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_bwd_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths &
         (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths,
        (size_t)x.batch_size * sizeof(int32_t));
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (work_space) {
    status = rnn_bwd_validate_device_pointer(
        work_space, work_space_size < required_workspace_bytes
                        ? work_space_size
                        : required_workspace_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  } else if (work_space_size) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (rnn_bwd_overlap(dweight_space, required_weight_bytes, x_pointer,
                      input_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, y_pointer,
                      output_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, hx_pointer,
                      h_state.span_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, work_space,
                      work_space_size)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = rnn_bwd_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const uint64_t weight_elements = required_weight_bytes / sizeof(float);
  nvk_cudnn_rnn_lstm_backward_wgrad_f32_params params = {
      (uint64_t)(uintptr_t)reserve_space,
      (uint64_t)(uintptr_t)x_pointer,
      (uint64_t)(uintptr_t)y_pointer,
      (uint64_t)(uintptr_t)hx_pointer,
      (uint64_t)(uintptr_t)device_sequence_lengths,
      (uint64_t)(uintptr_t)dweight_space,
      (uint32_t)x.max_sequence_length,
      (uint32_t)x.batch_size,
      (uint32_t)rnn.input_size,
      (uint32_t)rnn.hidden_size,
      h_state.batch_stride,
      h_state.hidden_stride,
      weight_elements,
      (uint32_t)add_grad,
      0};
  status = rnn_bwd_launch(kernels, kernels->wgrad, &params, weight_elements,
                          (CUstream)stream);

done:
  if (x_ready)
    rnn_bwd_free_data_info(&x);
  if (y_ready)
    rnn_bwd_free_data_info(&y);
  return rnn_bwd_record(status, "cudnnRNNBackwardWeights_v8");
}
