#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cudnn_subquadratic_ops.h"
#include "kernels/cudnn/b2b_causal_conv1d_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_B2B_CAUSAL_CUBIN_ENV "NVK_CUDNN_B2B_CAUSAL_CONV1D_CUBIN"
#define NVK_B2B_CAUSAL_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_B2B_CAUSAL_VERSION ((size_t)92801)

enum b2b_kernel {
  B2B_FORWARD,
  B2B_FORWARD_16BIT,
  B2B_PREPARE_GRADIENTS,
  B2B_PROPAGATE_MIXER,
  B2B_INPUT_GRADIENT,
  B2B_PARAMETER_GRADIENTS,
  B2B_KERNEL_COUNT
};

static const char *const b2b_kernel_names[B2B_KERNEL_COUNT][2] = {
    [B2B_FORWARD] = {"nvk_cudnn_b2b_causal_conv1d_forward_f32_v1",
                     "nvk_cudnn_b2b_causal_conv1d_forward_f64_v1"},
    [B2B_FORWARD_16BIT] = {"nvk_cudnn_b2b_causal_conv1d_forward_16bit_v1", NULL},
    [B2B_PREPARE_GRADIENTS] = {"nvk_cudnn_b2b_prepare_gradients_f32",
                               "nvk_cudnn_b2b_prepare_gradients_f64"},
    [B2B_PROPAGATE_MIXER] = {"nvk_cudnn_b2b_propagate_mixer_f32",
                             "nvk_cudnn_b2b_propagate_mixer_f64"},
    [B2B_INPUT_GRADIENT] = {"nvk_cudnn_b2b_input_gradient_f32",
                            "nvk_cudnn_b2b_input_gradient_f64"},
    [B2B_PARAMETER_GRADIENTS] = {"nvk_cudnn_b2b_parameter_gradients_f32",
                                 "nvk_cudnn_b2b_parameter_gradients_f64"}
};

struct b2b_causal_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction kernels[B2B_KERNEL_COUNT][2];
  uint32_t max_grid_x;
  struct b2b_causal_module_cache *next;
};

static struct b2b_causal_module_cache *g_b2b_causal_modules;
static pthread_mutex_t g_b2b_causal_modules_lock = PTHREAD_MUTEX_INITIALIZER;

static cudnnStatus_t b2b_causal_map_driver_error(CUresult result) {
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

static bool b2b_causal_checked_product(uint64_t a, uint64_t b,
                                       uint64_t *product) {
  if (!product || a == 0 || b == 0 || a > UINT64_MAX / b)
    return false;
  *product = a * b;
  return *product <= NVK_B2B_CAUSAL_MAX_ELEMENTS &&
         *product <= SIZE_MAX / sizeof(double);
}

static bool b2b_causal_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_B2B_CAUSAL_CUBIN_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnB2BCausalConv1dForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "../../kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void b2b_causal_discard_destroyed_contexts(void) {
  struct b2b_causal_module_cache **link = &g_b2b_causal_modules;
  while (*link) {
    struct b2b_causal_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
    } else {
      link = &entry->next;
    }
  }
}

static cudnnStatus_t b2b_causal_validate_kernel_abi(CUfunction function,
                                                    size_t argument_bytes) {
  uint32_t count = 0;
  size_t offset = 0, size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &count);
  if (result == CUDA_SUCCESS && count == 1)
    result = cuFuncGetParamInfo(function, 0, &offset, &size);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);
  if (count != 1 || offset != 0 || size != argument_bytes)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t b2b_causal_get_module(
    struct b2b_causal_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);

  pthread_mutex_lock(&g_b2b_causal_modules_lock);
  b2b_causal_discard_destroyed_contexts();
  for (struct b2b_causal_module_cache *entry = g_b2b_causal_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_b2b_causal_modules_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  int max_grid_x = 0, max_threads = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                 CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads,
                                 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 device);
  if (result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return b2b_causal_map_driver_error(result);
  }
  if (max_grid_x <= 0 ||
      max_threads < (int)NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  char path[PATH_MAX];
  if (!b2b_causal_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  struct b2b_causal_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto load_failed;
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_b2b_causal_modules;
  g_b2b_causal_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_b2b_causal_modules_lock);
  return CUDNN_STATUS_SUCCESS;

load_failed: {
  const cudnnStatus_t status = b2b_causal_map_driver_error(result);
  free(entry);
  pthread_mutex_unlock(&g_b2b_causal_modules_lock);
  return status;
}
}

static cudnnStatus_t b2b_causal_get_kernel(struct b2b_causal_module_cache *cache,
                                              enum b2b_kernel kernel,
                                              bool fp64, CUfunction *out) {
  const char *name = b2b_kernel_names[kernel][fp64];
  CUfunction *entry = &cache->kernels[kernel][fp64];
  pthread_mutex_lock(&g_b2b_causal_modules_lock);
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (!*entry) {
    CUfunction function = NULL;
    CUresult result = cuModuleGetFunction(&function, cache->module, name);
    if (result == CUDA_ERROR_NOT_FOUND)
      status = CUDNN_STATUS_NOT_SUPPORTED;
    else if (result != CUDA_SUCCESS)
      status = b2b_causal_map_driver_error(result);
    else
      status = b2b_causal_validate_kernel_abi(function,
          kernel == B2B_FORWARD || kernel == B2B_FORWARD_16BIT
              ? sizeof(nvk_cudnn_b2b_causal_conv1d_params)
              : sizeof(nvk_cudnn_b2b_causal_backward_params));
    if (status == CUDNN_STATUS_SUCCESS)
      *entry = function;
  }
  *out = *entry;
  pthread_mutex_unlock(&g_b2b_causal_modules_lock);
  return status;
}

struct b2b_shape {
  uint64_t x, y, proj, mixer, bias;
  size_t element_width;
  uint32_t type;
};

static cudnnStatus_t b2b_causal_shape(int batch, int dim, int length,
    int proj, int mixer, cudnnDataType_t type, struct b2b_shape *shape) {
  if (cudnnGetVersion() != NVK_B2B_CAUSAL_VERSION)
    return CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
  switch (type) {
  case CUDNN_DATA_FLOAT:
    shape->type = NVK_B2B_FLOAT;
    shape->element_width = sizeof(float);
    break;
  case CUDNN_DATA_DOUBLE:
    shape->type = NVK_B2B_DOUBLE;
    shape->element_width = sizeof(double);
    break;
  case CUDNN_DATA_HALF:
    shape->type = NVK_B2B_HALF;
    shape->element_width = sizeof(uint16_t);
    break;
  case CUDNN_DATA_BFLOAT16:
    shape->type = NVK_B2B_BFLOAT16;
    shape->element_width = sizeof(uint16_t);
    break;
  default:
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  }
  if (batch <= 0 || dim <= 0 || length <= 0 || proj < 2 || proj > 32 ||
      mixer < 2 || mixer > 256)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  uint64_t batch_dim, three_dim;
  if (!b2b_causal_checked_product(batch, dim, &batch_dim) ||
      !b2b_causal_checked_product(batch_dim, length, &shape->y) ||
      !b2b_causal_checked_product(shape->y, 3, &shape->x) ||
      !b2b_causal_checked_product(dim, 3, &three_dim) ||
      !b2b_causal_checked_product(three_dim, proj, &shape->proj) ||
      !b2b_causal_checked_product(dim, mixer, &shape->mixer))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  shape->bias = (uint64_t)dim;
  return CUDNN_STATUS_SUCCESS;
}

struct b2b_buffer {
  const void *pointer;
  size_t bytes;
  size_t alignment;
};

static cudnnStatus_t b2b_validate_buffers(const struct b2b_buffer *inputs,
    size_t input_count, const struct b2b_buffer *outputs, size_t output_count) {
  for (size_t i = 0; i < input_count + output_count; ++i) {
    const struct b2b_buffer *buffer =
        i < input_count ? &inputs[i] : &outputs[i - input_count];
    if (!buffer->pointer)
      return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    if ((uintptr_t)buffer->pointer % buffer->alignment)
      return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_device_span(
        buffer->pointer, buffer->bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  for (size_t i = 0; i < output_count; ++i) {
    const struct b2b_buffer *output = &outputs[i];
    for (size_t j = 0; j < input_count + i; ++j) {
      const struct b2b_buffer *other =
          j < input_count ? &inputs[j] : &outputs[j - input_count];
      if (nvk_cudnn_pooling_internal_ranges_overlap(
              output->pointer, output->bytes, other->pointer, other->bytes))
        return CUDNN_STATUS_BAD_PARAM;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t b2b_launch(const struct b2b_causal_module_cache *cache,
    CUfunction kernel, uint64_t count, CUstream stream, void *params) {
  const unsigned int threads = NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE;
  uint64_t blocks = (count + threads - 1) / threads;
  if (blocks > cache->max_grid_x)
    blocks = cache->max_grid_x;
  void *arguments[] = {params};
  return b2b_causal_map_driver_error(cuLaunchKernel(
      kernel, (unsigned int)blocks, 1, 1, threads, 1, 1, 0, stream,
      arguments, NULL));
}

static cudnnStatus_t b2b_causal_forward(cudaStream_t stream,
    const void *x, const void *weights_proj, const void *weights_mixer,
    const void *skip_bias, void *y, void *y_gated, int batch, int dim,
    int seq_len, int kernel_size_proj, int kernel_size_mixer,
    cudnnDataType_t data_type) {
  if (!x || !weights_proj || !weights_mixer || !skip_bias || !y || !y_gated)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  struct b2b_shape shape;
  cudnnStatus_t status = b2b_causal_shape(batch, dim, seq_len,
      kernel_size_proj, kernel_size_mixer, data_type, &shape);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const size_t width = shape.element_width;
  const struct b2b_buffer inputs[] = {
      {x, shape.x * width, width},
      {weights_proj, shape.proj * width, width},
      {weights_mixer, shape.mixer * width, width},
      {skip_bias, shape.bias * width, width}
  };
  const struct b2b_buffer outputs[] = {
      {y, shape.y * width, width}, {y_gated, shape.y * width, width}
  };
  status = b2b_validate_buffers(inputs, 4, outputs, 2);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  struct b2b_causal_module_cache *cache = NULL;
  status = b2b_causal_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUfunction kernel = NULL;
  enum b2b_kernel kind =
      width == sizeof(uint16_t) ? B2B_FORWARD_16BIT : B2B_FORWARD;
  status = b2b_causal_get_kernel(cache, kind,
                                data_type == CUDNN_DATA_DOUBLE, &kernel);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  nvk_cudnn_b2b_causal_conv1d_params params = {
      .x = (uintptr_t)x, .weights_proj = (uintptr_t)weights_proj,
      .weights_mixer = (uintptr_t)weights_mixer,
      .skip_bias = (uintptr_t)skip_bias, .y = (uintptr_t)y,
      .y_gated = (uintptr_t)y_gated, .batch = (uint32_t)batch,
      .dim = (uint32_t)dim, .seq_len = (uint32_t)seq_len,
      .kernel_size_proj = (uint32_t)kernel_size_proj,
      .kernel_size_mixer = (uint32_t)kernel_size_mixer, .type = shape.type
  };
  return b2b_launch(cache, kernel, shape.y, (CUstream)stream, &params);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnB2BCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weights_proj,
    const void *weights_mixer, const void *skip_bias, void *y, void *y_gated,
    int batch, int dim, int seq_len, int kernel_size_proj,
    int kernel_size_mixer, cudnnDataType_t data_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = b2b_causal_forward(stream, x, weights_proj,
      weights_mixer, skip_bias, y, y_gated, batch, dim, seq_len,
      kernel_size_proj, kernel_size_mixer, data_type);
  nvk_cudnn_error_record(status, "cudnnB2BCausalConv1dForward", NULL);
  return status;
}

static cudnnStatus_t b2b_causal_backward(cudaStream_t stream,
    const void *x, const void *weights_proj, const void *weights_mixer,
    const void *skip_bias, const void *y, const void *dy, void *dx,
    void *dweights_proj, void *dweights_mixer, void *dskip_bias,
    int batch, int dim, int seq_len, int kernel_size_proj,
    int kernel_size_mixer, cudnnDataType_t data_type,
    cudnnDataType_t gradient_type) {
  struct b2b_shape shape;
  cudnnStatus_t status = b2b_causal_shape(batch, dim, seq_len,
      kernel_size_proj, kernel_size_mixer, data_type, &shape);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const bool fp64 = data_type == CUDNN_DATA_DOUBLE;
  if (gradient_type != (fp64 ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT))
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  const size_t width = shape.element_width;
  const size_t gradient_width = fp64 ? sizeof(double) : sizeof(float);
  const struct b2b_buffer inputs[] = {
      {x, shape.x * width, width},
      {weights_proj, shape.proj * width, width},
      {weights_mixer, shape.mixer * width, width},
      {skip_bias, shape.bias * width, width},
      {y, shape.y * width, width}, {dy, shape.y * width, width}
  };
  const struct b2b_buffer outputs[] = {
      {dx, shape.x * width, width},
      {dweights_proj, shape.proj * gradient_width, gradient_width},
      {dweights_mixer, shape.mixer * gradient_width, gradient_width},
      {dskip_bias, shape.bias * gradient_width, gradient_width}
  };
  status = b2b_validate_buffers(inputs, 6, outputs, 4);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  struct b2b_causal_module_cache *cache = NULL;
  status = b2b_causal_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  struct {
    enum b2b_kernel kind;
    uint64_t count;
    CUfunction function;
  } stages[] = {
      {B2B_PREPARE_GRADIENTS, shape.y, NULL},
      {B2B_PROPAGATE_MIXER, shape.y, NULL},
      {B2B_INPUT_GRADIENT, shape.x, NULL},
      {B2B_PARAMETER_GRADIENTS, shape.proj + shape.mixer + shape.bias, NULL}
  };
  const size_t stage_count = sizeof(stages) / sizeof(stages[0]);
  for (size_t i = 0; i < stage_count; ++i) {
    status = b2b_causal_get_kernel(cache, stages[i].kind, fp64,
                                  &stages[i].function);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  CUdeviceptr scratch = 0;
  CUresult result = cuMemAllocAsync(&scratch, 5 * shape.y * gradient_width,
                                    (CUstream)stream);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);

  nvk_cudnn_b2b_causal_backward_params params = {
      .forward = {
          .x = (uintptr_t)x, .weights_proj = (uintptr_t)weights_proj,
          .weights_mixer = (uintptr_t)weights_mixer,
          .skip_bias = (uintptr_t)skip_bias, .y = (uintptr_t)y,
          .batch = (uint32_t)batch, .dim = (uint32_t)dim,
          .seq_len = (uint32_t)seq_len,
          .kernel_size_proj = (uint32_t)kernel_size_proj,
          .kernel_size_mixer = (uint32_t)kernel_size_mixer, .type = shape.type
      },
      .dy = (uintptr_t)dy, .dx = (uintptr_t)dx,
      .dweights_proj = (uintptr_t)dweights_proj,
      .dweights_mixer = (uintptr_t)dweights_mixer,
      .dskip_bias = (uintptr_t)dskip_bias, .scratch = scratch
  };
  for (size_t i = 0; i < stage_count && status == CUDNN_STATUS_SUCCESS; ++i)
    status = b2b_launch(cache, stages[i].function, stages[i].count,
                        (CUstream)stream, &params);
  const cudnnStatus_t free_status =
      b2b_causal_map_driver_error(cuMemFreeAsync(scratch, (CUstream)stream));
  return status == CUDNN_STATUS_SUCCESS ? free_status : status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnB2BCausalConv1dBackward(
    cudaStream_t stream, const void *x, const void *weights_proj,
    const void *weights_mixer, const void *skip_bias, const void *y,
    const void *dy, void *dx, void *dweights_proj, void *dweights_mixer,
    void *dskip_bias, int batch, int dim, int seq_len, int kernel_size_proj,
    int kernel_size_mixer, cudnnDataType_t data_type,
    cudnnDataType_t gradient_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = b2b_causal_backward(stream, x, weights_proj,
      weights_mixer, skip_bias, y, dy, dx, dweights_proj, dweights_mixer,
      dskip_bias, batch, dim, seq_len, kernel_size_proj, kernel_size_mixer,
      data_type, gradient_type);
  nvk_cudnn_error_record(status, "cudnnB2BCausalConv1dBackward", NULL);
  return status;
}
