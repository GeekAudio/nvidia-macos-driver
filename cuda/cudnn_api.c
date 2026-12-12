#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_backend_internal.h"
#include "include/cudnn.h"
#include "include/cufft.h"
#include "cudnn_error_internal.h"
#include "cudnn_graph_plan.h"
#include "cudnn_matmul_internal.h"
#include "cudnn_pooling_internal.h"
#include "cudnn_pointwise_internal.h"
#include "cudnn_reorder_internal.h"
#include "kernels/cudnn/activation_f32_abi.h"
#include "kernels/cudnn/activation_rank5_abi.h"
#include "kernels/cudnn/batchnorm_inference_f32_abi.h"
#include "kernels/cudnn/batchnorm_inference_rank5_abi.h"
#include "kernels/cudnn/batchnorm_training_f32_abi.h"
#include "kernels/cudnn/conv2d_f32_abi.h"
#include "kernels/cudnn/conv3d_abi.h"
#include "kernels/cudnn/conv_bias_abi.h"
#include "kernels/cublaslt/gemm_type_codes.h"
#include "kernels/cudnn/norm_forward_abi.h"
#include "kernels/cudnn/sdpa_forward_abi.h"
#include "kernels/cudnn/sdpa_backward_abi.h"
#include "kernels/cudnn/norm_backward_abi.h"
#include "kernels/cudnn/softmax_f32_abi.h"
#include "kernels/cudnn/op_tensor_f32_abi.h"
#include "kernels/cudnn/tensor_fill_f32_abi.h"
#include "kernels/cudnn/tensor_update_f32_abi.h"
#include "kernels/cudnn/transform_tensor_abi.h"
#include "kernels/cudnn/transform_tensor_rank5_abi.h"
#include "kernels/cudnn/conv2d_backward_fft_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUDNN_HANDLE_MAGIC UINT64_C(0x4e564b4355444e4e)
#define CUDNN_DEVICE_INDEX_LIMIT UINT64_C(0x100000000)
#define CUDNN_TENSOR_MAX_ELEMENTS UINT64_C(0x80000000)
enum { NVK_CUDNN_VERSION_MAJOR = 9, NVK_CUDNN_VERSION_MINOR = 28,
       NVK_CUDNN_VERSION_PATCH = 1 };
#define NVK_CUDNN_VERSION_ENCODED \
  ((size_t)(NVK_CUDNN_VERSION_MAJOR * 10000 + NVK_CUDNN_VERSION_MINOR * 100 + \
            NVK_CUDNN_VERSION_PATCH))
#define NVK_CUDNN_ADV_COMPONENT_VERSION ((size_t)92801)
#define NVK_CUDNN_CNN_COMPONENT_VERSION ((size_t)92801)
#define NVK_CUDNN_GRAPH_COMPONENT_VERSION ((size_t)92801)
#define NVK_CUDNN_OPS_COMPONENT_VERSION ((size_t)92801)
#define CUDNN_KERNEL_NAME "nvk_cudnn_conv2d_f32_v2"
#define CUDNN_KERNEL_ENV "NVK_CUDNN_CUBIN"
#define CUDNN_SOFTMAX_KERNEL_NAME "nvk_cudnn_softmax_v2"
#define CUDNN_SOFTMAX_KERNEL_ENV "NVK_CUDNN_SOFTMAX_CUBIN"
#define CUDNN_ACTIVATION_KERNEL_NAME "nvk_cudnn_activation_v3"
#define CUDNN_ACTIVATION_KERNEL_ENV "NVK_CUDNN_ACTIVATION_CUBIN"
#define CUDNN_POOLING_KERNEL_NAME "nvk_cudnn_pooling_f32"
#define CUDNN_POOLING_KERNEL_ENV "NVK_CUDNN_POOLING_CUBIN"
#define CUDNN_OP_TENSOR_KERNEL_NAME "nvk_cudnn_op_tensor_f32"
#define CUDNN_OP_TENSOR_KERNEL_ENV "NVK_CUDNN_OP_TENSOR_CUBIN"
#define CUDNN_TENSOR_FILL_KERNEL_NAME "nvk_cudnn_tensor_fill_f32"
#define CUDNN_TENSOR_UPDATE_KERNEL_NAME "nvk_cudnn_tensor_update_f32"
#define CUDNN_TRANSFORM_TENSOR_KERNEL_NAME "nvk_cudnn_transform_tensor_v1"
#define CUDNN_TRANSFORM_TENSOR_RANK5_KERNEL_NAME "nvk_cudnn_transform_tensor_v2"
#define CUDNN_TRANSFORM_TENSOR_KERNEL_ENV "NVK_CUDNN_TRANSFORM_TENSOR_CUBIN"
#define CUDNN_BACKWARD_FFT_KERNEL_ENV "NVK_CUDNN_BACKWARD_FFT_CUBIN"
#define CUDNN_BACKWARD_FFT_TILE_DIM 32u
#define CUDNN_BACKWARD_FFT_WORKSPACE_ALIGNMENT 256u
#define CUDNN_BACKWARD_FFT_WORKSPACE_BASE_ALIGNMENT _Alignof(cufftComplex)

struct nvk_cudnn_backward_fft_plan;

struct cudnnTensorStruct {
  int rank;
  int n, c, d, h, w;
  int n_stride, c_stride, d_stride, h_stride, w_stride;
  cudnnDataType_t data_type;
  cudnnTensorFormat_t format;
  bool configured;
  bool empty_weight;
  struct cudnnTensorStruct *next;
};

struct cudnnFilterStruct {
  int rank;
  int dimensions[5];
  uint32_t strides[5];
  size_t elements;
  cudnnDataType_t data_type;
  cudnnTensorFormat_t format;
  bool configured;
  struct cudnnFilterStruct *next;
};

struct cudnnConvolutionStruct {
  int spatial_rank;
  int pre_padding[3], post_padding[3];
  int stride[3], dilation[3];
  int group_count;
  cudnnConvolutionMode_t mode;
  cudnnDataType_t compute_type;
  cudnnMathType_t math_type;
  cudnnReorderType_t reorder_type;
  bool configured;
  struct cudnnConvolutionStruct *next;
};

struct cudnnActivationStruct {
  cudnnActivationMode_t mode;
  cudnnNanPropagation_t nan_propagation;
  double coef;
  double swish_beta;
  bool configured;
  struct cudnnActivationStruct *next;
};

struct cudnnOpTensorStruct {
  cudnnOpTensorOp_t op;
  cudnnDataType_t compute_type;
  cudnnNanPropagation_t nan_propagation;
  bool configured;
  struct cudnnOpTensorStruct *next;
};

typedef struct cudnnRuntimeErrorStream {
  CUstream stream;
  CUevent event;
  bool recorded;
  struct cudnnRuntimeErrorStream *next;
} cudnnRuntimeErrorStream;

struct nvk_cudnn_backward_fft_plan {
  int fft_h;
  int fft_w;
  CUstream stream;
  cufftHandle forward_plan;
  cufftHandle inverse_plan;
  bool forward_created;
  bool inverse_created;
  size_t forward_work_size;
  size_t inverse_work_size;
  struct nvk_cudnn_backward_fft_plan *next;
};

typedef struct nvk_cudnn_backward_fft_workspace_layout {
  int fft_h;
  int fft_w;
  uint64_t fft_area;
  uint64_t spectrum_count;
  size_t fft_real_bytes;
  size_t fft_complex_bytes;
  size_t forward_work_offset;
  size_t inverse_work_offset;
  size_t dy_real_offset;
  size_t filter_real_offset;
  size_t inverse_real_offset;
  size_t dy_spectrum_offset;
  size_t filter_spectrum_offset;
  size_t product_spectrum_offset;
  size_t total_bytes;
} nvk_cudnn_backward_fft_workspace_layout;

struct cudnnContext {
  uint64_t magic;
  pthread_t owner;
  CUcontext context;
  CUmodule module;
  CUfunction function;
  CUfunction strided_forward[5];
  CUmodule backward_module;
  CUfunction backward_function;
  CUfunction strided_backward[5];
  CUmodule backward_fft_module;
  CUfunction backward_fft_functions[4];
  struct nvk_cudnn_backward_fft_plan *backward_fft_plans;
  CUmodule volume_convolution_module;
  CUfunction volume_convolution_functions[3][5];
  CUmodule bias_gradient_module;
  CUfunction bias_gradient_function;
  CUmodule softmax_module;
  CUfunction softmax_function;
  CUfunction graph_softmax_function;
  CUfunction graph_softmax_sink_function;
  CUmodule activation_module;
  CUfunction activation_function;
  CUfunction activation_rank5_function;
  CUmodule pooling_module;
  CUfunction pooling_function;
  CUmodule op_tensor_module;
  CUfunction op_tensor_function;
  CUfunction tensor_fill_function;
  CUfunction tensor_update_function;
  CUmodule transform_tensor_module;
  CUfunction transform_tensor_function;
  CUfunction transform_tensor_rank5_function;
  CUmodule resample_modules[2];
  CUfunction resample_functions[2][3];
  CUmodule bn_inference_module;
  CUfunction bn_inference_function;
  CUfunction bn_inference_f16_function;
  CUfunction bn_inference_bf16_function;
  CUmodule bn_training_module;
  CUfunction bn_training_function;
  CUfunction bn_training_f16_function;
  CUfunction bn_training_bf16_function;
  CUmodule bn_graph_module;
  CUfunction bn_graph_function;
  CUmodule sdpa_forward_module;
  CUfunction sdpa_forward_function;
  CUfunction sdpa_forward_bias_function;
  CUfunction sdpa_forward_sink_function;
  CUmodule sdpa_backward_module;
  CUfunction sdpa_backward_functions[NVK_SDPA_DO];
  CUfunction sdpa_backward_bias_functions[NVK_SDPA_DO];
  CUfunction sdpa_dbias_function;
  CUfunction sdpa_dsink_function;
  CUmodule norm_forward_module;
  CUfunction norm_forward_function;
  CUmodule norm_backward_module;
  CUfunction norm_backward_data_function;
  CUfunction norm_backward_affine_function;
  cublasHandle_t matmul_handle;
  cudaStream_t stream;
  uint32_t *runtime_error_host;
  CUdeviceptr runtime_error_device;
  CUevent runtime_error_query_event;
  cudnnRuntimeErrorStream *runtime_error_streams;
  bool runtime_error_poisoned;
  struct cudnnContext *next;
};

static cudnnHandle_t g_handles;
static cudnnTensorDescriptor_t g_tensors;
static cudnnFilterDescriptor_t g_filters;
static cudnnConvolutionDescriptor_t g_convolutions;
static cudnnActivationDescriptor_t g_activations;
static cudnnOpTensorDescriptor_t g_op_tensors;

static pthread_once_t g_cudnn_api_lock_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_cudnn_api_lock;
static _Thread_local unsigned g_cudnn_api_lock_depth;
static _Atomic unsigned g_cudnn_api_active_count;

static void initialize_cudnn_api_lock(void) {
  pthread_mutexattr_t attributes;
  if (pthread_mutexattr_init(&attributes) != 0)
    abort();
  if (pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE) != 0) {
    (void)pthread_mutexattr_destroy(&attributes);
    abort();
  }
  int result = pthread_mutex_init(&g_cudnn_api_lock, &attributes);
  (void)pthread_mutexattr_destroy(&attributes);
  if (result != 0)
    abort();
}

void nvk_cudnn_api_lock_enter(nvk_cudnn_api_guard *guard) {
  if (!guard || guard->active)
    abort();
  const unsigned active_before =
      atomic_fetch_add_explicit(&g_cudnn_api_active_count, 1,
                                memory_order_acq_rel);
  if (active_before == UINT_MAX ||
      pthread_once(&g_cudnn_api_lock_once, initialize_cudnn_api_lock) != 0 ||
      pthread_mutex_lock(&g_cudnn_api_lock) != 0)
    abort();
  guard->active = 1;
  if (g_cudnn_api_lock_depth == UINT_MAX)
    abort();
  ++g_cudnn_api_lock_depth;
}

void nvk_cudnn_api_lock_leave(nvk_cudnn_api_guard *guard) {
  if (!guard || !guard->active)
    return;
  if (g_cudnn_api_lock_depth == 0)
    abort();
  guard->active = 0;
  --g_cudnn_api_lock_depth;
  const unsigned active_before =
      atomic_fetch_sub_explicit(&g_cudnn_api_active_count, 1,
                                memory_order_acq_rel);
  if (active_before == 0)
    abort();
  if (active_before == 1)
    nvk_cudnn_backend_reap_pending_internal();
  if (pthread_mutex_unlock(&g_cudnn_api_lock) != 0)
    abort();
}

/* Release every recursive level before a blocking CUDA wait. The handle or
 * descriptor used by each wait is protected by its existing per-thread owner
 * rule, and each wait site reacquires before touching any shared registry. */
unsigned nvk_cudnn_api_lock_suspend(void) {
  const unsigned depth = g_cudnn_api_lock_depth;
  for (unsigned i = 0; i < depth; ++i) {
    if (pthread_mutex_unlock(&g_cudnn_api_lock) != 0)
      abort();
  }
  g_cudnn_api_lock_depth = 0;
  return depth;
}

void nvk_cudnn_api_lock_resume(unsigned depth) {
  if (g_cudnn_api_lock_depth != 0)
    abort();
  for (unsigned i = 0; i < depth; ++i) {
    if (pthread_mutex_lock(&g_cudnn_api_lock) != 0)
      abort();
    ++g_cudnn_api_lock_depth;
  }
}

unsigned nvk_cudnn_api_lock_active_count(void) {
  return atomic_load_explicit(&g_cudnn_api_active_count, memory_order_acquire);
}

static cudnnStatus_t unload_backward_state(cudnnHandle_t handle);
static cudnnStatus_t ensure_backward_state(cudnnHandle_t handle);
static cudnnStatus_t unload_backward_fft_state(cudnnHandle_t handle);
static cudnnStatus_t ensure_volume_convolution(
    cudnnHandle_t handle, nvk_cudnn_convolution_direction direction,
    size_t type_index, CUfunction *function);
static void tensor_copy_strides(const cudnnTensorDescriptor_t desc,
                                uint32_t strides[4]);
static cudnnStatus_t unload_softmax_state(cudnnHandle_t handle);
static cudnnStatus_t unload_activation_state(cudnnHandle_t handle);
static cudnnStatus_t unload_pooling_state(cudnnHandle_t handle);

static cudnnStatus_t require_owner(void) {
  /* cuInit is process-wide; the CUDA context itself is selected per thread.
   * Do not require the Driver's initialization-owner thread here. */
  CUresult result = cuInit(0);
  if (result == CUDA_SUCCESS)
    return CUDNN_STATUS_SUCCESS;
  return result == CUDA_ERROR_NOT_SUPPORTED ? CUDNN_STATUS_NOT_SUPPORTED
                                            : CUDNN_STATUS_NOT_INITIALIZED;
}

static cudnnStatus_t map_cuda_error(cudaError_t error) {
  switch (error) {
  case cudaSuccess:
    return CUDNN_STATUS_SUCCESS;
  case cudaErrorMemoryAllocation:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case cudaErrorInitializationError:
  case cudaErrorDeviceUninitialized:
    return CUDNN_STATUS_NOT_INITIALIZED;
  case cudaErrorNotSupported:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case cudaErrorInvalidValue:
  case cudaErrorInvalidDevicePointer:
  case cudaErrorInvalidMemcpyDirection:
    return CUDNN_STATUS_BAD_PARAM;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDART;
  }
}

static cudnnStatus_t map_driver_error(CUresult result) {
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
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_DEVICE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND:
    return CUDNN_STATUS_BAD_PARAM;
  case CUDA_ERROR_INVALID_IMAGE:
    return CUDNN_STATUS_ARCH_MISMATCH;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

/* Exported cuDNN calls hold the recursive component lock while traversing or
 * mutating registries, including registries implemented in other translation
 * units. Handles retain their per-thread owner and current-context checks.
 */
static bool checked_elements(int rank, const int dimensions[], size_t *elements) {
  size_t value = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (dimensions[axis] <= 0 ||
        (uint64_t)dimensions[axis] > (CUDNN_DEVICE_INDEX_LIMIT - 1) / value)
      return false;
    value *= (size_t)dimensions[axis];
  }
  *elements = value;
  return true;
}

static bool checked_tensor_elements(int n, int c, int h, int w, size_t *elements) {
  const int dimensions[] = {n, c, h, w};
  return checked_elements(4, dimensions, elements);
}

static cudnnStatus_t checked_tensor_span(int rank, const int dimensions[],
                                         const int strides[], uint64_t *span_elements) {
  uint64_t max_offset = 0;
  uint64_t count = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (dimensions[axis] <= 0 || strides[axis] < 0)
      return CUDNN_STATUS_BAD_PARAM;
    const uint64_t extent = (uint64_t)dimensions[axis];
    const uint64_t stride = (uint64_t)strides[axis];
    if (count > CUDNN_TENSOR_MAX_ELEMENTS / extent ||
        ((extent - 1) && stride > (UINT64_MAX - max_offset) / (extent - 1)))
      return CUDNN_STATUS_NOT_SUPPORTED;
    count *= extent;
    max_offset += (extent - 1) * stride;
  }
  if (max_offset >= CUDNN_TENSOR_MAX_ELEMENTS)
    return CUDNN_STATUS_NOT_SUPPORTED;
  *span_elements = max_offset + 1u;
  return CUDNN_STATUS_SUCCESS;
}

static void tensor_shape(const cudnnTensorDescriptor_t desc,
                         int dimensions[5], int strides[5]) {
  dimensions[0] = desc->n;
  dimensions[1] = desc->c;
  strides[0] = desc->n_stride;
  strides[1] = desc->c_stride;
  if (desc->rank == 5) {
    dimensions[2] = desc->d;
    strides[2] = desc->d_stride;
  }
  if (desc->rank >= 4) {
    dimensions[desc->rank - 2] = desc->h;
    strides[desc->rank - 2] = desc->h_stride;
  }
  dimensions[desc->rank - 1] = desc->w;
  strides[desc->rank - 1] = desc->w_stride;
}

static cudnnStatus_t checked_span_for_device_pointer(const void *pointer,
                                                     size_t bytes) {
  if (!pointer || bytes == 0)
    return CUDNN_STATUS_BAD_PARAM;
  CUdeviceptr base = 0;
  size_t allocation_size = 0;
  CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
  CUresult result = cuMemGetAddressRange_v2(&base, &allocation_size, address);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (address < base)
    return CUDNN_STATUS_BAD_PARAM;
  uint64_t offset = address - base;
  return offset <= allocation_size && bytes <= allocation_size - (size_t)offset
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_BAD_PARAM;
}

static bool device_ranges_overlap(const void *left, size_t left_size,
                                  const void *right, size_t right_size) {
  uintptr_t left_begin = (uintptr_t)left;
  uintptr_t right_begin = (uintptr_t)right;
  if (left_size > UINTPTR_MAX - left_begin ||
      right_size > UINTPTR_MAX - right_begin)
    return true;
  uintptr_t left_end = left_begin + left_size;
  uintptr_t right_end = right_begin + right_size;
  return left_begin < right_end && right_begin < left_end;
}

static bool softmax_dimensions_equal(const cudnnTensorDescriptor_t left,
                                     const cudnnTensorDescriptor_t right) {
  return left->rank == 4 && right->rank == 4 &&
         left->n == right->n && left->c == right->c && left->h == right->h && left->w == right->w;
}

static bool softmax_strides_equal(const cudnnTensorDescriptor_t left,
                                  const cudnnTensorDescriptor_t right) {
  return left->n_stride == right->n_stride &&
         left->c_stride == right->c_stride &&
         left->h_stride == right->h_stride &&
         left->w_stride == right->w_stride;
}

static bool softmax_descriptors_equal(const cudnnTensorDescriptor_t left,
                                      const cudnnTensorDescriptor_t right) {
  return softmax_dimensions_equal(left, right) &&
         softmax_strides_equal(left, right) &&
         left->data_type == right->data_type && left->format == right->format;
}

static bool activation_dimensions_equal(const cudnnTensorDescriptor_t left,
                                        const cudnnTensorDescriptor_t right) {
  if (!left || !right || left->rank != right->rank ||
      (left->rank != 4 && left->rank != 5))
    return false;
  return left->n == right->n && left->c == right->c &&
         (left->rank != 5 || left->d == right->d) &&
         left->h == right->h && left->w == right->w;
}

static bool activation_strides_equal(const cudnnTensorDescriptor_t left,
                                     const cudnnTensorDescriptor_t right) {
  if (!activation_dimensions_equal(left, right))
    return false;
  return left->n_stride == right->n_stride &&
         left->c_stride == right->c_stride &&
         (left->rank != 5 || left->d_stride == right->d_stride) &&
         left->h_stride == right->h_stride &&
         left->w_stride == right->w_stride &&
         left->data_type == right->data_type && left->format == right->format;
}

static void activation_copy_dimensions(const cudnnTensorDescriptor_t desc,
                                       uint32_t dimensions[5]) {
  dimensions[0] = (uint32_t)desc->n;
  dimensions[1] = (uint32_t)desc->c;
  dimensions[2] = desc->rank == 5 ? (uint32_t)desc->d : 1u;
  dimensions[3] = (uint32_t)desc->h;
  dimensions[4] = (uint32_t)desc->w;
}

static void activation_copy_strides(const cudnnTensorDescriptor_t desc,
                                    uint32_t strides[5]) {
  strides[0] = (uint32_t)desc->n_stride;
  strides[1] = (uint32_t)desc->c_stride;
  strides[2] = desc->rank == 5 ? (uint32_t)desc->d_stride : 0u;
  strides[3] = (uint32_t)desc->h_stride;
  strides[4] = (uint32_t)desc->w_stride;
}

static bool activation_element_count(const cudnnTensorDescriptor_t desc,
                                     size_t *elements) {
  if (!desc || !elements)
    return false;
  uint64_t count = (uint64_t)desc->n * (uint64_t)desc->c *
                   (uint64_t)(desc->rank == 5 ? desc->d : 1) *
                   (uint64_t)desc->h * (uint64_t)desc->w;
  if (count == 0 || count > SIZE_MAX)
    return false;
  *elements = (size_t)count;
  return true;
}

static cudnnStatus_t tensor_span_bytes(
    const cudnnTensorDescriptor_t desc, bool require_nonoverlapping,
    size_t *span_bytes) {
  if (!desc || !desc->configured || !span_bytes)
    return CUDNN_STATUS_BAD_PARAM;
  int dimensions[5], strides[5];
  tensor_shape(desc, dimensions, strides);
  uint64_t span;
  cudnnStatus_t status = checked_tensor_span(desc->rank, dimensions, strides, &span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const size_t width = nvk_cudnn_float_storage_bytes(desc->data_type);
  if (!width || span > SIZE_MAX / width)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int axes[5];
  int axis_count = 0;
  for (int axis = 0; axis < desc->rank; ++axis) {
    if (strides[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
    if (require_nonoverlapping && dimensions[axis] > 1) {
      int position = axis_count;
      while (position > 0 && strides[axes[position - 1]] > strides[axis]) {
        axes[position] = axes[position - 1];
        --position;
      }
      axes[position] = axis;
      ++axis_count;
    }
  }
  uint64_t covered_span = 1;
  for (int i = 0; i < axis_count; ++i) {
    const int axis = axes[i];
    const uint64_t stride = (uint64_t)strides[axis];
    if (stride < covered_span)
      return CUDNN_STATUS_BAD_PARAM;
    covered_span += (uint64_t)(dimensions[axis] - 1) * stride;
  }
  *span_bytes = (size_t)span * width;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t tensor4d_span_bytes(
    const cudnnTensorDescriptor_t desc, bool require_nonoverlapping,
    size_t *span_bytes) {
  if (!desc || desc->rank != 4)
    return CUDNN_STATUS_BAD_PARAM;
  return tensor_span_bytes(desc, require_nonoverlapping, span_bytes);
}

static bool has_contiguous_nchw_strides(const cudnnTensorDescriptor_t desc) {
  int64_t h_stride = desc->w;
  int64_t c_stride = h_stride * desc->h;
  int64_t n_stride = c_stride * desc->c;
  return desc->rank == 4 && desc->format == CUDNN_TENSOR_NCHW && desc->w_stride == 1 &&
         desc->h_stride == h_stride && desc->c_stride == c_stride &&
         desc->n_stride == n_stride && n_stride <= INT_MAX;
}

static cudnnTensorDescriptor_t find_tensor(cudnnTensorDescriptor_t candidate) {
  for (cudnnTensorDescriptor_t item = g_tensors; item; item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnFilterDescriptor_t find_filter(cudnnFilterDescriptor_t candidate) {
  for (cudnnFilterDescriptor_t item = g_filters; item; item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnConvolutionDescriptor_t
find_convolution(cudnnConvolutionDescriptor_t candidate) {
  for (cudnnConvolutionDescriptor_t item = g_convolutions; item;
       item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnActivationDescriptor_t
find_activation(cudnnActivationDescriptor_t candidate) {
  for (cudnnActivationDescriptor_t item = g_activations; item;
       item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnOpTensorDescriptor_t
find_op_tensor(cudnnOpTensorDescriptor_t candidate) {
  for (cudnnOpTensorDescriptor_t item = g_op_tensors; item; item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnHandle_t find_handle(cudnnHandle_t candidate) {
  for (cudnnHandle_t item = g_handles; item; item = item->next)
    if (item == candidate && item->magic == CUDNN_HANDLE_MAGIC)
      return item;
  return NULL;
}

static cudnnStatus_t validate_handle(cudnnHandle_t candidate,
                                     cudnnHandle_t *handle_out) {
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnHandle_t handle = find_handle(candidate);
  if (!handle)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (!pthread_equal(handle->owner, pthread_self()))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS || current != handle->context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (handle_out)
    *handle_out = handle;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_capture_status(CUstream stream,
                                                  bool *capturing) {
  if (!capturing)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *capturing = false;
  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  CUresult result = cuStreamIsCapturing(stream, &capture_status);
  if (result == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT) {
    *capturing = true;
    return CUDNN_STATUS_SUCCESS;
  }
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  *capturing = capture_status != CU_STREAM_CAPTURE_STATUS_NONE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_ensure_storage(cudnnHandle_t handle) {
  if (handle->runtime_error_host && handle->runtime_error_device)
    return CUDNN_STATUS_SUCCESS;

  void *host = NULL;
  CUresult result = cuMemHostAlloc(&host, sizeof(uint32_t), 0);
  if (result != CUDA_SUCCESS)
    return result == CUDA_ERROR_OUT_OF_MEMORY
               ? CUDNN_STATUS_ALLOC_FAILED : CUDNN_STATUS_MAPPING_ERROR;
  if (!host || (uintptr_t)host % _Alignof(uint32_t) != 0) {
    (void)cuMemFreeHost(host);
    return CUDNN_STATUS_MAPPING_ERROR;
  }

  CUdeviceptr device = 0;
  result = cuMemHostGetDevicePointer_v2(&device, host, 0);
  if (result != CUDA_SUCCESS || !device || device % _Alignof(uint32_t) != 0) {
    (void)cuMemFreeHost(host);
    return CUDNN_STATUS_MAPPING_ERROR;
  }
  *(volatile uint32_t *)host = 0;
  handle->runtime_error_host = host;
  handle->runtime_error_device = device;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnRuntimeErrorStream *runtime_error_find_stream(
    cudnnHandle_t handle, CUstream stream) {
  for (cudnnRuntimeErrorStream *item = handle->runtime_error_streams;
       item; item = item->next)
    if (item->stream == stream)
      return item;
  return NULL;
}

static cudnnStatus_t runtime_error_ensure_stream(cudnnHandle_t handle,
                                                 CUstream stream,
                                                 cudnnRuntimeErrorStream **out) {
  if (!out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *out = runtime_error_find_stream(handle, stream);
  if (*out)
    return CUDNN_STATUS_SUCCESS;

  cudnnRuntimeErrorStream *item = calloc(1, sizeof(*item));
  if (!item)
    return CUDNN_STATUS_ALLOC_FAILED;
  item->stream = stream;
  CUresult result = cuEventCreate(&item->event, CU_EVENT_DISABLE_TIMING);
  if (result != CUDA_SUCCESS) {
    free(item);
    return map_driver_error(result);
  }
  item->next = handle->runtime_error_streams;
  handle->runtime_error_streams = item;
  *out = item;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_prepare_batchnorm(
    cudnnHandle_t handle, uint64_t *device_pointer) {
  if (!device_pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *device_pointer = 0;
  CUstream stream = (CUstream)handle->stream;
  bool captured = false;
  cudnnStatus_t status = runtime_error_capture_status(stream, &captured);
  if (status != CUDNN_STATUS_SUCCESS || captured)
    return status;
  status = runtime_error_ensure_storage(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnRuntimeErrorStream *slot = NULL;
  status = runtime_error_ensure_stream(handle, stream, &slot);
  if (status == CUDNN_STATUS_SUCCESS)
    *device_pointer = handle->runtime_error_device;
  return status;
}

static cudnnStatus_t runtime_error_record_batchnorm(cudnnHandle_t handle,
                                                    CUstream stream) {
  cudnnRuntimeErrorStream *slot = runtime_error_find_stream(handle, stream);
  if (!slot)
    return CUDNN_STATUS_INTERNAL_ERROR;
  CUresult result = cuEventRecord(slot->event, stream);
  if (result == CUDA_SUCCESS) {
    slot->recorded = true;
    return CUDNN_STATUS_SUCCESS;
  }

  /* The launch is already queued. Synchronize this stream before any query is
   * allowed to read its host-visible status word. */
  const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
  CUresult synchronized = cuStreamSynchronize(stream);
  nvk_cudnn_api_lock_resume(lock_depth);
  if (synchronized != CUDA_SUCCESS) {
    handle->runtime_error_poisoned = true;
    return map_driver_error(synchronized);
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_ensure_query_event(cudnnHandle_t handle) {
  if (handle->runtime_error_query_event)
    return CUDNN_STATUS_SUCCESS;
  CUresult result = cuEventCreate(&handle->runtime_error_query_event,
                                  CU_EVENT_DISABLE_TIMING);
  return map_driver_error(result);
}

static cudnnStatus_t runtime_error_check_diagnostic_events(
    cudnnHandle_t handle, bool wait, bool *ready) {
  if (!ready)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *ready = true;
  for (cudnnRuntimeErrorStream *item = handle->runtime_error_streams;
       item; item = item->next) {
    if (!item->recorded)
      continue;
    CUresult result;
    if (wait) {
      const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
      result = cuEventSynchronize(item->event);
      nvk_cudnn_api_lock_resume(lock_depth);
    } else {
      result = cuEventQuery(item->event);
    }
    if (result == CUDA_ERROR_NOT_READY) {
      *ready = false;
      return CUDNN_STATUS_SUCCESS;
    }
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_clear_streams(cudnnHandle_t handle) {
  cudnnRuntimeErrorStream **link = &handle->runtime_error_streams;
  while (*link) {
    cudnnRuntimeErrorStream *item = *link;
    CUresult result = cuEventDestroy_v2(item->event);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    *link = item->next;
    free(item);
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_read_and_clear(cudnnHandle_t handle,
                                                 cudnnStatus_t *status_out) {
  if (!status_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  bool ready = false;
  cudnnStatus_t status = runtime_error_check_diagnostic_events(
      handle, false, &ready);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!ready) {
    *status_out = CUDNN_STATUS_RUNTIME_IN_PROGRESS;
    return CUDNN_STATUS_SUCCESS;
  }

  status = runtime_error_clear_streams(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const uint32_t raw = handle->runtime_error_host
      ? *(volatile uint32_t *)handle->runtime_error_host : 0;
  /* This is the only CPU reset of the mapped GPU status word. The completed
   * diagnostic events above guarantee no queued producer can race this store. */
  if (handle->runtime_error_host)
    *(volatile uint32_t *)handle->runtime_error_host = 0;
  if (raw == (uint32_t)CUDNN_STATUS_SUCCESS)
    *status_out = CUDNN_STATUS_SUCCESS;
  else if (raw == (uint32_t)CUDNN_STATUS_RUNTIME_FP_OVERFLOW)
    *status_out = CUDNN_STATUS_RUNTIME_FP_OVERFLOW;
  else
    *status_out = CUDNN_STATUS_INTERNAL_ERROR;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t runtime_error_release(cudnnHandle_t handle) {
  cudnnStatus_t status = runtime_error_clear_streams(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (handle->runtime_error_query_event) {
    CUresult result = cuEventDestroy_v2(handle->runtime_error_query_event);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    handle->runtime_error_query_event = NULL;
  }
  if (handle->runtime_error_host) {
    CUresult result = cuMemFreeHost(handle->runtime_error_host);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    handle->runtime_error_host = NULL;
    handle->runtime_error_device = 0;
  }
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_convolution_output_axis(
    int64_t input, int64_t filter, int64_t pre, int64_t post,
    int64_t stride, int64_t dilation, int *output) {
  if (input <= 0 || filter <= 0 || pre < 0 || post < 0 || stride <= 0 || dilation <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (input > INT_MAX || filter > INT_MAX || pre > INT_MAX || post > INT_MAX ||
      stride > INT_MAX || dilation > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED;

  const int64_t padded = input + pre + post;
  const int64_t filter_span = (filter - 1) * dilation;
  if (padded <= filter_span)
    return CUDNN_STATUS_BAD_PARAM;
  const int64_t result = (padded - 1 - filter_span) / stride + 1;
  if (result > INT_MAX || (result - 1) * stride + filter_span > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED;
  *output = (int)result;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t compute_output_dims(
    const cudnnConvolutionDescriptor_t conv, const cudnnTensorDescriptor_t input,
    const cudnnFilterDescriptor_t filter, int output[5]) {
  if (!conv || !input || !filter || !conv->configured || !input->configured ||
      !filter->configured)
    return CUDNN_STATUS_BAD_PARAM;
  if (input->rank != conv->spatial_rank + 2 || input->rank != filter->rank)
    return CUDNN_STATUS_BAD_PARAM;
  if (conv->compute_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (input->c % conv->group_count != 0 ||
      filter->dimensions[1] != input->c / conv->group_count ||
      filter->dimensions[0] % conv->group_count != 0)
    return CUDNN_STATUS_BAD_PARAM;

  int dimensions[5], strides[5];
  tensor_shape(input, dimensions, strides);
  output[0] = input->n;
  output[1] = filter->dimensions[0];
  for (int axis = 0; axis < conv->spatial_rank; ++axis) {
    cudnnStatus_t status = nvk_cudnn_convolution_output_axis(
        dimensions[axis + 2], filter->dimensions[axis + 2],
        conv->pre_padding[axis], conv->post_padding[axis], conv->stride[axis],
        conv->dilation[axis], &output[axis + 2]);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  size_t elements;
  return checked_elements(input->rank, output, &elements)
             ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED;
}

static void fill_conv_params(nvk_cudnn_conv2d_params *params, const void *x,
                             const void *w, const void *y,
                             cudnnTensorDescriptor_t xd,
                             cudnnFilterDescriptor_t wd,
                             cudnnTensorDescriptor_t yd,
                             cudnnConvolutionDescriptor_t conv,
                             const void *alpha, const void *beta,
                             int mode_bits) {
  memset(params, 0, sizeof(*params));
  params->x = (uint64_t)(uintptr_t)x;
  params->w = (uint64_t)(uintptr_t)w;
  params->y = (uint64_t)(uintptr_t)y;
  params->n = xd->n;
  params->c = xd->c;
  params->h = xd->h;
  params->width = xd->w;
  params->k = wd->dimensions[0];
  params->r = wd->dimensions[2];
  params->s = wd->dimensions[3];
  params->out_h = yd->h;
  params->out_w = yd->w;
  params->stride_h = conv->stride[0];
  params->stride_w = conv->stride[1];
  params->pad_h = conv->pre_padding[0];
  params->pad_w = conv->pre_padding[1];
  params->dilation_h = conv->dilation[0];
  params->dilation_w = conv->dilation[1];
  params->groups = conv->group_count;
  params->mode =
      (conv->mode == CUDNN_CONVOLUTION ? 1 : 0) | mode_bits;
  memcpy(&params->alpha, alpha, sizeof(params->alpha));
  memcpy(&params->beta, beta, sizeof(params->beta));
}

static CUresult load_single_parameter_kernel(CUmodule module, const char *entry,
                                   size_t expected_bytes, CUfunction *function) {
  CUresult result = cuModuleGetFunction(function, module, entry);
  uint32_t count;
  if (result == CUDA_SUCCESS)
    result = nvkCuFunctionGetParameterCount(*function, &count);
  if (result != CUDA_SUCCESS)
    return result;
  if (count != 1)
    return CUDA_ERROR_INVALID_IMAGE;
  size_t offset, bytes;
  result = cuFuncGetParamInfo(*function, 0, &offset, &bytes);
  if (result != CUDA_SUCCESS)
    return result;
  return offset == 0 && bytes == expected_bytes
             ? CUDA_SUCCESS : CUDA_ERROR_INVALID_IMAGE;
}

static cudnnStatus_t prepare_graph_kernel(CUmodule module, const char *entry,
                                          size_t bytes, CUfunction *cached) {
  if (*cached)
    return CUDNN_STATUS_SUCCESS;
  CUfunction function = NULL;
  CUresult result = load_single_parameter_kernel(module, entry, bytes, &function);
  if (result != CUDA_SUCCESS)
    return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED : map_driver_error(result);
  *cached = function;
  return CUDNN_STATUS_SUCCESS;
}

typedef struct convolution_storage {
  cudnnDataType_t first, second, destination;
} convolution_storage;

static convolution_storage get_convolution_storage(
    cudnnDataType_t x, cudnnDataType_t w, cudnnDataType_t y,
    nvk_cudnn_convolution_direction direction) {
  if (direction == NVK_CUDNN_CONV_INPUT_GRADIENT)
    return (convolution_storage){w, y, x};
  if (direction == NVK_CUDNN_CONV_FILTER_GRADIENT)
    return (convolution_storage){x, y, w};
  return (convolution_storage){x, w, y};
}

bool nvk_cudnn_convolution_supports_storage(
    cudnnDataType_t x, cudnnDataType_t w, cudnnDataType_t y,
    nvk_cudnn_convolution_direction direction, bool mixed) {
  const convolution_storage types = get_convolution_storage(x, w, y, direction);
  return nvk_cudnn_float_storage_bytes(types.first) != 0 &&
         types.first == types.second &&
         (types.destination == types.first || (mixed && types.destination == CUDNN_DATA_FLOAT));
}

static cudnnStatus_t convolution_function(cudnnHandle_t handle,
    cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd,
    cudnnTensorDescriptor_t yd, nvk_cudnn_convolution_direction direction,
    bool *strided, CUfunction *function) {
  const convolution_storage types = get_convolution_storage(
      xd->data_type, wd->data_type, yd->data_type, direction);
  const bool mixed = types.destination != types.first;
  const size_t index = types.first == CUDNN_DATA_FLOAT ? 0 :
                       (types.first == CUDNN_DATA_HALF ? 1u : 2u) + (mixed ? 2u : 0u);
  if (xd->rank == 5) {
    *strided = true;
    return ensure_volume_convolution(handle, direction, index, function);
  }
  *strided = types.first != CUDNN_DATA_FLOAT ||
      wd->format != CUDNN_TENSOR_NCHW ||
      !has_contiguous_nchw_strides(xd) || !has_contiguous_nchw_strides(yd);
  const bool backward = direction != NVK_CUDNN_CONV_FORWARD;
  if (backward) {
    cudnnStatus_t status = ensure_backward_state(handle);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (!*strided) {
    *function = backward ? handle->backward_function : handle->function;
    return CUDNN_STATUS_SUCCESS;
  }

  static const char *const entries[2][5] = {
      {"nvk_cudnn_conv2d_f32_v3", "nvk_cudnn_conv2d_f16_v3",
       "nvk_cudnn_conv2d_bf16_v3", "nvk_cudnn_conv2d_f16_f32_v3",
       "nvk_cudnn_conv2d_bf16_f32_v3"},
      {"nvk_cudnn_conv2d_backward_f32_v3", "nvk_cudnn_conv2d_backward_f16_v3",
       "nvk_cudnn_conv2d_backward_bf16_v3", "nvk_cudnn_conv2d_backward_f16_f32_v3",
       "nvk_cudnn_conv2d_backward_bf16_f32_v3"}};
  CUfunction *cached = (backward ? handle->strided_backward
                                  : handle->strided_forward) + index;
  if (!*cached) {
    CUfunction loaded = NULL;
    CUresult result = load_single_parameter_kernel(
        backward ? handle->backward_module : handle->module,
        entries[backward][index], sizeof(nvk_cudnn_conv2d_strided_params), &loaded);
    if (result != CUDA_SUCCESS)
      return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                             : map_driver_error(result);
    *cached = loaded;
  }
  *function = *cached;
  return CUDNN_STATUS_SUCCESS;
}

static nvk_cudnn_conv3d_tensor conv3d_tensor(
    cudnnTensorDescriptor_t descriptor, const void *pointer) {
  int dimensions[5], strides[5];
  tensor_shape(descriptor, dimensions, strides);
  nvk_cudnn_conv3d_tensor tensor = {.address = (uint64_t)(uintptr_t)pointer};
  for (int axis = 0; axis < 5; ++axis) {
    tensor.dimensions[axis] = (uint32_t)dimensions[axis];
    tensor.strides[axis] = (uint32_t)strides[axis];
  }
  return tensor;
}

static cudnnStatus_t launch_conv_kernel(
    cudnnHandle_t handle, const void *x, const void *w, const void *y,
    cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd,
    cudnnTensorDescriptor_t yd, cudnnConvolutionDescriptor_t conv,
    const void *alpha, const void *beta,
    nvk_cudnn_convolution_direction direction, uint64_t outputs) {
  bool strided;
  CUfunction function;
  cudnnStatus_t status = convolution_function(
      handle, xd, wd, yd, direction, &strided, &function);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  nvk_cudnn_conv2d_strided_params params2d;
  nvk_cudnn_conv3d_params params3d;
  void *argument;
  if (xd->rank == 5) {
    memset(&params3d, 0, sizeof(params3d));
    params3d.x = conv3d_tensor(xd, x);
    params3d.y = conv3d_tensor(yd, y);
    params3d.w.address = (uint64_t)(uintptr_t)w;
    for (int axis = 0; axis < 5; ++axis)
      params3d.w.dimensions[axis] = (uint32_t)wd->dimensions[axis];
    memcpy(params3d.w.strides, wd->strides, sizeof(params3d.w.strides));
    memcpy(params3d.padding, conv->pre_padding, sizeof(params3d.padding));
    memcpy(params3d.stride, conv->stride, sizeof(params3d.stride));
    memcpy(params3d.dilation, conv->dilation, sizeof(params3d.dilation));
    params3d.groups = (uint32_t)conv->group_count;
    params3d.flip = conv->mode == CUDNN_CONVOLUTION;
    memcpy(&params3d.alpha, alpha, sizeof(params3d.alpha));
    memcpy(&params3d.beta, beta, sizeof(params3d.beta));
    argument = &params3d;
  } else {
    fill_conv_params(&params2d.base, x, w, y, xd, wd, yd, conv, alpha, beta,
                     direction == NVK_CUDNN_CONV_FILTER_GRADIENT ? 2 : 0);
    argument = &params2d.base;
    if (strided) {
      tensor_copy_strides(xd, params2d.x_strides);
      memcpy(params2d.w_strides, wd->strides, sizeof(params2d.w_strides));
      tensor_copy_strides(yd, params2d.y_strides);
      argument = &params2d;
    }
  }

  void *kernel_params[] = {argument};
  unsigned int grid = (unsigned int)((outputs + 127) / 128);
  return map_driver_error(cuLaunchKernel(
      function, grid, 1, 1, 128, 1, 1, 0, (CUstream)handle->stream,
      kernel_params, NULL));
}

static bool find_library_kernel_path(
    char *path, size_t capacity, const char *environment_variable,
    const char *const *candidates, size_t candidate_count,
    bool reject_invalid_override) {
  const char *override = getenv(environment_variable);
  if (override && *override) {
    if (strlen(override) < capacity && access(override, R_OK) == 0 &&
        snprintf(path, capacity, "%s", override) > 0)
      return true;
    if (reject_invalid_override)
      return false;
  }
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnCreate, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  for (size_t index = 0; index < candidate_count; ++index) {
    int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t ensure_volume_convolution(
    cudnnHandle_t handle, nvk_cudnn_convolution_direction direction,
    size_t index, CUfunction *function) {
  static const char *const candidates[] = {
      "../kernels/cudnn/conv3d.sm_86.cubin",
      "../../kernels/cudnn/conv3d.sm_86.cubin",
      "../cuda/kernels/cudnn/conv3d.sm_86.cubin",
      "kernels/cudnn/conv3d.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/conv3d.sm_86.cubin"};
  static const char *const entries[3][5] = {
      {"nvk_cudnn_conv3d_fwd_f32", "nvk_cudnn_conv3d_fwd_f16", "nvk_cudnn_conv3d_fwd_bf16",
       "nvk_cudnn_conv3d_fwd_f16_f32", "nvk_cudnn_conv3d_fwd_bf16_f32"},
      {"nvk_cudnn_conv3d_dx_f32", "nvk_cudnn_conv3d_dx_f16", "nvk_cudnn_conv3d_dx_bf16",
       "nvk_cudnn_conv3d_dx_f16_f32", "nvk_cudnn_conv3d_dx_bf16_f32"},
      {"nvk_cudnn_conv3d_dw_f32", "nvk_cudnn_conv3d_dw_f16", "nvk_cudnn_conv3d_dw_bf16",
       "nvk_cudnn_conv3d_dw_f16_f32", "nvk_cudnn_conv3d_dw_bf16_f32"}};
  if (!handle->volume_convolution_module) {
    char path[PATH_MAX];
    if (!find_library_kernel_path(path, sizeof(path), "NVK_CUDNN_CONV3D_CUBIN",
                                  candidates, sizeof(candidates) / sizeof(candidates[0]), true))
      return CUDNN_STATUS_NOT_SUPPORTED;
    CUresult result = cuModuleLoad(&handle->volume_convolution_module, path);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  CUfunction *cached = &handle->volume_convolution_functions[direction][index];
  if (!*cached) {
    CUfunction loaded = NULL;
    CUresult result = load_single_parameter_kernel(handle->volume_convolution_module,
        entries[direction][index], sizeof(nvk_cudnn_conv3d_params), &loaded);
    if (result != CUDA_SUCCESS)
      return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                             : map_driver_error(result);
    *cached = loaded;
  }
  *function = *cached;
  return CUDNN_STATUS_SUCCESS;
}

static bool find_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/conv2d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/conv2d_f32.sm_86.cubin",
      "kernels/cudnn/conv2d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/conv2d_f32.sm_86.cubin"};
  return find_library_kernel_path(path, capacity, CUDNN_KERNEL_ENV, candidates,
                                  sizeof(candidates) / sizeof(candidates[0]),
                                  false);
}

static bool find_softmax_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/softmax_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/softmax_f32.sm_86.cubin",
      "kernels/cudnn/softmax_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/softmax_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_SOFTMAX_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static bool find_activation_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/activation_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/activation_f32.sm_86.cubin",
      "kernels/cudnn/activation_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/activation_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_ACTIVATION_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static bool find_pooling_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/pooling_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/pooling_f32.sm_86.cubin",
      "kernels/cudnn/pooling_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/pooling_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_POOLING_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static bool find_op_tensor_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/op_tensor_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/op_tensor_f32.sm_86.cubin",
      "kernels/cudnn/op_tensor_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/op_tensor_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_OP_TENSOR_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static cudnnStatus_t ensure_op_tensor_kernel(cudnnHandle_t handle) {
  if (!handle->op_tensor_module) {
    char path[PATH_MAX];
    if (!find_op_tensor_kernel_path(path, sizeof(path)))
      return CUDNN_STATUS_NOT_SUPPORTED;
    CUresult result = cuModuleLoad(&handle->op_tensor_module, path);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  if (!handle->op_tensor_function) {
    CUfunction function = NULL;
    CUresult result = load_single_parameter_kernel(
        handle->op_tensor_module, CUDNN_OP_TENSOR_KERNEL_NAME,
        sizeof(nvk_cudnn_op_tensor_f32_params), &function);
    if (result != CUDA_SUCCESS)
      return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                             : map_driver_error(result);
    handle->op_tensor_function = function;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ensure_tensor_fill_kernel(cudnnHandle_t handle) {
  cudnnStatus_t status = ensure_op_tensor_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle->tensor_fill_function) {
    CUfunction function = NULL;
    CUresult result = load_single_parameter_kernel(
        handle->op_tensor_module, CUDNN_TENSOR_FILL_KERNEL_NAME,
        sizeof(nvk_cudnn_tensor_fill_f32_params), &function);
    if (result != CUDA_SUCCESS)
      return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                             : map_driver_error(result);
    handle->tensor_fill_function = function;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ensure_tensor_update_kernel(cudnnHandle_t handle) {
  cudnnStatus_t status = ensure_op_tensor_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle->tensor_update_function) {
    CUfunction function = NULL;
    CUresult result = load_single_parameter_kernel(
        handle->op_tensor_module, CUDNN_TENSOR_UPDATE_KERNEL_NAME,
        sizeof(nvk_cudnn_tensor_update_f32_params), &function);
    if (result != CUDA_SUCCESS)
      return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                             : map_driver_error(result);
    handle->tensor_update_function = function;
  }
  return CUDNN_STATUS_SUCCESS;
}

static bool find_transform_tensor_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/transform_tensor_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/transform_tensor_f32.sm_86.cubin",
      "kernels/cudnn/transform_tensor_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/transform_tensor_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_TRANSFORM_TENSOR_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static cudnnStatus_t ensure_transform_tensor_kernel(cudnnHandle_t handle) {
  if (handle->transform_tensor_function)
    return CUDNN_STATUS_SUCCESS;

  char path[PATH_MAX];
  if (!find_transform_tensor_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUfunction function = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result == CUDA_SUCCESS)
    result = load_single_parameter_kernel(
        module, CUDNN_TRANSFORM_TENSOR_KERNEL_NAME,
        sizeof(nvk_cudnn_transform_tensor_params), &function);
  if (result != CUDA_SUCCESS) {
    if (module)
      (void)cuModuleUnload(module);
    return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                           : map_driver_error(result);
  }
  handle->transform_tensor_module = module;
  handle->transform_tensor_function = function;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ensure_transform_tensor_rank5_kernel(
    cudnnHandle_t handle) {
  if (handle->transform_tensor_rank5_function)
    return CUDNN_STATUS_SUCCESS;
  cudnnStatus_t status = ensure_transform_tensor_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUresult result = load_single_parameter_kernel(
      handle->transform_tensor_module, CUDNN_TRANSFORM_TENSOR_RANK5_KERNEL_NAME,
      sizeof(nvk_cudnn_transform_tensor_rank5_params),
      &handle->transform_tensor_rank5_function);
  if (result == CUDA_ERROR_NOT_FOUND)
    return CUDNN_STATUS_NOT_SUPPORTED;
  return result == CUDA_SUCCESS ? CUDNN_STATUS_SUCCESS : map_driver_error(result);
}

static void unlink_handle(cudnnHandle_t handle) {
  cudnnHandle_t *link = &g_handles;
  while (*link && *link != handle)
    link = &(*link)->next;
  if (*link)
    *link = handle->next;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreate(cudnnHandle_t *handle_out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle_out)
    return CUDNN_STATUS_BAD_PARAM;

  cudaError_t cuda_error = cudaFree(NULL);
  if (cuda_error != cudaSuccess)
    return map_cuda_error(cuda_error);
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS || !context)
    return map_driver_error(
        result != CUDA_SUCCESS ? result : CUDA_ERROR_INVALID_CONTEXT);

  cudnnHandle_t handle = calloc(1, sizeof(*handle));
  if (!handle)
    return CUDNN_STATUS_ALLOC_FAILED;
  handle->magic = CUDNN_HANDLE_MAGIC;
  handle->owner = pthread_self();
  handle->context = context;

  char path[PATH_MAX];
  if (!find_kernel_path(path, sizeof(path))) {
    free(handle);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  result = cuModuleLoad(&handle->module, path);
  if (result == CUDA_SUCCESS)
    result = load_single_parameter_kernel(handle->module, CUDNN_KERNEL_NAME,
                                sizeof(nvk_cudnn_conv2d_params), &handle->function);
  if (result != CUDA_SUCCESS) {
    if (handle->module)
      cuModuleUnload(handle->module);
    handle->magic = 0;
    free(handle);
    return map_driver_error(result);
  }
  handle->next = g_handles;
  g_handles = handle;
  *handle_out = handle;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_from_blas_status(cublasStatus_t status) {
  switch (status) {
  case CUBLAS_STATUS_SUCCESS: return CUDNN_STATUS_SUCCESS;
  case CUBLAS_STATUS_NOT_INITIALIZED: return CUDNN_STATUS_NOT_INITIALIZED;
  case CUBLAS_STATUS_INVALID_VALUE: return CUDNN_STATUS_BAD_PARAM;
  case CUBLAS_STATUS_ALLOC_FAILED: return CUDNN_STATUS_ALLOC_FAILED;
  case CUBLAS_STATUS_ARCH_MISMATCH: return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  case CUBLAS_STATUS_NOT_SUPPORTED: return CUDNN_STATUS_NOT_SUPPORTED;
  default: return CUDNN_STATUS_EXECUTION_FAILED_CUBLAS;
  }
}

cudnnStatus_t nvk_cudnn_prepare_matmul(cudnnHandle_t candidate,
                                       cublasHandle_t *blas) {
  cudnnHandle_t handle;
  if (!blas)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *blas = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle->matmul_handle) {
    cublasStatus_t result = cublasCreate_v2(&handle->matmul_handle);
    if (result != CUBLAS_STATUS_SUCCESS)
      return nvk_cudnn_from_blas_status(result);
  }
  cublasStatus_t result = cublasSetStream_v2(handle->matmul_handle, handle->stream);
  if (result == CUBLAS_STATUS_SUCCESS)
    *blas = handle->matmul_handle;
  return nvk_cudnn_from_blas_status(result);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroy(cudnnHandle_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
  CUresult result = cuCtxSynchronize();
  nvk_cudnn_api_lock_resume(lock_depth);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  status = runtime_error_release(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (handle->matmul_handle) {
    cublasStatus_t cleanup = cublasDestroy_v2(handle->matmul_handle);
    if (cleanup != CUBLAS_STATUS_SUCCESS)
      return nvk_cudnn_from_blas_status(cleanup);
    handle->matmul_handle = NULL;
  }
  cudnnStatus_t backward_cleanup_status = unload_backward_state(handle);
  cudnnStatus_t backward_fft_cleanup_status =
      unload_backward_fft_state(handle);
  cudnnStatus_t softmax_cleanup_status = unload_softmax_state(handle);
  cudnnStatus_t activation_cleanup_status = unload_activation_state(handle);
  cudnnStatus_t pooling_cleanup_status = unload_pooling_state(handle);
  CUresult transform_tensor_cleanup = handle->transform_tensor_module
      ? cuModuleUnload(handle->transform_tensor_module) : CUDA_SUCCESS;
  CUresult op_tensor_cleanup = handle->op_tensor_module
      ? cuModuleUnload(handle->op_tensor_module) : CUDA_SUCCESS;
  CUresult volume_convolution_cleanup = handle->volume_convolution_module
      ? cuModuleUnload(handle->volume_convolution_module) : CUDA_SUCCESS;
  CUresult bias_gradient_cleanup = handle->bias_gradient_module
      ? cuModuleUnload(handle->bias_gradient_module) : CUDA_SUCCESS;
  CUresult bn_cleanup = handle->bn_inference_module
                            ? cuModuleUnload(handle->bn_inference_module)
                            : CUDA_SUCCESS;
  CUresult training_cleanup = handle->bn_training_module
                                  ? cuModuleUnload(handle->bn_training_module)
                                  : CUDA_SUCCESS;
  CUresult graph_bn_cleanup = handle->bn_graph_module
      ? cuModuleUnload(handle->bn_graph_module) : CUDA_SUCCESS;
  CUresult sdpa_backward_cleanup = handle->sdpa_backward_module
      ? cuModuleUnload(handle->sdpa_backward_module) : CUDA_SUCCESS;
  CUresult sdpa_forward_cleanup = handle->sdpa_forward_module
      ? cuModuleUnload(handle->sdpa_forward_module) : CUDA_SUCCESS;
  CUresult norm_forward_cleanup = handle->norm_forward_module
      ? cuModuleUnload(handle->norm_forward_module) : CUDA_SUCCESS;
  CUresult norm_backward_cleanup = handle->norm_backward_module
      ? cuModuleUnload(handle->norm_backward_module) : CUDA_SUCCESS;
  CUresult resample_cleanup = CUDA_SUCCESS;
  for (size_t i = 0; i < sizeof(handle->resample_modules) / sizeof(handle->resample_modules[0]); ++i) {
    if (handle->resample_modules[i]) {
      CUresult result = cuModuleUnload(handle->resample_modules[i]);
      if (resample_cleanup == CUDA_SUCCESS)
        resample_cleanup = result;
    }
  }
  unlink_handle(handle);
  handle->magic = 0;
  CUresult module_result = cuModuleUnload(handle->module);
  free(handle);
  if (backward_cleanup_status != CUDNN_STATUS_SUCCESS)
    return backward_cleanup_status;
  if (backward_fft_cleanup_status != CUDNN_STATUS_SUCCESS)
    return backward_fft_cleanup_status;
  if (softmax_cleanup_status != CUDNN_STATUS_SUCCESS)
    return softmax_cleanup_status;
  if (activation_cleanup_status != CUDNN_STATUS_SUCCESS)
    return activation_cleanup_status;
  if (pooling_cleanup_status != CUDNN_STATUS_SUCCESS)
    return pooling_cleanup_status;
  if (op_tensor_cleanup != CUDA_SUCCESS)
    return map_driver_error(op_tensor_cleanup);
  if (transform_tensor_cleanup != CUDA_SUCCESS)
    return map_driver_error(transform_tensor_cleanup);
  if (volume_convolution_cleanup != CUDA_SUCCESS)
    return map_driver_error(volume_convolution_cleanup);
  if (bias_gradient_cleanup != CUDA_SUCCESS)
    return map_driver_error(bias_gradient_cleanup);
  if (bn_cleanup != CUDA_SUCCESS)
    return map_driver_error(bn_cleanup);
  if (training_cleanup != CUDA_SUCCESS)
    return map_driver_error(training_cleanup);
  if (graph_bn_cleanup != CUDA_SUCCESS)
    return map_driver_error(graph_bn_cleanup);
  if (sdpa_backward_cleanup != CUDA_SUCCESS)
    return map_driver_error(sdpa_backward_cleanup);
  if (sdpa_forward_cleanup != CUDA_SUCCESS)
    return map_driver_error(sdpa_forward_cleanup);
  if (norm_forward_cleanup != CUDA_SUCCESS)
    return map_driver_error(norm_forward_cleanup);
  if (norm_backward_cleanup != CUDA_SUCCESS)
    return map_driver_error(norm_backward_cleanup);
  if (resample_cleanup != CUDA_SUCCESS)
    return map_driver_error(resample_cleanup);
  return map_driver_error(module_result);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetStream(cudnnHandle_t candidate,
                                                  cudaStream_t stream) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (stream) {
    unsigned int flags = 0;
    CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  handle->stream = stream;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetStream(cudnnHandle_t candidate,
                                                  cudaStream_t *stream_out) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!stream_out)
    return CUDNN_STATUS_BAD_PARAM;
  *stream_out = handle->stream;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnQueryRuntimeError(
    cudnnHandle_t candidate, cudnnStatus_t *rstatus,
    cudnnErrQueryMode_t mode, cudnnRuntimeTag_t *tag) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!rstatus)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (tag || (mode != CUDNN_ERRQUERY_RAWCODE &&
              mode != CUDNN_ERRQUERY_NONBLOCKING &&
              mode != CUDNN_ERRQUERY_BLOCKING))
    return CUDNN_STATUS_BAD_PARAM;
  if (handle->runtime_error_poisoned)
    return CUDNN_STATUS_INTERNAL_ERROR;

  if (mode == CUDNN_ERRQUERY_RAWCODE) {
    bool ready = false;
    status = runtime_error_check_diagnostic_events(handle, false, &ready);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    if (!ready) {
      *rstatus = CUDNN_STATUS_RUNTIME_IN_PROGRESS;
      return CUDNN_STATUS_SUCCESS;
    }
    return runtime_error_read_and_clear(handle, rstatus);
  }

  CUstream stream = (CUstream)handle->stream;
  bool capturing = false;
  status = runtime_error_capture_status(stream, &capturing);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (capturing)
    return CUDNN_STATUS_NOT_SUPPORTED;
  status = runtime_error_ensure_query_event(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  CUresult result = cuEventRecord(handle->runtime_error_query_event, stream);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (mode == CUDNN_ERRQUERY_NONBLOCKING) {
    result = cuEventQuery(handle->runtime_error_query_event);
    if (result == CUDA_ERROR_NOT_READY) {
      *rstatus = CUDNN_STATUS_RUNTIME_IN_PROGRESS;
      return CUDNN_STATUS_SUCCESS;
    }
  } else {
    const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
    result = cuEventSynchronize(handle->runtime_error_query_event);
    nvk_cudnn_api_lock_resume(lock_depth);
  }
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  bool ready = false;
  status = runtime_error_check_diagnostic_events(
      handle, mode == CUDNN_ERRQUERY_BLOCKING, &ready);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!ready) {
    *rstatus = CUDNN_STATUS_RUNTIME_IN_PROGRESS;
    return CUDNN_STATUS_SUCCESS;
  }
  return runtime_error_read_and_clear(handle, rstatus);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!out)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnTensorDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc)
    return CUDNN_STATUS_ALLOC_FAILED;
  desc->next = g_tensors;
  g_tensors = desc;
  *out = desc;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t desc = find_tensor(candidate);
  if (!desc)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnTensorDescriptor_t *link = &g_tensors;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t set_tensor_nd(cudnnTensorDescriptor_t desc,
                                   cudnnTensorFormat_t format, cudnnDataType_t data_type,
                                   int rank, const int dimensions[], const int strides[]) {
  if (!desc || !dimensions || !strides || rank < 3)
    return CUDNN_STATUS_BAD_PARAM;
  if (rank > 5 || !nvk_cudnn_float_storage_bytes(data_type))
    return CUDNN_STATUS_NOT_SUPPORTED;
  uint64_t span;
  cudnnStatus_t status = checked_tensor_span(rank, dimensions, strides, &span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  desc->rank = rank;
  desc->n = dimensions[0];
  desc->c = dimensions[1];
  desc->d = rank == 5 ? dimensions[2] : 1;
  desc->h = rank >= 4 ? dimensions[rank - 2] : 1;
  desc->w = dimensions[rank - 1];
  desc->n_stride = strides[0];
  desc->c_stride = strides[1];
  desc->d_stride = rank == 5 ? strides[2] : 0;
  desc->h_stride = rank >= 4 ? strides[rank - 2] : 0;
  desc->w_stride = strides[rank - 1];
  desc->data_type = data_type;
  desc->format = format;
  desc->configured = true;
  desc->empty_weight = false;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_set_empty_weight_tensor(cudnnTensorDescriptor_t candidate) {
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t desc = find_tensor(candidate);
  if (!desc)
    return CUDNN_STATUS_BAD_PARAM;
  /* Weight queries expose the zero shape to metadata readers only. */
  *desc = (struct cudnnTensorStruct){
      .rank = 3, .data_type = CUDNN_DATA_FLOAT, .format = CUDNN_TENSOR_NCHW,
      .empty_weight = true, .next = desc->next};
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t candidate, cudnnDataType_t data_type,
    int rank, const int dimensions[], const int strides[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return set_tensor_nd(find_tensor(candidate), CUDNN_TENSOR_NCHW,
                       data_type, rank, dimensions, strides);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t candidate, cudnnTensorFormat_t format,
    cudnnDataType_t data_type, int rank, const int dimensions[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t desc = find_tensor(candidate);
  if (!desc || !dimensions || rank < 3)
    return CUDNN_STATUS_BAD_PARAM;
  if (rank > 5 || (format != CUDNN_TENSOR_NCHW && format != CUDNN_TENSOR_NHWC))
    return CUDNN_STATUS_NOT_SUPPORTED;

  int order[5] = {0, 1, 2, 3, 4};
  if (format == CUDNN_TENSOR_NHWC) {
    for (int i = 1; i < rank - 1; ++i)
      order[i] = i + 1;
    order[rank - 1] = 1;
  }
  int strides[5];
  uint64_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    const int axis = order[i];
    if (dimensions[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
    if (stride > INT_MAX || stride > CUDNN_TENSOR_MAX_ELEMENTS / (uint64_t)dimensions[axis])
      return CUDNN_STATUS_NOT_SUPPORTED;
    strides[axis] = (int)stride;
    stride *= (uint64_t)dimensions[axis];
  }
  return set_tensor_nd(desc, format, data_type, rank, dimensions, strides);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensor4dDescriptor(
    cudnnTensorDescriptor_t candidate, cudnnTensorFormat_t format,
    cudnnDataType_t data_type, int n, int c, int h, int w) {
  NVK_CUDNN_API_GUARD();
  const int dimensions[] = {n, c, h, w};
  return cudnnSetTensorNdDescriptorEx(candidate, format, data_type, 4, dimensions);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensor4dDescriptorEx(
    cudnnTensorDescriptor_t candidate, cudnnDataType_t data_type, int n, int c,
    int h, int w, int ns, int cs, int hs, int ws) {
  NVK_CUDNN_API_GUARD();
  const int dimensions[] = {n, c, h, w};
  const int strides[] = {ns, cs, hs, ws};
  return cudnnSetTensorNdDescriptor(candidate, data_type, 4, dimensions, strides);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t candidate, int capacity,
    cudnnDataType_t *data_type, int *rank, int dimensions[], int strides[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t desc = find_tensor(candidate);
  if (!desc || (!desc->configured && !desc->empty_weight) ||
      capacity <= 0 || !rank || !data_type ||
      !dimensions || !strides)
    return CUDNN_STATUS_BAD_PARAM;
  int dims[5], steps[5];
  tensor_shape(desc, dims, steps);
  const int count = capacity < desc->rank ? capacity : desc->rank;
  memcpy(dimensions, dims, (size_t)count * sizeof(int));
  memcpy(strides, steps, (size_t)count * sizeof(int));
  *rank = desc->rank;
  *data_type = desc->data_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensor4dDescriptor(
    const cudnnTensorDescriptor_t candidate, cudnnDataType_t *data_type, int *n,
    int *c, int *h, int *w, int *ns, int *cs, int *hs, int *ws) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t desc =
      find_tensor((cudnnTensorDescriptor_t)candidate);
  if (!desc || !desc->configured || desc->rank != 4)
    return CUDNN_STATUS_BAD_PARAM;
  if (data_type)
    *data_type = desc->data_type;
  if (n)
    *n = desc->n;
  if (c)
    *c = desc->c;
  if (h)
    *h = desc->h;
  if (w)
    *w = desc->w;
  if (ns)
    *ns = desc->n_stride;
  if (cs)
    *cs = desc->c_stride;
  if (hs)
    *hs = desc->h_stride;
  if (ws)
    *ws = desc->w_stride;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetTensorSizeInBytes(const cudnnTensorDescriptor_t candidate,
                          size_t *size) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t desc =
      find_tensor((cudnnTensorDescriptor_t)candidate);
  if (!desc || (!desc->configured && !desc->empty_weight) || !size)
    return CUDNN_STATUS_BAD_PARAM;
  if (desc->empty_weight) {
    *size = 0;
    return CUDNN_STATUS_SUCCESS;
  }

  int dimensions[5], strides[5];
  tensor_shape(desc, dimensions, strides);
  uint64_t span_elements;
  status = checked_tensor_span(desc->rank, dimensions, strides, &span_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *size = (size_t)span_elements * nvk_cudnn_float_storage_bytes(desc->data_type);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateOpTensorDescriptor(cudnnOpTensorDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!out) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *out = NULL;
  cudnnOpTensorDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  desc->next = g_op_tensors;
  g_op_tensors = desc;
  *out = desc;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnCreateOpTensorDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyOpTensorDescriptor(cudnnOpTensorDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnOpTensorDescriptor_t desc = find_op_tensor(candidate);
  if (!desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnOpTensorDescriptor_t *link = &g_op_tensors;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnDestroyOpTensorDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetOpTensorDescriptor(cudnnOpTensorDescriptor_t candidate,
                           cudnnOpTensorOp_t op,
                           cudnnDataType_t compute_type,
                           cudnnNanPropagation_t nan_propagation) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnOpTensorDescriptor_t desc = find_op_tensor(candidate);
  if (!desc || op < CUDNN_OP_TENSOR_ADD || op > CUDNN_OP_TENSOR_NOT ||
      (nan_propagation != CUDNN_NOT_PROPAGATE_NAN &&
       nan_propagation != CUDNN_PROPAGATE_NAN)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (compute_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  desc->op = op;
  desc->compute_type = compute_type;
  desc->nan_propagation = nan_propagation;
  desc->configured = true;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnSetOpTensorDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetOpTensorDescriptor(const cudnnOpTensorDescriptor_t candidate,
                           cudnnOpTensorOp_t *op,
                           cudnnDataType_t *compute_type,
                           cudnnNanPropagation_t *nan_propagation) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnOpTensorDescriptor_t desc = find_op_tensor(candidate);
  if (!desc || !desc->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (op)
    *op = desc->op;
  if (compute_type)
    *compute_type = desc->compute_type;
  if (nan_propagation)
    *nan_propagation = desc->nan_propagation;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnGetOpTensorDescriptor", NULL);
  return status;
}

static bool op_tensor_shape_equal(const cudnnTensorDescriptor_t left,
                                  const cudnnTensorDescriptor_t right) {
  if (!left || !right || left->rank != right->rank)
    return false;
  int left_dimensions[5] = {0}, left_strides[5] = {0};
  int right_dimensions[5] = {0}, right_strides[5] = {0};
  tensor_shape(left, left_dimensions, left_strides);
  tensor_shape(right, right_dimensions, right_strides);
  return memcmp(left_dimensions, right_dimensions,
                (size_t)left->rank * sizeof(int)) == 0;
}

static bool op_tensor_same_layout(const cudnnTensorDescriptor_t left,
                                  const cudnnTensorDescriptor_t right) {
  if (!op_tensor_shape_equal(left, right))
    return false;
  int left_dimensions[5] = {0}, left_strides[5] = {0};
  int right_dimensions[5] = {0}, right_strides[5] = {0};
  tensor_shape(left, left_dimensions, left_strides);
  tensor_shape(right, right_dimensions, right_strides);
  return memcmp(left_strides, right_strides,
                (size_t)left->rank * sizeof(int)) == 0;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnOpTensor(cudnnHandle_t candidate,
              const cudnnOpTensorDescriptor_t op_candidate,
              const void *alpha1, const cudnnTensorDescriptor_t a_candidate,
              const void *a, const void *alpha2,
              const cudnnTensorDescriptor_t b_candidate, const void *b,
              const void *beta, const cudnnTensorDescriptor_t c_candidate,
              void *c) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudnnOpTensorDescriptor_t op_desc = find_op_tensor(
      (cudnnOpTensorDescriptor_t)op_candidate);
  cudnnTensorDescriptor_t a_desc = find_tensor(
      (cudnnTensorDescriptor_t)a_candidate);
  cudnnTensorDescriptor_t b_desc = find_tensor(
      (cudnnTensorDescriptor_t)b_candidate);
  cudnnTensorDescriptor_t c_desc = find_tensor(
      (cudnnTensorDescriptor_t)c_candidate);
  if (!op_desc || !op_desc->configured || !a_desc || !a_desc->configured ||
      !c_desc || !c_desc->configured || !alpha1 || !beta || !a || !c) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  const bool unary = op_desc->op == CUDNN_OP_TENSOR_SQRT ||
                     op_desc->op == CUDNN_OP_TENSOR_NOT;
  if (!unary && (!b_desc || !b_desc->configured || !alpha2 || !b)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (op_desc->compute_type != CUDNN_DATA_FLOAT ||
      a_desc->data_type != CUDNN_DATA_FLOAT ||
      c_desc->data_type != CUDNN_DATA_FLOAT ||
      (!unary && b_desc->data_type != CUDNN_DATA_FLOAT)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (a_desc->rank < 4 || a_desc->rank > 5 ||
      c_desc->rank != a_desc->rank ||
      (!unary && b_desc->rank != a_desc->rank) ||
      a_desc->format == CUDNN_TENSOR_NCHW_VECT_C ||
      c_desc->format == CUDNN_TENSOR_NCHW_VECT_C ||
      (!unary && b_desc->format == CUDNN_TENSOR_NCHW_VECT_C) ||
      !op_tensor_shape_equal(a_desc, c_desc)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  int dimensions[5] = {1, 1, 1, 1, 1};
  int a_strides[5] = {0}, b_strides[5] = {0}, c_strides[5] = {0};
  int b_dimensions[5] = {1, 1, 1, 1, 1};
  tensor_shape(c_desc, dimensions, c_strides);
  tensor_shape(a_desc, b_dimensions, a_strides);
  if (!unary)
    tensor_shape(b_desc, b_dimensions, b_strides);
  size_t elements = 1;
  for (int axis = 0; axis < c_desc->rank; ++axis) {
    if (dimensions[axis] <= 0 || b_dimensions[axis] <= 0 ||
        (uint64_t)dimensions[axis] > CUDNN_TENSOR_MAX_ELEMENTS / elements) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    elements *= (size_t)dimensions[axis];
    if (!unary && b_dimensions[axis] != 1 &&
        b_dimensions[axis] != dimensions[axis]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    if (!unary && b_dimensions[axis] == 1)
      b_strides[axis] = 0;
  }

  size_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
  status = tensor_span_bytes(a_desc, false, &a_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = tensor_span_bytes(c_desc, true, &c_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!unary) {
    status = tensor_span_bytes(b_desc, false, &b_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = checked_span_for_device_pointer(a, a_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!unary) {
    status = checked_span_for_device_pointer(b, b_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = checked_span_for_device_pointer(c, c_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (device_ranges_overlap(a, a_bytes, c, c_bytes) &&
      (a != c || !op_tensor_same_layout(a_desc, c_desc))) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!unary && device_ranges_overlap(b, b_bytes, c, c_bytes) &&
      (b != c || !op_tensor_same_layout(b_desc, c_desc))) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_op_tensor_f32_params params = {0};
  params.a = (uint64_t)(uintptr_t)a;
  params.b = (uint64_t)(uintptr_t)b;
  params.c = (uint64_t)(uintptr_t)c;
  params.count = (uint32_t)elements;
  params.rank = (uint32_t)c_desc->rank;
  params.op = (uint32_t)op_desc->op;
  params.propagate_nan = op_desc->nan_propagation == CUDNN_PROPAGATE_NAN;
  memcpy(&params.alpha1, alpha1, sizeof(params.alpha1));
  if (!unary)
    memcpy(&params.alpha2, alpha2, sizeof(params.alpha2));
  memcpy(&params.beta, beta, sizeof(params.beta));
  for (int axis = 0; axis < c_desc->rank; ++axis) {
    params.dimensions[axis] = (uint32_t)dimensions[axis];
    params.a_strides[axis] = (uint32_t)a_strides[axis];
    params.b_strides[axis] = (uint32_t)b_strides[axis];
    params.c_strides[axis] = (uint32_t)c_strides[axis];
  }

  status = ensure_op_tensor_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  void *kernel_params[] = {&params};
  const unsigned int blocks = (params.count + 127u) / 128u;
  status = map_driver_error(cuLaunchKernel(
      handle->op_tensor_function, blocks, 1, 1, 128, 1, 1, 0,
      (CUstream)handle->stream, kernel_params, NULL));
done:
  nvk_cudnn_error_record(status, "cudnnOpTensor", NULL);
  return status;
}

static cudnnStatus_t prepare_tensor_update(
    cudnnTensorDescriptor_t x_desc, const void *x,
    cudnnTensorDescriptor_t y_desc, void *y, uint32_t operation,
    float alpha, float beta, nvk_cudnn_tensor_update_f32_params *params) {
  if (!x_desc || !x_desc->configured || !y_desc || !y_desc->configured ||
      !x || !y || !params)
    return CUDNN_STATUS_BAD_PARAM;
  if (x_desc->data_type != CUDNN_DATA_FLOAT ||
      y_desc->data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (x_desc->rank < 4 || x_desc->rank > 5 ||
      y_desc->rank != x_desc->rank ||
      x_desc->format == CUDNN_TENSOR_NCHW_VECT_C ||
      y_desc->format == CUDNN_TENSOR_NCHW_VECT_C)
    return CUDNN_STATUS_BAD_PARAM;

  int dimensions[5] = {1, 1, 1, 1, 1};
  int x_dimensions[5] = {1, 1, 1, 1, 1};
  int x_strides[5] = {0}, y_strides[5] = {0};
  tensor_shape(y_desc, dimensions, y_strides);
  tensor_shape(x_desc, x_dimensions, x_strides);
  size_t elements = 1;
  for (int axis = 0; axis < y_desc->rank; ++axis) {
    if (dimensions[axis] <= 0 || x_dimensions[axis] <= 0 ||
        (uint64_t)dimensions[axis] > CUDNN_TENSOR_MAX_ELEMENTS / elements)
      return CUDNN_STATUS_BAD_PARAM;
    elements *= (size_t)dimensions[axis];
    if (operation == NVK_CUDNN_TENSOR_UPDATE_ADD &&
        x_dimensions[axis] != 1 && x_dimensions[axis] != dimensions[axis])
      return CUDNN_STATUS_BAD_PARAM;
    if (operation == NVK_CUDNN_TENSOR_UPDATE_ADD &&
        x_dimensions[axis] == 1 && dimensions[axis] != 1)
      x_strides[axis] = 0;
  }

  size_t x_bytes = 0, y_bytes = 0;
  cudnnStatus_t status = tensor_span_bytes(x_desc, false, &x_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = tensor_span_bytes(y_desc, true, &y_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(x, x_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(y, y_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (device_ranges_overlap(x, x_bytes, y, y_bytes) &&
      (x != y || !op_tensor_same_layout(x_desc, y_desc)))
    return CUDNN_STATUS_BAD_PARAM;

  memset(params, 0, sizeof(*params));
  params->x = (uint64_t)(uintptr_t)x;
  params->y = (uint64_t)(uintptr_t)y;
  params->count = (uint32_t)elements;
  params->rank = (uint32_t)y_desc->rank;
  params->operation = operation;
  params->alpha = alpha;
  params->beta = beta;
  for (int axis = 0; axis < y_desc->rank; ++axis) {
    params->dimensions[axis] = (uint32_t)dimensions[axis];
    params->x_strides[axis] = (uint32_t)x_strides[axis];
    params->y_strides[axis] = (uint32_t)y_strides[axis];
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t launch_tensor_update(
    cudnnHandle_t handle,
    const nvk_cudnn_tensor_update_f32_params *params) {
  cudnnStatus_t status = ensure_tensor_update_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  void *kernel_params[] = {(void *)params};
  const unsigned int blocks =
      (unsigned int)(((uint64_t)params->count + 127u) / 128u);
  return map_driver_error(cuLaunchKernel(
      handle->tensor_update_function, blocks, 1, 1, 128, 1, 1, 0,
      (CUstream)handle->stream, kernel_params, NULL));
}

static uint32_t transform_tensor_storage_type(cudnnDataType_t data_type) {
  switch (data_type) {
  case CUDNN_DATA_FLOAT: return NVK_GEMM_TYPE_F32;
  case CUDNN_DATA_HALF: return NVK_GEMM_TYPE_F16;
  case CUDNN_DATA_BFLOAT16: return NVK_GEMM_TYPE_BF16;
  default: return UINT32_MAX;
  }
}

static cudnnStatus_t launch_transform_tensor(
    cudnnHandle_t handle, const nvk_cudnn_transform_tensor_params *params) {
  cudnnStatus_t status = ensure_transform_tensor_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  CUdevice device = 0;
  CUresult result = cuCtxGetDevice(&device);
  int max_grid_x = 0;
  int max_threads = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(
        &max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  const uint64_t blocks = ((uint64_t)params->count + 127u) / 128u;
  if (max_grid_x <= 0 || blocks > (uint32_t)max_grid_x || max_threads < 128)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int function_threads = 0;
  result = cuFuncGetAttribute(&function_threads,
                              CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                              handle->transform_tensor_function);
  if (result == CUDA_SUCCESS && function_threads < 128)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_SUPPORTED)
    return map_driver_error(result);

  void *kernel_params[] = {(void *)params};
  return map_driver_error(cuLaunchKernel(
      handle->transform_tensor_function, (unsigned int)blocks, 1, 1,
      128, 1, 1, 0, (CUstream)handle->stream, kernel_params, NULL));
}

static cudnnStatus_t launch_transform_tensor_rank5(
    cudnnHandle_t handle,
    const nvk_cudnn_transform_tensor_rank5_params *params) {
  cudnnStatus_t status = ensure_transform_tensor_rank5_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  CUdevice device = 0;
  CUresult result = cuCtxGetDevice(&device);
  int max_grid_x = 0;
  int max_threads = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(
        &max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  const uint64_t blocks = ((uint64_t)params->count + 127u) / 128u;
  if (max_grid_x <= 0 || blocks > (uint32_t)max_grid_x || max_threads < 128)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int function_threads = 0;
  result = cuFuncGetAttribute(&function_threads,
                              CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                              handle->transform_tensor_rank5_function);
  if (result == CUDA_SUCCESS && function_threads < 128)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_SUPPORTED)
    return map_driver_error(result);

  void *kernel_params[] = {(void *)params};
  return map_driver_error(cuLaunchKernel(
      handle->transform_tensor_rank5_function, (unsigned int)blocks, 1, 1,
      128, 1, 1, 0, (CUstream)handle->stream, kernel_params, NULL));
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensor(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t x_candidate, const void *x,
    const void *beta, const cudnnTensorDescriptor_t y_candidate, void *y) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudnnTensorDescriptor_t x_desc =
      find_tensor((cudnnTensorDescriptor_t)x_candidate);
  cudnnTensorDescriptor_t y_desc =
      find_tensor((cudnnTensorDescriptor_t)y_candidate);
  if (!alpha || !beta || !x || !y || !x_desc || !y_desc ||
      !x_desc->configured || !y_desc->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if ((x_desc->rank != 4 && x_desc->rank != 5) ||
      y_desc->rank != x_desc->rank) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  int x_dimensions[5] = {0}, y_dimensions[5] = {0};
  int x_strides[5] = {0}, y_strides[5] = {0};
  tensor_shape(x_desc, x_dimensions, x_strides);
  tensor_shape(y_desc, y_dimensions, y_strides);
  for (int axis = 0; axis < x_desc->rank; ++axis) {
    if (x_dimensions[axis] != y_dimensions[axis]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  if (x_desc->data_type != y_desc->data_type) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  const uint32_t storage_type =
      transform_tensor_storage_type(x_desc->data_type);
  if (storage_type == UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  size_t elements = 0;
  if (!checked_elements(x_desc->rank, x_dimensions, &elements) ||
      elements > UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  size_t x_span = 0;
  size_t y_span = 0;
  status = x_desc->rank == 5 ? tensor_span_bytes(x_desc, false, &x_span)
                             : tensor4d_span_bytes(x_desc, false, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = y_desc->rank == 5 ? tensor_span_bytes(y_desc, true, &y_span)
                             : tensor4d_span_bytes(y_desc, true, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  const size_t alignment = nvk_cudnn_float_storage_bytes(x_desc->data_type);
  if (!alignment || (uintptr_t)x % alignment != 0 ||
      (uintptr_t)y % alignment != 0) {
    status = alignment ? CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER
                       : CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if (device_ranges_overlap(x, x_span, y, y_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = checked_span_for_device_pointer(x, x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(y, y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (x_desc->rank == 5) {
    nvk_cudnn_transform_tensor_rank5_params params = {0};
    params.x = (uint64_t)(uintptr_t)x;
    params.y = (uint64_t)(uintptr_t)y;
    for (int axis = 0; axis < 5; ++axis) {
      params.dimensions[axis] = (uint32_t)x_dimensions[axis];
      params.x_strides[axis] = (uint32_t)x_strides[axis];
      params.y_strides[axis] = (uint32_t)y_strides[axis];
    }
    params.count = (uint32_t)elements;
    params.storage_type = storage_type;
    memcpy(&params.alpha, alpha, sizeof(params.alpha));
    memcpy(&params.beta, beta, sizeof(params.beta));
    status = launch_transform_tensor_rank5(handle, &params);
  } else {
    nvk_cudnn_transform_tensor_params params = {0};
    params.x = (uint64_t)(uintptr_t)x;
    params.y = (uint64_t)(uintptr_t)y;
    for (int axis = 0; axis < 4; ++axis) {
      params.dimensions[axis] = (uint32_t)x_dimensions[axis];
      params.x_strides[axis] = (uint32_t)x_strides[axis];
      params.y_strides[axis] = (uint32_t)y_strides[axis];
    }
    params.count = (uint32_t)elements;
    params.storage_type = storage_type;
    memcpy(&params.alpha, alpha, sizeof(params.alpha));
    memcpy(&params.beta, beta, sizeof(params.beta));
    status = launch_transform_tensor(handle, &params);
  }

done:
  nvk_cudnn_error_record(status, "cudnnTransformTensor", NULL);
  return status;
}

static cudnnStatus_t prepare_low_precision_add_tensor_pointwise(
    cudnnTensorDescriptor_t a_desc, const void *a,
    cudnnTensorDescriptor_t c_desc, void *c, float alpha, float beta,
    nvk_cudnn_pointwise_params *params) {
  if (!a_desc || !a_desc->configured || !c_desc || !c_desc->configured ||
      !a || !c || !params)
    return CUDNN_STATUS_BAD_PARAM;
  if (a_desc->data_type != c_desc->data_type ||
      (a_desc->data_type != CUDNN_DATA_HALF &&
       a_desc->data_type != CUDNN_DATA_BFLOAT16))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (a_desc->rank < 4 || a_desc->rank > 5 ||
      c_desc->rank != a_desc->rank ||
      a_desc->format == CUDNN_TENSOR_NCHW_VECT_C ||
      c_desc->format == CUDNN_TENSOR_NCHW_VECT_C)
    return CUDNN_STATUS_BAD_PARAM;

  int dimensions[5] = {1, 1, 1, 1, 1};
  int a_dimensions[5] = {1, 1, 1, 1, 1};
  int a_strides[5] = {0}, c_strides[5] = {0};
  tensor_shape(c_desc, dimensions, c_strides);
  tensor_shape(a_desc, a_dimensions, a_strides);
  size_t elements = 1;
  for (int axis = 0; axis < c_desc->rank; ++axis) {
    if (dimensions[axis] <= 0 || a_dimensions[axis] <= 0 ||
        (uint64_t)dimensions[axis] > CUDNN_TENSOR_MAX_ELEMENTS / elements)
      return CUDNN_STATUS_BAD_PARAM;
    elements *= (size_t)dimensions[axis];
    if (a_dimensions[axis] != 1 && a_dimensions[axis] != dimensions[axis])
      return CUDNN_STATUS_BAD_PARAM;
    if (a_dimensions[axis] == 1 && dimensions[axis] != 1)
      a_strides[axis] = 0;
    if (a_strides[axis] < 0 || c_strides[axis] < 0 ||
        (uint64_t)a_strides[axis] > UINT32_MAX ||
        (uint64_t)c_strides[axis] > UINT32_MAX)
      return CUDNN_STATUS_BAD_PARAM;
  }

  size_t a_bytes = 0, c_bytes = 0;
  cudnnStatus_t status = tensor_span_bytes(a_desc, false, &a_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = tensor_span_bytes(c_desc, true, &c_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(a, a_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(c, c_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (device_ranges_overlap(a, a_bytes, c, c_bytes) &&
      (a != c || !op_tensor_same_layout(a_desc, c_desc)))
    return CUDNN_STATUS_BAD_PARAM;

  memset(params, 0, sizeof(*params));
  params->x = (uint64_t)(uintptr_t)a;
  params->z = (uint64_t)(uintptr_t)c;
  params->count = (uint32_t)elements;
  params->kind = beta == 0.0f ? NVK_CUDNN_POINTWISE_IDENTITY
                              : NVK_CUDNN_POINTWISE_ADD;
  params->x_type = transform_tensor_storage_type(a_desc->data_type);
  params->z_type = transform_tensor_storage_type(c_desc->data_type);
  params->alpha1 = alpha;
  params->alpha2 = beta;
  for (int axis = 0; axis < 5; ++axis) {
    params->dimensions[axis] = (uint32_t)dimensions[axis];
    params->x_strides[axis] = (uint32_t)a_strides[axis];
    params->z_strides[axis] = (uint32_t)c_strides[axis];
  }
  if (beta != 0.0f) {
    params->b = (uint64_t)(uintptr_t)c;
    params->b_type = transform_tensor_storage_type(c_desc->data_type);
    memcpy(params->b_strides, params->z_strides, sizeof(params->b_strides));
  }
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnAddTensor(cudnnHandle_t candidate, const void *alpha,
               const cudnnTensorDescriptor_t a_candidate, const void *a,
               const void *beta, const cudnnTensorDescriptor_t c_candidate,
               void *c) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t a_desc =
      find_tensor((cudnnTensorDescriptor_t)a_candidate);
  cudnnTensorDescriptor_t c_desc =
      find_tensor((cudnnTensorDescriptor_t)c_candidate);
  if (!a_desc || !a_desc->configured || !c_desc || !c_desc->configured ||
      !alpha || !a || !beta || !c || a_desc->data_type != c_desc->data_type) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  float alpha_value, beta_value;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (a_desc->data_type == CUDNN_DATA_HALF ||
      a_desc->data_type == CUDNN_DATA_BFLOAT16) {
    nvk_cudnn_pointwise_params pointwise;
    status = prepare_low_precision_add_tensor_pointwise(
        a_desc, a, c_desc, c, alpha_value, beta_value, &pointwise);
    if (status == CUDNN_STATUS_SUCCESS)
      status = nvk_cudnn_pointwise_execute(&pointwise, true, handle->stream, NULL);
  } else {
    nvk_cudnn_tensor_update_f32_params params;
    status = prepare_tensor_update(a_desc, a, c_desc, c,
                                   NVK_CUDNN_TENSOR_UPDATE_ADD, alpha_value,
                                   beta_value, &params);
    if (status == CUDNN_STATUS_SUCCESS)
      status = launch_tensor_update(handle, &params);
  }
done:
  nvk_cudnn_error_record(status, "cudnnAddTensor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnScaleTensor(cudnnHandle_t candidate,
                 const cudnnTensorDescriptor_t y_candidate, void *y,
                 const void *alpha) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t y_desc =
      find_tensor((cudnnTensorDescriptor_t)y_candidate);
  if (!y_desc || !y_desc->configured || !alpha || !y) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  if (y_desc->data_type == CUDNN_DATA_HALF ||
      y_desc->data_type == CUDNN_DATA_BFLOAT16) {
    const float zero = 0.0f;
    status = cudnnAddTensor(candidate, alpha, y_desc, y, &zero, y_desc, y);
    goto done;
  }

  float alpha_value;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  nvk_cudnn_tensor_update_f32_params params;
  status = prepare_tensor_update(y_desc, y, y_desc, y,
                                 NVK_CUDNN_TENSOR_UPDATE_SCALE,
                                 alpha_value, 0.0f, &params);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch_tensor_update(handle, &params);
done:
  nvk_cudnn_error_record(status, "cudnnScaleTensor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetTensor(cudnnHandle_t candidate,
               const cudnnTensorDescriptor_t y_candidate, void *y,
               const void *value) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t y_desc =
      find_tensor((cudnnTensorDescriptor_t)y_candidate);
  if (!y_desc || !y_desc->configured || !value || !y) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (y_desc->data_type != CUDNN_DATA_FLOAT &&
      y_desc->data_type != CUDNN_DATA_HALF &&
      y_desc->data_type != CUDNN_DATA_BFLOAT16) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (y_desc->rank < 4 || y_desc->rank > 5 ||
      y_desc->format == CUDNN_TENSOR_NCHW_VECT_C) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  size_t y_bytes = 0;
  status = tensor_span_bytes(y_desc, true, &y_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(y, y_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  int dimensions[5] = {1, 1, 1, 1, 1};
  int strides[5] = {0};
  tensor_shape(y_desc, dimensions, strides);
  size_t elements = 1;
  for (int axis = 0; axis < y_desc->rank; ++axis) {
    if (dimensions[axis] <= 0 ||
        (uint64_t)dimensions[axis] > CUDNN_TENSOR_MAX_ELEMENTS / elements) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    elements *= (size_t)dimensions[axis];
  }
  if (elements > UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  if (y_desc->data_type == CUDNN_DATA_HALF ||
      y_desc->data_type == CUDNN_DATA_BFLOAT16) {
    uint32_t scalar_bits = 0;
    memcpy(&scalar_bits, value, sizeof(scalar_bits));
    nvk_cudnn_pointwise_params params = {0};
    params.x = scalar_bits;
    params.z = (uint64_t)(uintptr_t)y;
    params.count = (uint32_t)elements;
    params.kind = NVK_CUDNN_POINTWISE_IDENTITY;
    params.x_type = NVK_CUDNN_POINTWISE_HOST_VALUE_F32;
    params.z_type = transform_tensor_storage_type(y_desc->data_type);
    params.alpha1 = 1.0f;
    for (int axis = 0; axis < y_desc->rank; ++axis) {
      params.dimensions[axis] = (uint32_t)dimensions[axis];
      params.z_strides[axis] = (uint32_t)strides[axis];
    }
    status = nvk_cudnn_pointwise_execute(&params, true, handle->stream, NULL);
    goto done;
  }

  nvk_cudnn_tensor_fill_f32_params params = {0};
  params.y = (uint64_t)(uintptr_t)y;
  params.count = (uint32_t)elements;
  params.rank = (uint32_t)y_desc->rank;
  memcpy(&params.value, value, sizeof(params.value));
  for (int axis = 0; axis < y_desc->rank; ++axis) {
    params.dimensions[axis] = (uint32_t)dimensions[axis];
    params.strides[axis] = (uint32_t)strides[axis];
  }

  status = ensure_tensor_fill_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  void *kernel_params[] = {&params};
  const unsigned int blocks =
      (unsigned int)(((uint64_t)params.count + 127u) / 128u);
  status = map_driver_error(cuLaunchKernel(
      handle->tensor_fill_function, blocks, 1, 1, 128, 1, 1, 0,
      (CUstream)handle->stream, kernel_params, NULL));
done:
  nvk_cudnn_error_record(status, "cudnnSetTensor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateActivationDescriptor(
    cudnnActivationDescriptor_t *activation_desc) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!activation_desc) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *activation_desc = NULL;
  cudnnActivationDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  desc->swish_beta = 1.0;
  desc->next = g_activations;
  g_activations = desc;
  *activation_desc = desc;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnCreateActivationDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyActivationDescriptor(cudnnActivationDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnActivationDescriptor_t desc = find_activation(candidate);
  if (!desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnActivationDescriptor_t *link = &g_activations;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnDestroyActivationDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetActivationDescriptor(cudnnActivationDescriptor_t candidate,
                             cudnnActivationMode_t mode,
                             cudnnNanPropagation_t nan_propagation,
                             double coef) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnActivationDescriptor_t desc = find_activation(candidate);
  if (!desc || mode < CUDNN_ACTIVATION_SIGMOID ||
      mode > CUDNN_ACTIVATION_SWISH ||
      (nan_propagation != CUDNN_NOT_PROPAGATE_NAN &&
       nan_propagation != CUDNN_PROPAGATE_NAN)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  desc->mode = mode;
  desc->nan_propagation = nan_propagation;
  desc->coef = coef;
  desc->configured = true;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnSetActivationDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetActivationDescriptor(const cudnnActivationDescriptor_t candidate,
                             cudnnActivationMode_t *mode,
                             cudnnNanPropagation_t *nan_propagation,
                             double *coef) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnActivationDescriptor_t desc =
      find_activation((cudnnActivationDescriptor_t)candidate);
  if (!desc || !desc->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (mode)
    *mode = desc->mode;
  if (nan_propagation)
    *nan_propagation = desc->nan_propagation;
  if (coef)
    *coef = desc->coef;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnGetActivationDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t candidate,
                                      double swish_beta) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status == CUDNN_STATUS_SUCCESS) {
    cudnnActivationDescriptor_t desc = find_activation(candidate);
    if (desc)
      desc->swish_beta = swish_beta;
    else
      status = CUDNN_STATUS_BAD_PARAM;
  }
  nvk_cudnn_error_record(status, "cudnnSetActivationDescriptorSwishBeta", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t candidate,
                                      double *swish_beta) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status == CUDNN_STATUS_SUCCESS) {
    cudnnActivationDescriptor_t desc = find_activation(candidate);
    if (desc && swish_beta)
      *swish_beta = desc->swish_beta;
    else
      status = CUDNN_STATUS_BAD_PARAM;
  }
  nvk_cudnn_error_record(status, "cudnnGetActivationDescriptorSwishBeta", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!out)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnFilterDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc)
    return CUDNN_STATUS_ALLOC_FAILED;
  desc->next = g_filters;
  g_filters = desc;
  *out = desc;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnFilterDescriptor_t desc = find_filter(candidate);
  if (!desc)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnFilterDescriptor_t *link = &g_filters;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t candidate, cudnnDataType_t data_type,
    cudnnTensorFormat_t format, int rank, const int dimensions[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnFilterDescriptor_t desc = find_filter(candidate);
  if (!desc || !dimensions || rank <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  const bool int8x32_filter =
      data_type == CUDNN_DATA_INT8x32 &&
      format == CUDNN_TENSOR_NCHW_VECT_C && rank == 4;
  if ((rank != 4 && rank != 5) ||
      (!int8x32_filter &&
       ((format != CUDNN_TENSOR_NCHW && format != CUDNN_TENSOR_NHWC) ||
        !nvk_cudnn_float_storage_bytes(data_type))))
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t elements;
  if (!checked_elements(rank, dimensions, &elements))
    return CUDNN_STATUS_BAD_PARAM;
  if (int8x32_filter) {
    size_t bytes = 0;
    if (!nvk_cudnn_int8x32_filter_bytes(dimensions, &bytes) ||
        bytes != elements)
      return CUDNN_STATUS_BAD_PARAM;
  }

  desc->rank = rank;
  desc->elements = elements;
  desc->format = format;
  desc->data_type = data_type;
  memcpy(desc->dimensions, dimensions, (size_t)rank * sizeof(*dimensions));
  uint32_t running = 1;
  if (format == CUDNN_TENSOR_NHWC) {
    desc->strides[1] = 1;
    running = (uint32_t)dimensions[1];
  }
  const int first = format == CUDNN_TENSOR_NHWC ? 2 : 1;
  for (int axis = rank - 1; axis >= first; --axis) {
    desc->strides[axis] = running;
    running *= (uint32_t)dimensions[axis];
  }
  desc->strides[0] = running;
  desc->configured = true;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetFilter4dDescriptor(
    cudnnFilterDescriptor_t candidate, cudnnDataType_t data_type,
    cudnnTensorFormat_t format, int k, int c, int h, int w) {
  NVK_CUDNN_API_GUARD();
  const int dimensions[] = {k, c, h, w};
  return cudnnSetFilterNdDescriptor(candidate, data_type, format, 4, dimensions);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFilterNdDescriptor(
    const cudnnFilterDescriptor_t candidate, int requested,
    cudnnDataType_t *data_type, cudnnTensorFormat_t *format, int *rank,
    int dimensions[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnFilterDescriptor_t desc = find_filter(candidate);
  if (!desc || !desc->configured || requested < 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (requested > 8)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (data_type)
    *data_type = desc->data_type;
  if (format)
    *format = desc->format;
  if (rank)
    *rank = desc->rank;
  const int count = requested < desc->rank ? requested : desc->rank;
  if (dimensions && count)
    memcpy(dimensions, desc->dimensions, (size_t)count * sizeof(*dimensions));
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFilter4dDescriptor(
    const cudnnFilterDescriptor_t candidate, cudnnDataType_t *data_type,
    cudnnTensorFormat_t *format, int *k, int *c, int *h, int *w) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnFilterDescriptor_t desc = find_filter(candidate);
  if (!desc || !desc->configured || desc->rank != 4)
    return CUDNN_STATUS_BAD_PARAM;
  if (data_type)
    *data_type = desc->data_type;
  if (format)
    *format = desc->format;
  if (k)
    *k = desc->dimensions[0];
  if (c)
    *c = desc->dimensions[1];
  if (h)
    *h = desc->dimensions[2];
  if (w)
    *w = desc->dimensions[3];
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFilterSizeInBytes(
    const cudnnFilterDescriptor_t candidate, size_t *bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnFilterDescriptor_t desc = find_filter(candidate);
  if (!desc || !desc->configured || !bytes)
    return CUDNN_STATUS_BAD_PARAM;
  size_t storage_bytes = nvk_cudnn_float_storage_bytes(desc->data_type);
  if (desc->data_type == CUDNN_DATA_INT8x32) {
    if (desc->rank != 4 ||
        desc->format != CUDNN_TENSOR_NCHW_VECT_C ||
        !nvk_cudnn_int8x32_filter_bytes(desc->dimensions, &storage_bytes))
      return CUDNN_STATUS_BAD_PARAM;
    *bytes = storage_bytes;
    return CUDNN_STATUS_SUCCESS;
  }
  if (storage_bytes == 0 || desc->elements > SIZE_MAX / storage_bytes)
    return CUDNN_STATUS_NOT_SUPPORTED;
  *bytes = desc->elements * storage_bytes;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnReorderFilterAndBias(
    cudnnHandle_t candidate, const cudnnFilterDescriptor_t filter_candidate,
    cudnnReorderType_t reorder_type, const void *filter_data,
    void *reordered_filter_data, int reorder_bias, const void *bias_data,
    void *reordered_bias_data) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || !filter_candidate || !filter_data ||
      !reordered_filter_data ||
      (reorder_bias > 0 && (!bias_data || !reordered_bias_data)))
    return CUDNN_STATUS_BAD_PARAM;
  if (reorder_type != CUDNN_DEFAULT_REORDER &&
      reorder_type != CUDNN_NO_REORDER)
    return CUDNN_STATUS_BAD_PARAM;

  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  cudnnFilterDescriptor_t filter = find_filter(filter_candidate);
  if (!filter || !filter->configured)
    return CUDNN_STATUS_BAD_PARAM;
  if (filter->rank != 4)
    return CUDNN_STATUS_BAD_PARAM;
  if (filter->data_type != CUDNN_DATA_INT8x32 ||
      filter->format != CUDNN_TENSOR_NCHW_VECT_C)
    return CUDNN_STATUS_NOT_SUPPORTED;

  /* The documented NCHW_VECT_C descriptor stores 32 INT8 channel lanes as
   * ordinary bytes in its expanded dimensions. This compatibility subset
   * supports the explicit no-reorder case only; the IMMA channel permutation
   * and bias element width are not specified here. */
  if (reorder_type != CUDNN_NO_REORDER || reorder_bias > 0)
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t bytes = 0;
  if (!nvk_cudnn_int8x32_filter_bytes(filter->dimensions, &bytes) ||
      bytes != filter->elements)
    return CUDNN_STATUS_BAD_PARAM;
  if (!nvk_cudnn_copy_ranges_are_safe(filter_data, reordered_filter_data,
                                       bytes))
    return CUDNN_STATUS_BAD_PARAM;
  status = nvk_cudnn_pooling_internal_validate_device_span(filter_data, bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_validate_device_span(reordered_filter_data,
                                                          bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (filter_data != reordered_filter_data)
    return map_cuda_error(cudaMemcpyAsync(
        reordered_filter_data, filter_data, bytes, cudaMemcpyDeviceToDevice,
        handle->stream));
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!out)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnConvolutionDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc)
    return CUDNN_STATUS_ALLOC_FAILED;
  desc->group_count = 1;
  desc->mode = CUDNN_CROSS_CORRELATION;
  desc->compute_type = CUDNN_DATA_FLOAT;
  desc->reorder_type = CUDNN_DEFAULT_REORDER;
  desc->next = g_convolutions;
  g_convolutions = desc;
  *out = desc;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnConvolutionDescriptor_t *link = &g_convolutions;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_set_convolution_geometry(
    cudnnConvolutionDescriptor_t candidate, int rank, const int pre[],
    const int post[], const int stride[], const int dilation[],
    cudnnConvolutionMode_t mode, cudnnDataType_t compute_type) {
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || !pre || !post || !stride || !dilation || rank <= 0 ||
      (mode != CUDNN_CONVOLUTION && mode != CUDNN_CROSS_CORRELATION))
    return CUDNN_STATUS_BAD_PARAM;
  if ((rank != 2 && rank != 3) || compute_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  for (int axis = 0; axis < rank; ++axis)
    if (pre[axis] < 0 || post[axis] < 0 || stride[axis] <= 0 || dilation[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
  for (int axis = 0; axis < rank; ++axis) {
    desc->pre_padding[axis] = pre[axis];
    desc->post_padding[axis] = post[axis];
    desc->stride[axis] = stride[axis];
    desc->dilation[axis] = dilation[axis];
  }
  desc->spatial_rank = rank;
  desc->mode = mode;
  desc->compute_type = compute_type;
  desc->configured = true;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionNdDescriptor(
    cudnnConvolutionDescriptor_t candidate, int rank, const int padding[],
    const int stride[], const int dilation[], cudnnConvolutionMode_t mode,
    cudnnDataType_t compute_type) {
  NVK_CUDNN_API_GUARD();
  return nvk_cudnn_set_convolution_geometry(candidate, rank, padding, padding,
                                            stride, dilation, mode, compute_type);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolution2dDescriptor(
    cudnnConvolutionDescriptor_t candidate, int ph, int pw, int sh, int sw,
    int dh, int dw, cudnnConvolutionMode_t mode, cudnnDataType_t compute_type) {
  NVK_CUDNN_API_GUARD();
  const int padding[] = {ph, pw}, stride[] = {sh, sw}, dilation[] = {dh, dw};
  return cudnnSetConvolutionNdDescriptor(candidate, 2, padding, stride,
                                         dilation, mode, compute_type);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionNdDescriptor(
    const cudnnConvolutionDescriptor_t candidate, int requested, int *rank,
    int padding[], int stride[], int dilation[], cudnnConvolutionMode_t *mode,
    cudnnDataType_t *compute_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || !desc->configured || requested < 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (requested > 6)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const int count = requested < desc->spatial_rank ? requested : desc->spatial_rank;
  for (int axis = 0; axis < count; ++axis) {
    if (padding)
      padding[axis] = desc->pre_padding[axis];
    if (stride)
      stride[axis] = desc->stride[axis];
    if (dilation)
      dilation[axis] = desc->dilation[axis];
  }
  if (rank)
    *rank = desc->spatial_rank;
  if (mode)
    *mode = desc->mode;
  if (compute_type)
    *compute_type = desc->compute_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolution2dDescriptor(
    const cudnnConvolutionDescriptor_t candidate, int *ph, int *pw, int *sh,
    int *sw, int *dh, int *dw, cudnnConvolutionMode_t *mode,
    cudnnDataType_t *compute_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || !desc->configured || desc->spatial_rank != 2)
    return CUDNN_STATUS_BAD_PARAM;
  if (ph)
    *ph = desc->pre_padding[0];
  if (pw)
    *pw = desc->pre_padding[1];
  if (sh)
    *sh = desc->stride[0];
  if (sw)
    *sw = desc->stride[1];
  if (dh)
    *dh = desc->dilation[0];
  if (dw)
    *dw = desc->dilation[1];
  if (mode)
    *mode = desc->mode;
  if (compute_type)
    *compute_type = desc->compute_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t candidate, int group_count) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || group_count < 1)
    return CUDNN_STATUS_BAD_PARAM;
  desc->group_count = group_count;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t candidate, int *group_count) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || !group_count)
    return CUDNN_STATUS_BAD_PARAM;
  *group_count = desc->group_count;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionReorderType(
    cudnnConvolutionDescriptor_t candidate, cudnnReorderType_t reorder_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc)
    return CUDNN_STATUS_BAD_PARAM;
  if (reorder_type != CUDNN_DEFAULT_REORDER &&
      reorder_type != CUDNN_NO_REORDER)
    return CUDNN_STATUS_BAD_PARAM;
  /* The supported legacy convolution paths use FP32, FP16, or BF16, where
   * filter reordering has no effect. INT8x32 remains rejected by descriptor
   * validation before convolution execution. */
  desc->reorder_type = reorder_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionReorderType(
    cudnnConvolutionDescriptor_t candidate, cudnnReorderType_t *reorder_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || !reorder_type)
    return CUDNN_STATUS_BAD_PARAM;
  *reorder_type = desc->reorder_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionMathType(
    cudnnConvolutionDescriptor_t candidate, cudnnMathType_t math_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || (math_type != CUDNN_DEFAULT_MATH && math_type != CUDNN_TENSOR_OP_MATH &&
                math_type != CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION &&
                math_type != CUDNN_FMA_MATH))
    return CUDNN_STATUS_BAD_PARAM;
  desc->math_type = math_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionMathType(
    cudnnConvolutionDescriptor_t candidate, cudnnMathType_t *math_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnConvolutionDescriptor_t desc = find_convolution(candidate);
  if (!desc || !math_type)
    return CUDNN_STATUS_BAD_PARAM;
  *math_type = desc->math_type;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionNdForwardOutputDim(
    const cudnnConvolutionDescriptor_t conv,
    const cudnnTensorDescriptor_t input, const cudnnFilterDescriptor_t filter,
    int requested, int dimensions[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t x = find_tensor(input);
  if (!x || !x->configured || !dimensions || requested < 0 || requested > x->rank)
    return CUDNN_STATUS_BAD_PARAM;
  int output[5];
  status = compute_output_dims(find_convolution(conv), x, find_filter(filter), output);
  if (status == CUDNN_STATUS_SUCCESS)
    memcpy(dimensions, output, (size_t)requested * sizeof(*dimensions));
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolution2dForwardOutputDim(
    const cudnnConvolutionDescriptor_t conv,
    const cudnnTensorDescriptor_t input, const cudnnFilterDescriptor_t filter,
    int *n, int *c, int *h, int *w) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t x = find_tensor(input);
  if (!n || !c || !h || !w || !x || x->rank != 4)
    return CUDNN_STATUS_BAD_PARAM;
  int output[5];
  status = compute_output_dims(find_convolution(conv), x, find_filter(filter), output);
  if (status == CUDNN_STATUS_SUCCESS) {
    *n = output[0];
    *c = output[1];
    *h = output[2];
    *w = output[3];
  }
  return status;
}

static cudnnStatus_t validate_convolution_descriptors(
    const cudnnTensorDescriptor_t x, const cudnnFilterDescriptor_t filter,
    const cudnnTensorDescriptor_t y, const cudnnConvolutionDescriptor_t conv,
    nvk_cudnn_convolution_direction direction, bool mixed,
    size_t *x_bytes, size_t *filter_bytes, size_t *y_bytes) {
  if (!y || !y->configured)
    return CUDNN_STATUS_BAD_PARAM;
  int expected[5];
  cudnnStatus_t status = compute_output_dims(conv, x, filter, expected);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!nvk_cudnn_convolution_supports_storage(
          x->data_type, filter->data_type, y->data_type, direction, mixed))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (y->rank != x->rank)
    return CUDNN_STATUS_BAD_PARAM;
  int dimensions[5], strides[5];
  tensor_shape(y, dimensions, strides);
  if (memcmp(dimensions, expected, (size_t)y->rank * sizeof(*expected)) != 0)
    return CUDNN_STATUS_BAD_PARAM;

  status = tensor_span_bytes(x, true, x_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = tensor_span_bytes(y, true, y_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *filter_bytes = filter->elements * nvk_cudnn_float_storage_bytes(filter->data_type);
  return CUDNN_STATUS_SUCCESS;
}

static uint64_t convolution_tensor_elements(const cudnnTensorDescriptor_t desc) {
  return (uint64_t)desc->n * (uint64_t)desc->c * (uint64_t)desc->h *
         (uint64_t)desc->w * (uint64_t)(desc->rank == 5 ? desc->d : 1);
}

static uint64_t convolution_destination_count(
    cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w, cudnnTensorDescriptor_t y,
    nvk_cudnn_convolution_direction direction) {
  if (direction == NVK_CUDNN_CONV_FILTER_GRADIENT)
    return w->elements;
  return convolution_tensor_elements(direction == NVK_CUDNN_CONV_FORWARD ? y : x);
}

static bool convolution_count_fits(uint64_t count) {
  /* Keep the rounded-up 128-thread grid within the 32-bit thread index. */
  return count > 0 && count <= CUDNN_DEVICE_INDEX_LIMIT - 128;
}

cudnnStatus_t nvk_cudnn_prepare_convolution(cudnnHandle_t handle,
    cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd, cudnnTensorDescriptor_t yd,
    cudnnConvolutionDescriptor_t conv, nvk_cudnn_convolution_direction direction) {
  size_t bytes[3];
  cudnnStatus_t status = validate_convolution_descriptors(
      xd, wd, yd, conv, direction, true, &bytes[0], &bytes[1], &bytes[2]);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!convolution_count_fits(convolution_destination_count(xd, wd, yd, direction)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  bool strided;
  CUfunction function;
  return convolution_function(handle, xd, wd, yd, direction, &strided, &function);
}

static size_t convolution_destination(nvk_cudnn_convolution_direction direction) {
  return direction == NVK_CUDNN_CONV_FORWARD ? 2 :
         direction == NVK_CUDNN_CONV_INPUT_GRADIENT ? 0 : 1;
}

static cudnnStatus_t validate_convolution_buffers(
    const void *const pointers[3], const size_t bytes[3],
    const cudnnDataType_t storage[3], size_t destination) {
  for (size_t index = 0; index < 3; ++index) {
    const size_t width = nvk_cudnn_float_storage_bytes(storage[index]);
    if ((uintptr_t)pointers[index] % width)
      return CUDNN_STATUS_BAD_PARAM;
    cudnnStatus_t status = checked_span_for_device_pointer(pointers[index], bytes[index]);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    if (index != destination &&
        device_ranges_overlap(pointers[index], bytes[index], pointers[destination],
                              bytes[destination]))
      return CUDNN_STATUS_BAD_PARAM;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t execute_convolution(
    cudnnHandle_t handle, cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd,
    cudnnTensorDescriptor_t yd, cudnnConvolutionDescriptor_t conv,
    const void *x, const void *w, const void *y, const void *alpha, const void *beta,
    nvk_cudnn_convolution_direction direction, bool mixed) {
  size_t bytes[3];
  cudnnStatus_t status = validate_convolution_descriptors(
      xd, wd, yd, conv, direction, mixed, &bytes[0], &bytes[1], &bytes[2]);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const void *const pointers[] = {x, w, y};
  const cudnnDataType_t storage[] = {xd->data_type, wd->data_type, yd->data_type};
  status = validate_convolution_buffers(pointers, bytes, storage,
                                        convolution_destination(direction));
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const uint64_t count = convolution_destination_count(xd, wd, yd, direction);
  if (!convolution_count_fits(count))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return launch_conv_kernel(handle, x, w, y, xd, wd, yd, conv, alpha, beta,
                            direction, count);
}

cudnnStatus_t nvk_cudnn_execute_convolution(cudnnHandle_t handle,
    cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd, cudnnTensorDescriptor_t yd,
    cudnnConvolutionDescriptor_t conv, const void *x, const void *w, const void *y,
    float alpha, float beta, nvk_cudnn_convolution_direction direction) {
  return execute_convolution(handle, xd, wd, yd, conv, x, w, y, &alpha, &beta,
                             direction, true);
}

static bool supported_forward_algorithm(cudnnConvolutionFwdAlgo_t algo) {
  return algo == CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM ||
         algo == CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardWorkspaceSize(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnFilterDescriptor_t w_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t y_desc, cudnnConvolutionFwdAlgo_t algo,
    size_t *size_out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = validate_handle(handle, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!size_out || !find_tensor((cudnnTensorDescriptor_t)x_desc) ||
      !find_filter((cudnnFilterDescriptor_t)w_desc) ||
      !find_convolution((cudnnConvolutionDescriptor_t)conv_desc) ||
      !find_tensor((cudnnTensorDescriptor_t)y_desc))
    return CUDNN_STATUS_BAD_PARAM;
  if (!supported_forward_algorithm(algo))
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t x_bytes, w_bytes, y_bytes;
  status = validate_convolution_descriptors(x_desc, w_desc, y_desc, conv_desc,
      NVK_CUDNN_CONV_FORWARD, false, &x_bytes, &w_bytes, &y_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *size_out = 0;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t nvk_cudnn_convolution_forward_impl(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionFwdAlgo_t algo, void *workspace, size_t workspace_size,
    const void *beta, const cudnnTensorDescriptor_t y_desc, void *y) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!supported_forward_algorithm(algo))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (!alpha || !beta || (workspace_size != 0 && !workspace))
    return CUDNN_STATUS_BAD_PARAM;
  cudnnTensorDescriptor_t xd = find_tensor((cudnnTensorDescriptor_t)x_desc);
  cudnnTensorDescriptor_t yd = find_tensor((cudnnTensorDescriptor_t)y_desc);
  cudnnFilterDescriptor_t wd = find_filter((cudnnFilterDescriptor_t)w_desc);
  cudnnConvolutionDescriptor_t conv = find_convolution((cudnnConvolutionDescriptor_t)conv_desc);
  return execute_convolution(handle, xd, wd, yd, conv, x, w, y, alpha, beta,
                             NVK_CUDNN_CONV_FORWARD, false);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionForward(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionFwdAlgo_t algo, void *workspace, size_t workspace_size,
    const void *beta, const cudnnTensorDescriptor_t y_desc, void *y)
{
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_convolution_forward_impl(
      candidate, alpha, x_desc, x, w_desc, w, conv_desc, algo, workspace,
      workspace_size, beta, y_desc, y);
  nvk_cudnn_error_record(status, "cudnnConvolutionForward", NULL);
  return status;
}

/* Defined with the activation entry points below. Preloading it here lets the
 * fused path finish all descriptor/module checks before its first output write. */
static cudnnStatus_t ensure_activation_state(cudnnHandle_t handle);

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBiasActivationForward(
    cudnnHandle_t candidate, const void *alpha1,
    const cudnnTensorDescriptor_t x_candidate, const void *x,
    const cudnnFilterDescriptor_t w_candidate, const void *w,
    const cudnnConvolutionDescriptor_t conv_candidate,
    cudnnConvolutionFwdAlgo_t algo, void *workspace, size_t workspace_size,
    const void *alpha2, const cudnnTensorDescriptor_t z_candidate,
    const void *z, const cudnnTensorDescriptor_t bias_candidate,
    const void *bias, const cudnnActivationDescriptor_t activation_candidate,
    const cudnnTensorDescriptor_t y_candidate, void *y) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudnnTensorDescriptor_t xd =
      find_tensor((cudnnTensorDescriptor_t)x_candidate);
  cudnnFilterDescriptor_t wd =
      find_filter((cudnnFilterDescriptor_t)w_candidate);
  cudnnConvolutionDescriptor_t conv =
      find_convolution((cudnnConvolutionDescriptor_t)conv_candidate);
  cudnnTensorDescriptor_t zd =
      find_tensor((cudnnTensorDescriptor_t)z_candidate);
  cudnnTensorDescriptor_t bd =
      find_tensor((cudnnTensorDescriptor_t)bias_candidate);
  cudnnActivationDescriptor_t activation =
      find_activation((cudnnActivationDescriptor_t)activation_candidate);
  cudnnTensorDescriptor_t yd =
      find_tensor((cudnnTensorDescriptor_t)y_candidate);
  if (!alpha1 || !alpha2 || !x || !w || !z || !bias || !y ||
      !xd || !xd->configured || !wd || !wd->configured ||
      !conv || !conv->configured || !zd || !zd->configured ||
      !bd || !bd->configured || !activation || !activation->configured ||
      !yd || !yd->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  const bool identity = activation->mode == CUDNN_ACTIVATION_IDENTITY;
  if (!supported_forward_algorithm(algo) ||
      (identity && algo != CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (workspace_size != 0 && !workspace) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!identity && (activation->mode != CUDNN_ACTIVATION_RELU ||
                    activation->nan_propagation != CUDNN_NOT_PROPAGATE_NAN)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (xd->rank != 4 || wd->rank != 4 || zd->rank != 4 ||
      bd->rank != 4 || yd->rank != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (xd->data_type != CUDNN_DATA_FLOAT ||
      wd->data_type != CUDNN_DATA_FLOAT ||
      conv->compute_type != CUDNN_DATA_FLOAT ||
      zd->data_type != CUDNN_DATA_FLOAT ||
      bd->data_type != CUDNN_DATA_FLOAT ||
      yd->data_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (xd->format == CUDNN_TENSOR_NCHW_VECT_C ||
      wd->format == CUDNN_TENSOR_NCHW_VECT_C ||
      bd->format == CUDNN_TENSOR_NCHW_VECT_C ||
      yd->format == CUDNN_TENSOR_NCHW_VECT_C) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!softmax_descriptors_equal(zd, yd)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int bias_dimensions[5] = {0}, bias_strides[5] = {0};
  tensor_shape(bd, bias_dimensions, bias_strides);
  if (bias_dimensions[0] != 1 ||
      bias_dimensions[1] != wd->dimensions[0] ||
      bias_dimensions[2] != 1 || bias_dimensions[3] != 1 ||
      bias_strides[1] != 1) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  size_t conv_bytes[3] = {0};
  status = validate_convolution_descriptors(
      xd, wd, yd, conv, NVK_CUDNN_CONV_FORWARD, false,
      &conv_bytes[0], &conv_bytes[1], &conv_bytes[2]);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!convolution_count_fits(convolution_destination_count(
          xd, wd, yd, NVK_CUDNN_CONV_FORWARD))) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  const void *conv_pointers[] = {x, w, y};
  const cudnnDataType_t conv_types[] = {
      xd->data_type, wd->data_type, yd->data_type};
  status = validate_convolution_buffers(conv_pointers, conv_bytes, conv_types, 2);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  size_t z_bytes = 0, bias_bytes = 0;
  status = tensor4d_span_bytes(zd, false, &z_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = tensor4d_span_bytes(bd, false, &bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (((uintptr_t)z % sizeof(float)) != 0 ||
      ((uintptr_t)bias % sizeof(float)) != 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = checked_span_for_device_pointer(z, z_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(bias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  const bool residual_in_place = z == y;
  if (device_ranges_overlap(x, conv_bytes[0], z, z_bytes) ||
      (device_ranges_overlap(z, z_bytes, y, conv_bytes[2]) &&
       (!residual_in_place || !softmax_descriptors_equal(zd, yd))) ||
      device_ranges_overlap(bias, bias_bytes, y, conv_bytes[2])) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  float convolution_alpha = 0.0f, residual_alpha = 0.0f;
  memcpy(&convolution_alpha, alpha1, sizeof(convolution_alpha));
  memcpy(&residual_alpha, alpha2, sizeof(residual_alpha));
  const float zero = 0.0f, one = 1.0f;
  nvk_cudnn_tensor_update_f32_params residual_params;
  nvk_cudnn_tensor_update_f32_params bias_params;
  if (!residual_in_place) {
    status = prepare_tensor_update(zd, z, yd, y, NVK_CUDNN_TENSOR_UPDATE_ADD,
                                   residual_alpha, 1.0f, &residual_params);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = prepare_tensor_update(bd, bias, yd, y, NVK_CUDNN_TENSOR_UPDATE_ADD,
                                 1.0f, 1.0f, &bias_params);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  /* Resolve every module/function before writing y. A rejected descriptor,
   * alias, range or missing kernel therefore cannot leave a partial result. */
  status = nvk_cudnn_prepare_convolution(
      handle, xd, wd, yd, conv, NVK_CUDNN_CONV_FORWARD);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = ensure_tensor_update_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!identity) {
    status = ensure_activation_state(handle);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  status = execute_convolution(
      handle, xd, wd, yd, conv, x, w, y, &convolution_alpha,
      residual_in_place ? &residual_alpha : &zero,
      NVK_CUDNN_CONV_FORWARD, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!residual_in_place) {
    status = launch_tensor_update(handle, &residual_params);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = launch_tensor_update(handle, &bias_params);
  if (status == CUDNN_STATUS_SUCCESS && !identity)
    status = cudnnActivationForward(handle, activation, &one, yd, y, &zero, yd, y);
done:
  nvk_cudnn_error_record(status, "cudnnConvolutionBiasActivationForward", NULL);
  return status;
}

CUDNNAPI size_t CUDNNWINAPI cudnnGetVersion(void) {
  NVK_CUDNN_API_GUARD();
  return NVK_CUDNN_VERSION_ENCODED;
}

CUDNNAPI size_t CUDNNWINAPI cudnnGetMaxDeviceVersion(void) {
  NVK_CUDNN_API_GUARD();
  /* This compatibility build contains sm_86 kernels and does not claim a
   * higher native architecture limit from NVIDIA's unrelated cuDNN binary. */
  return 860;
}

CUDNNAPI size_t CUDNNWINAPI cudnnGetCudartVersion(void) {
  NVK_CUDNN_API_GUARD();
  int version = 0;
  if (cudaRuntimeGetVersion(&version) != cudaSuccess || version <= 0)
    return 0;
  return (size_t)version;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetProperty(
    libraryPropertyType type, int *value) {
  NVK_CUDNN_API_GUARD();
  if (!value)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  const size_t version = cudnnGetVersion();
  switch (type) {
  case MAJOR_VERSION:
    *value = (int)(version / 10000u);
    return CUDNN_STATUS_SUCCESS;
  case MINOR_VERSION:
    *value = (int)((version / 100u) % 100u);
    return CUDNN_STATUS_SUCCESS;
  case PATCH_LEVEL:
    *value = (int)(version % 100u);
    return CUDNN_STATUS_SUCCESS;
  default:
    return CUDNN_STATUS_INVALID_VALUE;
  }
}

static cudnnStatus_t check_component_version(size_t component_version) {
  return cudnnGetVersion() == component_version
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnAdvVersionCheck(void) {
  NVK_CUDNN_API_GUARD();
  return check_component_version(NVK_CUDNN_ADV_COMPONENT_VERSION);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGraphVersionCheck(void) {
  NVK_CUDNN_API_GUARD();
  return check_component_version(NVK_CUDNN_GRAPH_COMPONENT_VERSION);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCnnVersionCheck(void) {
  NVK_CUDNN_API_GUARD();
  return check_component_version(NVK_CUDNN_CNN_COMPONENT_VERSION);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnOpsVersionCheck(void) {
  NVK_CUDNN_API_GUARD();
  return check_component_version(NVK_CUDNN_OPS_COMPONENT_VERSION);
}

CUDNNAPI const char *CUDNNWINAPI cudnnGetErrorString(cudnnStatus_t status) {
  NVK_CUDNN_API_GUARD();
  switch (status) {
  case CUDNN_STATUS_SUCCESS:
    return "The operation completed successfully.";
  case CUDNN_STATUS_NOT_INITIALIZED:
    return "The cuDNN handle or underlying CUDA context is not initialized.";
  case CUDNN_STATUS_ALLOC_FAILED:
    return "A host or device allocation failed.";
  case CUDNN_STATUS_BAD_PARAM:
    return "A cuDNN parameter, descriptor, or device memory range is invalid.";
  case CUDNN_STATUS_NOT_SUPPORTED:
    return "The requested cuDNN configuration is not supported by this "
           "implementation.";
  case CUDNN_STATUS_EXECUTION_FAILED:
    return "The GPU kernel failed to execute.";
  case CUDNN_STATUS_ARCH_MISMATCH:
    return "The cubin is incompatible with the active GPU.";
  case CUDNN_STATUS_MAPPING_ERROR:
    return "The device memory mapping is invalid.";
  case CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED:
    return "A device allocation failed.";
  case CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER:
    return "The CUDA driver failed to execute the GPU operation.";
  case CUDNN_STATUS_EXECUTION_FAILED_CUDART:
    return "The CUDA runtime failed to execute the GPU operation.";
  default:
    switch (CUDNN_STATUS_CATEGORY(status)) {
    case 1000:
      return "A cuDNN initialization, version, or runtime status occurred.";
    case 2000:
      return "A cuDNN parameter or descriptor is invalid.";
    case 3000:
      return "The requested cuDNN operation or configuration is unsupported.";
    case 4000:
      return "A cuDNN internal error occurred.";
    case 5000:
      return "A GPU operation failed during execution.";
    default:
      return "Unrecognized cuDNN status code.";
    }
  }
}

/* The backward cubin is kept out of cudnnCreate so programs that use only the
 * forward API do not require this optional kernel artifact. */
#define CUDNN_BACKWARD_KERNEL_NAME "nvk_cudnn_conv2d_backward_f32_v2"
#define CUDNN_BACKWARD_KERNEL_ENV "NVK_CUDNN_BACKWARD_CUBIN"

static bool find_backward_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/conv2d_backward_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin",
      "kernels/cudnn/conv2d_backward_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_BACKWARD_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static cudnnStatus_t ensure_backward_state(cudnnHandle_t handle) {
  if (handle->backward_function)
    return CUDNN_STATUS_SUCCESS;
  cudnnStatus_t cleanup = unload_backward_state(handle);
  if (cleanup != CUDNN_STATUS_SUCCESS)
    return cleanup;
  char path[PATH_MAX];
  if (!find_backward_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUfunction function = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result == CUDA_SUCCESS)
    result = load_single_parameter_kernel(module, CUDNN_BACKWARD_KERNEL_NAME,
                                sizeof(nvk_cudnn_conv2d_params), &function);
  if (result != CUDA_SUCCESS) {
    /* Capture may prevent immediate unload of an incompatible override.
     * Retain the module so a subsequent call can release it safely. */
    handle->backward_module = module;
    (void)unload_backward_state(handle);
    return map_driver_error(result);
  }
  handle->backward_module = module;
  handle->backward_function = function;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ensure_softmax_state(cudnnHandle_t handle) {
  if (handle->softmax_module && handle->softmax_function)
    return CUDNN_STATUS_SUCCESS;

  char path[PATH_MAX];
  if (!find_softmax_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUfunction function = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result == CUDA_SUCCESS)
    result = load_single_parameter_kernel(
        module, CUDNN_SOFTMAX_KERNEL_NAME,
        sizeof(nvk_cudnn_softmax_params), &function);
  if (result != CUDA_SUCCESS) {
    if (module)
      (void)cuModuleUnload(module);
    return map_driver_error(result);
  }
  handle->softmax_module = module;
  handle->softmax_function = function;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_softmax_prepare(cudnnHandle_t candidate, bool sink) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = ensure_softmax_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (sink)
    return prepare_graph_kernel(handle->softmax_module, "nvk_cudnn_graph_softmax_sink_fwd_v1",
        sizeof(nvk_cudnn_graph_softmax_sink_params), &handle->graph_softmax_sink_function);
  return prepare_graph_kernel(handle->softmax_module, "nvk_cudnn_graph_softmax_fwd_v1",
      sizeof(nvk_cudnn_graph_softmax_params), &handle->graph_softmax_function);
}

cudnnStatus_t nvk_cudnn_graph_softmax_launch(
    cudnnHandle_t candidate, const nvk_cudnn_graph_softmax_sink_params *params) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const bool sink = params->sink_address != 0;
  CUfunction function = sink ? handle->graph_softmax_sink_function : handle->graph_softmax_function;
  if (!function)
    return CUDNN_STATUS_NOT_INITIALIZED;
  const uint32_t *dims = params->base.dimensions;
  const uint32_t rows = dims[0] * dims[1] * dims[2];
  const void *parameter_block = sink ? (const void *)params : &params->base;
  void *args[] = {(void *)parameter_block};
  return map_driver_error(cuLaunchKernel(function, rows, 1, 1,
      NVK_CUDNN_SOFTMAX_BLOCK_SIZE, 1, 1, 0, (CUstream)handle->stream, args, NULL));
}

static cudnnStatus_t ensure_activation_state(cudnnHandle_t handle) {
  if (handle->activation_module && handle->activation_function)
    return CUDNN_STATUS_SUCCESS;

  char path[PATH_MAX];
  if (!find_activation_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUfunction function = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&function, module,
                                 CUDNN_ACTIVATION_KERNEL_NAME);
  if (result != CUDA_SUCCESS) {
    if (module)
      (void)cuModuleUnload(module);
    return map_driver_error(result);
  }
  handle->activation_module = module;
  handle->activation_function = function;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t load_tensor_kernel(CUmodule *module, CUfunction *function,
                                       const char *path, const char *entry,
                                       size_t parameter_bytes) {
  CUmodule loaded = NULL;
  CUfunction found = NULL;
  CUresult result = cuModuleLoad(&loaded, path);
  if (result == CUDA_SUCCESS)
    result = parameter_bytes
                 ? load_single_parameter_kernel(loaded, entry, parameter_bytes, &found)
                 : cuModuleGetFunction(&found, loaded, entry);
  if (result != CUDA_SUCCESS) {
    if (loaded)
      (void)cuModuleUnload(loaded);
    return map_driver_error(result);
  }
  *module = loaded;
  *function = found;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ensure_pooling_state(cudnnHandle_t handle) {
  if (handle->pooling_function)
    return CUDNN_STATUS_SUCCESS;
  char path[PATH_MAX];
  if (!find_pooling_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return load_tensor_kernel(&handle->pooling_module, &handle->pooling_function,
                            path, CUDNN_POOLING_KERNEL_NAME, 0);
}

static int resample_kernel_index(cudnnDataType_t storage_type) {
  switch (storage_type) {
  case CUDNN_DATA_FLOAT: return 0;
  case CUDNN_DATA_HALF: return 1;
  case CUDNN_DATA_BFLOAT16: return 2;
  default: return -1;
  }
}

cudnnStatus_t nvk_cudnn_graph_resample_prepare(cudnnHandle_t candidate,
                                               cudnnDataType_t storage_type,
                                               bool volumetric) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const int index = resample_kernel_index(storage_type);
  if (index < 0)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

  CUmodule *module = &handle->resample_modules[volumetric];
  CUfunction *function = &handle->resample_functions[volumetric][index];
  if (*function)
    return CUDNN_STATUS_SUCCESS;
  static const char *const entries[][3] = {
      {"nvk_cudnn_resample_f32", "nvk_cudnn_resample_f16", "nvk_cudnn_resample_bf16"},
      {"nvk_cudnn_resample3d_f32", "nvk_cudnn_resample3d_f16", "nvk_cudnn_resample3d_bf16"}};
  const char *entry = entries[volumetric][index];
  if (*module)
    return map_driver_error(cuModuleGetFunction(function, *module, entry));

  static const char *const candidates[][4] = {{
      "../kernels/cudnn/resample_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/resample_f32.sm_86.cubin",
      "kernels/cudnn/resample_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/resample_f32.sm_86.cubin"}, {
      "../kernels/cudnn/resample3d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/resample3d_f32.sm_86.cubin",
      "kernels/cudnn/resample3d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/resample3d_f32.sm_86.cubin"}};
  const char *variable = volumetric ? "NVK_CUDNN_RESAMPLE3D_CUBIN" : "NVK_CUDNN_RESAMPLE_CUBIN";
  char path[PATH_MAX];
  if (!find_library_kernel_path(path, sizeof(path), variable, candidates[volumetric],
                                sizeof(candidates[0]) / sizeof(candidates[0][0]), true))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return load_tensor_kernel(module, function, path, entry, 0);
}

static cudnnStatus_t ensure_bn_inference_state(cudnnHandle_t handle) {
  if (handle->bn_inference_function)
    return CUDNN_STATUS_SUCCESS;
  static const char *const candidates[] = {
      "../kernels/cudnn/batchnorm_inference_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/batchnorm_inference_f32.sm_86.cubin",
      "kernels/cudnn/batchnorm_inference_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/batchnorm_inference_f32.sm_86.cubin"};
  char path[PATH_MAX];
  if (!find_library_kernel_path(path, sizeof(path), "NVK_CUDNN_BATCHNORM_CUBIN",
                                candidates, sizeof(candidates) / sizeof(candidates[0]), true))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return load_tensor_kernel(&handle->bn_inference_module, &handle->bn_inference_function,
                            path, "nvk_cudnn_batchnorm_inference_f32", 0);
}

static cudnnStatus_t ensure_bn_inference_typed_state(
    cudnnHandle_t handle, cudnnDataType_t data_type, CUfunction *function) {
  cudnnStatus_t status = ensure_bn_inference_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (data_type == CUDNN_DATA_FLOAT) {
    *function = handle->bn_inference_function;
    return CUDNN_STATUS_SUCCESS;
  }
  CUfunction *cached = NULL;
  const char *entry = NULL;
  if (data_type == CUDNN_DATA_HALF) {
    cached = &handle->bn_inference_f16_function;
    entry = "nvk_cudnn_batchnorm_inference_f16_v1";
  } else if (data_type == CUDNN_DATA_BFLOAT16) {
    cached = &handle->bn_inference_bf16_function;
    entry = "nvk_cudnn_batchnorm_inference_bf16_v1";
  } else {
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  }
  if (!*cached) {
    CUresult result = cuModuleGetFunction(cached, handle->bn_inference_module,
                                          entry);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  *function = *cached;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ensure_bn_inference_rank5_state(
    cudnnHandle_t handle, cudnnDataType_t data_type, CUfunction *function) {
  cudnnStatus_t status = ensure_bn_inference_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const char *entry = NULL;
  switch (data_type) {
  case CUDNN_DATA_FLOAT:
    entry = "nvk_cudnn_batchnorm_inference_f32_v2";
    break;
  case CUDNN_DATA_HALF:
    entry = "nvk_cudnn_batchnorm_inference_f16_v2";
    break;
  case CUDNN_DATA_BFLOAT16:
    entry = "nvk_cudnn_batchnorm_inference_bf16_v2";
    break;
  default:
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  }
  CUresult result = cuModuleGetFunction(function, handle->bn_inference_module,
                                         entry);
  return result == CUDA_SUCCESS ? CUDNN_STATUS_SUCCESS : map_driver_error(result);
}

cudnnStatus_t nvk_cudnn_batchnorm_training_prepare(cudnnHandle_t candidate) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (handle->bn_training_function)
    return CUDNN_STATUS_SUCCESS;
  static const char *const candidates[] = {
      "../kernels/cudnn/batchnorm_training_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/batchnorm_training_f32.sm_86.cubin",
      "kernels/cudnn/batchnorm_training_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/batchnorm_training_f32.sm_86.cubin"};
  char path[PATH_MAX];
  if (!find_library_kernel_path(path, sizeof(path), "NVK_CUDNN_BATCHNORM_TRAINING_CUBIN",
                                candidates, sizeof(candidates) / sizeof(candidates[0]), true))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return load_tensor_kernel(&handle->bn_training_module, &handle->bn_training_function,
                            path, "nvk_cudnn_batchnorm_training_f32_v4", 0);
}

cudnnStatus_t nvk_cudnn_graph_batchnorm_prepare(cudnnHandle_t candidate) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS || handle->bn_graph_function)
    return status;
  static const char *const candidates[] = {
      "../kernels/cudnn/batchnorm_graph_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/batchnorm_graph_f32.sm_86.cubin",
      "kernels/cudnn/batchnorm_graph_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/batchnorm_graph_f32.sm_86.cubin"};
  char path[PATH_MAX];
  if (!find_library_kernel_path(path, sizeof(path), "NVK_CUDNN_BATCHNORM_GRAPH_CUBIN",
                                candidates, sizeof(candidates) / sizeof(candidates[0]), true))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return load_tensor_kernel(&handle->bn_graph_module, &handle->bn_graph_function,
                            path, "nvk_cudnn_batchnorm_graph_f32", 0);
}

cudnnStatus_t nvk_cudnn_graph_batchnorm_launch(
    cudnnHandle_t handle, const nvk_cudnn_bn_graph_params *params) {
  const unsigned threads = NVK_CUDNN_BN_GRAPH_THREADS;
  unsigned blocks = (params->element_count + threads - 1) / threads;
  if (blocks > 65535)
    blocks = 65535;
  void *args[] = {(void *)params};
  return map_driver_error(cuLaunchKernel(handle->bn_graph_function, blocks,
      1, 1, threads, 1, 1, 0, (CUstream)handle->stream, args, NULL));
}

static cudnnStatus_t load_sdpa_backward_module(cudnnHandle_t handle) {
  if (handle->sdpa_backward_module)
    return CUDNN_STATUS_SUCCESS;
  static const char *const candidates[] = {
      "../kernels/cudnn/sdpa_backward.sm_86.cubin",
      "../cuda/kernels/cudnn/sdpa_backward.sm_86.cubin",
      "kernels/cudnn/sdpa_backward.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/sdpa_backward.sm_86.cubin"};
  char path[PATH_MAX];
  if (!find_library_kernel_path(path, sizeof(path), "NVK_CUDNN_SDPA_BACKWARD_CUBIN",
                                candidates, sizeof(candidates) / sizeof(candidates[0]), true))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  static const char *const entries[] = {
      "nvk_cudnn_sdpa_backward_q", "nvk_cudnn_sdpa_backward_k", "nvk_cudnn_sdpa_backward_v"};
  CUfunction functions[NVK_SDPA_DO];
  for (size_t i = 0; i < NVK_SDPA_DO; ++i) {
    result = load_single_parameter_kernel(module, entries[i],
                                           sizeof(nvk_cudnn_sdpa_backward_params), &functions[i]);
    if (result != CUDA_SUCCESS) {
      (void)cuModuleUnload(module);
      return map_driver_error(result);
    }
  }
  memcpy(handle->sdpa_backward_functions, functions, sizeof(functions));
  handle->sdpa_backward_module = module;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_sdpa_backward_prepare(cudnnHandle_t candidate,
                                                   bool bias, bool dbias, bool dsink) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = load_sdpa_backward_module(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const size_t parameter_size = sizeof(nvk_cudnn_sdpa_backward_bias_params);
  if (bias && !handle->sdpa_backward_bias_functions[0]) {
    static const char *const entries[] = {
        "nvk_cudnn_sdpa_backward_q_bias_v1", "nvk_cudnn_sdpa_backward_k_bias_v1",
        "nvk_cudnn_sdpa_backward_v_bias_v1"};
    CUfunction functions[NVK_SDPA_DO];
    for (size_t i = 0; i < NVK_SDPA_DO; ++i) {
      CUresult result = load_single_parameter_kernel(handle->sdpa_backward_module,
                                                       entries[i], parameter_size, &functions[i]);
      if (result != CUDA_SUCCESS)
        return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED : map_driver_error(result);
    }
    memcpy(handle->sdpa_backward_bias_functions, functions, sizeof(functions));
  }
  if (dbias) {
    status = prepare_graph_kernel(handle->sdpa_backward_module, "nvk_cudnn_sdpa_backward_dbias_v1",
                                 parameter_size, &handle->sdpa_dbias_function);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (dsink)
    return prepare_graph_kernel(handle->sdpa_backward_module, "nvk_cudnn_sdpa_backward_dsink_v1",
        sizeof(nvk_cudnn_sdpa_backward_sink_params), &handle->sdpa_dsink_function);
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_sdpa_backward_launch(
    cudnnHandle_t candidate, const nvk_cudnn_sdpa_backward_sink_params *arguments) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const nvk_cudnn_sdpa_backward_bias_params *params = &arguments->base;
  const CUfunction *functions = params->bias.address ? handle->sdpa_backward_bias_functions
                                                     : handle->sdpa_backward_functions;
  if (!functions[0] || (params->dbias.address && !handle->sdpa_dbias_function) ||
      (arguments->dsink_address && !handle->sdpa_dsink_function))
    return CUDNN_STATUS_NOT_INITIALIZED;
  const nvk_cudnn_sdpa_forward_params *a = &params->base.attention;
  const uint32_t batches = params->batches;
  const uint32_t rows[] = {batches * a->query_heads * a->query_length,
                           batches * a->key_heads * a->kv_length,
                           batches * a->value_heads * a->kv_length};
  const uint32_t width[] = {a->qk_depth, a->qk_depth, a->value_depth};
  const void *parameter_block = params->bias.address ? (const void *)params : &params->base;
  void *args[] = {(void *)parameter_block};
  for (size_t i = 0; i < NVK_SDPA_DO; ++i) {
    const unsigned columns = 1 + (width[i] - 1) / NVK_CUDNN_SDPA_THREADS;
    CUresult result = cuLaunchKernel(functions[i], rows[i], columns, 1,
        NVK_CUDNN_SDPA_THREADS, 1, 1, 0, (CUstream)handle->stream, args, NULL);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  if (params->dbias.address) {
    uint64_t count = 1;
    for (size_t axis = 0; axis < 4; ++axis)
      count *= params->dbias_dimensions[axis];
    const uint32_t blocks = (uint32_t)((count + NVK_CUDNN_SDPA_THREADS - 1) / NVK_CUDNN_SDPA_THREADS);
    CUresult result = cuLaunchKernel(handle->sdpa_dbias_function, blocks, 1, 1,
        NVK_CUDNN_SDPA_THREADS, 1, 1, 0, (CUstream)handle->stream, args, NULL);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  if (arguments->dsink_address) {
    void *sink_args[] = {(void *)arguments};
    return map_driver_error(cuLaunchKernel(handle->sdpa_dsink_function, a->query_heads, 1, 1,
        NVK_CUDNN_SDPA_THREADS, 1, 1, 0, (CUstream)handle->stream, sink_args, NULL));
  }
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_sdpa_forward_prepare(cudnnHandle_t candidate, bool bias, bool sink) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle->sdpa_forward_function) {
    static const char *const candidates[] = {
        "../kernels/cudnn/sdpa_forward.sm_86.cubin",
        "../cuda/kernels/cudnn/sdpa_forward.sm_86.cubin",
        "kernels/cudnn/sdpa_forward.sm_86.cubin",
        "../share/nvk-cuda/kernels/cudnn/sdpa_forward.sm_86.cubin"};
    char path[PATH_MAX];
    if (!find_library_kernel_path(path, sizeof(path),
                                  "NVK_CUDNN_SDPA_FORWARD_CUBIN", candidates,
                                  sizeof(candidates) / sizeof(candidates[0]), true))
      return CUDNN_STATUS_NOT_SUPPORTED;
    status = load_tensor_kernel(&handle->sdpa_forward_module, &handle->sdpa_forward_function,
        path, "nvk_cudnn_sdpa_forward", sizeof(nvk_cudnn_sdpa_forward_params));
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (sink)
    return prepare_graph_kernel(handle->sdpa_forward_module, "nvk_cudnn_sdpa_forward_sink_v1",
        sizeof(nvk_cudnn_sdpa_forward_sink_params), &handle->sdpa_forward_sink_function);
  if (bias)
    return prepare_graph_kernel(handle->sdpa_forward_module, "nvk_cudnn_sdpa_forward_bias_v1",
        sizeof(nvk_cudnn_sdpa_forward_bias_params), &handle->sdpa_forward_bias_function);
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_sdpa_forward_launch(
    cudnnHandle_t candidate, const nvk_cudnn_sdpa_forward_sink_params *params, uint32_t rows) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUfunction function = handle->sdpa_forward_function;
  const void *parameter_block = &params->base.base;
  if (params->sink_address) {
    function = handle->sdpa_forward_sink_function;
    parameter_block = params;
  } else if (params->base.bias.address) {
    function = handle->sdpa_forward_bias_function;
    parameter_block = &params->base;
  }
  if (!function)
    return CUDNN_STATUS_NOT_INITIALIZED;
  const unsigned columns = 1 + (params->base.base.value_depth - 1) / NVK_CUDNN_SDPA_THREADS;
  void *args[] = {(void *)parameter_block};
  return map_driver_error(cuLaunchKernel(
      function, rows, columns, 1,
      NVK_CUDNN_SDPA_THREADS, 1, 1, 0, (CUstream)handle->stream, args, NULL));
}

cudnnStatus_t nvk_cudnn_graph_norm_forward_prepare(cudnnHandle_t candidate) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS || handle->norm_forward_function)
    return status;
  static const char *const candidates[] = {
      "../kernels/cudnn/norm_forward.sm_86.cubin",
      "../cuda/kernels/cudnn/norm_forward.sm_86.cubin",
      "kernels/cudnn/norm_forward.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/norm_forward.sm_86.cubin"};
  char path[PATH_MAX];
  if (!find_library_kernel_path(path, sizeof(path),
                                "NVK_CUDNN_NORM_FORWARD_CUBIN", candidates,
                                sizeof(candidates) / sizeof(candidates[0]), true))
    return CUDNN_STATUS_NOT_SUPPORTED;
  return load_tensor_kernel(&handle->norm_forward_module,
                            &handle->norm_forward_function, path,
                            "nvk_cudnn_norm_forward", sizeof(nvk_cudnn_norm_forward_params));
}

cudnnStatus_t nvk_cudnn_graph_norm_forward_launch(
    cudnnHandle_t candidate, const nvk_cudnn_norm_forward_params *params) {
  cudnnHandle_t handle;
  if (!params)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle->norm_forward_function)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (params->rows == 0)
    return CUDNN_STATUS_BAD_PARAM;
  void *args[] = {(void *)params};
  return map_driver_error(cuLaunchKernel(
      handle->norm_forward_function, params->rows, 1, 1,
      NVK_CUDNN_NORM_FORWARD_THREADS, 1, 1, 0,
      (CUstream)handle->stream, args, NULL));
}

cudnnStatus_t nvk_cudnn_graph_norm_backward_prepare(cudnnHandle_t candidate) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (handle->norm_backward_data_function &&
      handle->norm_backward_affine_function)
    return CUDNN_STATUS_SUCCESS;

  static const char *const candidates[] = {
      "../kernels/cudnn/norm_backward.sm_86.cubin",
      "../cuda/kernels/cudnn/norm_backward.sm_86.cubin",
      "kernels/cudnn/norm_backward.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/norm_backward.sm_86.cubin"};
  char path[PATH_MAX];
  CUmodule newly_loaded = NULL;
  CUmodule module = handle->norm_backward_module;
  if (!module) {
    if (!find_library_kernel_path(
            path, sizeof(path), "NVK_CUDNN_NORM_BACKWARD_CUBIN", candidates,
            sizeof(candidates) / sizeof(candidates[0]), true))
      return CUDNN_STATUS_NOT_SUPPORTED;
    CUresult result = cuModuleLoad(&newly_loaded, path);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    module = newly_loaded;
  }

  CUfunction data_function = handle->norm_backward_data_function;
  CUfunction affine_function = handle->norm_backward_affine_function;
  CUresult result = CUDA_SUCCESS;
  if (!data_function)
    result = load_single_parameter_kernel(
        module, "nvk_cudnn_norm_backward_data",
        sizeof(nvk_cudnn_norm_backward_params), &data_function);
  if (result == CUDA_SUCCESS && !affine_function)
    result = load_single_parameter_kernel(
        module, "nvk_cudnn_norm_backward_affine",
        sizeof(nvk_cudnn_norm_backward_params), &affine_function);
  if (result != CUDA_SUCCESS) {
    if (newly_loaded)
      (void)cuModuleUnload(newly_loaded);
    return map_driver_error(result);
  }

  if (newly_loaded)
    handle->norm_backward_module = newly_loaded;
  handle->norm_backward_data_function = data_function;
  handle->norm_backward_affine_function = affine_function;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_norm_backward_launch(
    cudnnHandle_t candidate, const nvk_cudnn_norm_backward_params *params) {
  if (!params)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!params->addresses[NVK_CUDNN_NORM_BACKWARD_X] ||
      !params->addresses[NVK_CUDNN_NORM_BACKWARD_DY] ||
      !params->addresses[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV] ||
      !params->addresses[NVK_CUDNN_NORM_BACKWARD_DX] ||
      params->rank < 2 || params->rank > 5 || params->axes == 0 ||
      params->rows == 0 || params->elements == 0 ||
      params->rows > INT32_MAX || params->elements > INT32_MAX)
    return CUDNN_STATUS_BAD_PARAM;
  const bool affine =
      params->addresses[NVK_CUDNN_NORM_BACKWARD_DSCALE] ||
      params->addresses[NVK_CUDNN_NORM_BACKWARD_DBIAS];
  if (!handle->norm_backward_data_function ||
      (affine && !handle->norm_backward_affine_function))
    return CUDNN_STATUS_NOT_INITIALIZED;

  void *args[] = {(void *)params};
  CUresult result = cuLaunchKernel(
      handle->norm_backward_data_function, params->rows, 1, 1,
      NVK_CUDNN_NORM_BACKWARD_THREADS, 1, 1, 0,
      (CUstream)handle->stream, args, NULL);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!affine)
    return CUDNN_STATUS_SUCCESS;
  result = cuLaunchKernel(
      handle->norm_backward_affine_function, params->elements, 1, 1,
      NVK_CUDNN_NORM_BACKWARD_THREADS, 1, 1, 0,
      (CUstream)handle->stream, args, NULL);
  return map_driver_error(result);
}

static cudnnStatus_t unload_softmax_state(cudnnHandle_t handle) {
  handle->graph_softmax_function = NULL;
  handle->graph_softmax_sink_function = NULL;
  if (!handle->softmax_module) {
    handle->softmax_function = NULL;
    return CUDNN_STATUS_SUCCESS;
  }
  CUmodule module = handle->softmax_module;
  handle->softmax_module = NULL;
  handle->softmax_function = NULL;
  return map_driver_error(cuModuleUnload(module));
}

static cudnnStatus_t unload_activation_state(cudnnHandle_t handle) {
  if (!handle->activation_module) {
    handle->activation_function = NULL;
    return CUDNN_STATUS_SUCCESS;
  }
  CUmodule module = handle->activation_module;
  handle->activation_module = NULL;
  handle->activation_function = NULL;
  return map_driver_error(cuModuleUnload(module));
}

static cudnnStatus_t unload_pooling_state(cudnnHandle_t handle) {
  if (!handle->pooling_module) {
    handle->pooling_function = NULL;
    return CUDNN_STATUS_SUCCESS;
  }
  CUmodule module = handle->pooling_module;
  handle->pooling_module = NULL;
  handle->pooling_function = NULL;
  return map_driver_error(cuModuleUnload(module));
}

cudnnStatus_t nvk_cudnn_pooling_internal_require_owner(void) {
  return require_owner();
}

cudnnStatus_t nvk_cudnn_pooling_internal_validate_handle(
    cudnnHandle_t candidate) {
  cudnnHandle_t handle = NULL;
  return validate_handle(candidate, &handle);
}

cudnnStatus_t nvk_cudnn_pooling_internal_tensor_view(
    cudnnTensorDescriptor_t candidate, nvk_cudnn_pooling_tensor_view *view) {
  if (!view)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnTensorDescriptor_t desc = find_tensor(candidate);
  if (!desc || !desc->configured)
    return CUDNN_STATUS_BAD_PARAM;
  view->rank = desc->rank;
  view->dimensions[0] = desc->n;
  view->dimensions[1] = desc->c;
  view->dimensions[2] = desc->d;
  view->dimensions[3] = desc->h;
  view->dimensions[4] = desc->w;
  view->strides[0] = desc->n_stride;
  view->strides[1] = desc->c_stride;
  view->strides[2] = desc->d_stride;
  view->strides[3] = desc->h_stride;
  view->strides[4] = desc->w_stride;
  view->data_type = desc->data_type;
  view->format = desc->format;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_pooling_internal_tensor_span(
    cudnnTensorDescriptor_t candidate, bool require_nonoverlapping,
    size_t *span_bytes) {
  cudnnTensorDescriptor_t desc = find_tensor(candidate);
  if (!desc || !desc->configured)
    return CUDNN_STATUS_BAD_PARAM;
  return tensor_span_bytes(desc, require_nonoverlapping, span_bytes);
}

cudnnStatus_t nvk_cudnn_pooling_internal_validate_device_span(
    const void *pointer, size_t bytes) {
  return checked_span_for_device_pointer(pointer, bytes);
}

bool nvk_cudnn_pooling_internal_ranges_overlap(const void *left,
                                               size_t left_size,
                                               const void *right,
                                               size_t right_size) {
  return device_ranges_overlap(left, left_size, right, right_size);
}

static cudnnStatus_t launch_pooling_kernel(cudnnHandle_t handle, CUfunction function,
                                            const void *params, uint64_t work_items) {
  if (!params || !function || work_items == 0 || work_items > CUDNN_TENSOR_MAX_ELEMENTS)
    return CUDNN_STATUS_BAD_PARAM;
  CUdevice device = 0;
  CUresult result = cuCtxGetDevice(&device);
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(
        &max_threads_per_block, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (max_threads_per_block < (int)NVK_CUDNN_POOLING_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  uint64_t blocks = (work_items + NVK_CUDNN_POOLING_BLOCK_SIZE - 1u) /
                    NVK_CUDNN_POOLING_BLOCK_SIZE;
  if (max_grid_x <= 0 || blocks > (uint32_t)max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  int function_max_threads = 0;
  result = cuFuncGetAttribute(&function_max_threads,
                              CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                              function);
  if (result == CUDA_SUCCESS &&
      function_max_threads < (int)NVK_CUDNN_POOLING_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_SUPPORTED)
    return map_driver_error(result);

  void *kernel_params[] = {(void *)params};
  result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
                          NVK_CUDNN_POOLING_BLOCK_SIZE, 1, 1, 0,
                          (CUstream)handle->stream, kernel_params, NULL);
  return map_driver_error(result);
}
cudnnStatus_t nvk_cudnn_pooling_internal_launch(
    cudnnHandle_t candidate, const nvk_cudnn_pooling_params *params,
    cudnnDataType_t storage_type, uint64_t work_items, const nvk_cudnn_pooling_depth *depth) {
  if (!params)
    return CUDNN_STATUS_BAD_PARAM;
  if (depth || storage_type != CUDNN_DATA_FLOAT) {
    cudnnStatus_t status = nvk_cudnn_graph_resample_prepare(candidate, storage_type, depth != NULL);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    const nvk_cudnn_resample_params typed = {.pooling = *params};
    return nvk_cudnn_graph_resample_launch(candidate, &typed, storage_type, work_items, depth);
  }
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = ensure_pooling_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return launch_pooling_kernel(handle, handle->pooling_function, params, work_items);
}

cudnnStatus_t nvk_cudnn_graph_resample_launch(
    cudnnHandle_t handle, const nvk_cudnn_resample_params *params,
    cudnnDataType_t storage_type, uint64_t work_items, const nvk_cudnn_pooling_depth *depth) {
  const int index = resample_kernel_index(storage_type);
  if (index < 0)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  CUfunction function = handle->resample_functions[depth != NULL][index];
  if (depth) {
    const nvk_cudnn_resample3d_params args = {.resample = *params, .depth = *depth};
    return launch_pooling_kernel(handle, function, &args, work_items);
  }
  return launch_pooling_kernel(handle, function, params, work_items);
}

static cudnnStatus_t softmax_launch_geometry(
    const cudnnTensorDescriptor_t desc, cudnnSoftmaxMode_t mode,
    uint64_t *rows_out) {
  if (!desc || !rows_out)
    return CUDNN_STATUS_BAD_PARAM;
  size_t element_count = 0;
  if (!checked_tensor_elements(desc->n, desc->c, desc->h, desc->w,
                               &element_count))
    return CUDNN_STATUS_BAD_PARAM;
  uint64_t spatial = (uint64_t)(uint32_t)desc->h * (uint32_t)desc->w;
  if (spatial > UINT64_MAX / (uint32_t)desc->n)
    return CUDNN_STATUS_NOT_SUPPORTED;
  uint64_t rows = mode == CUDNN_SOFTMAX_MODE_INSTANCE
                      ? (uint32_t)desc->n
                      : (uint64_t)(uint32_t)desc->n * spatial;
  /* The kernel uses 32-bit row and reduction counts. The full tensor product
   * was checked above against 2^32 before descriptor fields are narrowed, so
   * both each reduction and the n*h*w grid fit the kernel ABI. */
  if ((uint64_t)element_count > UINT32_MAX || rows == 0 ||
      rows > UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED;
  *rows_out = rows;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t softmax_validate_launch_limits(cudnnHandle_t handle,
                                                    uint64_t rows) {
  CUdevice device = 0;
  CUresult result = cuDeviceGet(&device, 0);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  int max_grid_x = 0;
  int max_threads = 0;
  int max_shared = 0;
  result = cuDeviceGetAttribute(&max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_shared,
                                  CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (max_grid_x <= 0 || rows > (uint32_t)max_grid_x ||
      max_threads < (int)NVK_CUDNN_SOFTMAX_BLOCK_SIZE ||
      max_shared < (int)(NVK_CUDNN_SOFTMAX_BLOCK_SIZE * sizeof(float)))
    return CUDNN_STATUS_NOT_SUPPORTED;

  int function_threads = 0;
  result = cuFuncGetAttribute(&function_threads,
                              CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                              handle->softmax_function);
  if (result == CUDA_SUCCESS &&
      function_threads < (int)NVK_CUDNN_SOFTMAX_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_SUPPORTED)
    return map_driver_error(result);

  int function_shared = 0;
  result = cuFuncGetAttribute(&function_shared,
                              CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                              handle->softmax_function);
  if (result == CUDA_SUCCESS && function_shared > max_shared)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_SUPPORTED)
    return map_driver_error(result);
  return CUDNN_STATUS_SUCCESS;
}

static void softmax_copy_strides(const cudnnTensorDescriptor_t desc,
                                 uint32_t *stride_n, uint32_t *stride_c,
                                 uint32_t *stride_d, uint32_t *stride_h,
                                 uint32_t *stride_w) {
  *stride_n = (uint32_t)desc->n_stride;
  *stride_c = (uint32_t)desc->c_stride;
  *stride_d = 0;
  *stride_h = (uint32_t)desc->h_stride;
  *stride_w = (uint32_t)desc->w_stride;
}

static uint32_t softmax_storage_type(cudnnDataType_t data_type) {
  switch (data_type) {
  case CUDNN_DATA_FLOAT: return NVK_GEMM_TYPE_F32;
  case CUDNN_DATA_HALF: return NVK_GEMM_TYPE_F16;
  case CUDNN_DATA_BFLOAT16: return NVK_GEMM_TYPE_BF16;
  default: return UINT32_MAX;
  }
}

static cudnnStatus_t softmax_validate_pointer_alignment(cudnnDataType_t type,
                                                        const void *pointer) {
  const size_t alignment = nvk_cudnn_float_storage_bytes(type);
  if (!alignment)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  return (uintptr_t)pointer % alignment == 0
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
}

static cudnnStatus_t launch_softmax(cudnnHandle_t handle,
                                    nvk_cudnn_softmax_params *params,
                                    uint64_t rows) {
  cudnnStatus_t status = ensure_softmax_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = softmax_validate_launch_limits(handle, rows);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUstream stream = (CUstream)handle->stream;
  void *kernel_params[] = {params};
  CUresult result = cuLaunchKernel(handle->softmax_function,
                                   (unsigned int)rows, 1, 1,
                                   NVK_CUDNN_SOFTMAX_BLOCK_SIZE, 1, 1, 0,
                                   stream, kernel_params, NULL);
  return map_driver_error(result);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSoftmaxForward(
    cudnnHandle_t candidate, cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t y_desc, void *y) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t xd =
      find_tensor((cudnnTensorDescriptor_t)x_desc);
  cudnnTensorDescriptor_t yd =
      find_tensor((cudnnTensorDescriptor_t)y_desc);
  if (!alpha || !beta || !x || !y || !xd || !yd || !xd->configured ||
      !yd->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (algo < CUDNN_SOFTMAX_FAST || algo > CUDNN_SOFTMAX_LOG ||
      (mode != CUDNN_SOFTMAX_MODE_INSTANCE &&
       mode != CUDNN_SOFTMAX_MODE_CHANNEL)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!softmax_dimensions_equal(xd, yd) || xd->data_type != yd->data_type) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  const uint32_t storage_type = softmax_storage_type(xd->data_type);
  if (storage_type == UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  size_t x_span = 0;
  size_t y_span = 0;
  status = tensor4d_span_bytes(xd, false, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = tensor4d_span_bytes(yd, true, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = softmax_validate_pointer_alignment(xd->data_type, x);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = softmax_validate_pointer_alignment(yd->data_type, y);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (x == y) {
    if (!softmax_descriptors_equal(xd, yd)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  } else if (device_ranges_overlap(x, x_span, y, y_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = checked_span_for_device_pointer(x, x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(y, y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  uint64_t rows = 0;
  status = softmax_launch_geometry(xd, mode, &rows);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_softmax_params params;
  memset(&params, 0, sizeof(params));
  params.x = (uint64_t)(uintptr_t)x;
  params.y = (uint64_t)(uintptr_t)y;
  params.n = (uint32_t)xd->n;
  params.c = (uint32_t)xd->c;
  params.d = 1;
  params.h = (uint32_t)xd->h;
  params.w = (uint32_t)xd->w;
  params.rank = 4;
  params.mode = (uint32_t)mode;
  params.algorithm = (uint32_t)algo;
  params.direction = NVK_CUDNN_SOFTMAX_FORWARD;
  params.storage_type = storage_type;
  softmax_copy_strides(xd, &params.x_stride_n,
                       &params.x_stride_c, &params.x_stride_d,
                       &params.x_stride_h, &params.x_stride_w);
  softmax_copy_strides(yd, &params.y_stride_n,
                       &params.y_stride_c, &params.y_stride_d,
                       &params.y_stride_h, &params.y_stride_w);
  memcpy(&params.alpha, alpha, sizeof(params.alpha));
  memcpy(&params.beta, beta, sizeof(params.beta));
  status = launch_softmax(handle, &params, rows);

done:
  nvk_cudnn_error_record(status, "cudnnSoftmaxForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSoftmaxBackward(
    cudnnHandle_t candidate, cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t y_desc, const void *y,
    const cudnnTensorDescriptor_t dy_desc, const void *dy, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t yd =
      find_tensor((cudnnTensorDescriptor_t)y_desc);
  cudnnTensorDescriptor_t dyd =
      find_tensor((cudnnTensorDescriptor_t)dy_desc);
  cudnnTensorDescriptor_t dxd =
      find_tensor((cudnnTensorDescriptor_t)dx_desc);
  if (!alpha || !beta || !y || !dy || !dx || !yd || !dyd || !dxd ||
      !yd->configured || !dyd->configured || !dxd->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (algo < CUDNN_SOFTMAX_FAST || algo > CUDNN_SOFTMAX_LOG ||
      (mode != CUDNN_SOFTMAX_MODE_INSTANCE &&
       mode != CUDNN_SOFTMAX_MODE_CHANNEL)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!softmax_dimensions_equal(yd, dyd) ||
      !softmax_dimensions_equal(yd, dxd) ||
      yd->data_type != dyd->data_type || yd->data_type != dxd->data_type) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  const uint32_t storage_type = softmax_storage_type(yd->data_type);
  if (storage_type == UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  size_t y_span = 0;
  size_t dy_span = 0;
  size_t dx_span = 0;
  status = tensor4d_span_bytes(yd, false, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = tensor4d_span_bytes(dyd, false, &dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = tensor4d_span_bytes(dxd, true, &dx_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = softmax_validate_pointer_alignment(yd->data_type, y);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = softmax_validate_pointer_alignment(dyd->data_type, dy);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = softmax_validate_pointer_alignment(dxd->data_type, dx);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (dy == dx) {
    if (!softmax_descriptors_equal(dyd, dxd)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  } else if (device_ranges_overlap(dy, dy_span, dx, dx_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (device_ranges_overlap(y, y_span, dx, dx_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = checked_span_for_device_pointer(y, y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(dy, dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(dx, dx_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  uint64_t rows = 0;
  status = softmax_launch_geometry(yd, mode, &rows);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_softmax_params params;
  memset(&params, 0, sizeof(params));
  params.y = (uint64_t)(uintptr_t)y;
  params.dy = (uint64_t)(uintptr_t)dy;
  params.dx = (uint64_t)(uintptr_t)dx;
  params.n = (uint32_t)yd->n;
  params.c = (uint32_t)yd->c;
  params.d = 1;
  params.h = (uint32_t)yd->h;
  params.w = (uint32_t)yd->w;
  params.rank = 4;
  params.mode = (uint32_t)mode;
  params.algorithm = (uint32_t)algo;
  params.direction = NVK_CUDNN_SOFTMAX_BACKWARD;
  params.storage_type = storage_type;
  softmax_copy_strides(yd, &params.y_stride_n,
                       &params.y_stride_c, &params.y_stride_d,
                       &params.y_stride_h, &params.y_stride_w);
  softmax_copy_strides(dyd, &params.dy_stride_n,
                       &params.dy_stride_c, &params.dy_stride_d,
                       &params.dy_stride_h, &params.dy_stride_w);
  softmax_copy_strides(dxd, &params.dx_stride_n,
                       &params.dx_stride_c, &params.dx_stride_d,
                       &params.dx_stride_h, &params.dx_stride_w);
  memcpy(&params.alpha, alpha, sizeof(params.alpha));
  memcpy(&params.beta, beta, sizeof(params.beta));
  status = launch_softmax(handle, &params, rows);

done:
  nvk_cudnn_error_record(status, "cudnnSoftmaxBackward", NULL);
  return status;
}

static void tensor_copy_strides(const cudnnTensorDescriptor_t desc,
                                    uint32_t strides[4]) {
  strides[0] = (uint32_t)desc->n_stride;
  strides[1] = (uint32_t)desc->c_stride;
  strides[2] = (uint32_t)desc->h_stride;
  strides[3] = (uint32_t)desc->w_stride;
}

static void tensor_copy_dimensions(const cudnnTensorDescriptor_t desc,
                                       uint32_t dimensions[4]) {
  dimensions[0] = (uint32_t)desc->n;
  dimensions[1] = (uint32_t)desc->c;
  dimensions[2] = (uint32_t)desc->h;
  dimensions[3] = (uint32_t)desc->w;
}

static void batchnorm_copy_dimensions(const cudnnTensorDescriptor_t desc,
                                      uint32_t dimensions[5]) {
  dimensions[0] = (uint32_t)desc->n;
  dimensions[1] = (uint32_t)desc->c;
  dimensions[2] = desc->rank == 5 ? (uint32_t)desc->d : 1u;
  dimensions[3] = (uint32_t)desc->h;
  dimensions[4] = (uint32_t)desc->w;
}

static void batchnorm_copy_strides(const cudnnTensorDescriptor_t desc,
                                   uint32_t strides[5]) {
  strides[0] = (uint32_t)desc->n_stride;
  strides[1] = (uint32_t)desc->c_stride;
  strides[2] = desc->rank == 5 ? (uint32_t)desc->d_stride : 0u;
  strides[3] = (uint32_t)desc->h_stride;
  strides[4] = (uint32_t)desc->w_stride;
}

static bool batchnorm_dimensions_equal(const cudnnTensorDescriptor_t left,
                                       const cudnnTensorDescriptor_t right) {
  if (!left || !right || left->rank != right->rank ||
      (left->rank != 4 && left->rank != 5))
    return false;
  return left->n == right->n && left->c == right->c &&
         (left->rank != 5 || left->d == right->d) &&
         left->h == right->h && left->w == right->w;
}

static bool batchnorm_strides_equal(const cudnnTensorDescriptor_t left,
                                    const cudnnTensorDescriptor_t right) {
  if (!batchnorm_dimensions_equal(left, right))
    return false;
  return left->n_stride == right->n_stride &&
         left->c_stride == right->c_stride &&
         (left->rank != 5 || left->d_stride == right->d_stride) &&
         left->h_stride == right->h_stride &&
         left->w_stride == right->w_stride;
}

static bool batchnorm_valid_mode(cudnnBatchNormMode_t mode) {
  return mode == CUDNN_BATCHNORM_PER_ACTIVATION || mode == CUDNN_BATCHNORM_SPATIAL ||
         mode == CUDNN_BATCHNORM_SPATIAL_PERSISTENT;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDeriveBNTensorDescriptor(
    cudnnTensorDescriptor_t derived, const cudnnTensorDescriptor_t x_desc,
    cudnnBatchNormMode_t mode) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t x = find_tensor(x_desc);
  if (!x || !x->configured || !find_tensor(derived) || !batchnorm_valid_mode(mode)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (x->rank != 4 && x->rank != 5) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  if (!nvk_cudnn_float_storage_bytes(x->data_type)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  bool per_activation = mode == CUDNN_BATCHNORM_PER_ACTIVATION;
  cudnnTensorFormat_t format = x->format;
  // Explicit-stride descriptors carry no layout flag. Recognize channel-last
  // storage for a packed per-activation parameter tensor.
  if (x->c_stride == 1 && x->w_stride >= x->c)
    format = CUDNN_TENSOR_NHWC;
  int dimensions[5] = {1, x->c, 1, 1, 1};
  int rank = x->rank;
  if (rank == 5) {
    dimensions[2] = per_activation ? x->d : 1;
    dimensions[3] = per_activation ? x->h : 1;
    dimensions[4] = per_activation ? x->w : 1;
  } else {
    dimensions[2] = per_activation ? x->h : 1;
    dimensions[3] = per_activation ? x->w : 1;
  }
  const cudnnDataType_t parameter_type =
      x->data_type == CUDNN_DATA_HALF ? CUDNN_DATA_FLOAT : x->data_type;
  status = cudnnSetTensorNdDescriptorEx(derived, format, parameter_type, rank,
                                        dimensions);
done:
  nvk_cudnn_error_record(status, "cudnnDeriveBNTensorDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDeriveNormTensorDescriptor(
    cudnnTensorDescriptor_t derived_scale_bias_desc,
    cudnnTensorDescriptor_t derived_mean_var_desc,
    const cudnnTensorDescriptor_t x_desc, cudnnNormMode_t mode,
    int group_count) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudnnTensorDescriptor_t x = find_tensor(x_desc);
  cudnnTensorDescriptor_t scale_bias = find_tensor(derived_scale_bias_desc);
  cudnnTensorDescriptor_t mean_var = find_tensor(derived_mean_var_desc);
  if (!x || !x->configured || !scale_bias || !mean_var || group_count != 1 ||
      (mode != CUDNN_NORM_PER_ACTIVATION && mode != CUDNN_NORM_PER_CHANNEL)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (x->rank != 4 && x->rank != 5) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!nvk_cudnn_float_storage_bytes(x->data_type)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  int dimensions[5] = {1, x->c, x->h, x->w, 1};
  if (x->rank == 5) {
    dimensions[2] = x->d;
    dimensions[3] = x->h;
    dimensions[4] = x->w;
  }
  if (mode == CUDNN_NORM_PER_CHANNEL) {
    for (int axis = 2; axis < x->rank; ++axis)
      dimensions[axis] = 1;
  }

  /* Explicit-stride descriptors do not carry a separate layout tag. Preserve
   * channel-last packing when its channel stride identifies that layout. */
  cudnnTensorFormat_t format = x->format;
  if (x->c_stride == 1 && x->w_stride >= x->c)
    format = CUDNN_TENSOR_NHWC;
  const cudnnDataType_t parameter_type =
      x->data_type == CUDNN_DATA_HALF ? CUDNN_DATA_FLOAT : x->data_type;

  status = cudnnSetTensorNdDescriptorEx(derived_scale_bias_desc, format,
                                        parameter_type, x->rank, dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnSetTensorNdDescriptorEx(derived_mean_var_desc, format,
                                        parameter_type, x->rank, dimensions);

done:
  nvk_cudnn_error_record(status, "cudnnDeriveNormTensorDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardInference(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode, const void *alpha,
    const void *beta, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t y_desc, void *y,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, const void *mean, const void *variance, double epsilon) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorDescriptor_t xd = find_tensor(x_desc), yd = find_tensor(y_desc);
  cudnnTensorDescriptor_t param = find_tensor(parameter_desc);
  if (!xd || !xd->configured || !yd || !yd->configured || !param || !param->configured ||
      !batchnorm_valid_mode(mode) || !(epsilon >= CUDNN_BN_MIN_EPSILON) ||
      !alpha || !beta || !batchnorm_dimensions_equal(xd, yd)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (xd->rank != 4 && xd->rank != 5) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  bool per_activation = mode == CUDNN_BATCHNORM_PER_ACTIVATION;
  if (param->rank != xd->rank || param->n != 1 || param->c != xd->c ||
      (param->rank == 5 && param->d != (per_activation ? xd->d : 1)) ||
      param->h != (per_activation ? xd->h : 1) ||
      param->w != (per_activation ? xd->w : 1)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  uint32_t storage_type;
  if (xd->data_type == CUDNN_DATA_FLOAT &&
      yd->data_type == CUDNN_DATA_FLOAT &&
      param->data_type == CUDNN_DATA_FLOAT) {
    storage_type = NVK_GEMM_TYPE_F32;
  } else if (xd->data_type == CUDNN_DATA_HALF &&
             yd->data_type == CUDNN_DATA_HALF &&
             param->data_type == CUDNN_DATA_FLOAT) {
    storage_type = NVK_GEMM_TYPE_F16;
  } else if (xd->data_type == CUDNN_DATA_BFLOAT16 &&
             yd->data_type == CUDNN_DATA_BFLOAT16 &&
             param->data_type == CUDNN_DATA_BFLOAT16) {
    storage_type = NVK_GEMM_TYPE_BF16;
  } else {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  size_t x_span, y_span, param_span;
  status = xd->rank == 5 ? tensor_span_bytes(xd, false, &x_span)
                         : tensor4d_span_bytes(xd, false, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = yd->rank == 5 ? tensor_span_bytes(yd, true, &y_span)
                         : tensor4d_span_bytes(yd, true, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = param->rank == 5 ? tensor_span_bytes(param, false, &param_span)
                            : tensor4d_span_bytes(param, false, &param_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  const void *buffers[] = {x, y, scale, bias, mean, variance};
  const cudnnTensorDescriptor_t buffer_descs[] = {
      xd, yd, param, param, param, param};
  const size_t spans[] = {x_span, y_span, param_span, param_span, param_span, param_span};
  for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
    const size_t alignment =
        nvk_cudnn_float_storage_bytes(buffer_descs[i]->data_type);
    if (!buffers[i] || alignment == 0 ||
        (uintptr_t)buffers[i] % alignment) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    status = checked_span_for_device_pointer(buffers[i], spans[i]);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    if (i != 1 && device_ranges_overlap(buffers[i], spans[i], y, y_span) &&
        !(i == 0 && x == y && batchnorm_strides_equal(xd, yd))) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  CUfunction function = NULL;
  status = xd->rank == 5
      ? ensure_bn_inference_rank5_state(handle, xd->data_type, &function)
      : ensure_bn_inference_typed_state(handle, xd->data_type, &function);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (xd->rank == 5) {
    nvk_cudnn_bn_inference_rank5_params p = {
        .x = (uintptr_t)x, .y = (uintptr_t)y, .scale = (uintptr_t)scale,
        .bias = (uintptr_t)bias, .mean = (uintptr_t)mean,
        .variance = (uintptr_t)variance, .epsilon = (float)epsilon,
        .storage_type = storage_type};
    memcpy(&p.alpha, alpha, sizeof(p.alpha));
    memcpy(&p.beta, beta, sizeof(p.beta));
    batchnorm_copy_dimensions(xd, p.dimensions);
    batchnorm_copy_strides(xd, p.x_stride);
    batchnorm_copy_strides(yd, p.y_stride);
    batchnorm_copy_strides(param, p.parameter_stride);
    if (!per_activation)
      p.parameter_stride[2] = p.parameter_stride[3] = p.parameter_stride[4] = 0;
    uint64_t count = (uint64_t)xd->n * xd->c * xd->d * xd->h * xd->w;
    void *args[] = {&p};
    status = map_driver_error(cuLaunchKernel(function,
        (unsigned)((count + 127) / 128), 1, 1, 128, 1, 1, 0,
        (CUstream)handle->stream, args, NULL));
  } else {
    nvk_cudnn_bn_inference_params p = {
        .x = (uintptr_t)x, .y = (uintptr_t)y, .scale = (uintptr_t)scale,
        .bias = (uintptr_t)bias, .mean = (uintptr_t)mean,
        .variance = (uintptr_t)variance, .epsilon = (float)epsilon,
        .storage_type = storage_type};
    memcpy(&p.alpha, alpha, sizeof(p.alpha));
    memcpy(&p.beta, beta, sizeof(p.beta));
    tensor_copy_dimensions(xd, p.dimensions);
    tensor_copy_strides(xd, p.x_stride);
    tensor_copy_strides(yd, p.y_stride);
    tensor_copy_strides(param, p.parameter_stride);
    if (!per_activation)
      p.parameter_stride[2] = p.parameter_stride[3] = 0;
    uint64_t count = (uint64_t)xd->n * xd->c * xd->h * xd->w;
    void *args[] = {&p};
    status = map_driver_error(cuLaunchKernel(function,
        (unsigned)((count + 127) / 128), 1, 1, 128, 1, 1, 0,
        (CUstream)handle->stream, args, NULL));
  }
done:
  nvk_cudnn_error_record(status, "cudnnBatchNormalizationForwardInference", NULL);
  return status;
}

typedef struct {
  const void *address;
  size_t span;
  size_t alignment;
  bool writable;
} BatchnormBuffer;

static cudnnStatus_t batchnorm_check_buffers(const BatchnormBuffer *buffers,
                                              size_t count,
                                              bool exact_alias) {
  for (size_t i = 0; i < count; ++i) {
    const BatchnormBuffer *buffer = &buffers[i];
    if (!buffer->address)
      continue; // Optional pairs are validated at the public entry point.
    if (buffer->alignment == 0 ||
        (uintptr_t)buffer->address % buffer->alignment != 0)
      return CUDNN_STATUS_BAD_PARAM;
    cudnnStatus_t status = checked_span_for_device_pointer(buffer->address, buffer->span);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    for (size_t j = 0; j < i; ++j) {
      const BatchnormBuffer *other = &buffers[j];
      if (!other->address || (!buffer->writable && !other->writable))
        continue;
      // The first two buffers are the only permitted in-place input/output pair.
      if (i == 1 && exact_alias)
        continue;
      if (device_ranges_overlap(buffer->address, buffer->span, other->address, other->span))
        return CUDNN_STATUS_BAD_PARAM;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static bool batchnorm_training_storage_supported(cudnnDataType_t type) {
  return type == CUDNN_DATA_FLOAT || type == CUDNN_DATA_HALF ||
         type == CUDNN_DATA_BFLOAT16;
}

static cudnnStatus_t batchnorm_training_descriptors(
    cudnnBatchNormMode_t mode, cudnnTensorDescriptor_t x,
    cudnnTensorDescriptor_t output, cudnnTensorDescriptor_t dy,
    cudnnTensorDescriptor_t parameter, nvk_cudnn_bn_training_params *p,
    size_t *x_span, size_t *output_span, size_t *dy_span, size_t *parameter_span) {
  if (!batchnorm_valid_mode(mode) || !x || !output || !parameter ||
      !x->configured || !output->configured || !parameter->configured ||
      !batchnorm_dimensions_equal(x, output) ||
      (p->backward &&
       (!dy || !dy->configured || !batchnorm_dimensions_equal(x, dy))))
    return CUDNN_STATUS_BAD_PARAM;
  if (x->rank != 4 && x->rank != 5)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (!batchnorm_training_storage_supported(x->data_type) ||
      output->data_type != x->data_type ||
      parameter->data_type != CUDNN_DATA_FLOAT ||
      (dy && dy->data_type != x->data_type))
    return CUDNN_STATUS_NOT_SUPPORTED;

  p->spatial = mode != CUDNN_BATCHNORM_PER_ACTIVATION;
  if (parameter->rank != x->rank || parameter->n != 1 ||
      parameter->c != x->c ||
      (parameter->rank == 5 &&
       parameter->d != (p->spatial ? 1 : x->d)) ||
      parameter->h != (p->spatial ? 1 : x->h) ||
      parameter->w != (p->spatial ? 1 : x->w))
    return CUDNN_STATUS_BAD_PARAM;

  cudnnStatus_t status = x->rank == 5 ? tensor_span_bytes(x, false, x_span)
                                     : tensor4d_span_bytes(x, false, x_span);
  if (status == CUDNN_STATUS_SUCCESS)
    status = x->rank == 5 ? tensor_span_bytes(output, true, output_span)
                          : tensor4d_span_bytes(output, true, output_span);
  if (status == CUDNN_STATUS_SUCCESS)
    status = x->rank == 5 ? tensor_span_bytes(parameter, true, parameter_span)
                          : tensor4d_span_bytes(parameter, true, parameter_span);
  if (status == CUDNN_STATUS_SUCCESS && dy)
    status = x->rank == 5 ? tensor_span_bytes(dy, false, dy_span)
                          : tensor4d_span_bytes(dy, false, dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  batchnorm_copy_dimensions(x, p->dimensions);
  batchnorm_copy_strides(x, p->x_stride);
  batchnorm_copy_strides(output, p->output_stride);
  batchnorm_copy_strides(parameter, p->parameter_stride);
  if (dy)
    batchnorm_copy_strides(dy, p->dy_stride);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t batchnorm_training_launch_typed(
    cudnnHandle_t handle, const nvk_cudnn_bn_training_params *p,
    cudnnDataType_t data_type) {
  cudnnStatus_t status = nvk_cudnn_batchnorm_training_prepare(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUfunction *function = &handle->bn_training_function;
  if (data_type != CUDNN_DATA_FLOAT) {
    const bool half = data_type == CUDNN_DATA_HALF;
    const char *entry = half ? "nvk_cudnn_batchnorm_training_f16_v1"
                             : "nvk_cudnn_batchnorm_training_bf16_v1";
    function = half ? &handle->bn_training_f16_function
                    : &handle->bn_training_bf16_function;
    status = prepare_graph_kernel(handle->bn_training_module, entry,
                                  sizeof(*p), function);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  uint64_t groups = p->dimensions[1];
  if (!p->spatial)
    groups *= (uint64_t)p->dimensions[2] * p->dimensions[3] * p->dimensions[4];
  // The kernel cycles through groups when the tensor exceeds one grid.
  unsigned blocks = groups > 65535 ? 65535u : (unsigned)groups;
  void *args[] = {(void *)p};
  return map_driver_error(cuLaunchKernel(*function, blocks,
      1, 1, NVK_CUDNN_BATCHNORM_BLOCK_SIZE, 1, 1, 0,
      (CUstream)handle->stream, args, NULL));
}

cudnnStatus_t nvk_cudnn_batchnorm_training_launch(
    cudnnHandle_t handle, const nvk_cudnn_bn_training_params *p) {
  return batchnorm_training_launch_typed(handle, p, CUDNN_DATA_FLOAT);
}

static cudnnStatus_t batchnorm_forward_training_impl(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha,
    const void *beta, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t y_desc, void *y,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, double average_factor, void *running_mean,
    void *running_variance, double epsilon, void *saved_mean, void *saved_inverse) {
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (!alpha || !beta || !x || !y || !scale || !bias ||
      !(epsilon >= CUDNN_BN_MIN_EPSILON) ||
      !(average_factor >= 0 && average_factor <= 1) ||
      (!!running_mean != !!running_variance) || (!!saved_mean != !!saved_inverse)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_bn_training_params p = {
      .x = (uintptr_t)x, .output = (uintptr_t)y, .scale = (uintptr_t)scale,
      .bias_or_dscale = (uintptr_t)bias, .running_mean = (uintptr_t)running_mean,
      .running_variance = (uintptr_t)running_variance, .saved_mean = (uintptr_t)saved_mean,
      .saved_inverse = (uintptr_t)saved_inverse, .epsilon = epsilon,
      .average_factor = average_factor};
  cudnnTensorDescriptor_t xd = find_tensor(x_desc), yd = find_tensor(y_desc);
  size_t xs, ys, ps;
  status = batchnorm_training_descriptors(mode, xd, yd, NULL,
      find_tensor(parameter_desc), &p, &xs, &ys, NULL, &ps);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const size_t data_alignment =
      xd->data_type == CUDNN_DATA_FLOAT ? sizeof(float) : sizeof(uint16_t);
  const BatchnormBuffer buffers[] = {
      {x, xs, data_alignment, false}, {y, ys, data_alignment, true},
      {scale, ps, sizeof(float), false}, {bias, ps, sizeof(float), false},
      {running_mean, ps, sizeof(float), true},
      {running_variance, ps, sizeof(float), true},
      {saved_mean, ps, sizeof(float), true},
      {saved_inverse, ps, sizeof(float), true}};
  status = batchnorm_check_buffers(buffers, sizeof(buffers) / sizeof(buffers[0]),
                                  x == y && batchnorm_strides_equal(xd, yd));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  memcpy(&p.alpha_data, alpha, sizeof(float));
  memcpy(&p.beta_data, beta, sizeof(float));
  if (mode == CUDNN_BATCHNORM_SPATIAL_PERSISTENT) {
    status = runtime_error_prepare_batchnorm(
        handle, &p.runtime_error_state);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = batchnorm_training_launch_typed(handle, &p, xd->data_type);
  if (status == CUDNN_STATUS_SUCCESS && p.runtime_error_state)
    status = runtime_error_record_batchnorm(handle, (CUstream)handle->stream);
done:
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardTraining(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode, const void *alpha,
    const void *beta, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t y_desc, void *y,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, double average_factor, void *running_mean,
    void *running_variance, double epsilon, void *saved_mean, void *saved_inverse) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_forward_training_impl(handle, mode, alpha, beta, x_desc, x,
        y_desc, y, parameter_desc, scale, bias, average_factor, running_mean,
        running_variance, epsilon, saved_mean, saved_inverse);
  nvk_cudnn_error_record(status, "cudnnBatchNormalizationForwardTraining", NULL);
  return status;
}

static cudnnStatus_t batchnorm_backward_impl(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha_data,
    const void *beta_data, const void *alpha_parameter, const void *beta_parameter,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnTensorDescriptor_t dx_desc, void *dx,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale, void *dscale,
    void *dbias, double epsilon, const void *saved_mean, const void *saved_inverse) {
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (!alpha_data || !beta_data || !alpha_parameter || !beta_parameter ||
      !x || !dy || !dx || !scale || !dscale || !dbias ||
      !(epsilon >= CUDNN_BN_MIN_EPSILON) || (!!saved_mean != !!saved_inverse)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  nvk_cudnn_bn_training_params p = {
      .x = (uintptr_t)x, .dy = (uintptr_t)dy, .output = (uintptr_t)dx,
      .scale = (uintptr_t)scale, .bias_or_dscale = (uintptr_t)dscale,
      .dbias = (uintptr_t)dbias, .saved_mean = (uintptr_t)saved_mean,
      .saved_inverse = (uintptr_t)saved_inverse, .epsilon = epsilon, .backward = 1};
  cudnnTensorDescriptor_t x_view = find_tensor(x_desc);
  cudnnTensorDescriptor_t dx_view = find_tensor(dx_desc), dy_view = find_tensor(dy_desc);
  size_t xs, dxs, dys, ps;
  status = batchnorm_training_descriptors(mode, x_view, dx_view,
      dy_view, find_tensor(parameter_desc), &p, &xs, &dxs, &dys, &ps);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const size_t data_alignment =
      x_view->data_type == CUDNN_DATA_FLOAT ? sizeof(float) : sizeof(uint16_t);
  const BatchnormBuffer buffers[] = {
      {dy, dys, data_alignment, false}, {dx, dxs, data_alignment, true},
      {x, xs, data_alignment, false}, {scale, ps, sizeof(float), false},
      {dscale, ps, sizeof(float), true}, {dbias, ps, sizeof(float), true},
      {saved_mean, ps, sizeof(float), false},
      {saved_inverse, ps, sizeof(float), false}};
  status = batchnorm_check_buffers(buffers, sizeof(buffers) / sizeof(buffers[0]),
                                  dx == dy && batchnorm_strides_equal(dx_view, dy_view));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  memcpy(&p.alpha_data, alpha_data, sizeof(float));
  memcpy(&p.beta_data, beta_data, sizeof(float));
  memcpy(&p.alpha_parameter, alpha_parameter, sizeof(float));
  memcpy(&p.beta_parameter, beta_parameter, sizeof(float));
  if (mode == CUDNN_BATCHNORM_SPATIAL_PERSISTENT) {
    status = runtime_error_prepare_batchnorm(
        handle, &p.runtime_error_state);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = batchnorm_training_launch_typed(handle, &p, x_view->data_type);
  if (status == CUDNN_STATUS_SUCCESS && p.runtime_error_state)
    status = runtime_error_record_batchnorm(handle, (CUstream)handle->stream);
done:
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationBackward(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode, const void *alpha_data,
    const void *beta_data, const void *alpha_parameter, const void *beta_parameter,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnTensorDescriptor_t dx_desc, void *dx,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale, void *dscale,
    void *dbias, double epsilon, const void *saved_mean, const void *saved_inverse) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_backward_impl(handle, mode, alpha_data, beta_data,
        alpha_parameter, beta_parameter, x_desc, x, dy_desc, dy, dx_desc, dx,
        parameter_desc, scale, dscale, dbias, epsilon, saved_mean, saved_inverse);
  nvk_cudnn_error_record(status, "cudnnBatchNormalizationBackward", NULL);
  return status;
}

static cudnnStatus_t batchnorm_ex_ops_status(cudnnBatchNormOps_t bn_ops) {
  switch (bn_ops) {
  case CUDNN_BATCHNORM_OPS_BN:
    return CUDNN_STATUS_SUCCESS;
  case CUDNN_BATCHNORM_OPS_BN_ACTIVATION:
  case CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION:
    return CUDNN_STATUS_NOT_SUPPORTED;
  default:
    return CUDNN_STATUS_BAD_PARAM;
  }
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode,
    cudnnBatchNormOps_t bn_ops, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t z_desc, const cudnnTensorDescriptor_t y_desc,
    const cudnnTensorDescriptor_t parameter_desc,
    const cudnnActivationDescriptor_t activation_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  (void)z_desc;
  (void)activation_desc;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  size_t result = 0;
  if (status == CUDNN_STATUS_SUCCESS && !size_in_bytes)
    status = CUDNN_STATUS_BAD_PARAM;
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_ex_ops_status(bn_ops);
  if (status == CUDNN_STATUS_SUCCESS) {
    nvk_cudnn_bn_training_params p = {0};
    size_t x_span = 0, y_span = 0, parameter_span = 0;
    status = batchnorm_training_descriptors(mode, find_tensor(x_desc),
        find_tensor(y_desc), NULL, find_tensor(parameter_desc), &p, &x_span,
        &y_span, NULL, &parameter_span);
    (void)x_span;
    (void)y_span;
    (void)parameter_span;
  }
  if (status == CUDNN_STATUS_SUCCESS)
    *size_in_bytes = result;
  nvk_cudnn_error_record(status,
      "cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode,
    cudnnBatchNormOps_t bn_ops, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t y_desc, const cudnnTensorDescriptor_t dy_desc,
    const cudnnTensorDescriptor_t dz_desc, const cudnnTensorDescriptor_t dx_desc,
    const cudnnTensorDescriptor_t parameter_desc,
    const cudnnActivationDescriptor_t activation_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  (void)y_desc;
  (void)dz_desc;
  (void)activation_desc;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  size_t result = 0;
  if (status == CUDNN_STATUS_SUCCESS && !size_in_bytes)
    status = CUDNN_STATUS_BAD_PARAM;
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_ex_ops_status(bn_ops);
  if (status == CUDNN_STATUS_SUCCESS) {
    nvk_cudnn_bn_training_params p = {.backward = 1};
    size_t x_span = 0, dx_span = 0, dy_span = 0, parameter_span = 0;
    status = batchnorm_training_descriptors(mode, find_tensor(x_desc),
        find_tensor(dx_desc), find_tensor(dy_desc), find_tensor(parameter_desc),
        &p, &x_span, &dx_span, &dy_span, &parameter_span);
    (void)x_span;
    (void)dx_span;
    (void)dy_span;
    (void)parameter_span;
  }
  if (status == CUDNN_STATUS_SUCCESS)
    *size_in_bytes = result;
  nvk_cudnn_error_record(status,
      "cudnnGetBatchNormalizationBackwardExWorkspaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode,
    cudnnBatchNormOps_t bn_ops,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t x_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  (void)activation_desc;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  size_t result = 0, x_span = 0;
  if (status == CUDNN_STATUS_SUCCESS && !size_in_bytes)
    status = CUDNN_STATUS_BAD_PARAM;
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_ex_ops_status(bn_ops);
  if (status == CUDNN_STATUS_SUCCESS && !batchnorm_valid_mode(mode))
    status = CUDNN_STATUS_BAD_PARAM;
  cudnnTensorDescriptor_t x = find_tensor(x_desc);
  if (status == CUDNN_STATUS_SUCCESS && (!x || !x->configured))
    status = CUDNN_STATUS_BAD_PARAM;
  if (status == CUDNN_STATUS_SUCCESS &&
      !batchnorm_training_storage_supported(x->data_type))
    status = CUDNN_STATUS_NOT_SUPPORTED;
  if (status == CUDNN_STATUS_SUCCESS)
    status = tensor_span_bytes(x, false, &x_span);
  (void)x_span;
  if (status == CUDNN_STATUS_SUCCESS)
    *size_in_bytes = result;
  nvk_cudnn_error_record(status,
      "cudnnGetBatchNormalizationTrainingExReserveSpaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardTrainingEx(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode,
    cudnnBatchNormOps_t bn_ops, const void *alpha, const void *beta,
    const cudnnTensorDescriptor_t x_desc, const void *x_data,
    const cudnnTensorDescriptor_t z_desc, const void *z_data,
    const cudnnTensorDescriptor_t y_desc, void *y_data,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, double average_factor, void *running_mean,
    void *running_variance, double epsilon, void *saved_mean,
    void *saved_inverse, cudnnActivationDescriptor_t activation_desc,
    void *workspace, size_t workspace_size_in_bytes, void *reserve_space,
    size_t reserve_space_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  (void)z_desc;
  (void)z_data;
  (void)activation_desc;
  (void)workspace;
  (void)workspace_size_in_bytes;
  (void)reserve_space;
  (void)reserve_space_size_in_bytes;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_ex_ops_status(bn_ops);
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_forward_training_impl(handle, mode, alpha, beta, x_desc,
        x_data, y_desc, y_data, parameter_desc, scale, bias, average_factor,
        running_mean, running_variance, epsilon, saved_mean, saved_inverse);
  nvk_cudnn_error_record(status, "cudnnBatchNormalizationForwardTrainingEx", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationBackwardEx(
    cudnnHandle_t candidate, cudnnBatchNormMode_t mode,
    cudnnBatchNormOps_t bn_ops, const void *alpha_data, const void *beta_data,
    const void *alpha_parameter, const void *beta_parameter,
    const cudnnTensorDescriptor_t x_desc, const void *x_data,
    const cudnnTensorDescriptor_t y_desc, const void *y_data,
    const cudnnTensorDescriptor_t dy_desc, const void *dy_data,
    const cudnnTensorDescriptor_t dz_desc, void *dz_data,
    const cudnnTensorDescriptor_t dx_desc, void *dx_data,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, void *dscale, void *dbias, double epsilon,
    const void *saved_mean, const void *saved_inverse,
    cudnnActivationDescriptor_t activation_desc, void *workspace,
    size_t workspace_size_in_bytes, void *reserve_space,
    size_t reserve_space_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  (void)y_desc;
  (void)y_data;
  (void)dz_desc;
  (void)dz_data;
  (void)bias;
  (void)activation_desc;
  (void)workspace;
  (void)workspace_size_in_bytes;
  (void)reserve_space;
  (void)reserve_space_size_in_bytes;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_ex_ops_status(bn_ops);
  if (status == CUDNN_STATUS_SUCCESS)
    status = batchnorm_backward_impl(handle, mode, alpha_data, beta_data,
        alpha_parameter, beta_parameter, x_desc, x_data, dy_desc, dy_data,
        dx_desc, dx_data, parameter_desc, scale, dscale, dbias, epsilon,
        saved_mean, saved_inverse);
  nvk_cudnn_error_record(status, "cudnnBatchNormalizationBackwardEx", NULL);
  return status;
}

static cudnnStatus_t activation_launch(cudnnHandle_t handle,
                                       nvk_cudnn_activation_params *params,
                                       size_t elements,
                                       const struct cudnnActivationStruct *activation) {
  params->mode = (uint32_t)activation->mode;
  params->parameter = (float)(activation->mode == CUDNN_ACTIVATION_SWISH
                                  ? activation->swish_beta : activation->coef);
  cudnnStatus_t status = ensure_activation_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  uint64_t blocks =
      ((uint64_t)elements + NVK_CUDNN_ACTIVATION_BLOCK_SIZE - 1u) /
      NVK_CUDNN_ACTIVATION_BLOCK_SIZE;
  if (blocks == 0 || blocks > UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *kernel_params[] = {params};
  CUresult result = cuLaunchKernel(
      handle->activation_function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_ACTIVATION_BLOCK_SIZE, 1, 1, 0, (CUstream)handle->stream,
      kernel_params, NULL);
  return map_driver_error(result);
}

static cudnnStatus_t activation_rank5_launch(
    cudnnHandle_t handle, nvk_cudnn_activation_rank5_params *params,
    size_t elements, const struct cudnnActivationStruct *activation) {
  params->mode = (uint32_t)activation->mode;
  params->parameter = (float)(activation->mode == CUDNN_ACTIVATION_SWISH
                                  ? activation->swish_beta : activation->coef);
  cudnnStatus_t status = ensure_activation_state(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!handle->activation_rank5_function) {
    CUresult result = cuModuleGetFunction(
        &handle->activation_rank5_function, handle->activation_module,
        "nvk_cudnn_activation_v4");
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }
  uint64_t blocks =
      ((uint64_t)elements + NVK_CUDNN_ACTIVATION_BLOCK_SIZE - 1u) /
      NVK_CUDNN_ACTIVATION_BLOCK_SIZE;
  if (blocks == 0 || blocks > UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *kernel_params[] = {params};
  CUresult result = cuLaunchKernel(
      handle->activation_rank5_function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_ACTIVATION_BLOCK_SIZE, 1, 1, 0, (CUstream)handle->stream,
      kernel_params, NULL);
  return map_driver_error(result);
}

static uint32_t activation_storage_type(cudnnDataType_t data_type) {
  switch (data_type) {
  case CUDNN_DATA_FLOAT: return NVK_ACTIVATION_F32;
  case CUDNN_DATA_HALF: return NVK_ACTIVATION_F16;
  case CUDNN_DATA_BFLOAT16: return NVK_ACTIVATION_BF16;
  default: return UINT32_MAX;
  }
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnActivationForward(
    cudnnHandle_t handle_candidate,
    cudnnActivationDescriptor_t activation_candidate, const void *alpha,
    const cudnnTensorDescriptor_t x_candidate, const void *x,
    const void *beta, const cudnnTensorDescriptor_t y_candidate, void *y) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(handle_candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnActivationDescriptor_t activation = find_activation(activation_candidate);
  cudnnTensorDescriptor_t xd =
      find_tensor((cudnnTensorDescriptor_t)x_candidate);
  cudnnTensorDescriptor_t yd =
      find_tensor((cudnnTensorDescriptor_t)y_candidate);
  if (!activation || !activation->configured || !alpha || !beta || !x || !y ||
      !xd || !yd || !xd->configured || !yd->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (activation->mode == CUDNN_ACTIVATION_IDENTITY) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!activation_dimensions_equal(xd, yd) || xd->data_type != yd->data_type) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (activation_storage_type(xd->data_type) == UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  size_t x_span = 0, y_span = 0, elements = 0;
  status = xd->rank == 5 ? tensor_span_bytes(xd, false, &x_span)
                         : tensor4d_span_bytes(xd, false, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = yd->rank == 5 ? tensor_span_bytes(yd, true, &y_span)
                         : tensor4d_span_bytes(yd, true, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!activation_element_count(xd, &elements)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  if (x == y) {
    if (!activation_strides_equal(xd, yd)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  } else if (device_ranges_overlap(x, x_span, y, y_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = checked_span_for_device_pointer(x, x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(y, y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  float alpha_value = 0.0f, beta_value = 0.0f;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (xd->rank == 5) {
    nvk_cudnn_activation_rank5_params params;
    memset(&params, 0, sizeof(params));
    params.x = (uint64_t)(uintptr_t)x;
    params.y = (uint64_t)(uintptr_t)y;
    params.dst = (uint64_t)(uintptr_t)y;
    activation_copy_dimensions(xd, params.dimensions);
    activation_copy_strides(xd, params.x_strides);
    activation_copy_strides(yd, params.dst_strides);
    params.direction = NVK_CUDNN_ACTIVATION_FORWARD;
    params.nan_propagation = activation->nan_propagation == CUDNN_PROPAGATE_NAN;
    params.alpha = alpha_value;
    params.beta = beta_value;
    params.storage_type = activation_storage_type(xd->data_type);
    status = activation_rank5_launch(handle, &params, elements, activation);
  } else {
    nvk_cudnn_activation_params params;
    memset(&params, 0, sizeof(params));
    params.x = (uint64_t)(uintptr_t)x;
    params.y = (uint64_t)(uintptr_t)y;
    params.dst = (uint64_t)(uintptr_t)y;
    tensor_copy_dimensions(xd, params.dimensions);
    tensor_copy_strides(xd, params.x_strides);
    tensor_copy_strides(yd, params.dst_strides);
    params.direction = NVK_CUDNN_ACTIVATION_FORWARD;
    params.nan_propagation = activation->nan_propagation == CUDNN_PROPAGATE_NAN;
    params.alpha = alpha_value;
    params.beta = beta_value;
    params.storage_type = activation_storage_type(xd->data_type);
    status = activation_launch(handle, &params, elements, activation);
  }
done:
  nvk_cudnn_error_record(status, "cudnnActivationForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnActivationBackward(
    cudnnHandle_t handle_candidate,
    cudnnActivationDescriptor_t activation_candidate, const void *alpha,
    const cudnnTensorDescriptor_t y_candidate, const void *y,
    const cudnnTensorDescriptor_t dy_candidate, const void *dy,
    const cudnnTensorDescriptor_t x_candidate, const void *x,
    const void *beta, const cudnnTensorDescriptor_t dx_candidate, void *dx) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(handle_candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnActivationDescriptor_t activation = find_activation(activation_candidate);
  cudnnTensorDescriptor_t yd =
      find_tensor((cudnnTensorDescriptor_t)y_candidate);
  cudnnTensorDescriptor_t dyd =
      find_tensor((cudnnTensorDescriptor_t)dy_candidate);
  cudnnTensorDescriptor_t xd =
      find_tensor((cudnnTensorDescriptor_t)x_candidate);
  cudnnTensorDescriptor_t dxd =
      find_tensor((cudnnTensorDescriptor_t)dx_candidate);
  if (!activation || !activation->configured || !alpha || !y || !dy || !x ||
      !beta || !dx || !yd || !dyd || !xd || !dxd || !yd->configured ||
      !dyd->configured || !xd->configured || !dxd->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (activation->mode == CUDNN_ACTIVATION_IDENTITY) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!activation_dimensions_equal(yd, dyd) ||
      !activation_dimensions_equal(yd, xd) ||
      !activation_dimensions_equal(yd, dxd)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (yd->data_type != dyd->data_type || yd->data_type != xd->data_type ||
      yd->data_type != dxd->data_type) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (activation_storage_type(yd->data_type) == UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  size_t y_span = 0, dy_span = 0, x_span = 0, dx_span = 0, elements = 0;
  status = yd->rank == 5 ? tensor_span_bytes(yd, false, &y_span)
                         : tensor4d_span_bytes(yd, false, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = dyd->rank == 5 ? tensor_span_bytes(dyd, false, &dy_span)
                          : tensor4d_span_bytes(dyd, false, &dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = xd->rank == 5 ? tensor_span_bytes(xd, false, &x_span)
                         : tensor4d_span_bytes(xd, false, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = dxd->rank == 5 ? tensor_span_bytes(dxd, true, &dx_span)
                          : tensor4d_span_bytes(dxd, true, &dx_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!activation_element_count(xd, &elements)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  if (dy == dx) {
    if (!activation_strides_equal(dyd, dxd)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  } else if (device_ranges_overlap(dy, dy_span, dx, dx_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (device_ranges_overlap(x, x_span, dx, dx_span) ||
      device_ranges_overlap(y, y_span, dx, dx_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = checked_span_for_device_pointer(y, y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(dy, dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(x, x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = checked_span_for_device_pointer(dx, dx_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (yd->rank == 5) {
    nvk_cudnn_activation_rank5_params params;
    memset(&params, 0, sizeof(params));
    params.x = (uint64_t)(uintptr_t)x;
    params.y = (uint64_t)(uintptr_t)y;
    params.dy = (uint64_t)(uintptr_t)dy;
    params.dst = (uint64_t)(uintptr_t)dx;
    activation_copy_dimensions(xd, params.dimensions);
    activation_copy_strides(xd, params.x_strides);
    activation_copy_strides(yd, params.y_strides);
    activation_copy_strides(dyd, params.dy_strides);
    activation_copy_strides(dxd, params.dst_strides);
    params.direction = NVK_CUDNN_ACTIVATION_BACKWARD;
    params.nan_propagation = activation->nan_propagation == CUDNN_PROPAGATE_NAN;
    memcpy(&params.alpha, alpha, sizeof(params.alpha));
    memcpy(&params.beta, beta, sizeof(params.beta));
    params.storage_type = activation_storage_type(yd->data_type);
    status = activation_rank5_launch(handle, &params, elements, activation);
  } else {
    nvk_cudnn_activation_params params;
    memset(&params, 0, sizeof(params));
    params.x = (uint64_t)(uintptr_t)x;
    params.y = (uint64_t)(uintptr_t)y;
    params.dy = (uint64_t)(uintptr_t)dy;
    params.dst = (uint64_t)(uintptr_t)dx;
    tensor_copy_dimensions(xd, params.dimensions);
    tensor_copy_strides(xd, params.x_strides);
    tensor_copy_strides(yd, params.y_strides);
    tensor_copy_strides(dyd, params.dy_strides);
    tensor_copy_strides(dxd, params.dst_strides);
    params.direction = NVK_CUDNN_ACTIVATION_BACKWARD;
    params.nan_propagation = activation->nan_propagation == CUDNN_PROPAGATE_NAN;
    memcpy(&params.alpha, alpha, sizeof(params.alpha));
    memcpy(&params.beta, beta, sizeof(params.beta));
    params.storage_type = activation_storage_type(yd->data_type);
    status = activation_launch(handle, &params, elements, activation);
  }
done:
  nvk_cudnn_error_record(status, "cudnnActivationBackward", NULL);
  return status;
}

static cudnnStatus_t unload_backward_state(cudnnHandle_t handle) {
  if (!handle->backward_module) {
    handle->backward_function = NULL;
    return CUDNN_STATUS_SUCCESS;
  }
  CUresult result = cuModuleUnload(handle->backward_module);
  if (result == CUDA_SUCCESS) {
    handle->backward_module = NULL;
    handle->backward_function = NULL;
    memset(handle->strided_backward, 0, sizeof(handle->strided_backward));
  }
  return map_driver_error(result);
}

static cudnnStatus_t nvk_cudnn_backward_fft_map_cufft(cufftResult result) {
  switch (result) {
  case CUFFT_SUCCESS:
    return CUDNN_STATUS_SUCCESS;
  case CUFFT_ALLOC_FAILED:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case CUFFT_INVALID_SIZE:
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  case CUFFT_NOT_SUPPORTED:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case CUFFT_INVALID_PLAN:
  case CUFFT_INVALID_TYPE:
  case CUFFT_INVALID_VALUE:
  case CUFFT_INCOMPLETE_PARAMETER_LIST:
    return CUDNN_STATUS_BAD_PARAM;
  case CUFFT_EXEC_FAILED:
    return CUDNN_STATUS_EXECUTION_FAILED;
  default:
    return CUDNN_STATUS_INTERNAL_ERROR;
  }
}

static bool nvk_cudnn_backward_fft_append_workspace(
    size_t *cursor, size_t bytes, size_t *offset) {
  const size_t alignment = CUDNN_BACKWARD_FFT_WORKSPACE_ALIGNMENT;
  if (!cursor || !offset || *cursor > SIZE_MAX - (alignment - 1u))
    return false;
  const size_t aligned = (*cursor + alignment - 1u) & ~(alignment - 1u);
  if (bytes > SIZE_MAX - aligned)
    return false;
  *offset = aligned;
  *cursor = aligned + bytes;
  return true;
}

static cudnnStatus_t nvk_cudnn_backward_fft_make_shape(
    const cudnnFilterDescriptor_t filter,
    const cudnnTensorDescriptor_t dy,
    const cudnnConvolutionDescriptor_t conv, int *fft_h_out,
    int *fft_w_out) {
  if (!filter || !dy || !conv || !fft_h_out || !fft_w_out ||
      filter->rank != 4 || dy->rank != 4 || conv->spatial_rank != 2 ||
      !conv->configured || !filter->configured || !dy->configured)
    return CUDNN_STATUS_BAD_PARAM;
  const uint32_t tile_h =
      (uint32_t)(dy->h < (int)CUDNN_BACKWARD_FFT_TILE_DIM
                     ? dy->h
                     : (int)CUDNN_BACKWARD_FFT_TILE_DIM);
  const uint32_t tile_w =
      (uint32_t)(dy->w < (int)CUDNN_BACKWARD_FFT_TILE_DIM
                     ? dy->w
                     : (int)CUDNN_BACKWARD_FFT_TILE_DIM);
  if (!tile_h || !tile_w || conv->stride[0] <= 0 || conv->stride[1] <= 0 ||
      conv->dilation[0] <= 0 || conv->dilation[1] <= 0)
    return CUDNN_STATUS_BAD_PARAM;

  const uint64_t support_h =
      (uint64_t)(tile_h - 1u) * (uint32_t)conv->stride[0] +
      (uint64_t)(filter->dimensions[2] - 1) *
          (uint32_t)conv->dilation[0] +
      1u;
  const uint64_t support_w =
      (uint64_t)(tile_w - 1u) * (uint32_t)conv->stride[1] +
      (uint64_t)(filter->dimensions[3] - 1) *
          (uint32_t)conv->dilation[1] +
      1u;
  if (!support_h || !support_w || support_h > INT_MAX ||
      support_w > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  uint64_t power_h = 1;
  uint64_t power_w = 1;
  while (power_h < support_h && power_h <= (uint64_t)INT_MAX / 2u)
    power_h <<= 1;
  while (power_w < support_w && power_w <= (uint64_t)INT_MAX / 2u)
    power_w <<= 1;
  if (power_h < support_h || power_w < support_w || power_h > INT_MAX ||
      power_w > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  const uint64_t area = power_h * power_w;
  const uint64_t spectrum_count = power_h * (power_w / 2u + 1u);
  if (area > INT_MAX || spectrum_count > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *fft_h_out = (int)power_h;
  *fft_w_out = (int)power_w;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t nvk_cudnn_backward_fft_make_workspace_layout(
    int fft_h, int fft_w, size_t forward_work_size,
    size_t inverse_work_size,
    nvk_cudnn_backward_fft_workspace_layout *layout) {
  if (!layout || fft_h <= 0 || fft_w <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t fft_area = (uint64_t)(uint32_t)fft_h * (uint32_t)fft_w;
  const uint64_t spectrum_count =
      (uint64_t)(uint32_t)fft_h * ((uint32_t)fft_w / 2u + 1u);
  if (!fft_area || !spectrum_count || fft_area > INT_MAX ||
      spectrum_count > INT_MAX || fft_area > SIZE_MAX / sizeof(float) ||
      spectrum_count > SIZE_MAX / sizeof(cufftComplex))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  memset(layout, 0, sizeof(*layout));
  layout->fft_h = fft_h;
  layout->fft_w = fft_w;
  layout->fft_area = fft_area;
  layout->spectrum_count = spectrum_count;
  layout->fft_real_bytes = (size_t)fft_area * sizeof(float);
  layout->fft_complex_bytes = (size_t)spectrum_count * sizeof(cufftComplex);

  size_t cursor = 0;
  if (!nvk_cudnn_backward_fft_append_workspace(
          &cursor, forward_work_size, &layout->forward_work_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, inverse_work_size, &layout->inverse_work_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, layout->fft_real_bytes, &layout->dy_real_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, layout->fft_real_bytes, &layout->filter_real_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, layout->fft_real_bytes, &layout->inverse_real_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, layout->fft_complex_bytes, &layout->dy_spectrum_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, layout->fft_complex_bytes,
          &layout->filter_spectrum_offset) ||
      !nvk_cudnn_backward_fft_append_workspace(
          &cursor, layout->fft_complex_bytes,
          &layout->product_spectrum_offset) ||
      cursor > SIZE_MAX - (CUDNN_BACKWARD_FFT_WORKSPACE_ALIGNMENT - 1u))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  layout->total_bytes =
      (cursor + CUDNN_BACKWARD_FFT_WORKSPACE_ALIGNMENT - 1u) &
      ~(CUDNN_BACKWARD_FFT_WORKSPACE_ALIGNMENT - 1u);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t nvk_cudnn_backward_fft_create_plan(
    cudnnHandle_t handle, int fft_h, int fft_w,
    struct nvk_cudnn_backward_fft_plan **plan_out) {
  if (!handle || !plan_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *plan_out = NULL;
  for (struct nvk_cudnn_backward_fft_plan *item =
           handle->backward_fft_plans;
       item; item = item->next) {
    if (item->fft_h == fft_h && item->fft_w == fft_w &&
        item->stream == (CUstream)handle->stream) {
      *plan_out = item;
      return CUDNN_STATUS_SUCCESS;
    }
  }

  struct nvk_cudnn_backward_fft_plan *entry =
      (struct nvk_cudnn_backward_fft_plan *)calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  entry->fft_h = fft_h;
  entry->fft_w = fft_w;
  entry->stream = (CUstream)handle->stream;

  const int dimensions[2] = {fft_h, fft_w};
  const int real_embed[2] = {fft_h, fft_w};
  const int complex_embed[2] = {fft_h, fft_w / 2 + 1};
  const int real_distance = fft_h * fft_w;
  const int complex_distance = fft_h * (fft_w / 2 + 1);
  cufftResult result = cufftCreate(&entry->forward_plan);
  if (result == CUFFT_SUCCESS) {
    entry->forward_created = true;
    result = cufftSetAutoAllocation(entry->forward_plan, 0);
  }
  if (result == CUFFT_SUCCESS) {
    int plan_dimensions[2] = {dimensions[0], dimensions[1]};
    int input_embed[2] = {real_embed[0], real_embed[1]};
    int output_embed[2] = {complex_embed[0], complex_embed[1]};
    result = cufftMakePlanMany(
        entry->forward_plan, 2, plan_dimensions, input_embed, 1,
        real_distance, output_embed, 1, complex_distance, CUFFT_R2C, 1,
        &entry->forward_work_size);
  }
  if (result == CUFFT_SUCCESS)
    result = cufftSetStream(entry->forward_plan, handle->stream);
  if (result == CUFFT_SUCCESS)
    result = cufftCreate(&entry->inverse_plan);
  if (result == CUFFT_SUCCESS) {
    entry->inverse_created = true;
    result = cufftSetAutoAllocation(entry->inverse_plan, 0);
  }
  if (result == CUFFT_SUCCESS) {
    int plan_dimensions[2] = {dimensions[0], dimensions[1]};
    int input_embed[2] = {complex_embed[0], complex_embed[1]};
    int output_embed[2] = {real_embed[0], real_embed[1]};
    result = cufftMakePlanMany(
        entry->inverse_plan, 2, plan_dimensions, input_embed, 1,
        complex_distance, output_embed, 1, real_distance, CUFFT_C2R, 1,
        &entry->inverse_work_size);
  }
  if (result == CUFFT_SUCCESS)
    result = cufftSetStream(entry->inverse_plan, handle->stream);
  if (result != CUFFT_SUCCESS) {
    if (entry->inverse_created)
      (void)cufftDestroy(entry->inverse_plan);
    if (entry->forward_created)
      (void)cufftDestroy(entry->forward_plan);
    free(entry);
    return nvk_cudnn_backward_fft_map_cufft(result);
  }

  entry->next = handle->backward_fft_plans;
  handle->backward_fft_plans = entry;
  *plan_out = entry;
  return CUDNN_STATUS_SUCCESS;
}

static bool find_backward_fft_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin",
      "kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin"};
  return find_library_kernel_path(
      path, capacity, CUDNN_BACKWARD_FFT_KERNEL_ENV, candidates,
      sizeof(candidates) / sizeof(candidates[0]), true);
}

static cudnnStatus_t ensure_backward_fft_kernels(cudnnHandle_t handle) {
  static const char *const names[4] = {
      "nvk_cudnn_conv2d_backward_fft_prepare_dy_tile_f32_v1",
      "nvk_cudnn_conv2d_backward_fft_prepare_filter_tile_f32_v1",
      "nvk_cudnn_conv2d_backward_fft_accumulate_product_f32_v1",
      "nvk_cudnn_conv2d_backward_fft_add_dx_tile_f32_v1"};
  if (handle->backward_fft_module) {
    for (size_t index = 0; index < 4; ++index) {
      if (!handle->backward_fft_functions[index])
        return CUDNN_STATUS_INTERNAL_ERROR;
    }
    return CUDNN_STATUS_SUCCESS;
  }

  char path[PATH_MAX];
  if (!find_backward_fft_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUfunction functions[4] = {NULL, NULL, NULL, NULL};
  CUresult result = cuModuleLoad(&module, path);
  for (size_t index = 0; index < 4 && result == CUDA_SUCCESS; ++index)
    result = load_single_parameter_kernel(
        module, names[index], sizeof(nvk_cudnn_conv2d_backward_fft_params),
        &functions[index]);
  if (result != CUDA_SUCCESS) {
    if (module)
      (void)cuModuleUnload(module);
    return result == CUDA_ERROR_NOT_FOUND || result == CUDA_ERROR_FILE_NOT_FOUND
               ? CUDNN_STATUS_NOT_SUPPORTED
               : map_driver_error(result);
  }
  handle->backward_fft_module = module;
  memcpy(handle->backward_fft_functions, functions, sizeof(functions));
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t nvk_cudnn_backward_fft_launch(
    cudnnHandle_t handle, CUfunction function,
    nvk_cudnn_conv2d_backward_fft_params *params, uint64_t work_items) {
  if (!handle || !function || !params || !work_items)
    return CUDNN_STATUS_BAD_PARAM;
  if (!convolution_count_fits(work_items))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  const unsigned int grid = (unsigned int)((work_items + 127u) / 128u);
  void *kernel_params[] = {params};
  return map_driver_error(cuLaunchKernel(
      function, grid, 1, 1, NVK_CUDNN_CONV2D_BACKWARD_FFT_BLOCK_SIZE, 1, 1,
      0, (CUstream)handle->stream, kernel_params, NULL));
}

static cudnnStatus_t unload_backward_fft_state(cudnnHandle_t handle) {
  if (!handle)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  struct nvk_cudnn_backward_fft_plan *entry = handle->backward_fft_plans;
  handle->backward_fft_plans = NULL;
  while (entry) {
    struct nvk_cudnn_backward_fft_plan *next = entry->next;
    if (entry->inverse_created) {
      const cufftResult result = cufftDestroy(entry->inverse_plan);
      if (status == CUDNN_STATUS_SUCCESS && result != CUFFT_SUCCESS)
        status = nvk_cudnn_backward_fft_map_cufft(result);
    }
    if (entry->forward_created) {
      const cufftResult result = cufftDestroy(entry->forward_plan);
      if (status == CUDNN_STATUS_SUCCESS && result != CUFFT_SUCCESS)
        status = nvk_cudnn_backward_fft_map_cufft(result);
    }
    free(entry);
    entry = next;
  }
  if (handle->backward_fft_module) {
    const CUresult result = cuModuleUnload(handle->backward_fft_module);
    handle->backward_fft_module = NULL;
    memset(handle->backward_fft_functions, 0,
           sizeof(handle->backward_fft_functions));
    if (status == CUDNN_STATUS_SUCCESS && result != CUDA_SUCCESS)
      status = map_driver_error(result);
  }
  return status;
}

static cudnnStatus_t nvk_cudnn_backward_fft_get_layout(
    cudnnHandle_t handle, cudnnTensorDescriptor_t dx,
    cudnnFilterDescriptor_t filter, cudnnTensorDescriptor_t dy,
    cudnnConvolutionDescriptor_t conv,
    struct nvk_cudnn_backward_fft_plan **plan_out,
    nvk_cudnn_backward_fft_workspace_layout *layout, size_t bytes[3]) {
  if (!handle || !dx || !filter || !dy || !conv || !layout || !bytes)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnStatus_t status = validate_convolution_descriptors(
      dx, filter, dy, conv, NVK_CUDNN_CONV_INPUT_GRADIENT, false, &bytes[0],
      &bytes[1], &bytes[2]);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (dx->rank != 4 || dy->rank != 4 || filter->rank != 4 ||
      conv->spatial_rank != 2)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (dx->data_type != CUDNN_DATA_FLOAT ||
      dy->data_type != CUDNN_DATA_FLOAT ||
      filter->data_type != CUDNN_DATA_FLOAT ||
      conv->compute_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if ((dx->format != CUDNN_TENSOR_NCHW &&
       dx->format != CUDNN_TENSOR_NHWC) ||
      (dy->format != CUDNN_TENSOR_NCHW &&
       dy->format != CUDNN_TENSOR_NHWC) ||
      (filter->format != CUDNN_TENSOR_NCHW &&
       filter->format != CUDNN_TENSOR_NHWC))
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  if (conv->mode != CUDNN_CROSS_CORRELATION &&
      conv->mode != CUDNN_CONVOLUTION)
    return CUDNN_STATUS_BAD_PARAM;
  if (conv->group_count <= 0 || dx->c % conv->group_count != 0 ||
      filter->dimensions[0] % conv->group_count != 0 ||
      filter->dimensions[1] != dx->c / conv->group_count)
    return CUDNN_STATUS_BAD_PARAM;
  if (!convolution_count_fits(convolution_tensor_elements(dx)))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  bool capturing = false;
  status = runtime_error_capture_status((CUstream)handle->stream, &capturing);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (capturing)
    return CUDNN_STATUS_NOT_SUPPORTED;

  int fft_h = 0;
  int fft_w = 0;
  status = nvk_cudnn_backward_fft_make_shape(filter, dy, conv, &fft_h,
                                              &fft_w);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  struct nvk_cudnn_backward_fft_plan *plan = NULL;
  status = nvk_cudnn_backward_fft_create_plan(handle, fft_h, fft_w, &plan);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_backward_fft_make_workspace_layout(
      fft_h, fft_w, plan->forward_work_size, plan->inverse_work_size, layout);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (plan_out)
    *plan_out = plan;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t nvk_cudnn_backward_fft_execute(
    cudnnHandle_t handle, cudnnTensorDescriptor_t dx,
    cudnnFilterDescriptor_t filter, cudnnTensorDescriptor_t dy,
    cudnnConvolutionDescriptor_t conv, const void *alpha, const void *filter_data,
    const void *dy_data, void *workspace, size_t workspace_size,
    const void *beta, void *dx_data) {
  if (!alpha || !beta || !filter_data || !dy_data || !dx_data)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  struct nvk_cudnn_backward_fft_plan *plan = NULL;
  nvk_cudnn_backward_fft_workspace_layout layout;
  size_t bytes[3] = {0};
  cudnnStatus_t status = nvk_cudnn_backward_fft_get_layout(
      handle, dx, filter, dy, conv, &plan, &layout, bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!workspace || workspace_size < layout.total_bytes ||
      (uintptr_t)workspace % CUDNN_BACKWARD_FFT_WORKSPACE_BASE_ALIGNMENT)
    return CUDNN_STATUS_BAD_PARAM;

  const void *const pointers[3] = {dx_data, filter_data, dy_data};
  const cudnnDataType_t storage[3] = {dx->data_type, filter->data_type,
                                     dy->data_type};
  status = validate_convolution_buffers(pointers, bytes, storage, 0);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(workspace, layout.total_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (device_ranges_overlap(workspace, layout.total_bytes, dx_data, bytes[0]) ||
      device_ranges_overlap(workspace, layout.total_bytes, filter_data,
                            bytes[1]) ||
      device_ranges_overlap(workspace, layout.total_bytes, dy_data, bytes[2]))
    return CUDNN_STATUS_BAD_PARAM;

  float alpha_value = 0.0f;
  float beta_value = 0.0f;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (beta_value == 0.0f) {
    const float zero = 0.0f;
    status = cudnnSetTensor(handle, dx, dx_data, &zero);
  } else if (beta_value != 1.0f) {
    status = cudnnScaleTensor(handle, dx, dx_data, &beta_value);
  }
  if (status != CUDNN_STATUS_SUCCESS || alpha_value == 0.0f)
    return status;

  status = ensure_backward_fft_kernels(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  unsigned char *workspace_bytes = (unsigned char *)workspace;
  if (plan->forward_work_size != 0u) {
    status = nvk_cudnn_backward_fft_map_cufft(cufftSetWorkArea(
        plan->forward_plan,
        workspace_bytes + layout.forward_work_offset));
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (plan->inverse_work_size != 0u) {
    status = nvk_cudnn_backward_fft_map_cufft(cufftSetWorkArea(
        plan->inverse_plan,
        workspace_bytes + layout.inverse_work_offset));
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }

  uint32_t convolution_mode = 0;
  switch (conv->mode) {
  case CUDNN_CROSS_CORRELATION:
    convolution_mode =
        NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CROSS_CORRELATION;
    break;
  case CUDNN_CONVOLUTION:
    convolution_mode = NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CONVOLUTION;
    break;
  default:
    return CUDNN_STATUS_BAD_PARAM;
  }

  float *dy_tile = (float *)(workspace_bytes + layout.dy_real_offset);
  float *filter_tile = (float *)(workspace_bytes + layout.filter_real_offset);
  float *inverse_tile =
      (float *)(workspace_bytes + layout.inverse_real_offset);
  cufftComplex *dy_spectrum =
      (cufftComplex *)(workspace_bytes + layout.dy_spectrum_offset);
  cufftComplex *filter_spectrum =
      (cufftComplex *)(workspace_bytes + layout.filter_spectrum_offset);
  cufftComplex *product_spectrum =
      (cufftComplex *)(workspace_bytes + layout.product_spectrum_offset);

  const uint64_t groups = (uint32_t)conv->group_count;
  const uint64_t input_channels_per_group = (uint32_t)filter->dimensions[1];
  const uint64_t output_channels_per_group =
      (uint32_t)filter->dimensions[0] / groups;
  const uint64_t n_stride_dx = (uint32_t)dx->n_stride;
  const uint64_t c_stride_dx = (uint32_t)dx->c_stride;
  const uint64_t n_stride_dy = (uint32_t)dy->n_stride;
  const uint64_t c_stride_dy = (uint32_t)dy->c_stride;
  const uint64_t filter_k_stride = filter->strides[0];
  const uint64_t filter_c_stride = filter->strides[1];
  /* Tile geometry is based on dY, independent of dX's spatial dimensions. */
  const uint64_t active_tile_h =
      dy->h < (int)CUDNN_BACKWARD_FFT_TILE_DIM
          ? (uint32_t)dy->h
          : CUDNN_BACKWARD_FFT_TILE_DIM;
  const uint64_t active_tile_w =
      dy->w < (int)CUDNN_BACKWARD_FFT_TILE_DIM
          ? (uint32_t)dy->w
          : CUDNN_BACKWARD_FFT_TILE_DIM;
  const uint64_t spectrum_items = layout.spectrum_count;
  const uint64_t fft_items = layout.fft_area;
  const float scaled_alpha = alpha_value / (float)layout.fft_area;

  for (uint64_t n = 0; n < (uint32_t)dx->n; ++n) {
    for (uint64_t group = 0; group < groups; ++group) {
      for (uint64_t input_channel = 0;
           input_channel < input_channels_per_group; ++input_channel) {
        const uint64_t global_input_channel =
            group * input_channels_per_group + input_channel;
        const uint64_t dx_plane_offset =
            n * n_stride_dx + global_input_channel * c_stride_dx;
        if (dx_plane_offset > UINTPTR_MAX / sizeof(float) ||
            (uint64_t)(uintptr_t)dx_data >
                UINTPTR_MAX - dx_plane_offset * sizeof(float))
          return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        float *dx_plane = (float *)((uintptr_t)dx_data +
                                    dx_plane_offset * sizeof(float));

        for (uint64_t tile_origin_h = 0; tile_origin_h < (uint32_t)dy->h;
             tile_origin_h += active_tile_h) {
          const uint64_t active_h =
              (uint32_t)dy->h - tile_origin_h < active_tile_h
                  ? (uint32_t)dy->h - tile_origin_h
                  : active_tile_h;
          for (uint64_t tile_origin_w = 0; tile_origin_w < (uint32_t)dy->w;
               tile_origin_w += active_tile_w) {
            const uint64_t active_w =
                (uint32_t)dy->w - tile_origin_w < active_tile_w
                    ? (uint32_t)dy->w - tile_origin_w
                    : active_tile_w;

            nvk_cudnn_conv2d_backward_fft_params params = {0};
            params.dx = (uint64_t)(uintptr_t)dx_plane;
            params.dy_tile = (uint64_t)(uintptr_t)dy_tile;
            params.filter_tile = (uint64_t)(uintptr_t)filter_tile;
            params.dy_spectrum = (uint64_t)(uintptr_t)dy_spectrum;
            params.filter_spectrum = (uint64_t)(uintptr_t)filter_spectrum;
            params.product_spectrum = (uint64_t)(uintptr_t)product_spectrum;
            params.inverse_tile = (uint64_t)(uintptr_t)inverse_tile;
            params.dy_stride_h = (uint32_t)dy->h_stride;
            params.dy_stride_w = (uint32_t)dy->w_stride;
            params.filter_stride_h = filter->strides[2];
            params.filter_stride_w = filter->strides[3];
            params.dx_stride_h = (uint32_t)dx->h_stride;
            params.dx_stride_w = (uint32_t)dx->w_stride;
            params.dx_h = (uint32_t)dx->h;
            params.dx_w = (uint32_t)dx->w;
            params.dy_h = (uint32_t)dy->h;
            params.dy_w = (uint32_t)dy->w;
            params.filter_h = (uint32_t)filter->dimensions[2];
            params.filter_w = (uint32_t)filter->dimensions[3];
            params.tile_dy_h = active_h;
            params.tile_dy_w = active_w;
            params.tile_origin_h = tile_origin_h;
            params.tile_origin_w = tile_origin_w;
            params.stride_h = (uint32_t)conv->stride[0];
            params.stride_w = (uint32_t)conv->stride[1];
            params.dilation_h = (uint32_t)conv->dilation[0];
            params.dilation_w = (uint32_t)conv->dilation[1];
            params.prepad_h = (uint32_t)conv->pre_padding[0];
            params.prepad_w = (uint32_t)conv->pre_padding[1];
            params.fft_h = (uint32_t)layout.fft_h;
            params.fft_w = (uint32_t)layout.fft_w;
            params.spectrum_pitch = (uint32_t)(layout.fft_w / 2 + 1);
            params.convolution_mode = convolution_mode;
            params.alpha = scaled_alpha;

            for (uint64_t output_channel = 0;
                 output_channel < output_channels_per_group;
                 ++output_channel) {
              const uint64_t global_k =
                  group * output_channels_per_group + output_channel;
              const uint64_t dy_plane_offset =
                  n * n_stride_dy + global_k * c_stride_dy;
              const uint64_t filter_plane_offset =
                  global_k * filter_k_stride + input_channel * filter_c_stride;
              if (dy_plane_offset > UINTPTR_MAX / sizeof(float) ||
                  (uint64_t)(uintptr_t)dy_data >
                      UINTPTR_MAX - dy_plane_offset * sizeof(float) ||
                  filter_plane_offset > UINTPTR_MAX / sizeof(float) ||
                  (uint64_t)(uintptr_t)filter_data >
                      UINTPTR_MAX - filter_plane_offset * sizeof(float))
                return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
              params.dy = (uint64_t)((uintptr_t)dy_data +
                                     dy_plane_offset * sizeof(float));
              params.filter = (uint64_t)((uintptr_t)filter_data +
                                         filter_plane_offset * sizeof(float));
              params.accumulate =
                  output_channel == 0
                      ? NVK_CUDNN_CONV2D_BACKWARD_FFT_OVERWRITE
                      : NVK_CUDNN_CONV2D_BACKWARD_FFT_ACCUMULATE;

              status = nvk_cudnn_backward_fft_launch(
                  handle, handle->backward_fft_functions[0], &params,
                  fft_items);
              if (status != CUDNN_STATUS_SUCCESS)
                return status;
              status = nvk_cudnn_backward_fft_map_cufft(cufftExecR2C(
                  plan->forward_plan, dy_tile, dy_spectrum));
              if (status != CUDNN_STATUS_SUCCESS)
                return status;
              status = nvk_cudnn_backward_fft_launch(
                  handle, handle->backward_fft_functions[1], &params,
                  fft_items);
              if (status != CUDNN_STATUS_SUCCESS)
                return status;
              status = nvk_cudnn_backward_fft_map_cufft(cufftExecR2C(
                  plan->forward_plan, filter_tile, filter_spectrum));
              if (status != CUDNN_STATUS_SUCCESS)
                return status;
              status = nvk_cudnn_backward_fft_launch(
                  handle, handle->backward_fft_functions[2], &params,
                  spectrum_items);
              if (status != CUDNN_STATUS_SUCCESS)
                return status;
            }

            status = nvk_cudnn_backward_fft_map_cufft(cufftExecC2R(
                plan->inverse_plan, product_spectrum, inverse_tile));
            if (status != CUDNN_STATUS_SUCCESS)
              return status;
            const uint64_t support_h =
                (active_h - 1u) * (uint32_t)conv->stride[0] +
                ((uint32_t)filter->dimensions[2] - 1u) *
                    (uint32_t)conv->dilation[0] +
                1u;
            const uint64_t support_w =
                (active_w - 1u) * (uint32_t)conv->stride[1] +
                ((uint32_t)filter->dimensions[3] - 1u) *
                    (uint32_t)conv->dilation[1] +
                1u;
            status = nvk_cudnn_backward_fft_launch(
                handle, handle->backward_fft_functions[3], &params,
                support_h * support_w);
            if (status != CUDNN_STATUS_SUCCESS)
              return status;
          }
        }
      }
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetConvolutionBackwardDataWorkspaceSize(
    cudnnHandle_t candidate, const cudnnFilterDescriptor_t w_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t dx_desc,
    cudnnConvolutionBwdDataAlgo_t algo, size_t *size_out) {
  NVK_CUDNN_API_GUARD();
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!size_out || !find_filter((cudnnFilterDescriptor_t)w_desc) ||
      !find_tensor((cudnnTensorDescriptor_t)dy_desc) ||
      !find_convolution((cudnnConvolutionDescriptor_t)conv_desc) ||
      !find_tensor((cudnnTensorDescriptor_t)dx_desc))
    return CUDNN_STATUS_BAD_PARAM;
  cudnnFilterDescriptor_t filter =
      find_filter((cudnnFilterDescriptor_t)w_desc);
  cudnnTensorDescriptor_t dy =
      find_tensor((cudnnTensorDescriptor_t)dy_desc);
  cudnnConvolutionDescriptor_t conv =
      find_convolution((cudnnConvolutionDescriptor_t)conv_desc);
  cudnnTensorDescriptor_t dx =
      find_tensor((cudnnTensorDescriptor_t)dx_desc);
  if (algo == CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING) {
    nvk_cudnn_backward_fft_workspace_layout layout;
    size_t bytes[3] = {0};
    status = nvk_cudnn_backward_fft_get_layout(handle, dx, filter, dy, conv,
                                                NULL, &layout, bytes);
    if (status == CUDNN_STATUS_SUCCESS)
      *size_out = layout.total_bytes;
    return status;
  }
  if (algo != CUDNN_CONVOLUTION_BWD_DATA_ALGO_1)
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t dx_bytes, w_bytes, dy_bytes;
  status = validate_convolution_descriptors(
      dx, filter, dy, conv, NVK_CUDNN_CONV_INPUT_GRADIENT, false, &dx_bytes,
      &w_bytes, &dy_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  uint64_t outputs = convolution_tensor_elements(dx);
  if (!convolution_count_fits(outputs))
    return CUDNN_STATUS_NOT_SUPPORTED;
  *size_out = 0;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetFoldedConvBackwardDataDescriptors(
    const cudnnHandle_t candidate, const cudnnFilterDescriptor_t filter_desc,
    const cudnnTensorDescriptor_t diff_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t grad_desc,
    const cudnnTensorFormat_t transform_format,
    cudnnFilterDescriptor_t folded_filter_desc,
    cudnnTensorDescriptor_t padded_diff_desc,
    cudnnConvolutionDescriptor_t folded_conv_desc,
    cudnnTensorDescriptor_t folded_grad_desc,
    cudnnTensorTransformDescriptor_t filter_fold_transform_desc,
    cudnnTensorTransformDescriptor_t diff_pad_transform_desc,
    cudnnTensorTransformDescriptor_t grad_fold_transform_desc,
    cudnnTensorTransformDescriptor_t grad_unfold_transform_desc) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || !filter_desc || !diff_desc || !conv_desc || !grad_desc ||
      !folded_filter_desc || !padded_diff_desc || !folded_conv_desc ||
      !folded_grad_desc || !filter_fold_transform_desc ||
      !diff_pad_transform_desc || !grad_fold_transform_desc ||
      !grad_unfold_transform_desc) {
    cudnnStatus_t null_status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    nvk_cudnn_error_record(
        null_status, "cudnnGetFoldedConvBackwardDataDescriptors", NULL);
    return null_status;
  }
  cudnnStatus_t status = validate_handle(candidate, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudnnFilterDescriptor_t filter = find_filter(
      (cudnnFilterDescriptor_t)filter_desc);
  cudnnTensorDescriptor_t diff = find_tensor(
      (cudnnTensorDescriptor_t)diff_desc);
  cudnnConvolutionDescriptor_t conv = find_convolution(
      (cudnnConvolutionDescriptor_t)conv_desc);
  cudnnTensorDescriptor_t grad = find_tensor(
      (cudnnTensorDescriptor_t)grad_desc);
  cudnnFilterDescriptor_t folded_filter = find_filter(folded_filter_desc);
  cudnnTensorDescriptor_t padded_diff = find_tensor(padded_diff_desc);
  cudnnConvolutionDescriptor_t folded_conv =
      find_convolution(folded_conv_desc);
  cudnnTensorDescriptor_t folded_grad = find_tensor(folded_grad_desc);
  if (!filter || !diff || !conv || !grad || !folded_filter || !padded_diff ||
      !folded_conv || !folded_grad || !filter_fold_transform_desc ||
      !diff_pad_transform_desc || !grad_fold_transform_desc ||
      !grad_unfold_transform_desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (filter_desc == folded_filter_desc || diff_desc == padded_diff_desc ||
      diff_desc == folded_grad_desc || grad_desc == padded_diff_desc ||
      grad_desc == folded_grad_desc ||
      padded_diff_desc == folded_grad_desc || conv_desc == folded_conv_desc ||
      filter_fold_transform_desc == diff_pad_transform_desc ||
      filter_fold_transform_desc == grad_fold_transform_desc ||
      filter_fold_transform_desc == grad_unfold_transform_desc ||
      diff_pad_transform_desc == grad_fold_transform_desc ||
      diff_pad_transform_desc == grad_unfold_transform_desc ||
      grad_fold_transform_desc == grad_unfold_transform_desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!filter->configured || !diff->configured || !conv->configured ||
      !grad->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (filter->rank != 4 || diff->rank != 4 || grad->rank != 4 ||
      conv->spatial_rank != 2) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (transform_format != CUDNN_TENSOR_NCHW &&
      transform_format != CUDNN_TENSOR_NHWC) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (filter->data_type != CUDNN_DATA_FLOAT ||
      diff->data_type != CUDNN_DATA_FLOAT ||
      grad->data_type != CUDNN_DATA_FLOAT ||
      conv->compute_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if ((filter->format != CUDNN_TENSOR_NCHW &&
       filter->format != CUDNN_TENSOR_NHWC) ||
      (diff->format != CUDNN_TENSOR_NCHW &&
       diff->format != CUDNN_TENSOR_NHWC) ||
      (grad->format != CUDNN_TENSOR_NCHW &&
       grad->format != CUDNN_TENSOR_NHWC)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
    goto done;
  }
  if (conv->mode != CUDNN_CROSS_CORRELATION || conv->dilation[0] != 1 ||
      conv->dilation[1] != 1) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int expected_diff[5] = {0};
  status = compute_output_dims(conv, grad, filter, expected_diff);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  int diff_dims[5], ignored_strides[5];
  tensor_shape(diff, diff_dims, ignored_strides);
  if (memcmp(expected_diff, diff_dims, sizeof(int) * 4u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (conv->group_count <= 0 || grad->c % conv->group_count != 0 ||
      filter->dimensions[0] % conv->group_count != 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  const int stride_h = conv->stride[0];
  const int stride_w = conv->stride[1];
  if (stride_h <= 0 || stride_w <= 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  const int64_t phase_count = (int64_t)stride_h * stride_w;
  if (grad->c <= 0 || filter->dimensions[1] <= 0 ||
      phase_count > INT_MAX / grad->c ||
      phase_count > INT_MAX / filter->dimensions[1]) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  const int64_t folded_channels = (int64_t)grad->c * phase_count;
  const int64_t folded_filter_channels =
      (int64_t)filter->dimensions[1] * phase_count;
  const int64_t padded_input_h = (int64_t)grad->h + conv->pre_padding[0] +
                                 conv->post_padding[0];
  const int64_t padded_input_w = (int64_t)grad->w + conv->pre_padding[1] +
                                 conv->post_padding[1];
  if (padded_input_h <= 0 || padded_input_w <= 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  const int64_t folded_h = (padded_input_h + stride_h - 1) / stride_h;
  const int64_t folded_w = (padded_input_w + stride_w - 1) / stride_w;
  const int64_t folded_filter_h =
      ((int64_t)filter->dimensions[2] + stride_h - 1) / stride_h;
  const int64_t folded_filter_w =
      ((int64_t)filter->dimensions[3] + stride_w - 1) / stride_w;
  const int64_t padded_diff_h = folded_h - folded_filter_h + 1;
  const int64_t padded_diff_w = folded_w - folded_filter_w + 1;
  if (folded_h <= 0 || folded_w <= 0 || folded_filter_h <= 0 ||
      folded_filter_w <= 0 || padded_diff_h < diff->h ||
      padded_diff_w < diff->w || padded_diff_h > INT_MAX ||
      padded_diff_w > INT_MAX || folded_h > INT_MAX || folded_w > INT_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  const int tail_h = (int)(folded_h * stride_h - padded_input_h);
  const int tail_w = (int)(folded_w * stride_w - padded_input_w);
  const int diff_pad_h = (int)(padded_diff_h - diff->h);
  const int diff_pad_w = (int)(padded_diff_w - diff->w);
  const int64_t grad_after_h = (int64_t)conv->post_padding[0] + tail_h;
  const int64_t grad_after_w = (int64_t)conv->post_padding[1] + tail_w;
  if (grad_after_h > INT32_MAX || grad_after_w > INT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  const int folded_filter_dims[4] = {
      filter->dimensions[0], (int)folded_filter_channels,
      (int)folded_filter_h, (int)folded_filter_w};
  const int padded_diff_dims[4] = {
      diff->n, diff->c, (int)padded_diff_h, (int)padded_diff_w};
  const int folded_grad_dims[4] = {
      grad->n, (int)folded_channels, (int)folded_h, (int)folded_w};
  status = cudnnSetFilterNdDescriptor(
      folded_filter, CUDNN_DATA_FLOAT, transform_format, 4,
      folded_filter_dims);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnSetTensorNdDescriptorEx(
      padded_diff, transform_format, CUDNN_DATA_FLOAT, 4, padded_diff_dims);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnSetTensorNdDescriptorEx(
      folded_grad, transform_format, CUDNN_DATA_FLOAT, 4, folded_grad_dims);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  {
    const int zero_padding[2] = {0, 0};
    const int unit_stride[2] = {1, 1};
    const int unit_dilation[2] = {1, 1};
    status = cudnnSetConvolutionNdDescriptor(
        folded_conv, 2, zero_padding, unit_stride, unit_dilation,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    status = cudnnSetConvolutionGroupCount(folded_conv,
                                           conv->group_count);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    status = cudnnSetConvolutionMathType(folded_conv, conv->math_type);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  {
    int32_t pad_before[4] = {0, 0, 0, 0};
    int32_t pad_after[4] = {0, 0, 0, 0};
    const uint32_t filter_fold[2] = {(uint32_t)stride_h,
                                     (uint32_t)stride_w};
    status = cudnnSetTensorTransformDescriptor(
        filter_fold_transform_desc, 4, transform_format, pad_before,
        pad_after, filter_fold, CUDNN_TRANSFORM_FOLD);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    const uint32_t no_fold[2] = {1, 1};
    pad_after[2] = diff_pad_h;
    pad_after[3] = diff_pad_w;
    status = cudnnSetTensorTransformDescriptor(
        diff_pad_transform_desc, 4, transform_format, pad_before, pad_after,
        no_fold, CUDNN_TRANSFORM_FOLD);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    memset(pad_before, 0, sizeof(pad_before));
    memset(pad_after, 0, sizeof(pad_after));
    pad_before[2] = conv->pre_padding[0];
    pad_before[3] = conv->pre_padding[1];
    pad_after[2] = (int32_t)grad_after_h;
    pad_after[3] = (int32_t)grad_after_w;
    status = cudnnSetTensorTransformDescriptor(
        grad_fold_transform_desc, 4, transform_format, pad_before, pad_after,
        filter_fold, CUDNN_TRANSFORM_FOLD);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    pad_before[2] = -conv->pre_padding[0];
    pad_before[3] = -conv->pre_padding[1];
    pad_after[2] = -(int32_t)grad_after_h;
    pad_after[3] = -(int32_t)grad_after_w;
    status = cudnnSetTensorTransformDescriptor(
        grad_unfold_transform_desc, 4, grad->format, pad_before, pad_after,
        filter_fold, CUDNN_TRANSFORM_UNFOLD);
  }

done:
  nvk_cudnn_error_record(status,
                         "cudnnGetFoldedConvBackwardDataDescriptors", NULL);
  return status;
}

static cudnnStatus_t nvk_cudnn_convolution_backward_data_impl(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionBwdDataAlgo_t algo, void *workspace,
    size_t workspace_size, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx) {
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!alpha || !beta || !dx || !w || !dy)
    return CUDNN_STATUS_BAD_PARAM;
  if (algo != CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 &&
      algo != CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (workspace_size != 0 && !workspace)
    return CUDNN_STATUS_BAD_PARAM;

  cudnnTensorDescriptor_t dxd = find_tensor((cudnnTensorDescriptor_t)dx_desc);
  cudnnTensorDescriptor_t dyd = find_tensor((cudnnTensorDescriptor_t)dy_desc);
  cudnnFilterDescriptor_t wd = find_filter((cudnnFilterDescriptor_t)w_desc);
  cudnnConvolutionDescriptor_t conv =
      find_convolution((cudnnConvolutionDescriptor_t)conv_desc);
  if (algo == CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING)
    return nvk_cudnn_backward_fft_execute(
        handle, dxd, wd, dyd, conv, alpha, w, dy, workspace, workspace_size,
        beta, dx);
  return execute_convolution(handle, dxd, wd, dyd, conv, dx, w, dy, alpha, beta,
                             NVK_CUDNN_CONV_INPUT_GRADIENT, false);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardData(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionBwdDataAlgo_t algo, void *workspace,
    size_t workspace_size, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx)
{
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_convolution_backward_data_impl(
      candidate, alpha, w_desc, w, dy_desc, dy, conv_desc, algo, workspace,
      workspace_size, beta, dx_desc, dx);
  nvk_cudnn_error_record(status, "cudnnConvolutionBackwardData", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetConvolutionBackwardFilterWorkspaceSize(
    cudnnHandle_t candidate, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnFilterDescriptor_t dw_desc,
    cudnnConvolutionBwdFilterAlgo_t algo, size_t *size_out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = validate_handle(candidate, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!size_out || !find_tensor((cudnnTensorDescriptor_t)x_desc) ||
      !find_tensor((cudnnTensorDescriptor_t)dy_desc) ||
      !find_convolution((cudnnConvolutionDescriptor_t)conv_desc) ||
      !find_filter((cudnnFilterDescriptor_t)dw_desc))
    return CUDNN_STATUS_BAD_PARAM;
  if (algo != CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1)
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t x_bytes, dw_bytes, dy_bytes;
  status = validate_convolution_descriptors(
      find_tensor((cudnnTensorDescriptor_t)x_desc),
      find_filter((cudnnFilterDescriptor_t)dw_desc),
      find_tensor((cudnnTensorDescriptor_t)dy_desc),
      find_convolution((cudnnConvolutionDescriptor_t)conv_desc),
      NVK_CUDNN_CONV_FILTER_GRADIENT, false, &x_bytes, &dw_bytes, &dy_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnFilterDescriptor_t dw =
      find_filter((cudnnFilterDescriptor_t)dw_desc);
  uint64_t outputs = dw->elements;
  if (!convolution_count_fits(outputs))
    return CUDNN_STATUS_NOT_SUPPORTED;
  *size_out = 0;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t nvk_cudnn_convolution_backward_filter_impl(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionBwdFilterAlgo_t algo, void *workspace,
    size_t workspace_size, const void *beta,
    const cudnnFilterDescriptor_t dw_desc, void *dw) {
  cudnnHandle_t handle = NULL;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!alpha || !beta || !x || !dy || !dw)
    return CUDNN_STATUS_BAD_PARAM;
  if (algo != CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (workspace_size != 0 && !workspace)
    return CUDNN_STATUS_BAD_PARAM;

  cudnnTensorDescriptor_t xd = find_tensor((cudnnTensorDescriptor_t)x_desc);
  cudnnTensorDescriptor_t dyd = find_tensor((cudnnTensorDescriptor_t)dy_desc);
  cudnnFilterDescriptor_t dwd =
      find_filter((cudnnFilterDescriptor_t)dw_desc);
  cudnnConvolutionDescriptor_t conv =
      find_convolution((cudnnConvolutionDescriptor_t)conv_desc);
  return execute_convolution(handle, xd, dwd, dyd, conv, x, dw, dy, alpha, beta,
                             NVK_CUDNN_CONV_FILTER_GRADIENT, false);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardFilter(
    cudnnHandle_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionBwdFilterAlgo_t algo, void *workspace,
    size_t workspace_size, const void *beta,
    const cudnnFilterDescriptor_t dw_desc, void *dw)
{
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_convolution_backward_filter_impl(
      candidate, alpha, x_desc, x, dy_desc, dy, conv_desc, algo, workspace,
      workspace_size, beta, dw_desc, dw);
  nvk_cudnn_error_record(status, "cudnnConvolutionBackwardFilter", NULL);
  return status;
}
static cudnnStatus_t convolution_algorithm_max_count(cudnnHandle_t handle,
                                                     int *count) {
  cudnnStatus_t status = validate_handle(handle, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!count)
    return CUDNN_STATUS_BAD_PARAM;
  *count = 1;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardAlgorithmMaxCount(
    cudnnHandle_t handle, int *count) {
  NVK_CUDNN_API_GUARD();
  return convolution_algorithm_max_count(handle, count);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardDataAlgorithmMaxCount(
    cudnnHandle_t handle, int *count) {
  NVK_CUDNN_API_GUARD();
  return convolution_algorithm_max_count(handle, count);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(
    cudnnHandle_t handle, int *count) {
  NVK_CUDNN_API_GUARD();
  return convolution_algorithm_max_count(handle, count);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardAlgorithm_v7(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnFilterDescriptor_t w_desc, const cudnnConvolutionDescriptor_t conv,
    const cudnnTensorDescriptor_t y_desc, int requested, int *returned,
    cudnnConvolutionFwdAlgoPerf_t results[]) {
  NVK_CUDNN_API_GUARD();
  if (requested <= 0 || !returned || !results)
    return CUDNN_STATUS_BAD_PARAM;
  const cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  size_t bytes;
  cudnnStatus_t status = cudnnGetConvolutionForwardWorkspaceSize(
      handle, x_desc, w_desc, conv, y_desc, algo, &bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  results[0] = (cudnnConvolutionFwdAlgoPerf_t){
      .algo = algo, .status = CUDNN_STATUS_SUCCESS, .memory = bytes,
      .determinism = CUDNN_DETERMINISTIC, .mathType = CUDNN_FMA_MATH};
  *returned = 1;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardDataAlgorithm_v7(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnConvolutionDescriptor_t conv,
    const cudnnTensorDescriptor_t dx_desc, int requested, int *returned,
    cudnnConvolutionBwdDataAlgoPerf_t results[]) {
  NVK_CUDNN_API_GUARD();
  if (requested <= 0 || !returned || !results)
    return CUDNN_STATUS_BAD_PARAM;
  const cudnnConvolutionBwdDataAlgo_t algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  size_t bytes;
  cudnnStatus_t status = cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, w_desc, dy_desc, conv, dx_desc, algo, &bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  results[0] = (cudnnConvolutionBwdDataAlgoPerf_t){
      .algo = algo, .status = CUDNN_STATUS_SUCCESS, .memory = bytes,
      .determinism = CUDNN_DETERMINISTIC, .mathType = CUDNN_FMA_MATH};
  *returned = 1;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardFilterAlgorithm_v7(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnConvolutionDescriptor_t conv,
    const cudnnFilterDescriptor_t dw_desc, int requested, int *returned,
    cudnnConvolutionBwdFilterAlgoPerf_t results[]) {
  NVK_CUDNN_API_GUARD();
  if (requested <= 0 || !returned || !results)
    return CUDNN_STATUS_BAD_PARAM;
  const cudnnConvolutionBwdFilterAlgo_t algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  size_t bytes;
  cudnnStatus_t status = cudnnGetConvolutionBackwardFilterWorkspaceSize(
      handle, x_desc, dy_desc, conv, dw_desc, algo, &bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  results[0] = (cudnnConvolutionBwdFilterAlgoPerf_t){
      .algo = algo, .status = CUDNN_STATUS_SUCCESS, .memory = bytes,
      .determinism = CUDNN_DETERMINISTIC, .mathType = CUDNN_FMA_MATH};
  *returned = 1;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t time_convolution(
    cudnnHandle_t handle, cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd,
    cudnnTensorDescriptor_t yd, cudnnConvolutionDescriptor_t conv,
    const void *const buffers[3], nvk_cudnn_convolution_direction direction,
    uint64_t outputs, float *milliseconds) {
  enum { iterations = 3 };
  const float alpha = 1.0f, beta = 0.0f;
  CUstream stream = (CUstream)handle->stream;
  CUevent start = NULL, stop = NULL;
  CUresult released_stop, released_start;
  CUresult result = cuEventCreate(&start, CU_EVENT_DEFAULT);
  if (result == CUDA_SUCCESS)
    result = cuEventCreate(&stop, CU_EVENT_BLOCKING_SYNC);
  cudnnStatus_t status = CUDNN_STATUS_INTERNAL_ERROR;
  if (result != CUDA_SUCCESS)
    goto cleanup;

  /* Resolve the device entry and run one warm-up before recording either
   * timestamp. Both timestamps and all iterations use the handle's stream. */
  status = launch_conv_kernel(handle, buffers[0], buffers[1], buffers[2],
                             xd, wd, yd, conv, &alpha, &beta, direction, outputs);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  result = cuEventRecord(start, stream);
  for (int repeat = 0; repeat < iterations &&
       status == CUDNN_STATUS_SUCCESS && result == CUDA_SUCCESS; ++repeat)
    status = launch_conv_kernel(handle, buffers[0], buffers[1], buffers[2],
                               xd, wd, yd, conv, &alpha, &beta, direction, outputs);
  if (status == CUDNN_STATUS_SUCCESS && result == CUDA_SUCCESS)
    result = cuEventRecord(stop, stream);
  if (status == CUDNN_STATUS_SUCCESS && result == CUDA_SUCCESS) {
    const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
    result = cuEventSynchronize(stop);
    nvk_cudnn_api_lock_resume(lock_depth);
  }
  if (status == CUDNN_STATUS_SUCCESS && result == CUDA_SUCCESS)
    result = cuEventElapsedTime_v2(milliseconds, start, stop);
  if (status == CUDNN_STATUS_SUCCESS)
    status = map_driver_error(result);
  if (status != CUDNN_STATUS_SUCCESS) {
    const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
    (void)cuStreamSynchronize(stream);
    nvk_cudnn_api_lock_resume(lock_depth);
  }
  else if (!isfinite(*milliseconds) || *milliseconds < 0.0f)
    status = CUDNN_STATUS_INTERNAL_ERROR;
  else
    *milliseconds /= iterations;

cleanup:
  released_stop = stop ? cuEventDestroy_v2(stop) : CUDA_SUCCESS;
  released_start = start ? cuEventDestroy_v2(start) : CUDA_SUCCESS;
  if (status == CUDNN_STATUS_SUCCESS &&
      (released_stop != CUDA_SUCCESS || released_start != CUDA_SUCCESS))
    return CUDNN_STATUS_INTERNAL_ERROR;
  return status;
}

static cudnnStatus_t find_convolution_algorithm(
    cudnnHandle_t candidate, cudnnTensorDescriptor_t x_desc,
    cudnnFilterDescriptor_t w_desc, cudnnTensorDescriptor_t y_desc,
    cudnnConvolutionDescriptor_t conv_desc, const void *const supplied[3],
    void *workspace, size_t workspace_size, nvk_cudnn_convolution_direction direction,
    int requested, int *returned, void *results) {
  if (!candidate || requested <= 0 || !returned || !results)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  cudnnTensorDescriptor_t xd = find_tensor(x_desc), yd = find_tensor(y_desc);
  cudnnFilterDescriptor_t wd = find_filter(w_desc);
  cudnnConvolutionDescriptor_t conv = find_convolution(conv_desc);
  size_t bytes[3];
  status = validate_convolution_descriptors(xd, wd, yd, conv, direction, false,
                                           &bytes[0], &bytes[1], &bytes[2]);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const uint64_t outputs = convolution_destination_count(xd, wd, yd, direction);
  if (!convolution_count_fits(outputs))
    return CUDNN_STATUS_NOT_SUPPORTED;
  const size_t destination = convolution_destination(direction);
  if (supplied) {
    const cudnnDataType_t storage[] = {xd->data_type, wd->data_type, yd->data_type};
    status = validate_convolution_buffers(supplied, bytes, storage, destination);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    if (workspace && workspace_size) {
      status = checked_span_for_device_pointer(workspace, workspace_size);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
  }

  CUstream stream = (CUstream)handle->stream;
  CUstreamCaptureStatus capturing;
  CUresult result = cuStreamIsCapturing(stream, &capturing);
  if (result == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT ||
      (result == CUDA_SUCCESS && capturing != CU_STREAM_CAPTURE_STATUS_NONE))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  CUdeviceptr allocations[3] = {0};
  const void *scratch[3];
  if (!supplied) {
    for (size_t index = 0; index < 3; ++index) {
      result = cuMemAlloc_v2(&allocations[index], bytes[index]);
      if (result != CUDA_SUCCESS) {
        status = result == CUDA_ERROR_OUT_OF_MEMORY ? CUDNN_STATUS_ALLOC_FAILED :
                                                    map_driver_error(result);
        goto cleanup;
      }
      scratch[index] = (const void *)(uintptr_t)allocations[index];
    }
    for (size_t index = 0; index < 3; ++index) {
      if (index == destination)
        continue;
      result = cuMemsetD8Async(allocations[index], 0, bytes[index], stream);
      if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        goto cleanup;
      }
    }
  }

  float milliseconds;
  status = time_convolution(handle, xd, wd, yd, conv, supplied ? supplied : scratch,
                            direction, outputs, &milliseconds);

cleanup:
  for (size_t index = 0; index < 3; ++index) {
    if (allocations[index] && cuMemFree_v2(allocations[index]) != CUDA_SUCCESS &&
        status == CUDNN_STATUS_SUCCESS)
      status = CUDNN_STATUS_INTERNAL_ERROR;
  }
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  switch (direction) {
  case NVK_CUDNN_CONV_FORWARD:
    *(cudnnConvolutionFwdAlgoPerf_t *)results = (cudnnConvolutionFwdAlgoPerf_t){
        .algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, .time = milliseconds,
        .status = CUDNN_STATUS_SUCCESS, .determinism = CUDNN_DETERMINISTIC,
        .mathType = CUDNN_FMA_MATH};
    break;
  case NVK_CUDNN_CONV_INPUT_GRADIENT:
    *(cudnnConvolutionBwdDataAlgoPerf_t *)results = (cudnnConvolutionBwdDataAlgoPerf_t){
        .algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, .time = milliseconds,
        .status = CUDNN_STATUS_SUCCESS, .determinism = CUDNN_DETERMINISTIC,
        .mathType = CUDNN_FMA_MATH};
    break;
  case NVK_CUDNN_CONV_FILTER_GRADIENT:
    *(cudnnConvolutionBwdFilterAlgoPerf_t *)results = (cudnnConvolutionBwdFilterAlgoPerf_t){
        .algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, .time = milliseconds,
        .status = CUDNN_STATUS_SUCCESS, .determinism = CUDNN_DETERMINISTIC,
        .mathType = CUDNN_FMA_MATH};
    break;
  }
  *returned = 1;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionForwardAlgorithm(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnFilterDescriptor_t w_desc, const cudnnConvolutionDescriptor_t conv,
    const cudnnTensorDescriptor_t y_desc, int requested, int *returned,
    cudnnConvolutionFwdAlgoPerf_t results[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = find_convolution_algorithm(handle, x_desc, w_desc, y_desc,
      conv, NULL, NULL, 0, NVK_CUDNN_CONV_FORWARD, requested, returned, results);
  nvk_cudnn_error_record(status, __func__, NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionForwardAlgorithmEx(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnConvolutionDescriptor_t conv, const cudnnTensorDescriptor_t y_desc,
    void *y, int requested, int *returned, cudnnConvolutionFwdAlgoPerf_t results[],
    void *workspace, size_t workspace_size) {
  NVK_CUDNN_API_GUARD();
  const void *buffers[] = {x, w, y};
  cudnnStatus_t status = find_convolution_algorithm(handle, x_desc, w_desc, y_desc,
      conv, buffers, workspace, workspace_size, NVK_CUDNN_CONV_FORWARD,
      requested, returned, results);
  nvk_cudnn_error_record(status, __func__, NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardDataAlgorithm(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnConvolutionDescriptor_t conv,
    const cudnnTensorDescriptor_t dx_desc, int requested, int *returned,
    cudnnConvolutionBwdDataAlgoPerf_t results[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = find_convolution_algorithm(handle, dx_desc, w_desc, dy_desc,
      conv, NULL, NULL, 0, NVK_CUDNN_CONV_INPUT_GRADIENT, requested, returned, results);
  nvk_cudnn_error_record(status, __func__, NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardDataAlgorithmEx(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv, const cudnnTensorDescriptor_t dx_desc,
    void *dx, int requested, int *returned, cudnnConvolutionBwdDataAlgoPerf_t results[],
    void *workspace, size_t workspace_size) {
  NVK_CUDNN_API_GUARD();
  const void *buffers[] = {dx, w, dy};
  cudnnStatus_t status = find_convolution_algorithm(handle, dx_desc, w_desc, dy_desc,
      conv, buffers, workspace, workspace_size, NVK_CUDNN_CONV_INPUT_GRADIENT,
      requested, returned, results);
  nvk_cudnn_error_record(status, __func__, NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardFilterAlgorithm(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnConvolutionDescriptor_t conv,
    const cudnnFilterDescriptor_t dw_desc, int requested, int *returned,
    cudnnConvolutionBwdFilterAlgoPerf_t results[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = find_convolution_algorithm(handle, x_desc, dw_desc, dy_desc,
      conv, NULL, NULL, 0, NVK_CUDNN_CONV_FILTER_GRADIENT, requested, returned, results);
  nvk_cudnn_error_record(status, __func__, NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardFilterAlgorithmEx(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv, const cudnnFilterDescriptor_t dw_desc,
    void *dw, int requested, int *returned, cudnnConvolutionBwdFilterAlgoPerf_t results[],
    void *workspace, size_t workspace_size) {
  NVK_CUDNN_API_GUARD();
  const void *buffers[] = {x, dw, dy};
  cudnnStatus_t status = find_convolution_algorithm(handle, x_desc, dw_desc, dy_desc,
      conv, buffers, workspace, workspace_size, NVK_CUDNN_CONV_FILTER_GRADIENT,
      requested, returned, results);
  nvk_cudnn_error_record(status, __func__, NULL);
  return status;
}

static cudnnStatus_t ensure_bias_gradient_kernel(cudnnHandle_t handle) {
  if (handle->bias_gradient_function)
    return CUDNN_STATUS_SUCCESS;
  if (!handle->bias_gradient_module) {
    static const char *const paths[] = {
        "../kernels/cudnn/conv_bias.sm_86.cubin",
        "../../kernels/cudnn/conv_bias.sm_86.cubin",
        "../cuda/kernels/cudnn/conv_bias.sm_86.cubin",
        "kernels/cudnn/conv_bias.sm_86.cubin",
        "../share/nvk-cuda/kernels/cudnn/conv_bias.sm_86.cubin"};
    char path[PATH_MAX];
    if (!find_library_kernel_path(path, sizeof(path), "NVK_CUDNN_CONV_BIAS_CUBIN",
                                  paths, sizeof(paths) / sizeof(paths[0]), true))
      return CUDNN_STATUS_NOT_SUPPORTED;
    CUresult result = cuModuleLoad(&handle->bias_gradient_module, path);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
  }

  CUfunction function = NULL;
  CUresult result = load_single_parameter_kernel(handle->bias_gradient_module,
      "nvk_cudnn_conv_bias_backward", sizeof(nvk_cudnn_conv_bias_params), &function);
  if (result == CUDA_SUCCESS)
    handle->bias_gradient_function = function;
  return map_driver_error(result);
}

static cudnnStatus_t convolution_backward_bias(
    cudnnHandle_t candidate, const void *alpha, const cudnnTensorDescriptor_t dy_desc,
    const void *dy, const void *beta, const cudnnTensorDescriptor_t db_desc, void *db) {
  cudnnHandle_t handle;
  cudnnStatus_t status = validate_handle(candidate, &handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnTensorDescriptor_t dyd = find_tensor(dy_desc);
  cudnnTensorDescriptor_t dbd = find_tensor(db_desc);
  if (!alpha || !beta || !dyd || !dbd || !dyd->configured || !dbd->configured ||
      dyd->rank != dbd->rank || dyd->data_type != dbd->data_type ||
      dyd->c != dbd->c || dbd->n != 1 || dbd->d != 1 || dbd->h != 1 || dbd->w != 1)
    return CUDNN_STATUS_BAD_PARAM;
  const size_t width = nvk_cudnn_float_storage_bytes(dyd->data_type);
  if (!width)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if ((uintptr_t)dy % width || (uintptr_t)db % width)
    return CUDNN_STATUS_BAD_PARAM;

  size_t dy_bytes, db_bytes;
  status = tensor_span_bytes(dyd, true, &dy_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = tensor_span_bytes(dbd, true, &db_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(dy, dy_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = checked_span_for_device_pointer(db, db_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (device_ranges_overlap(dy, dy_bytes, db, db_bytes))
    return CUDNN_STATUS_BAD_PARAM;
  status = ensure_bias_gradient_kernel(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  nvk_cudnn_conv_bias_params params = {
      .dy = (uint64_t)(uintptr_t)dy, .db = (uint64_t)(uintptr_t)db,
      .dy_strides = {(uint32_t)dyd->n_stride, (uint32_t)dyd->c_stride,
                     (uint32_t)dyd->d_stride, (uint32_t)dyd->h_stride,
                     (uint32_t)dyd->w_stride},
      .db_channel_stride = (uint32_t)dbd->c_stride,
      .positions = (uint32_t)(convolution_tensor_elements(dyd) / (uint64_t)dyd->c),
      .depth = (uint32_t)dyd->d, .height = (uint32_t)dyd->h,
      .width = (uint32_t)dyd->w,
      .storage_type = dyd->data_type == CUDNN_DATA_FLOAT ? NVK_GEMM_TYPE_F32 :
                      dyd->data_type == CUDNN_DATA_HALF ? NVK_GEMM_TYPE_F16 : NVK_GEMM_TYPE_BF16};
  memcpy(&params.alpha, alpha, sizeof(params.alpha));
  memcpy(&params.beta, beta, sizeof(params.beta));
  void *arguments[] = {&params};
  return map_driver_error(cuLaunchKernel(handle->bias_gradient_function,
      (uint32_t)dyd->c, 1, 1, NVK_CUDNN_CONV_BIAS_BLOCK_SIZE, 1, 1, 0,
      (CUstream)handle->stream, arguments, NULL));
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardBias(
    cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t dy_desc,
    const void *dy, const void *beta, const cudnnTensorDescriptor_t db_desc, void *db) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = convolution_backward_bias(handle, alpha, dy_desc, dy,
                                                   beta, db_desc, db);
  nvk_cudnn_error_record(status, "cudnnConvolutionBackwardBias", NULL);
  return status;
}
