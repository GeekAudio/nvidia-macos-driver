#include "cuda_subset.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/multihead_attn_f32_abi.h"

#include <stdint.h>
#include <string.h>

struct CUctx_st { int marker; };
struct CUmod_st { int marker; };
struct CUfunc_st { int marker; };
struct CUstream_st { int marker; };
struct cudnnContext { int marker; };
struct cudnnTensorStruct {
  cudnnDataType_t data_type;
  int rank;
  int dimensions[8];
  int strides[8];
  int configured;
};

static struct CUctx_st g_context = {1};
static struct CUmod_st g_module = {2};
static struct CUfunc_st g_function = {3};
static struct CUstream_st g_stream = {4};

struct fake_launch {
  nvk_cudnn_attn_f32_params params;
  unsigned int grid_x;
  unsigned int block_x;
};

static struct fake_launch g_launches[64];
static size_t g_launch_count;

void nvk_attn_fake_reset(void) { g_launch_count = 0; }

size_t nvk_attn_fake_launch_count(void) { return g_launch_count; }

int nvk_attn_fake_get_launch(size_t index, struct fake_launch *out) {
  if (!out || index >= g_launch_count)
    return 0;
  *out = g_launches[index];
  return 1;
}

void nvk_cudnn_error_record(cudnnStatus_t status, const char *operation,
                            const char *detail) {
  (void)status;
  (void)operation;
  (void)detail;
}

cudnnStatus_t CUDNNWINAPI cudnnGetStream(cudnnHandle_t handle,
                                          cudaStream_t *stream_out) {
  if (!handle || !stream_out)
    return CUDNN_STATUS_BAD_PARAM;
  *stream_out = (cudaStream_t)&g_stream;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t CUDNNWINAPI
cudnnSetTensorNdDescriptor(cudnnTensorDescriptor_t candidate,
                           cudnnDataType_t data_type, int rank,
                           const int dimensions[], const int strides[]) {
  struct cudnnTensorStruct *descriptor =
      (struct cudnnTensorStruct *)candidate;
  if (!descriptor || !dimensions || !strides || rank <= 0 || rank > 8)
    return CUDNN_STATUS_BAD_PARAM;
  descriptor->data_type = data_type;
  descriptor->rank = rank;
  for (int index = 0; index < rank; ++index) {
    descriptor->dimensions[index] = dimensions[index];
    descriptor->strides[index] = strides[index];
  }
  descriptor->configured = 1;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_set_empty_weight_tensor(cudnnTensorDescriptor_t descriptor) {
  const int zeros[3] = {0};
  return cudnnSetTensorNdDescriptor(descriptor, CUDNN_DATA_FLOAT, 3, zeros, zeros);
}

CUresult cuCtxGetCurrent(CUcontext *context) {
  if (!context)
    return CUDA_ERROR_INVALID_VALUE;
  *context = &g_context;
  return CUDA_SUCCESS;
}

CUresult cuCtxGetId(CUcontext context, unsigned long long *context_id) {
  if (context != &g_context || !context_id)
    return CUDA_ERROR_INVALID_CONTEXT;
  *context_id = 0xA771u;
  return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice *device) {
  if (!device)
    return CUDA_ERROR_INVALID_VALUE;
  *device = 0;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *value, CUdevice_attribute attribute,
                              CUdevice device) {
  if (!value || device != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (attribute == CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X) {
    *value = 1024;
    return CUDA_SUCCESS;
  }
  if (attribute == CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK) {
    *value = 1024;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemGetAddressRange_v2(CUdeviceptr *base, size_t *size,
                                 CUdeviceptr pointer) {
  (void)base;
  (void)size;
  (void)pointer;
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuStreamQuery(CUstream stream) {
  return stream == &g_stream ? CUDA_ERROR_NOT_READY : CUDA_ERROR_INVALID_HANDLE;
}

CUresult cuModuleLoad(CUmodule *module, const char *path) {
  if (!module || !path)
    return CUDA_ERROR_INVALID_VALUE;
  *module = &g_module;
  return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction *function, CUmodule module,
                             const char *name) {
  if (!function || module != &g_module || !name ||
      strcmp(name, NVK_CUDNN_ATTN_F32_KERNEL) != 0)
    return CUDA_ERROR_NOT_FOUND;
  *function = &g_function;
  return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule module) {
  return module == &g_module ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

CUresult nvkCuFunctionGetParameterCount(CUfunction function,
                                        uint32_t *parameter_count) {
  if (function != &g_function || !parameter_count)
    return CUDA_ERROR_INVALID_VALUE;
  *parameter_count = 1;
  return CUDA_SUCCESS;
}

CUresult cuFuncGetParamInfo(CUfunction function, size_t parameter_index,
                            size_t *parameter_offset,
                            size_t *parameter_size) {
  if (function != &g_function || parameter_index != 0 || !parameter_offset ||
      !parameter_size)
    return CUDA_ERROR_INVALID_VALUE;
  *parameter_offset = 0;
  *parameter_size = sizeof(nvk_cudnn_attn_f32_params);
  return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction function, unsigned int grid_x,
                        unsigned int grid_y, unsigned int grid_z,
                        unsigned int block_x, unsigned int block_y,
                        unsigned int block_z, unsigned int shared_memory_bytes,
                        CUstream stream, void **kernel_parameters,
                        void **extra) {
  (void)shared_memory_bytes;
  (void)extra;
  if (function != &g_function || grid_y != 1 || grid_z != 1 || !grid_x ||
      block_x != NVK_CUDNN_ATTN_F32_BLOCK_SIZE || block_y != 1 ||
      block_z != 1 || stream != &g_stream || !kernel_parameters ||
      !kernel_parameters[0] || g_launch_count >= 64)
    return CUDA_ERROR_INVALID_VALUE;
  struct fake_launch *launch = &g_launches[g_launch_count++];
  memcpy(&launch->params, kernel_parameters[0], sizeof(launch->params));
  launch->grid_x = grid_x;
  launch->block_x = block_x;
  return CUDA_SUCCESS;
}
