#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/bsrsv2_abi.h"
#include "kernels/cusparse/bsrsv2_complex_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct bsrsv2Info {
  bool analyzed;
  CUcontext context;
  unsigned long long context_id;
  CUstream last_stream;
  const void *block_values;
  const int *row_offsets;
  const int *column_indices;
  const void *buffer;
  size_t buffer_bytes;
  int mb;
  int nnzb;
  int block_dim;
  int scalar_width;
  cusparseIndexBase_t base;
  cusparseDirection_t direction;
  cusparseOperation_t operation;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  cusparseSolvePolicy_t analysis_policy;
  struct bsrsv2Info *next;
};

typedef struct Bsrsv2KernelSet {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction analysis;
  CUfunction solve_f32;
  CUfunction solve_f64;
  struct Bsrsv2KernelSet *next;
} Bsrsv2KernelSet;

typedef struct Bsrsv2ComplexKernelSet {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction solve_c32;
  CUfunction solve_c64;
  struct Bsrsv2ComplexKernelSet *next;
} Bsrsv2ComplexKernelSet;

typedef struct {
  uint64_t vector_count;
  uint64_t block_value_count;
  size_t row_bytes;
  size_t column_bytes;
  size_t value_bytes;
  size_t buffer_bytes;
  uint32_t workspace_offset;
} Bsrsv2Shape;

static bsrsv2Info_t bsrsv2_infos;
static Bsrsv2KernelSet *bsrsv2_kernel_sets;
static Bsrsv2ComplexKernelSet *bsrsv2_complex_kernel_sets;
static pthread_mutex_t bsrsv2_info_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t bsrsv2_kernel_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t bsrsv2_complex_kernel_lock = PTHREAD_MUTEX_INITIALIZER;

static cusparseStatus_t bsrsv2_from_driver(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CUSPARSE_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUSPARSE_STATUS_ALLOC_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
    return CUSPARSE_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CUSPARSE_STATUS_INVALID_VALUE;
  case CUDA_ERROR_NOT_SUPPORTED:
  case CUDA_ERROR_NO_BINARY_FOR_GPU:
  case CUDA_ERROR_INVALID_IMAGE:
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  default:
    return CUSPARSE_STATUS_EXECUTION_FAILED;
  }
}

static bsrsv2Info_t *bsrsv2_info_link(bsrsv2Info_t candidate) {
  bsrsv2Info_t *link = &bsrsv2_infos;
  while (*link && *link != candidate)
    link = &(*link)->next;
  return link;
}

static bool bsrsv2_valid_direction(cusparseDirection_t direction) {
  return direction == CUSPARSE_DIRECTION_ROW ||
         direction == CUSPARSE_DIRECTION_COLUMN;
}

static bool bsrsv2_valid_operation(cusparseOperation_t operation) {
  return operation >= CUSPARSE_OPERATION_NON_TRANSPOSE &&
         operation <= CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
}

static bool bsrsv2_valid_policy(cusparseSolvePolicy_t policy) {
  return policy == CUSPARSE_SOLVE_POLICY_NO_LEVEL ||
         policy == CUSPARSE_SOLVE_POLICY_USE_LEVEL;
}

static bool bsrsv2_align_size(size_t value, size_t alignment, size_t *out) {
  if (!out || !alignment || value > SIZE_MAX - (alignment - 1u))
    return false;
  *out = (value + alignment - 1u) & ~(alignment - 1u);
  return true;
}

static bool bsrsv2_size_product(uint64_t left, uint64_t right,
                                size_t *out) {
  if (!out || (right && left > SIZE_MAX / right))
    return false;
  *out = (size_t)(left * right);
  return true;
}

static cusparseStatus_t bsrsv2_context(cusparseHandle_t handle,
                                      cudaStream_t *stream_out,
                                      CUcontext *context_out,
                                      unsigned long long *context_id_out) {
  if (!stream_out || !context_out || !context_id_out)
    return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseStatus_t status = cusparseGetStream(handle, stream_out);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  CUresult result = cuCtxGetCurrent(context_out);
  if (result != CUDA_SUCCESS)
    return bsrsv2_from_driver(result);
  if (!*context_out)
    return CUSPARSE_STATUS_NOT_INITIALIZED;
  result = cuCtxGetId(*context_out, context_id_out);
  return bsrsv2_from_driver(result);
}

static cusparseStatus_t bsrsv2_descriptor(
    const cusparseMatDescr_t descr, cusparseIndexBase_t *base_out,
    cusparseFillMode_t *fill_out, cusparseDiagType_t *diag_out) {
  if (!base_out || !fill_out || !diag_out)
    return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseStatus_t status =
      nvk_cusparse_legacy_general_base((cusparseMatDescr_t)descr, base_out);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  *fill_out = cusparseGetMatFillMode(descr);
  *diag_out = cusparseGetMatDiagType(descr);
  if ((*fill_out != CUSPARSE_FILL_MODE_LOWER &&
       *fill_out != CUSPARSE_FILL_MODE_UPPER) ||
      (*diag_out != CUSPARSE_DIAG_TYPE_NON_UNIT &&
       *diag_out != CUSPARSE_DIAG_TYPE_UNIT))
    return CUSPARSE_STATUS_INVALID_VALUE;
  return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrsv2_shape(int mb, int nnzb, int block_dim,
                                    size_t width, Bsrsv2Shape *shape) {
  if (!shape || mb <= 0 || nnzb < 0 || block_dim <= 0 || width == 0 ||
      (uint64_t)(unsigned)mb * (uint64_t)(unsigned)block_dim > INT_MAX)
    return CUSPARSE_STATUS_INVALID_VALUE;
  memset(shape, 0, sizeof(*shape));
  const uint64_t block_area = (uint64_t)(unsigned)block_dim *
                              (uint64_t)(unsigned)block_dim;
  if ((uint64_t)(unsigned)nnzb > UINT64_MAX / block_area)
    return CUSPARSE_STATUS_INVALID_VALUE;
  shape->vector_count = (uint64_t)(unsigned)mb *
                        (uint64_t)(unsigned)block_dim;
  shape->block_value_count = (uint64_t)(unsigned)nnzb * block_area;
  if (!bsrsv2_size_product((uint64_t)(unsigned)mb + 1u, sizeof(int),
                           &shape->row_bytes) ||
      !bsrsv2_size_product((uint64_t)(unsigned)nnzb, sizeof(int),
                           &shape->column_bytes) ||
      !bsrsv2_size_product(shape->block_value_count, width,
                           &shape->value_bytes))
    return CUSPARSE_STATUS_INVALID_VALUE;

  size_t diagonal_bytes = 0, workspace_start = 0, workspace_elements = 0;
  size_t workspace_bytes = 0, total = 0;
  if (!bsrsv2_size_product((uint64_t)(unsigned)mb, sizeof(int32_t),
                           &diagonal_bytes) ||
      diagonal_bytes > SIZE_MAX - NVK_CUSPARSE_BSRSV2_STATE_BYTES ||
      !bsrsv2_align_size(NVK_CUSPARSE_BSRSV2_STATE_BYTES + diagonal_bytes,
                         NVK_CUSPARSE_BSRSV2_BUFFER_ALIGNMENT,
                         &workspace_start) ||
      (uint64_t)(unsigned)block_dim * (uint64_t)(unsigned)block_dim >
          SIZE_MAX - (uint64_t)(unsigned)block_dim)
    return CUSPARSE_STATUS_INVALID_VALUE;
  workspace_elements = (size_t)((uint64_t)(unsigned)block_dim *
                                (uint64_t)(unsigned)block_dim +
                                (uint64_t)(unsigned)block_dim);
  if (!bsrsv2_size_product(workspace_elements, width, &workspace_bytes) ||
      workspace_start > SIZE_MAX - workspace_bytes ||
      !bsrsv2_align_size(workspace_start + workspace_bytes,
                         NVK_CUSPARSE_BSRSV2_BUFFER_ALIGNMENT, &total) ||
      workspace_start > UINT32_MAX)
    return CUSPARSE_STATUS_INVALID_VALUE;
  shape->workspace_offset = (uint32_t)workspace_start;
  shape->buffer_bytes = total;
  return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrsv2_validate_matrix_width(
    const void *block_values, const int *row_offsets,
    const int *column_indices, int mb, int nnzb, int block_dim, size_t width,
    Bsrsv2Shape *shape) {
  cusparseStatus_t status =
      bsrsv2_shape(mb, nnzb, block_dim, width, shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  size_t ignored = 0;
  if (!nvk_cusparse_device_span(row_offsets, (uint64_t)(unsigned)mb + 1u,
                               sizeof(int), &ignored) ||
      (nnzb &&
       (!nvk_cusparse_device_span(column_indices, (uint64_t)(unsigned)nnzb,
                                  sizeof(int), &ignored) ||
        !nvk_cusparse_device_span(block_values, shape->block_value_count,
                                  width, &ignored))))
    return CUSPARSE_STATUS_INVALID_VALUE;
  return CUSPARSE_STATUS_SUCCESS;
}

static bool bsrsv2_host_scalar(const void *pointer, size_t width,
                              double *value) {
  uint64_t bits = 0;
  mach_vm_size_t copied = 0;
  if (!pointer || !value || width > sizeof(bits) ||
      mach_vm_read_overwrite(mach_task_self(),
          (mach_vm_address_t)(uintptr_t)pointer, width,
          (mach_vm_address_t)(uintptr_t)&bits, &copied) != KERN_SUCCESS ||
      copied != width)
    return false;
  if (width == sizeof(float)) {
    float scalar = 0.0f;
    memcpy(&scalar, &bits, sizeof(scalar));
    *value = (double)scalar;
  } else {
    memcpy(value, &bits, sizeof(double));
  }
  return true;
}

static bool bsrsv2_host_complex_scalar(const void *pointer, size_t width,
                                      double *real, double *imag) {
  uint8_t bits[sizeof(double) * 2] = {0};
  mach_vm_size_t copied = 0;
  if (!pointer || !real || !imag ||
      (width != sizeof(cuComplex) && width != sizeof(cuDoubleComplex)) ||
      mach_vm_read_overwrite(mach_task_self(),
          (mach_vm_address_t)(uintptr_t)pointer, width,
          (mach_vm_address_t)(uintptr_t)bits, &copied) != KERN_SUCCESS ||
      copied != width)
    return false;
  if (width == sizeof(cuComplex)) {
    float values[2];
    memcpy(values, bits, sizeof(values));
    *real = (double)values[0];
    *imag = (double)values[1];
  } else {
    double values[2];
    memcpy(values, bits, sizeof(values));
    *real = values[0];
    *imag = values[1];
  }
  return true;
}

static bool bsrsv2_write_host_int(int *pointer, int value) {
  if (!pointer)
    return false;
  return mach_vm_write(mach_task_self(),
      (mach_vm_address_t)(uintptr_t)pointer, (vm_offset_t)(uintptr_t)&value,
      sizeof(value)) == KERN_SUCCESS;
}

static cusparseStatus_t bsrsv2_get_kernels(Bsrsv2KernelSet **out) {
  if (!out)
    return CUSPARSE_STATUS_INVALID_VALUE;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  CUresult result = cuCtxGetCurrent(&context);
  if (result == CUDA_SUCCESS && context)
    result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return bsrsv2_from_driver(result);
  if (!context)
    return CUSPARSE_STATUS_NOT_INITIALIZED;

  pthread_mutex_lock(&bsrsv2_kernel_lock);
  Bsrsv2KernelSet **link = &bsrsv2_kernel_sets;
  while (*link) {
    Bsrsv2KernelSet *entry = *link;
    if (entry->context == context && entry->context_id == context_id) {
      *out = entry;
      pthread_mutex_unlock(&bsrsv2_kernel_lock);
      return CUSPARSE_STATUS_SUCCESS;
    }
    unsigned long long live_id = 0;
    CUresult live = cuCtxGetId(entry->context, &live_id);
    if (live == CUDA_ERROR_INVALID_CONTEXT ||
        (live == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
    } else {
      link = &entry->next;
    }
  }

  Bsrsv2KernelSet *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&bsrsv2_kernel_lock);
    return CUSPARSE_STATUS_ALLOC_FAILED;
  }
  char path[PATH_MAX];
  if (!nvk_cusparse_kernel_path(path, "NVK_CUSPARSE_BSRSV2_CUBIN",
                               "bsrsv2.sm_86.cubin")) {
    free(entry);
    pthread_mutex_unlock(&bsrsv2_kernel_lock);
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->analysis, entry->module,
                                 "nvk_cusparse_bsrsv2_analysis");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->solve_f32, entry->module,
                                 "nvk_cusparse_bsrsv2_solve_f32");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->solve_f64, entry->module,
                                 "nvk_cusparse_bsrsv2_solve_f64");
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&bsrsv2_kernel_lock);
    return bsrsv2_from_driver(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->next = bsrsv2_kernel_sets;
  bsrsv2_kernel_sets = entry;
  *out = entry;
  pthread_mutex_unlock(&bsrsv2_kernel_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrsv2_get_complex_kernels(
    Bsrsv2ComplexKernelSet **out) {
  if (!out)
    return CUSPARSE_STATUS_INVALID_VALUE;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  CUresult result = cuCtxGetCurrent(&context);
  if (result == CUDA_SUCCESS && context)
    result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return bsrsv2_from_driver(result);
  if (!context)
    return CUSPARSE_STATUS_NOT_INITIALIZED;

  pthread_mutex_lock(&bsrsv2_complex_kernel_lock);
  Bsrsv2ComplexKernelSet **link = &bsrsv2_complex_kernel_sets;
  while (*link) {
    Bsrsv2ComplexKernelSet *entry = *link;
    if (entry->context == context && entry->context_id == context_id) {
      *out = entry;
      pthread_mutex_unlock(&bsrsv2_complex_kernel_lock);
      return CUSPARSE_STATUS_SUCCESS;
    }
    unsigned long long live_id = 0;
    CUresult live = cuCtxGetId(entry->context, &live_id);
    if (live == CUDA_ERROR_INVALID_CONTEXT ||
        (live == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
    } else {
      link = &entry->next;
    }
  }

  Bsrsv2ComplexKernelSet *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&bsrsv2_complex_kernel_lock);
    return CUSPARSE_STATUS_ALLOC_FAILED;
  }
  char path[PATH_MAX];
  if (!nvk_cusparse_kernel_path(path,
          "NVK_CUSPARSE_BSRSV2_COMPLEX_CUBIN",
          "bsrsv2_complex.sm_86.cubin")) {
    free(entry);
    pthread_mutex_unlock(&bsrsv2_complex_kernel_lock);
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->solve_c32, entry->module,
                                 "nvk_cusparse_bsrsv2_solve_c32");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->solve_c64, entry->module,
                                 "nvk_cusparse_bsrsv2_solve_c64");
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&bsrsv2_complex_kernel_lock);
    return bsrsv2_from_driver(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->next = bsrsv2_complex_kernel_sets;
  bsrsv2_complex_kernel_sets = entry;
  *out = entry;
  pthread_mutex_unlock(&bsrsv2_complex_kernel_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

static bool bsrsv2_info_matches(bsrsv2Info_t info, CUcontext context,
                                unsigned long long context_id, int mb,
                                int nnzb, int block_dim, size_t width,
                                cusparseIndexBase_t base,
                                cusparseDirection_t direction,
                                cusparseOperation_t operation,
                                cusparseFillMode_t fill_mode,
                                cusparseDiagType_t diag_type,
                                const void *block_values,
                                const int *row_offsets,
                                const int *column_indices,
                                const void *buffer,
                                cusparseSolvePolicy_t solve_policy) {
  if (!info->analyzed || info->context != context ||
      info->context_id != context_id || info->mb != mb ||
      info->nnzb != nnzb || info->block_dim != block_dim ||
      info->scalar_width != (int)width || info->base != base ||
      info->direction != direction || info->operation != operation ||
      info->fill_mode != fill_mode || info->diag_type != diag_type ||
      info->block_values != block_values || info->row_offsets != row_offsets ||
      info->column_indices != column_indices || info->buffer != buffer)
    return false;
  return info->analysis_policy != CUSPARSE_SOLVE_POLICY_NO_LEVEL ||
         solve_policy == CUSPARSE_SOLVE_POLICY_NO_LEVEL;
}

static nvk_cusparse_bsrsv2_params bsrsv2_parameters(
    const void *block_values, const int *row_offsets,
    const int *column_indices, const void *rhs, void *solution,
    const void *alpha_device, const void *buffer, int mb, int nnzb,
    int block_dim, cusparseIndexBase_t base,
    cusparseDirection_t direction, cusparseOperation_t operation,
    cusparseFillMode_t fill_mode, cusparseDiagType_t diag_type,
    bool alpha_is_device, size_t width, double alpha_host,
    uint32_t workspace_offset) {
  nvk_cusparse_bsrsv2_params params = {0};
  params.block_values = (uintptr_t)block_values;
  params.row_offsets = (uintptr_t)row_offsets;
  params.column_indices = (uintptr_t)column_indices;
  params.rhs = (uintptr_t)rhs;
  params.solution = (uintptr_t)solution;
  params.alpha_device = (uintptr_t)alpha_device;
  params.buffer = (uintptr_t)buffer;
  params.mb = (uint32_t)mb;
  params.nnzb = (uint32_t)nnzb;
  params.block_dim = (uint32_t)block_dim;
  params.index_base = (uint32_t)base;
  params.direction = (uint32_t)direction;
  params.operation = (uint32_t)operation;
  params.fill_mode = (uint32_t)fill_mode;
  params.diag_type = (uint32_t)diag_type;
  params.alpha_is_device = alpha_is_device ? 1u : 0u;
  params.diag_index_offset = NVK_CUSPARSE_BSRSV2_STATE_BYTES;
  params.workspace_offset = workspace_offset;
  params.scalar_width = (uint32_t)width;
  params.alpha_host = alpha_host;
  return params;
}

cusparseStatus_t CUSPARSEAPI cusparseCreateBsrsv2Info(bsrsv2Info_t *info) {
    NVK_CUSPARSE_LOCK_SCOPE;
  if (!info)
    return CUSPARSE_STATUS_INVALID_VALUE;
  *info = NULL;
  bsrsv2Info_t created = calloc(1, sizeof(*created));
  if (!created)
    return CUSPARSE_STATUS_ALLOC_FAILED;
  pthread_mutex_lock(&bsrsv2_info_lock);
  created->next = bsrsv2_infos;
  bsrsv2_infos = created;
  pthread_mutex_unlock(&bsrsv2_info_lock);
  *info = created;
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroyBsrsv2Info(bsrsv2Info_t info) {
    NVK_CUSPARSE_LOCK_SCOPE;
  if (!info)
    return CUSPARSE_STATUS_INVALID_VALUE;
  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *link = bsrsv2_info_link(info);
  if (!*link) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  *link = info->next;
  pthread_mutex_unlock(&bsrsv2_info_lock);
  free(info);
  return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrsv2_buffer_size(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const void *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, size_t width, int *buffer_size_in_bytes) {
  if (!buffer_size_in_bytes || !info || !bsrsv2_valid_direction(direction) ||
      !bsrsv2_valid_operation(operation))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsv2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  (void)stream;
  Bsrsv2Shape shape;
  status = bsrsv2_validate_matrix_width(block_values, row_offsets,
      column_indices, mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if (shape.buffer_bytes > INT_MAX)
    return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsv2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base)
    return CUSPARSE_STATUS_INVALID_VALUE;
  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *link = bsrsv2_info_link(info);
  if (!*link || (info->analyzed &&
      (info->context != context || info->context_id != context_id))) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  pthread_mutex_unlock(&bsrsv2_info_lock);
  *buffer_size_in_bytes = (int)shape.buffer_bytes;
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_buffer_size(handle, direction, operation, mb, nnzb,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      sizeof(float), buffer_size_in_bytes);
}

cusparseStatus_t CUSPARSEAPI cusparseDbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_buffer_size(handle, direction, operation, mb, nnzb,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      sizeof(double), buffer_size_in_bytes);
}

cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_buffer_size(handle, direction, operation, mb, nnzb,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      sizeof(cuComplex), buffer_size_in_bytes);
}

cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_bufferSize(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuDoubleComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, int *buffer_size_in_bytes) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_buffer_size(handle, direction, operation, mb, nnzb,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      sizeof(cuDoubleComplex), buffer_size_in_bytes);
}

static cusparseStatus_t bsrsv2_buffer_size_ext(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, void *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, size_t width, size_t *buffer_size_in_bytes) {
  if (!buffer_size_in_bytes)
    return CUSPARSE_STATUS_INVALID_VALUE;
  if (!info || !bsrsv2_valid_direction(direction) ||
      !bsrsv2_valid_operation(operation))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsv2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  (void)stream;
  Bsrsv2Shape shape;
  status = bsrsv2_validate_matrix_width(block_values, row_offsets,
      column_indices, mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsv2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base)
    return CUSPARSE_STATUS_INVALID_VALUE;
  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *link = bsrsv2_info_link(info);
  if (!*link || (info->analyzed &&
      (info->context != context || info->context_id != context_id))) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  pthread_mutex_unlock(&bsrsv2_info_lock);
  *buffer_size_in_bytes = shape.buffer_bytes;
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_bufferSizeExt(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, size_t *buffer_size_in_bytes) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_buffer_size_ext(handle, direction, operation, mb, nnzb,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      sizeof(cuComplex), buffer_size_in_bytes);
}

cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_bufferSizeExt(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, cuDoubleComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, size_t *buffer_size_in_bytes) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_buffer_size_ext(handle, direction, operation, mb, nnzb,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      sizeof(cuDoubleComplex), buffer_size_in_bytes);
}

static cusparseStatus_t bsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const void *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer,
    size_t width) {
  if (!info || !bsrsv2_valid_direction(direction) ||
      !bsrsv2_valid_operation(operation) || !bsrsv2_valid_policy(policy))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsv2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  Bsrsv2Shape shape;
  status = bsrsv2_validate_matrix_width(block_values, row_offsets,
      column_indices, mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsv2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base ||
      !buffer || ((uintptr_t)buffer %
          NVK_CUSPARSE_BSRSV2_BUFFER_ALIGNMENT) != 0)
    return CUSPARSE_STATUS_INVALID_VALUE;
  size_t buffer_span = 0;
  if (!nvk_cusparse_device_span(buffer, shape.buffer_bytes, 1,
                                &buffer_span) ||
      nvk_cusparse_overlaps(buffer, buffer_span, row_offsets,
                            shape.row_bytes) ||
      (nnzb && (nvk_cusparse_overlaps(buffer, buffer_span, column_indices,
                                      shape.column_bytes) ||
                nvk_cusparse_overlaps(buffer, buffer_span, block_values,
                                      shape.value_bytes))))
    return CUSPARSE_STATUS_INVALID_VALUE;

  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *info_link = bsrsv2_info_link(info);
  if (!*info_link || (info->analyzed &&
      (info->context != context || info->context_id != context_id))) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->analyzed && info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return bsrsv2_from_driver(sync_result);
    }
  }
  info->analyzed = false;
  Bsrsv2KernelSet *kernels = NULL;
  status = bsrsv2_get_kernels(&kernels);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return status;
  }
  nvk_cusparse_bsrsv2_params params = bsrsv2_parameters(
      block_values, row_offsets, column_indices, NULL, NULL, NULL, buffer,
      mb, nnzb, block_dim, base, direction, operation, fill_mode, diag_type,
      false, width, 0.0, shape.workspace_offset);
  void *arguments[] = {&params};
  const CUresult launch = cuLaunchKernel(kernels->analysis, 1, 1, 1,
      1, 1, 1, 0, (CUstream)stream, arguments, NULL);
  if (launch != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return bsrsv2_from_driver(launch);
  }
  info->context = context;
  info->context_id = context_id;
  info->last_stream = (CUstream)stream;
  info->block_values = block_values;
  info->row_offsets = row_offsets;
  info->column_indices = column_indices;
  info->buffer = buffer;
  info->buffer_bytes = shape.buffer_bytes;
  info->mb = mb;
  info->nnzb = nnzb;
  info->block_dim = block_dim;
  info->scalar_width = (int)width;
  info->base = base;
  info->direction = direction;
  info->operation = operation;
  info->fill_mode = fill_mode;
  info->diag_type = diag_type;
  info->analysis_policy = policy;
  info->analyzed = true;
  pthread_mutex_unlock(&bsrsv2_info_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_analysis(handle, direction, operation, mb, nnzb, matrix_a,
      block_values, row_offsets, column_indices, block_dim, info, policy,
      buffer, sizeof(float));
}

cusparseStatus_t CUSPARSEAPI cusparseDbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_analysis(handle, direction, operation, mb, nnzb, matrix_a,
      block_values, row_offsets, column_indices, block_dim, info, policy,
      buffer, sizeof(double));
}

cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a, const cuComplex *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_analysis(handle, direction, operation, mb, nnzb, matrix_a,
      block_values, row_offsets, column_indices, block_dim, info, policy,
      buffer, sizeof(cuComplex));
}

cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cusparseMatDescr_t matrix_a,
    const cuDoubleComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsv2Info_t info,
    cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_analysis(handle, direction, operation, mb, nnzb, matrix_a,
      block_values, row_offsets, column_indices, block_dim, info, policy,
      buffer, sizeof(cuDoubleComplex));
}

static cusparseStatus_t bsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const void *alpha,
    const cusparseMatDescr_t matrix_a, const void *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, const void *rhs, void *solution,
    cusparseSolvePolicy_t policy, void *buffer, size_t width) {
  if (!info || !alpha || !rhs || !solution ||
      !bsrsv2_valid_direction(direction) ||
      !bsrsv2_valid_operation(operation) || !bsrsv2_valid_policy(policy))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsv2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  Bsrsv2Shape shape;
  status = bsrsv2_validate_matrix_width(block_values, row_offsets,
      column_indices, mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsv2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base ||
      !buffer || ((uintptr_t)buffer %
          NVK_CUSPARSE_BSRSV2_BUFFER_ALIGNMENT) != 0)
    return CUSPARSE_STATUS_INVALID_VALUE;
  size_t buffer_span = 0, vector_span = 0;
  if (!nvk_cusparse_device_span(buffer, shape.buffer_bytes, 1,
                                &buffer_span) ||
      !nvk_cusparse_device_span(rhs, shape.vector_count, width, &vector_span) ||
      !nvk_cusparse_device_span(solution, shape.vector_count, width,
                                &vector_span) ||
      nvk_cusparse_overlaps(buffer, buffer_span, rhs,
                            (size_t)shape.vector_count * width) ||
      nvk_cusparse_overlaps(buffer, buffer_span, solution,
                            (size_t)shape.vector_count * width) ||
      nvk_cusparse_overlaps(solution, (size_t)shape.vector_count * width,
                            row_offsets, shape.row_bytes) ||
      (nnzb && (nvk_cusparse_overlaps(solution,
                         (size_t)shape.vector_count * width, block_values,
                         shape.value_bytes) ||
                nvk_cusparse_overlaps(solution,
                         (size_t)shape.vector_count * width, column_indices,
                         shape.column_bytes))) ||
      (rhs != solution && nvk_cusparse_overlaps(
           rhs, (size_t)shape.vector_count * width,
           solution, (size_t)shape.vector_count * width)))
    return CUSPARSE_STATUS_INVALID_VALUE;

  cusparsePointerMode_t pointer_mode;
  status = cusparseGetPointerMode(handle, &pointer_mode);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  bool alpha_is_device = false;
  double alpha_host = 0.0;
  if (pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
    size_t alpha_span = 0;
    if (!nvk_cusparse_device_span(alpha, 1, width, &alpha_span) ||
        nvk_cusparse_overlaps(alpha, alpha_span, solution,
                              (size_t)shape.vector_count * width))
      return CUSPARSE_STATUS_INVALID_VALUE;
    alpha_is_device = true;
  } else if (pointer_mode == CUSPARSE_POINTER_MODE_HOST) {
    if (!bsrsv2_host_scalar(alpha, width, &alpha_host))
      return CUSPARSE_STATUS_INVALID_VALUE;
  } else {
    return CUSPARSE_STATUS_INVALID_VALUE;
  }

  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *info_link = bsrsv2_info_link(info);
  if (!*info_link || !bsrsv2_info_matches(info, context, context_id, mb,
        nnzb, block_dim, width, base, direction, operation, fill_mode,
        diag_type, block_values, row_offsets, column_indices, buffer, policy)) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return bsrsv2_from_driver(sync_result);
    }
  }
  Bsrsv2KernelSet *kernels = NULL;
  status = bsrsv2_get_kernels(&kernels);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return status;
  }
  nvk_cusparse_bsrsv2_params params = bsrsv2_parameters(
      block_values, row_offsets, column_indices, rhs, solution,
      alpha_is_device ? alpha : NULL, buffer, mb, nnzb, block_dim, base,
      direction, operation, fill_mode, diag_type, alpha_is_device, width,
      alpha_host, shape.workspace_offset);
  void *arguments[] = {&params};
  CUfunction function = width == sizeof(float) ? kernels->solve_f32
                                                : kernels->solve_f64;
  const CUresult launch = cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0,
      (CUstream)stream, arguments, NULL);
  if (launch != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return bsrsv2_from_driver(launch);
  }
  info->last_stream = (CUstream)stream;
  pthread_mutex_unlock(&bsrsv2_info_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseSbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const float *alpha,
    const cusparseMatDescr_t matrix_a, const float *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, const float *rhs, float *solution,
    cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_solve(handle, direction, operation, mb, nnzb, alpha, matrix_a,
      block_values, row_offsets, column_indices, block_dim, info, rhs,
      solution, policy, buffer, sizeof(float));
}

cusparseStatus_t CUSPARSEAPI cusparseDbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const double *alpha,
    const cusparseMatDescr_t matrix_a, const double *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, const double *rhs, double *solution,
    cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_solve(handle, direction, operation, mb, nnzb, alpha, matrix_a,
      block_values, row_offsets, column_indices, block_dim, info, rhs,
      solution, policy, buffer, sizeof(double));
}

static nvk_cusparse_bsrsv2_complex_params bsrsv2_complex_parameters(
    const void *block_values, const int *row_offsets,
    const int *column_indices, const void *rhs, void *solution,
    const void *alpha_device, const void *buffer, int mb, int nnzb,
    int block_dim, cusparseIndexBase_t base,
    cusparseDirection_t direction, cusparseOperation_t operation,
    cusparseFillMode_t fill_mode, cusparseDiagType_t diag_type,
    bool alpha_is_device, size_t width, double alpha_real, double alpha_imag,
    uint32_t workspace_offset) {
  nvk_cusparse_bsrsv2_complex_params params = {0};
  params.block_values = (uintptr_t)block_values;
  params.row_offsets = (uintptr_t)row_offsets;
  params.column_indices = (uintptr_t)column_indices;
  params.rhs = (uintptr_t)rhs;
  params.solution = (uintptr_t)solution;
  params.alpha_device = (uintptr_t)alpha_device;
  params.buffer = (uintptr_t)buffer;
  params.mb = (uint32_t)mb;
  params.nnzb = (uint32_t)nnzb;
  params.block_dim = (uint32_t)block_dim;
  params.index_base = (uint32_t)base;
  params.direction = (uint32_t)direction;
  params.operation = (uint32_t)operation;
  params.fill_mode = (uint32_t)fill_mode;
  params.diag_type = (uint32_t)diag_type;
  params.alpha_is_device = alpha_is_device ? 1u : 0u;
  params.diag_index_offset = NVK_CUSPARSE_BSRSV2_STATE_BYTES;
  params.workspace_offset = workspace_offset;
  params.scalar_width = (uint32_t)width;
  params.alpha_real = alpha_real;
  params.alpha_imag = alpha_imag;
  return params;
}

static cusparseStatus_t bsrsv2_solve_complex(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb, const void *alpha,
    const cusparseMatDescr_t matrix_a, const void *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsv2Info_t info, const void *rhs, void *solution,
    cusparseSolvePolicy_t policy, void *buffer, size_t width) {
  if (!info || !alpha || !rhs || !solution ||
      !bsrsv2_valid_direction(direction) ||
      !bsrsv2_valid_operation(operation) || !bsrsv2_valid_policy(policy) ||
      (width != sizeof(cuComplex) && width != sizeof(cuDoubleComplex)))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsv2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  Bsrsv2Shape shape;
  status = bsrsv2_validate_matrix_width(block_values, row_offsets,
      column_indices, mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsv2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base ||
      !buffer || ((uintptr_t)buffer %
          NVK_CUSPARSE_BSRSV2_BUFFER_ALIGNMENT) != 0)
    return CUSPARSE_STATUS_INVALID_VALUE;
  size_t buffer_span = 0, vector_span = 0;
  const size_t vector_bytes = (size_t)shape.vector_count * width;
  if (!nvk_cusparse_device_span(buffer, shape.buffer_bytes, 1,
                                &buffer_span) ||
      !nvk_cusparse_device_span(rhs, shape.vector_count, width, &vector_span) ||
      !nvk_cusparse_device_span(solution, shape.vector_count, width,
                                &vector_span) ||
      nvk_cusparse_overlaps(buffer, buffer_span, rhs, vector_bytes) ||
      nvk_cusparse_overlaps(buffer, buffer_span, solution, vector_bytes) ||
      nvk_cusparse_overlaps(solution, vector_bytes, row_offsets,
                            shape.row_bytes) ||
      (nnzb && (nvk_cusparse_overlaps(solution, vector_bytes, block_values,
                                      shape.value_bytes) ||
                nvk_cusparse_overlaps(solution, vector_bytes, column_indices,
                                      shape.column_bytes))) ||
      (rhs != solution && nvk_cusparse_overlaps(rhs, vector_bytes,
                                                solution, vector_bytes)))
    return CUSPARSE_STATUS_INVALID_VALUE;

  cusparsePointerMode_t pointer_mode;
  status = cusparseGetPointerMode(handle, &pointer_mode);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  bool alpha_is_device = false;
  double alpha_real = 0.0, alpha_imag = 0.0;
  if (pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
    size_t alpha_span = 0;
    if (!nvk_cusparse_device_span(alpha, 1, width, &alpha_span) ||
        nvk_cusparse_overlaps(alpha, alpha_span, solution, vector_bytes) ||
        nvk_cusparse_overlaps(alpha, alpha_span, buffer, buffer_span))
      return CUSPARSE_STATUS_INVALID_VALUE;
    alpha_is_device = true;
  } else if (pointer_mode == CUSPARSE_POINTER_MODE_HOST) {
    if (!bsrsv2_host_complex_scalar(alpha, width, &alpha_real, &alpha_imag))
      return CUSPARSE_STATUS_INVALID_VALUE;
  } else {
    return CUSPARSE_STATUS_INVALID_VALUE;
  }

  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *info_link = bsrsv2_info_link(info);
  if (!*info_link || !bsrsv2_info_matches(info, context, context_id, mb,
        nnzb, block_dim, width, base, direction, operation, fill_mode,
        diag_type, block_values, row_offsets, column_indices, buffer, policy)) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return bsrsv2_from_driver(sync_result);
    }
  }
  Bsrsv2ComplexKernelSet *kernels = NULL;
  status = bsrsv2_get_complex_kernels(&kernels);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return status;
  }
  nvk_cusparse_bsrsv2_complex_params params = bsrsv2_complex_parameters(
      block_values, row_offsets, column_indices, rhs, solution,
      alpha_is_device ? alpha : NULL, buffer, mb, nnzb, block_dim, base,
      direction, operation, fill_mode, diag_type, alpha_is_device, width,
      alpha_real, alpha_imag, shape.workspace_offset);
  void *arguments[] = {&params};
  CUfunction function = width == sizeof(cuComplex) ? kernels->solve_c32
                                                    : kernels->solve_c64;
  const CUresult launch = cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0,
      (CUstream)stream, arguments, NULL);
  if (launch != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return bsrsv2_from_driver(launch);
  }
  info->last_stream = (CUstream)stream;
  pthread_mutex_unlock(&bsrsv2_info_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseCbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cuComplex *alpha, const cusparseMatDescr_t matrix_a,
    const cuComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsv2Info_t info,
    const cuComplex *rhs, cuComplex *solution,
    cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_solve_complex(handle, direction, operation, mb, nnzb, alpha,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      rhs, solution, policy, buffer, sizeof(cuComplex));
}

cusparseStatus_t CUSPARSEAPI cusparseZbsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation, int mb, int nnzb,
    const cuDoubleComplex *alpha, const cusparseMatDescr_t matrix_a,
    const cuDoubleComplex *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsv2Info_t info,
    const cuDoubleComplex *rhs, cuDoubleComplex *solution,
    cusparseSolvePolicy_t policy, void *buffer) {
    NVK_CUSPARSE_LOCK_SCOPE;
  return bsrsv2_solve_complex(handle, direction, operation, mb, nnzb, alpha,
      matrix_a, block_values, row_offsets, column_indices, block_dim, info,
      rhs, solution, policy, buffer, sizeof(cuDoubleComplex));
}

cusparseStatus_t CUSPARSEAPI cusparseXbsrsv2_zeroPivot(
    cusparseHandle_t handle, bsrsv2Info_t info, int *position) {
    NVK_CUSPARSE_LOCK_SCOPE;
  if (!info || !position)
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsv2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparsePointerMode_t pointer_mode;
  status = cusparseGetPointerMode(handle, &pointer_mode);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;

  pthread_mutex_lock(&bsrsv2_info_lock);
  bsrsv2Info_t *info_link = bsrsv2_info_link(info);
  if (!*info_link || !info->analyzed || info->context != context ||
      info->context_id != context_id) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return bsrsv2_from_driver(sync_result);
    }
  }
  CUresult driver_result = cuStreamSynchronize(info->last_stream);
  if (driver_result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return bsrsv2_from_driver(driver_result);
  }
  nvk_cusparse_bsrsv2_state device_state;
  driver_result = cuMemcpyDtoH_v2(&device_state,
      (CUdeviceptr)(uintptr_t)info->buffer, sizeof(device_state));
  if (driver_result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return bsrsv2_from_driver(driver_result);
  }
  int result_position = -1;
  if (device_state.structural_pivot >= 0)
    result_position = device_state.structural_pivot;
  if (device_state.numerical_pivot >= 0 &&
      (result_position < 0 ||
       device_state.numerical_pivot < result_position))
    result_position = device_state.numerical_pivot;
  if (pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
    size_t position_bytes = 0;
    if (!nvk_cusparse_device_span(position, 1, sizeof(*position),
                                  &position_bytes) ||
        nvk_cusparse_overlaps(position, position_bytes, info->buffer,
                              info->buffer_bytes)) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return CUSPARSE_STATUS_INVALID_VALUE;
    }
    driver_result = cuMemcpyHtoD_v2((CUdeviceptr)(uintptr_t)position,
                                    &result_position, sizeof(result_position));
    if (driver_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return bsrsv2_from_driver(driver_result);
    }
  } else if (pointer_mode == CUSPARSE_POINTER_MODE_HOST) {
    if (!bsrsv2_write_host_int(position, result_position)) {
      pthread_mutex_unlock(&bsrsv2_info_lock);
      return CUSPARSE_STATUS_INVALID_VALUE;
    }
  } else {
    pthread_mutex_unlock(&bsrsv2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  const bool invalid_matrix = device_state.error != 0;
  pthread_mutex_unlock(&bsrsv2_info_lock);
  if (invalid_matrix)
    return CUSPARSE_STATUS_INVALID_VALUE;
  return result_position < 0 ? CUSPARSE_STATUS_SUCCESS
                             : CUSPARSE_STATUS_ZERO_PIVOT;
}
