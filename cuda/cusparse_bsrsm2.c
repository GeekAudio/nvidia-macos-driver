#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cusparse_internal.h"
#include "kernels/cusparse/bsrsm2_abi.h"

#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct bsrsm2Info {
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
  int n;
  int nnzb;
  int block_dim;
  int scalar_width;
  int scalar_type;
  cusparseIndexBase_t base;
  cusparseDirection_t direction;
  cusparseOperation_t operation_a;
  cusparseOperation_t operation_x;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  cusparseSolvePolicy_t analysis_policy;
  struct bsrsm2Info *next;
};

typedef struct Bsrsm2KernelSet {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction analysis;
  CUfunction solve[4];
  struct Bsrsm2KernelSet *next;
} Bsrsm2KernelSet;

typedef struct {
  uint64_t block_value_count;
  uint64_t rhs_elements;
  size_t row_bytes;
  size_t column_bytes;
  size_t value_bytes;
  size_t rhs_bytes;
  size_t solution_bytes;
  size_t workspace_offset;
  size_t buffer_bytes;
} Bsrsm2Shape;

enum { BSRS2_F32, BSRS2_F64, BSRS2_C32, BSRS2_C64, BSRS2_TYPE_COUNT };

static bsrsm2Info_t bsrsm2_infos;
static Bsrsm2KernelSet *bsrsm2_kernel_sets;
static pthread_mutex_t bsrsm2_info_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t bsrsm2_kernel_lock = PTHREAD_MUTEX_INITIALIZER;

static cusparseStatus_t bsrsm2_from_driver(CUresult result) {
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

static bsrsm2Info_t *bsrsm2_info_link(bsrsm2Info_t candidate) {
  bsrsm2Info_t *link = &bsrsm2_infos;
  while (*link && *link != candidate)
    link = &(*link)->next;
  return link;
}

static bool bsrsm2_valid_direction(cusparseDirection_t direction) {
  return direction == CUSPARSE_DIRECTION_ROW ||
         direction == CUSPARSE_DIRECTION_COLUMN;
}

static bool bsrsm2_valid_operation_x(cusparseOperation_t operation) {
  return operation == CUSPARSE_OPERATION_NON_TRANSPOSE ||
         operation == CUSPARSE_OPERATION_TRANSPOSE;
}

static bool bsrsm2_valid_policy(cusparseSolvePolicy_t policy) {
  return policy == CUSPARSE_SOLVE_POLICY_NO_LEVEL ||
         policy == CUSPARSE_SOLVE_POLICY_USE_LEVEL;
}

static bool bsrsm2_align_size(size_t value, size_t alignment, size_t *out) {
  if (!out || !alignment || (alignment & (alignment - 1u)) != 0 ||
      value > SIZE_MAX - (alignment - 1u))
    return false;
  *out = (value + alignment - 1u) & ~(alignment - 1u);
  return true;
}

static bool bsrsm2_size_product(uint64_t left, uint64_t right, size_t *out) {
  if (!out || (right && left > SIZE_MAX / right))
    return false;
  *out = (size_t)(left * right);
  return true;
}

static cusparseStatus_t bsrsm2_context(cusparseHandle_t handle,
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
    return bsrsm2_from_driver(result);
  if (!*context_out)
    return CUSPARSE_STATUS_NOT_INITIALIZED;
  result = cuCtxGetId(*context_out, context_id_out);
  return bsrsm2_from_driver(result);
}

static cusparseStatus_t bsrsm2_descriptor(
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

static bool bsrsm2_matrix_span(int rows, int columns, int leading_dimension,
                              bool transposed, size_t width, size_t *bytes) {
  if (!bytes || rows <= 0 || columns <= 0 || leading_dimension <= 0)
    return false;
  const uint64_t major = transposed ? (uint64_t)(unsigned)rows
                                    : (uint64_t)(unsigned)columns;
  const uint64_t minor = transposed ? (uint64_t)(unsigned)columns
                                    : (uint64_t)(unsigned)rows;
  if ((uint64_t)(unsigned)leading_dimension < minor)
    return false;
  const uint64_t elements = (major - 1u) *
      (uint64_t)(unsigned)leading_dimension + minor;
  return bsrsm2_size_product(elements, width, bytes);
}

static cusparseStatus_t bsrsm2_shape(
    int mb, int n, int nnzb, int block_dim, int ldb, int ldx,
    size_t width, cusparseOperation_t operation_x, Bsrsm2Shape *shape) {
  if (!shape || mb <= 0 || n <= 0 || nnzb < 0 || block_dim <= 0 ||
      !width || (uint64_t)(unsigned)mb * (uint64_t)(unsigned)block_dim >
                    INT_MAX)
    return CUSPARSE_STATUS_INVALID_VALUE;
  memset(shape, 0, sizeof(*shape));
  const uint64_t block_area = (uint64_t)(unsigned)block_dim *
                              (uint64_t)(unsigned)block_dim;
  if ((uint64_t)(unsigned)nnzb > UINT64_MAX / block_area)
    return CUSPARSE_STATUS_INVALID_VALUE;
  shape->block_value_count = (uint64_t)(unsigned)nnzb * block_area;
  const uint64_t scalar_rows = (uint64_t)(unsigned)mb *
                               (uint64_t)(unsigned)block_dim;
  const bool transposed = operation_x != CUSPARSE_OPERATION_NON_TRANSPOSE;
  if (!bsrsm2_size_product((uint64_t)(unsigned)mb + 1u, sizeof(int),
                           &shape->row_bytes) ||
      !bsrsm2_size_product((uint64_t)(unsigned)nnzb, sizeof(int),
                           &shape->column_bytes) ||
      !bsrsm2_size_product(shape->block_value_count, width,
                           &shape->value_bytes) ||
      !bsrsm2_matrix_span((int)scalar_rows, n, ldb, transposed, width,
                          &shape->rhs_bytes) ||
      !bsrsm2_matrix_span((int)scalar_rows, n, ldx, transposed, width,
                          &shape->solution_bytes))
    return CUSPARSE_STATUS_INVALID_VALUE;

  size_t diagonal_bytes = 0, workspace_elements = 0, workspace_bytes = 0;
  if (!bsrsm2_size_product((uint64_t)(unsigned)mb, sizeof(int32_t),
                           &diagonal_bytes) ||
      diagonal_bytes > SIZE_MAX - NVK_CUSPARSE_BSRSM2_STATE_BYTES ||
      !bsrsm2_align_size(NVK_CUSPARSE_BSRSM2_STATE_BYTES + diagonal_bytes,
                         NVK_CUSPARSE_BSRSM2_BUFFER_ALIGNMENT,
                         &shape->workspace_offset) ||
      block_area > SIZE_MAX - (uint64_t)(unsigned)block_dim)
    return CUSPARSE_STATUS_INVALID_VALUE;
  workspace_elements = (size_t)(block_area + (uint64_t)(unsigned)block_dim);
  if (!bsrsm2_size_product(workspace_elements, width, &workspace_bytes) ||
      shape->workspace_offset > SIZE_MAX - workspace_bytes ||
      !bsrsm2_align_size(shape->workspace_offset + workspace_bytes,
                         NVK_CUSPARSE_BSRSM2_BUFFER_ALIGNMENT,
                         &shape->buffer_bytes) ||
      shape->buffer_bytes > INT_MAX)
    return CUSPARSE_STATUS_INVALID_VALUE;
  shape->rhs_elements = (uint64_t)scalar_rows * (uint64_t)(unsigned)n;
  return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrsm2_validate_matrix(
    const void *block_values, const int *row_offsets,
    const int *column_indices, int mb, int nnzb, int block_dim, size_t width,
    Bsrsm2Shape *shape) {
  if (!shape || !row_offsets || mb <= 0 || nnzb < 0 || block_dim <= 0 ||
      (uint64_t)(unsigned)mb * (uint64_t)(unsigned)block_dim > INT_MAX)
    return CUSPARSE_STATUS_INVALID_VALUE;
  const int scalar_rows = (int)((uint64_t)(unsigned)mb *
                                (uint64_t)(unsigned)block_dim);
  const cusparseStatus_t shape_status = bsrsm2_shape(
      mb, 1, nnzb, block_dim, scalar_rows, scalar_rows, width,
      CUSPARSE_OPERATION_NON_TRANSPOSE, shape);
  if (shape_status != CUSPARSE_STATUS_SUCCESS)
    return shape_status;
  size_t ignored = 0;
  if (!nvk_cusparse_device_span(row_offsets, (uint64_t)(unsigned)mb + 1u,
                                sizeof(int), &ignored) ||
      (nnzb &&
       (!column_indices || !block_values ||
        !nvk_cusparse_device_span(column_indices, (uint64_t)(unsigned)nnzb,
                                  sizeof(int), &ignored) ||
        !nvk_cusparse_device_span(block_values, shape->block_value_count,
                                  width, &ignored))))
    return CUSPARSE_STATUS_INVALID_VALUE;
  return CUSPARSE_STATUS_SUCCESS;
}

static bool bsrsm2_host_scalar(const void *pointer, int type,
                              double *real_out, double *imag_out) {
  uint8_t bytes[sizeof(cuDoubleComplex)] = {0};
  const size_t width = type == BSRS2_F32 ? sizeof(float) :
      type == BSRS2_F64 ? sizeof(double) :
      type == BSRS2_C32 ? sizeof(cuComplex) : sizeof(cuDoubleComplex);
  mach_vm_size_t copied = 0;
  if (!pointer || !real_out || !imag_out ||
      mach_vm_read_overwrite(mach_task_self(),
          (mach_vm_address_t)(uintptr_t)pointer, width,
          (mach_vm_address_t)(uintptr_t)bytes, &copied) != KERN_SUCCESS ||
      copied != width)
    return false;
  *imag_out = 0.0;
  switch (type) {
  case BSRS2_F32: {
    float value;
    memcpy(&value, bytes, sizeof(value));
    *real_out = value;
    return true;
  }
  case BSRS2_F64:
    memcpy(real_out, bytes, sizeof(double));
    return true;
  case BSRS2_C32: {
    cuComplex value;
    memcpy(&value, bytes, sizeof(value));
    *real_out = value.x;
    *imag_out = value.y;
    return true;
  }
  case BSRS2_C64: {
    cuDoubleComplex value;
    memcpy(&value, bytes, sizeof(value));
    *real_out = value.x;
    *imag_out = value.y;
    return true;
  }
  default:
    return false;
  }
}

static bool bsrsm2_write_host_int(int *pointer, int value) {
  return pointer && mach_vm_write(mach_task_self(),
      (mach_vm_address_t)(uintptr_t)pointer,
      (vm_offset_t)(uintptr_t)&value, sizeof(value)) == KERN_SUCCESS;
}

static cusparseStatus_t bsrsm2_get_kernels(Bsrsm2KernelSet **out) {
  if (!out)
    return CUSPARSE_STATUS_INVALID_VALUE;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  CUresult result = cuCtxGetCurrent(&context);
  if (result == CUDA_SUCCESS && context)
    result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return bsrsm2_from_driver(result);
  if (!context)
    return CUSPARSE_STATUS_NOT_INITIALIZED;

  pthread_mutex_lock(&bsrsm2_kernel_lock);
  Bsrsm2KernelSet **link = &bsrsm2_kernel_sets;
  while (*link) {
    Bsrsm2KernelSet *entry = *link;
    if (entry->context == context && entry->context_id == context_id) {
      *out = entry;
      pthread_mutex_unlock(&bsrsm2_kernel_lock);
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

  Bsrsm2KernelSet *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&bsrsm2_kernel_lock);
    return CUSPARSE_STATUS_ALLOC_FAILED;
  }
  char path[PATH_MAX];
  if (!nvk_cusparse_kernel_path(path, "NVK_CUSPARSE_BSRSM2_CUBIN",
                               "bsrsm2.sm_86.cubin")) {
    free(entry);
    pthread_mutex_unlock(&bsrsm2_kernel_lock);
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->analysis, entry->module,
                                 "nvk_cusparse_bsrsm2_analysis");
  static const char *const solve_names[BSRS2_TYPE_COUNT] = {
      "nvk_cusparse_bsrsm2_solve_f32", "nvk_cusparse_bsrsm2_solve_f64",
      "nvk_cusparse_bsrsm2_solve_c32", "nvk_cusparse_bsrsm2_solve_c64"};
  for (int i = 0; result == CUDA_SUCCESS && i < BSRS2_TYPE_COUNT; ++i)
    result = cuModuleGetFunction(&entry->solve[i], entry->module,
                                 solve_names[i]);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&bsrsm2_kernel_lock);
    return bsrsm2_from_driver(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->next = bsrsm2_kernel_sets;
  bsrsm2_kernel_sets = entry;
  *out = entry;
  pthread_mutex_unlock(&bsrsm2_kernel_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

static bool bsrsm2_info_matches(
    bsrsm2Info_t info, CUcontext context, unsigned long long context_id,
    cusparseDirection_t direction, cusparseOperation_t operation_a,
    cusparseOperation_t operation_x, int mb, int n, int nnzb, int block_dim,
    const void *block_values, const int *row_offsets,
    const int *column_indices, const void *buffer, size_t width,
    int scalar_type, cusparseIndexBase_t base, cusparseFillMode_t fill_mode,
    cusparseDiagType_t diag_type, cusparseSolvePolicy_t policy) {
  if (!info->analyzed || info->context != context ||
      info->context_id != context_id || info->direction != direction ||
      info->operation_a != operation_a || info->operation_x != operation_x ||
      info->mb != mb || info->n != n || info->nnzb != nnzb ||
      info->block_dim != block_dim || info->block_values != block_values ||
      info->row_offsets != row_offsets ||
      info->column_indices != column_indices || info->buffer != buffer ||
      info->scalar_width != (int)width || info->scalar_type != scalar_type ||
      info->base != base || info->fill_mode != fill_mode ||
      info->diag_type != diag_type)
    return false;
  return info->analysis_policy != CUSPARSE_SOLVE_POLICY_NO_LEVEL ||
         policy == CUSPARSE_SOLVE_POLICY_NO_LEVEL;
}

static nvk_cusparse_bsrsm2_params bsrsm2_parameters(
    const void *block_values, const int *row_offsets,
    const int *column_indices, const void *rhs, void *solution,
    const void *alpha_device, void *buffer, int mb, int n, int nnzb,
    int block_dim, cusparseIndexBase_t base, cusparseDirection_t direction,
    cusparseFillMode_t fill_mode, cusparseDiagType_t diag_type,
    cusparseOperation_t operation_x, bool alpha_is_device, int scalar_width,
    int ldb, int ldx, double alpha_real, double alpha_imag,
    size_t workspace_offset) {
  nvk_cusparse_bsrsm2_params params = {0};
  params.block_values = (uintptr_t)block_values;
  params.row_offsets = (uintptr_t)row_offsets;
  params.column_indices = (uintptr_t)column_indices;
  params.rhs = (uintptr_t)rhs;
  params.solution = (uintptr_t)solution;
  params.alpha_device = (uintptr_t)alpha_device;
  params.buffer = (uintptr_t)buffer;
  params.mb = (uint32_t)mb;
  params.n = (uint32_t)n;
  params.nnzb = (uint32_t)nnzb;
  params.block_dim = (uint32_t)block_dim;
  params.index_base = (uint32_t)base;
  params.direction = (uint32_t)direction;
  params.fill_mode = (uint32_t)fill_mode;
  params.diag_type = (uint32_t)diag_type;
  params.trans_x = (uint32_t)operation_x;
  params.alpha_is_device = alpha_is_device ? 1u : 0u;
  params.diag_index_offset = NVK_CUSPARSE_BSRSM2_STATE_BYTES;
  params.workspace_offset = (uint32_t)workspace_offset;
  params.scalar_width = (uint32_t)scalar_width;
  params.ldb = (uint32_t)ldb;
  params.ldx = (uint32_t)ldx;
  params.alpha_host_real = alpha_real;
  params.alpha_host_imag = alpha_imag;
  return params;
}

cusparseStatus_t CUSPARSEAPI cusparseCreateBsrsm2Info(bsrsm2Info_t *info) {
    NVK_CUSPARSE_LOCK_SCOPE;
  if (!info)
    return CUSPARSE_STATUS_INVALID_VALUE;
  *info = NULL;
  bsrsm2Info_t created = calloc(1, sizeof(*created));
  if (!created)
    return CUSPARSE_STATUS_ALLOC_FAILED;
  pthread_mutex_lock(&bsrsm2_info_lock);
  created->next = bsrsm2_infos;
  bsrsm2_infos = created;
  pthread_mutex_unlock(&bsrsm2_info_lock);
  *info = created;
  return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t CUSPARSEAPI cusparseDestroyBsrsm2Info(bsrsm2Info_t info) {
    NVK_CUSPARSE_LOCK_SCOPE;
  if (!info)
    return CUSPARSE_STATUS_INVALID_VALUE;
  pthread_mutex_lock(&bsrsm2_info_lock);
  bsrsm2Info_t *link = bsrsm2_info_link(info);
  if (!*link) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  *link = info->next;
  pthread_mutex_unlock(&bsrsm2_info_lock);
  free(info);
  return CUSPARSE_STATUS_SUCCESS;
}

static cusparseStatus_t bsrsm2_buffer_size(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_x,
    int mb, int n, int nnzb, const cusparseMatDescr_t matrix_a,
    const void *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsm2Info_t info,
    size_t width, int scalar_type, int *buffer_size_in_bytes) {
  if (!buffer_size_in_bytes || !info ||
      !bsrsm2_valid_direction(direction) ||
      operation_a != CUSPARSE_OPERATION_NON_TRANSPOSE ||
      !bsrsm2_valid_operation_x(operation_x))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsm2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  (void)stream;
  Bsrsm2Shape shape;
  status = bsrsm2_validate_matrix(block_values, row_offsets, column_indices,
      mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  size_t rhs_bytes = 0, solution_bytes = 0;
  if (!bsrsm2_matrix_span(mb * block_dim, n,
          operation_x == CUSPARSE_OPERATION_NON_TRANSPOSE ? mb * block_dim : n,
          operation_x != CUSPARSE_OPERATION_NON_TRANSPOSE, width, &rhs_bytes) ||
      !bsrsm2_matrix_span(mb * block_dim, n,
          operation_x == CUSPARSE_OPERATION_NON_TRANSPOSE ? mb * block_dim : n,
          operation_x != CUSPARSE_OPERATION_NON_TRANSPOSE, width,
          &solution_bytes))
    return CUSPARSE_STATUS_INVALID_VALUE;
  (void)rhs_bytes;
  (void)solution_bytes;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsm2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base)
    return CUSPARSE_STATUS_INVALID_VALUE;
  pthread_mutex_lock(&bsrsm2_info_lock);
  bsrsm2Info_t *link = bsrsm2_info_link(info);
  if (!*link || (info->analyzed &&
      (info->context != context || info->context_id != context_id))) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  pthread_mutex_unlock(&bsrsm2_info_lock);
  *buffer_size_in_bytes = (int)shape.buffer_bytes;
  (void)scalar_type;
  return CUSPARSE_STATUS_SUCCESS;
}

#define BSRSM2_BUFFER_WRAPPER(PREFIX, TYPE, WIDTH, KIND) \
cusparseStatus_t CUSPARSEAPI cusparse##PREFIX##bsrsm2_bufferSize( \
    cusparseHandle_t handle, cusparseDirection_t direction, \
    cusparseOperation_t operation_a, cusparseOperation_t operation_x, \
    int mb, int n, int nnzb, const cusparseMatDescr_t matrix_a, \
    TYPE *block_values, const int *row_offsets, const int *column_indices, \
    int block_dim, bsrsm2Info_t info, int *buffer_size_in_bytes) { \
    NVK_CUSPARSE_LOCK_SCOPE; \
  return bsrsm2_buffer_size(handle, direction, operation_a, operation_x, \
      mb, n, nnzb, matrix_a, block_values, row_offsets, column_indices, \
      block_dim, info, WIDTH, KIND, buffer_size_in_bytes); \
}

BSRSM2_BUFFER_WRAPPER(S, float, sizeof(float), BSRS2_F32)
BSRSM2_BUFFER_WRAPPER(D, double, sizeof(double), BSRS2_F64)
BSRSM2_BUFFER_WRAPPER(C, cuComplex, sizeof(cuComplex), BSRS2_C32)
BSRSM2_BUFFER_WRAPPER(Z, cuDoubleComplex, sizeof(cuDoubleComplex), BSRS2_C64)

#undef BSRSM2_BUFFER_WRAPPER

static cusparseStatus_t bsrsm2_analysis(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_x,
    int mb, int n, int nnzb, const cusparseMatDescr_t matrix_a,
    const void *block_values, const int *row_offsets,
    const int *column_indices, int block_dim, bsrsm2Info_t info,
    cusparseSolvePolicy_t policy, void *buffer, size_t width,
    int scalar_type) {
  if (!info || mb <= 0 || n <= 0 || nnzb < 0 || block_dim <= 0 ||
      !bsrsm2_valid_direction(direction) ||
      operation_a != CUSPARSE_OPERATION_NON_TRANSPOSE ||
      !bsrsm2_valid_operation_x(operation_x) ||
      !bsrsm2_valid_policy(policy))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsm2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  Bsrsm2Shape shape;
  status = bsrsm2_validate_matrix(block_values, row_offsets, column_indices,
      mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsm2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base ||
      !buffer || ((uintptr_t)buffer %
          NVK_CUSPARSE_BSRSM2_BUFFER_ALIGNMENT) != 0)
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

  pthread_mutex_lock(&bsrsm2_info_lock);
  bsrsm2Info_t *info_link = bsrsm2_info_link(info);
  if (!*info_link || (info->analyzed &&
      (info->context != context || info->context_id != context_id))) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->analyzed && info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsm2_info_lock);
      return bsrsm2_from_driver(sync_result);
    }
  }
  info->analyzed = false;
  Bsrsm2KernelSet *kernels = NULL;
  status = bsrsm2_get_kernels(&kernels);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return status;
  }
  nvk_cusparse_bsrsm2_params params = bsrsm2_parameters(
      block_values, row_offsets, column_indices, NULL, NULL, NULL, buffer,
      mb, n, nnzb, block_dim, base, direction, fill_mode, diag_type,
      operation_x, false, (int)width, 0, 0, 0.0, 0.0,
      shape.workspace_offset);
  void *kernel_params[] = {&params};
  const CUresult launch = cuLaunchKernel(kernels->analysis, 1, 1, 1,
      1, 1, 1, 0, (CUstream)stream, kernel_params, NULL);
  if (launch != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return bsrsm2_from_driver(launch);
  }
  info->analyzed = true;
  info->context = context;
  info->context_id = context_id;
  info->last_stream = (CUstream)stream;
  info->block_values = block_values;
  info->row_offsets = row_offsets;
  info->column_indices = column_indices;
  info->buffer = buffer;
  info->buffer_bytes = shape.buffer_bytes;
  info->mb = mb;
  info->n = n;
  info->nnzb = nnzb;
  info->block_dim = block_dim;
  info->scalar_width = (int)width;
  info->scalar_type = scalar_type;
  info->base = base;
  info->direction = direction;
  info->operation_a = operation_a;
  info->operation_x = operation_x;
  info->fill_mode = fill_mode;
  info->diag_type = diag_type;
  info->analysis_policy = policy;
  pthread_mutex_unlock(&bsrsm2_info_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

#define BSRSM2_ANALYSIS_WRAPPER(PREFIX, TYPE, WIDTH, KIND) \
cusparseStatus_t CUSPARSEAPI cusparse##PREFIX##bsrsm2_analysis( \
    cusparseHandle_t handle, cusparseDirection_t direction, \
    cusparseOperation_t operation_a, cusparseOperation_t operation_x, \
    int mb, int n, int nnzb, const cusparseMatDescr_t matrix_a, \
    const TYPE *block_values, const int *row_offsets, \
    const int *column_indices, int block_dim, bsrsm2Info_t info, \
    cusparseSolvePolicy_t policy, void *buffer) { \
    NVK_CUSPARSE_LOCK_SCOPE; \
  return bsrsm2_analysis(handle, direction, operation_a, operation_x, \
      mb, n, nnzb, matrix_a, block_values, row_offsets, column_indices, \
      block_dim, info, policy, buffer, WIDTH, KIND); \
}

BSRSM2_ANALYSIS_WRAPPER(S, float, sizeof(float), BSRS2_F32)
BSRSM2_ANALYSIS_WRAPPER(D, double, sizeof(double), BSRS2_F64)
BSRSM2_ANALYSIS_WRAPPER(C, cuComplex, sizeof(cuComplex), BSRS2_C32)
BSRSM2_ANALYSIS_WRAPPER(Z, cuDoubleComplex, sizeof(cuDoubleComplex), BSRS2_C64)

#undef BSRSM2_ANALYSIS_WRAPPER

static cusparseStatus_t bsrsm2_solve(
    cusparseHandle_t handle, cusparseDirection_t direction,
    cusparseOperation_t operation_a, cusparseOperation_t operation_x,
    int mb, int n, int nnzb, const void *alpha,
    const cusparseMatDescr_t matrix_a, const void *block_values,
    const int *row_offsets, const int *column_indices, int block_dim,
    bsrsm2Info_t info, const void *rhs, int ldb, void *solution, int ldx,
    cusparseSolvePolicy_t policy, void *buffer, size_t width,
    int scalar_type) {
  if (!alpha || !info || !rhs || !solution ||
      !bsrsm2_valid_direction(direction) ||
      operation_a != CUSPARSE_OPERATION_NON_TRANSPOSE ||
      !bsrsm2_valid_operation_x(operation_x) ||
      !bsrsm2_valid_policy(policy))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsm2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  Bsrsm2Shape shape;
  status = bsrsm2_shape(mb, n, nnzb, block_dim, ldb, ldx, width,
                        operation_x, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  status = bsrsm2_validate_matrix(block_values, row_offsets, column_indices,
      mb, nnzb, block_dim, width, &shape);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  /* Recompute solve spans after matrix validation populates the shape. */
  if (!bsrsm2_matrix_span(mb * block_dim, n, ldb,
          operation_x != CUSPARSE_OPERATION_NON_TRANSPOSE, width,
          &shape.rhs_bytes) ||
      !bsrsm2_matrix_span(mb * block_dim, n, ldx,
          operation_x != CUSPARSE_OPERATION_NON_TRANSPOSE, width,
          &shape.solution_bytes))
    return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseIndexBase_t base;
  cusparseFillMode_t fill_mode;
  cusparseDiagType_t diag_type;
  status = bsrsm2_descriptor(matrix_a, &base, &fill_mode, &diag_type);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if ((uint64_t)(unsigned)nnzb > (uint64_t)INT_MAX - (uint64_t)base ||
      !buffer || ((uintptr_t)buffer %
          NVK_CUSPARSE_BSRSM2_BUFFER_ALIGNMENT) != 0)
    return CUSPARSE_STATUS_INVALID_VALUE;
  cusparsePointerMode_t pointer_mode;
  status = cusparseGetPointerMode(handle, &pointer_mode);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  if (pointer_mode != CUSPARSE_POINTER_MODE_HOST &&
      pointer_mode != CUSPARSE_POINTER_MODE_DEVICE)
    return CUSPARSE_STATUS_INVALID_VALUE;
  size_t alpha_real_device_bytes = 0;
  if (pointer_mode == CUSPARSE_POINTER_MODE_DEVICE &&
      !nvk_cusparse_device_span(alpha, 1, width,
                                &alpha_real_device_bytes))
    return CUSPARSE_STATUS_INVALID_VALUE;
  double alpha_real = 0.0, alpha_imag = 0.0;
  if (pointer_mode == CUSPARSE_POINTER_MODE_HOST &&
      !bsrsm2_host_scalar(alpha, scalar_type, &alpha_real, &alpha_imag))
    return CUSPARSE_STATUS_INVALID_VALUE;
  size_t buffer_span = 0, rhs_span = 0, solution_span = 0;
  if (!nvk_cusparse_device_span(buffer, shape.buffer_bytes, 1, &buffer_span) ||
      !nvk_cusparse_device_span(rhs, shape.rhs_bytes / width, width,
                                &rhs_span) ||
      !nvk_cusparse_device_span(solution, shape.solution_bytes / width,
                                width, &solution_span) ||
      nvk_cusparse_overlaps(buffer, buffer_span, row_offsets,
                            shape.row_bytes) ||
      (nnzb && (nvk_cusparse_overlaps(buffer, buffer_span, column_indices,
                                      shape.column_bytes) ||
                nvk_cusparse_overlaps(buffer, buffer_span, block_values,
                                      shape.value_bytes))) ||
      nvk_cusparse_overlaps(buffer, buffer_span, rhs, rhs_span) ||
      nvk_cusparse_overlaps(buffer, buffer_span, solution, solution_span) ||
      nvk_cusparse_overlaps(rhs, rhs_span, row_offsets,
                            shape.row_bytes) ||
      nvk_cusparse_overlaps(solution, solution_span, row_offsets,
                            shape.row_bytes) ||
      (nnzb && (nvk_cusparse_overlaps(rhs, rhs_span, column_indices,
                                      shape.column_bytes) ||
                nvk_cusparse_overlaps(solution, solution_span,
                                      column_indices, shape.column_bytes) ||
                nvk_cusparse_overlaps(rhs, rhs_span, block_values,
                                      shape.value_bytes) ||
                nvk_cusparse_overlaps(solution, solution_span, block_values,
                                      shape.value_bytes))) ||
      (pointer_mode == CUSPARSE_POINTER_MODE_DEVICE &&
       (nvk_cusparse_overlaps(buffer, buffer_span, alpha,
                              alpha_real_device_bytes) ||
        nvk_cusparse_overlaps(rhs, rhs_span, alpha,
                              alpha_real_device_bytes) ||
        nvk_cusparse_overlaps(solution, solution_span, alpha,
                              alpha_real_device_bytes))) ||
      (rhs != solution &&
       nvk_cusparse_overlaps(rhs, rhs_span, solution, solution_span)) ||
      (rhs == solution && ldb != ldx))
    return CUSPARSE_STATUS_INVALID_VALUE;

  pthread_mutex_lock(&bsrsm2_info_lock);
  bsrsm2Info_t *info_link = bsrsm2_info_link(info);
  if (!*info_link || !bsrsm2_info_matches(info, context, context_id,
      direction, operation_a, operation_x, mb, n, nnzb, block_dim,
      block_values, row_offsets, column_indices, buffer, width, scalar_type,
      base, fill_mode, diag_type, policy) ||
      info->buffer_bytes < shape.buffer_bytes) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsm2_info_lock);
      return bsrsm2_from_driver(sync_result);
    }
  }
  Bsrsm2KernelSet *kernels = NULL;
  status = bsrsm2_get_kernels(&kernels);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return status;
  }
  nvk_cusparse_bsrsm2_params params = bsrsm2_parameters(
      block_values, row_offsets, column_indices, rhs, solution, alpha,
      buffer, mb, n, nnzb, block_dim, base, direction, fill_mode, diag_type,
      operation_x, pointer_mode == CUSPARSE_POINTER_MODE_DEVICE,
      (int)width, ldb, ldx, alpha_real, alpha_imag, shape.workspace_offset);
  void *kernel_params[] = {&params};
  const CUresult launch = cuLaunchKernel(kernels->solve[scalar_type],
      1, 1, 1, 1, 1, 1, 0, (CUstream)stream, kernel_params, NULL);
  if (launch != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return bsrsm2_from_driver(launch);
  }
  info->last_stream = (CUstream)stream;
  pthread_mutex_unlock(&bsrsm2_info_lock);
  return CUSPARSE_STATUS_SUCCESS;
}

#define BSRSM2_SOLVE_WRAPPER(PREFIX, TYPE, WIDTH, KIND) \
cusparseStatus_t CUSPARSEAPI cusparse##PREFIX##bsrsm2_solve( \
    cusparseHandle_t handle, cusparseDirection_t direction, \
    cusparseOperation_t operation_a, cusparseOperation_t operation_x, \
    int mb, int n, int nnzb, const TYPE *alpha, \
    const cusparseMatDescr_t matrix_a, const TYPE *block_values, \
    const int *row_offsets, const int *column_indices, int block_dim, \
    bsrsm2Info_t info, const TYPE *rhs, int ldb, TYPE *solution, int ldx, \
    cusparseSolvePolicy_t policy, void *buffer) { \
    NVK_CUSPARSE_LOCK_SCOPE; \
  return bsrsm2_solve(handle, direction, operation_a, operation_x, \
      mb, n, nnzb, alpha, matrix_a, block_values, row_offsets, \
      column_indices, block_dim, info, rhs, ldb, solution, ldx, policy, \
      buffer, WIDTH, KIND); \
}

BSRSM2_SOLVE_WRAPPER(S, float, sizeof(float), BSRS2_F32)
BSRSM2_SOLVE_WRAPPER(D, double, sizeof(double), BSRS2_F64)
BSRSM2_SOLVE_WRAPPER(C, cuComplex, sizeof(cuComplex), BSRS2_C32)
BSRSM2_SOLVE_WRAPPER(Z, cuDoubleComplex, sizeof(cuDoubleComplex), BSRS2_C64)

#undef BSRSM2_SOLVE_WRAPPER

cusparseStatus_t CUSPARSEAPI cusparseXbsrsm2_zeroPivot(
    cusparseHandle_t handle, bsrsm2Info_t info, int *position) {
    NVK_CUSPARSE_LOCK_SCOPE;
  if (!info || !position)
    return CUSPARSE_STATUS_INVALID_VALUE;
  cudaStream_t stream = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  cusparseStatus_t status =
      bsrsm2_context(handle, &stream, &context, &context_id);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;
  cusparsePointerMode_t pointer_mode;
  status = cusparseGetPointerMode(handle, &pointer_mode);
  if (status != CUSPARSE_STATUS_SUCCESS)
    return status;

  pthread_mutex_lock(&bsrsm2_info_lock);
  bsrsm2Info_t *info_link = bsrsm2_info_link(info);
  if (!*info_link || !info->analyzed || info->context != context ||
      info->context_id != context_id) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  if (info->last_stream != (CUstream)stream) {
    const CUresult sync_result = cuStreamSynchronize(info->last_stream);
    if (sync_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsm2_info_lock);
      return bsrsm2_from_driver(sync_result);
    }
  }
  CUresult driver_result = cuStreamSynchronize(info->last_stream);
  if (driver_result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return bsrsm2_from_driver(driver_result);
  }
  nvk_cusparse_bsrsm2_state device_state;
  driver_result = cuMemcpyDtoH_v2(&device_state,
      (CUdeviceptr)(uintptr_t)info->buffer, sizeof(device_state));
  if (driver_result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return bsrsm2_from_driver(driver_result);
  }
  if (device_state.error) {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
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
      pthread_mutex_unlock(&bsrsm2_info_lock);
      return CUSPARSE_STATUS_INVALID_VALUE;
    }
    driver_result = cuMemcpyHtoD_v2((CUdeviceptr)(uintptr_t)position,
                                    &result_position, sizeof(result_position));
    if (driver_result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&bsrsm2_info_lock);
      return bsrsm2_from_driver(driver_result);
    }
  } else if (pointer_mode == CUSPARSE_POINTER_MODE_HOST) {
    if (!bsrsm2_write_host_int(position, result_position)) {
      pthread_mutex_unlock(&bsrsm2_info_lock);
      return CUSPARSE_STATUS_INVALID_VALUE;
    }
  } else {
    pthread_mutex_unlock(&bsrsm2_info_lock);
    return CUSPARSE_STATUS_INVALID_VALUE;
  }
  pthread_mutex_unlock(&bsrsm2_info_lock);
  return result_position < 0 ? CUSPARSE_STATUS_SUCCESS
                             : CUSPARSE_STATUS_ZERO_PIVOT;
}
