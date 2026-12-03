#define _DARWIN_C_SOURCE 1

#include "cublaslt_internal.h"
#include "include/cuda_runtime_api.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct LtLayoutState {
  cublasLtMatrixLayout_t object;
  cudaDataType type;
  uint64_t rows;
  uint64_t cols;
  int64_t ld;
  cublasLtOrder_t order;
  int32_t batch_count;
  int64_t batch_stride;
  struct LtLayoutState *next;
};

struct LtMatmulDescState {
  cublasLtMatmulDesc_t object;
  cublasComputeType_t compute_type;
  cudaDataType scale_type;
  cublasLtPointerMode_t pointer_mode;
  cublasOperation_t transa;
  cublasOperation_t transb;
  cublasOperation_t transc;
  cublasFillMode_t fill_mode;
  cublasLtEpilogue_t epilogue;
  const void *bias_pointer;
  int64_t bias_batch_stride;
  int32_t bias_data_type;
  struct LtMatmulDescState *next;
};

struct LtPreferenceState {
  cublasLtMatmulPreference_t object;
  uint32_t search_mode;
  uint64_t max_workspace_bytes;
  uint32_t reduction_scheme_mask;
  uint32_t min_alignment_a_bytes;
  uint32_t min_alignment_b_bytes;
  uint32_t min_alignment_c_bytes;
  uint32_t min_alignment_d_bytes;
  float max_waves_count;
  uint64_t impl_mask;
  struct LtPreferenceState *next;
};

static struct cublasLtContext *g_handles;
static struct LtLayoutState *g_layouts;
static struct LtMatmulDescState *g_matmul_descs;
static struct LtPreferenceState *g_preferences;
static pthread_mutex_t g_registry_mutex;
static pthread_cond_t g_registry_idle = PTHREAD_COND_INITIALIZER;
static pthread_once_t g_registry_once = PTHREAD_ONCE_INIT;
static int g_registry_init_error;

static void initialize_registry_mutex(void) {
  pthread_mutexattr_t attributes;
  int error = pthread_mutexattr_init(&attributes);
  if (error != 0) {
    g_registry_init_error = error;
    return;
  }
  error = pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE);
  if (error == 0)
    error = pthread_mutex_init(&g_registry_mutex, &attributes);
  pthread_mutexattr_destroy(&attributes);
  g_registry_init_error = error;
}

int nvk_cublaslt_registry_lock(void) {
  int error = pthread_once(&g_registry_once, initialize_registry_mutex);
  if (error != 0)
    return error;
  if (g_registry_init_error != 0)
    return g_registry_init_error;
  return pthread_mutex_lock(&g_registry_mutex);
}

void nvk_cublaslt_registry_unlock(void) {
  (void)pthread_mutex_unlock(&g_registry_mutex);
}

int nvk_cublaslt_registry_wait_idle(struct cublasLtContext *state) {
  if (!state)
    return EINVAL;
  while (state->active_calls != 0) {
    int error = pthread_cond_wait(&g_registry_idle, &g_registry_mutex);
    if (error != 0)
      return error;
  }
  return 0;
}

cublasStatus_t nvk_cublaslt_require_initialized(void) {
  CUresult result = cuInit(0);
  if (result == CUDA_SUCCESS)
    return CUBLAS_STATUS_SUCCESS;
  return result == CUDA_ERROR_NOT_SUPPORTED ? CUBLAS_STATUS_NOT_SUPPORTED
                                            : CUBLAS_STATUS_NOT_INITIALIZED;
}

void nvk_cublaslt_release_handle(struct cublasLtContext *state) {
  if (!state || nvk_cublaslt_registry_lock() != 0)
    return;
  if (state->active_calls > 0) {
    --state->active_calls;
    if (state->active_calls == 0)
      (void)pthread_cond_broadcast(&g_registry_idle);
  }
  nvk_cublaslt_registry_unlock();
}

static cublasStatus_t map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CUBLAS_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUBLAS_STATUS_ALLOC_FAILED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUBLAS_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_CONTEXT:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_DEINITIALIZED:
    return CUBLAS_STATUS_NOT_INITIALIZED;
  default:
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

static struct cublasLtContext *find_handle(cublasLtHandle_t candidate) {
  for (struct cublasLtContext *handle = g_handles; handle;
       handle = handle->next) {
    if (handle == candidate && handle->magic == NVK_CUBLASLT_HANDLE_MAGIC)
      return handle;
  }
  return NULL;
}

cublasStatus_t nvk_cublaslt_validate_handle(
    cublasLtHandle_t candidate, CUcontext current_context,
    struct cublasLtContext **state) {
  if (state)
    *state = NULL;
  struct cublasLtContext *handle = find_handle(candidate);
  if (!handle || handle->destroying || !current_context ||
      current_context != handle->context)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  if (state)
    *state = handle;
  return CUBLAS_STATUS_SUCCESS;
}

static struct LtLayoutState *find_layout(cublasLtMatrixLayout_t candidate) {
  for (struct LtLayoutState *layout = g_layouts; layout;
       layout = layout->next) {
    if (layout->object == candidate)
      return layout;
  }
  return NULL;
}

static struct LtMatmulDescState *
find_matmul_desc(cublasLtMatmulDesc_t candidate) {
  for (struct LtMatmulDescState *desc = g_matmul_descs; desc;
       desc = desc->next) {
    if (desc->object == candidate)
      return desc;
  }
  return NULL;
}

static struct LtPreferenceState *
find_preference(cublasLtMatmulPreference_t candidate) {
  for (struct LtPreferenceState *pref = g_preferences; pref;
       pref = pref->next) {
    if (pref->object == candidate)
      return pref;
  }
  return NULL;
}

static bool known_data_type(cudaDataType type) {
  switch (type) {
  case CUDA_R_32F:
  case CUDA_C_32F:
  case CUDA_R_64F:
  case CUDA_C_64F:
  case CUDA_R_16F:
  case CUDA_C_16F:
  case CUDA_R_8I:
  case CUDA_C_8I:
  case CUDA_R_8U:
  case CUDA_C_8U:
  case CUDA_R_32I:
  case CUDA_C_32I:
  case CUDA_R_32U:
  case CUDA_C_32U:
  case CUDA_R_16BF:
  case CUDA_C_16BF:
  case CUDA_R_8F_E4M3:
  case CUDA_R_8F_E5M2:
  case CUDA_R_8F_UE8M0:
  case CUDA_R_6F_E2M3:
  case CUDA_R_6F_E3M2:
  case CUDA_R_4F_E2M1:
  case CUDA_R_4I:
  case CUDA_C_4I:
  case CUDA_R_4U:
  case CUDA_C_4U:
  case CUDA_R_16I:
  case CUDA_C_16I:
  case CUDA_R_16U:
  case CUDA_C_16U:
  case CUDA_R_64I:
  case CUDA_C_64I:
  case CUDA_R_64U:
  case CUDA_C_64U:
    return true;
  default:
    return false;
  }
}

static bool known_compute_type(cublasComputeType_t type) {
  switch (type) {
  case CUBLAS_COMPUTE_16F:
  case CUBLAS_COMPUTE_16F_PEDANTIC:
  case CUBLAS_COMPUTE_32F:
  case CUBLAS_COMPUTE_32F_PEDANTIC:
  case CUBLAS_COMPUTE_64F:
  case CUBLAS_COMPUTE_64F_PEDANTIC:
  case CUBLAS_COMPUTE_32I:
  case CUBLAS_COMPUTE_32I_PEDANTIC:
  case CUBLAS_COMPUTE_32F_FAST_16F:
  case CUBLAS_COMPUTE_32F_FAST_16BF:
  case CUBLAS_COMPUTE_32F_FAST_TF32:
  case CUBLAS_COMPUTE_32F_EMULATED_16BFX9:
    return true;
  default:
    return false;
  }
}

static bool valid_layout_metadata(uint64_t rows, uint64_t cols, int64_t ld) {
  return rows != 0 && cols != 0 && ld >= 0;
}

static cublasStatus_t get_output(const void *value, size_t value_size,
                                 void *buf, size_t size, size_t *size_written) {
  if (size == 0) {
    if (!size_written)
      return CUBLAS_STATUS_INVALID_VALUE;
    *size_written = value_size;
    return CUBLAS_STATUS_SUCCESS;
  }
  if (!buf || size != value_size)
    return CUBLAS_STATUS_INVALID_VALUE;
  memcpy(buf, value, value_size);
  if (size_written)
    *size_written = value_size;
  return CUBLAS_STATUS_SUCCESS;
}

static bool layout_attr_size(cublasLtMatrixLayoutAttribute_t attr,
                             size_t *size_out) {
  switch (attr) {
  case CUBLASLT_MATRIX_LAYOUT_TYPE:
  case CUBLASLT_MATRIX_LAYOUT_BATCH_MODE:
    *size_out = sizeof(uint32_t);
    return true;
  case CUBLASLT_MATRIX_LAYOUT_ORDER:
  case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
    *size_out = sizeof(int32_t);
    return true;
  case CUBLASLT_MATRIX_LAYOUT_ROWS:
  case CUBLASLT_MATRIX_LAYOUT_COLS:
    *size_out = sizeof(uint64_t);
    return true;
  case CUBLASLT_MATRIX_LAYOUT_LD:
  case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
  case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET:
    *size_out = sizeof(int64_t);
    return true;
  default:
    return false;
  }
}

static bool matmul_desc_attr_size(cublasLtMatmulDescAttributes_t attr,
                                  size_t *size_out) {
  switch (attr) {
  case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE:
  case CUBLASLT_MATMUL_DESC_SCALE_TYPE:
  case CUBLASLT_MATMUL_DESC_POINTER_MODE:
  case CUBLASLT_MATMUL_DESC_TRANSA:
  case CUBLASLT_MATMUL_DESC_TRANSB:
  case CUBLASLT_MATMUL_DESC_TRANSC:
  case CUBLASLT_MATMUL_DESC_FILL_MODE:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE:
  case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:
  case CUBLASLT_MATMUL_DESC_ATOMIC_SYNC_NUM_CHUNKS_D_ROWS:
  case CUBLASLT_MATMUL_DESC_ATOMIC_SYNC_NUM_CHUNKS_D_COLS:
  case CUBLASLT_MATMUL_DESC_A_SCALE_MODE:
  case CUBLASLT_MATMUL_DESC_B_SCALE_MODE:
  case CUBLASLT_MATMUL_DESC_C_SCALE_MODE:
  case CUBLASLT_MATMUL_DESC_D_SCALE_MODE:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_MODE:
  case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE:
  case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET:
    *size_out = sizeof(int32_t);
    return true;
  case CUBLASLT_MATMUL_DESC_EPILOGUE:
    *size_out = sizeof(uint32_t);
    return true;
  case CUBLASLT_MATMUL_DESC_FAST_ACCUM:
    *size_out = sizeof(int8_t);
    return true;
  case CUBLASLT_MATMUL_DESC_BIAS_POINTER:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER:
  case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER:
  case CUBLASLT_MATMUL_DESC_ATOMIC_SYNC_IN_COUNTERS_POINTER:
  case CUBLASLT_MATMUL_DESC_ATOMIC_SYNC_OUT_COUNTERS_POINTER:
  case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER:
    *size_out = sizeof(void *);
    return true;
  case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD:
  case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE:
  case CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE:
    *size_out = sizeof(int64_t);
    return true;
  default:
    return false;
  }
}

static bool preference_attr_size(cublasLtMatmulPreferenceAttributes_t attr,
                                 size_t *size_out) {
  switch (attr) {
  case CUBLASLT_MATMUL_PREF_SEARCH_MODE:
  case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES:
    *size_out = sizeof(uint32_t);
    return true;
  case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
  case CUBLASLT_MATMUL_PREF_IMPL_MASK:
    *size_out = sizeof(uint64_t);
    return true;
  case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT:
    *size_out = sizeof(float);
    return true;
  default:
    return false;
  }
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtCreate(cublasLtHandle_t *light_handle_out) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  if (!light_handle_out)
    return CUBLAS_STATUS_INVALID_VALUE;
  *light_handle_out = NULL;

  /* Match the runtime's primary-context initialization without creating a
   * classic cuBLAS handle or loading the classic GEMM module. */
  if (cudaFree(NULL) != cudaSuccess)
    return CUBLAS_STATUS_NOT_INITIALIZED;

  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result == CUDA_ERROR_NOT_SUPPORTED)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS || !current)
    return CUBLAS_STATUS_NOT_INITIALIZED;

  struct cublasLtContext *handle = calloc(1, sizeof(*handle));
  if (!handle)
    return CUBLAS_STATUS_ALLOC_FAILED;
  if (pthread_mutex_init(&handle->kernel_mutex, NULL) != 0) {
    free(handle);
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  handle->magic = NVK_CUBLASLT_HANDLE_MAGIC;
  handle->context = current;
  if (nvk_cublaslt_registry_lock() != 0) {
    pthread_mutex_destroy(&handle->kernel_mutex);
    free(handle);
    return CUBLAS_STATUS_INTERNAL_ERROR;
  }
  handle->next = g_handles;
  g_handles = handle;
  *light_handle_out = handle;
  nvk_cublaslt_registry_unlock();
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtDestroy(cublasLtHandle_t candidate) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  CUcontext current = NULL;
  CUresult driver_result = cuCtxGetCurrent(&current);
  if (driver_result == CUDA_ERROR_NOT_SUPPORTED)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (driver_result != CUDA_SUCCESS || !current)
    return CUBLAS_STATUS_NOT_INITIALIZED;

  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct cublasLtContext *handle = NULL;
  status = nvk_cublaslt_validate_handle(candidate, current, &handle);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  if (handle->destroying)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  handle->destroying = true;
  if (nvk_cublaslt_registry_wait_idle(handle) != 0) {
    handle->destroying = false;
    return CUBLAS_STATUS_INTERNAL_ERROR;
  }

  nvk_cublaslt_registry_unlock();
  nvk_cublaslt_registry_scope_.locked = false;

  if (handle->matmul_module) {
    driver_result = cuCtxSynchronize();
    if (driver_result != CUDA_SUCCESS)
      goto restore_handle;
    driver_result = cuModuleUnload(handle->matmul_module);
    if (driver_result != CUDA_SUCCESS)
      goto restore_handle;
    handle->matmul_module = NULL;
    handle->matmul_function = NULL;
  }

  if (nvk_cublaslt_registry_lock() != 0)
    return CUBLAS_STATUS_INTERNAL_ERROR;
  struct cublasLtContext **link = &g_handles;
  while (*link && *link != handle)
    link = &(*link)->next;
  if (!*link) {
    nvk_cublaslt_registry_unlock();
    return CUBLAS_STATUS_NOT_INITIALIZED;
  }
  *link = handle->next;
  handle->magic = 0;
  nvk_cublaslt_registry_unlock();
  pthread_mutex_destroy(&handle->kernel_mutex);
  free(handle);
  return CUBLAS_STATUS_SUCCESS;

restore_handle:
  status = map_driver_error(driver_result);
  if (nvk_cublaslt_registry_lock() == 0) {
    handle->destroying = false;
    nvk_cublaslt_registry_unlock();
  }
  return status;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *layout_out,
                           cudaDataType type, uint64_t rows, uint64_t cols,
                           int64_t ld) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  if (!layout_out)
    return CUBLAS_STATUS_INVALID_VALUE;
  *layout_out = NULL;
  if (!known_data_type(type) || !valid_layout_metadata(rows, cols, ld))
    return CUBLAS_STATUS_INVALID_VALUE;

  struct LtLayoutState *layout = calloc(1, sizeof(*layout));
  cublasLtMatrixLayout_t object = calloc(1, sizeof(*object));
  if (!layout || !object) {
    free(layout);
    free(object);
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  layout->object = object;
  layout->type = type;
  layout->rows = rows;
  layout->cols = cols;
  layout->ld = ld;
  layout->order = CUBLASLT_ORDER_COL;
  layout->batch_count = 1;
  layout->batch_stride = 0;
  layout->next = g_layouts;
  g_layouts = layout;
  *layout_out = object;
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t candidate) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtLayoutState *layout = find_layout(candidate);
  if (!layout)
    return CUBLAS_STATUS_INVALID_VALUE;
  struct LtLayoutState **link = &g_layouts;
  while (*link && *link != layout)
    link = &(*link)->next;
  *link = layout->next;
  free(layout->object);
  free(layout);
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t candidate,
                                 cublasLtMatrixLayoutAttribute_t attr,
                                 const void *buf, size_t size_in_bytes) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtLayoutState *layout = find_layout(candidate);
  if (!layout)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t expected_size = 0;
  if (!layout_attr_size(attr, &expected_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!buf || size_in_bytes != expected_size)
    return CUBLAS_STATUS_INVALID_VALUE;

  switch (attr) {
  case CUBLASLT_MATRIX_LAYOUT_TYPE: {
    uint32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cudaDataType value = (cudaDataType)raw;
    if (!known_data_type(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    layout->type = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_ORDER: {
    int32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cublasLtOrder_t value = (cublasLtOrder_t)raw;
    if (value != CUBLASLT_ORDER_COL && value != CUBLASLT_ORDER_ROW) {
      if (value >= CUBLASLT_ORDER_COL32 &&
          value <= CUBLASLT_ORDER_COL32_2R_4R4)
        return CUBLAS_STATUS_NOT_SUPPORTED;
      return CUBLAS_STATUS_INVALID_VALUE;
    }
    layout->order = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_ROWS: {
    uint64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value == 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    layout->rows = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_COLS: {
    uint64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value == 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    layout->cols = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_LD: {
    int64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value < 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    layout->ld = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: {
    int32_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value <= 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    layout->batch_count = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: {
    int64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value < 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    layout->batch_stride = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: {
    int64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    return value == 0 ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
  }
  case CUBLASLT_MATRIX_LAYOUT_BATCH_MODE: {
    uint32_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value == CUBLASLT_BATCH_MODE_STRIDED)
      return CUBLAS_STATUS_SUCCESS;
    if (value == CUBLASLT_BATCH_MODE_POINTER_ARRAY)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  default:
    return CUBLAS_STATUS_INVALID_VALUE;
  }
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t candidate,
                                 cublasLtMatrixLayoutAttribute_t attr,
                                 void *buf, size_t size_in_bytes,
                                 size_t *size_written) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtLayoutState *layout = find_layout(candidate);
  if (!layout)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t expected_size = 0;
  if (!layout_attr_size(attr, &expected_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  switch (attr) {
  case CUBLASLT_MATRIX_LAYOUT_TYPE: {
    uint32_t value = (uint32_t)layout->type;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATRIX_LAYOUT_ORDER: {
    int32_t value = (int32_t)layout->order;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATRIX_LAYOUT_ROWS:
    return get_output(&layout->rows, sizeof(layout->rows), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATRIX_LAYOUT_COLS:
    return get_output(&layout->cols, sizeof(layout->cols), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATRIX_LAYOUT_LD:
    return get_output(&layout->ld, sizeof(layout->ld), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
    return get_output(&layout->batch_count, sizeof(layout->batch_count), buf,
                      size_in_bytes, size_written);
  case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
    return get_output(&layout->batch_stride, sizeof(layout->batch_stride), buf,
                      size_in_bytes, size_written);
  case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: {
    int64_t value = 0;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATRIX_LAYOUT_BATCH_MODE: {
    uint32_t value = CUBLASLT_BATCH_MODE_STRIDED;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  default:
    return CUBLAS_STATUS_INVALID_VALUE;
  }
}

static bool known_operation(cublasOperation_t operation) {
  return operation == CUBLAS_OP_N || operation == CUBLAS_OP_T ||
         operation == CUBLAS_OP_C;
}

static bool known_epilogue(cublasLtEpilogue_t epilogue) {
  switch (epilogue) {
  case CUBLASLT_EPILOGUE_DEFAULT:
  case CUBLASLT_EPILOGUE_RELU:
  case CUBLASLT_EPILOGUE_RELU_AUX:
  case CUBLASLT_EPILOGUE_BIAS:
  case CUBLASLT_EPILOGUE_RELU_BIAS:
  case CUBLASLT_EPILOGUE_RELU_AUX_BIAS:
  case CUBLASLT_EPILOGUE_DRELU:
  case CUBLASLT_EPILOGUE_DRELU_BGRAD:
  case CUBLASLT_EPILOGUE_GELU:
  case CUBLASLT_EPILOGUE_GELU_AUX:
  case CUBLASLT_EPILOGUE_GELU_BIAS:
  case CUBLASLT_EPILOGUE_GELU_AUX_BIAS:
  case CUBLASLT_EPILOGUE_DGELU:
  case CUBLASLT_EPILOGUE_DGELU_BGRAD:
  case CUBLASLT_EPILOGUE_BGRADA:
  case CUBLASLT_EPILOGUE_BGRADB:
    return true;
  default:
    return false;
  }
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *desc_out,
                         cublasComputeType_t compute_type,
                         cudaDataType_t scale_type) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  if (!desc_out)
    return CUBLAS_STATUS_INVALID_VALUE;
  *desc_out = NULL;
  if (!known_compute_type(compute_type) || !known_data_type(scale_type))
    return CUBLAS_STATUS_INVALID_VALUE;

  struct LtMatmulDescState *desc = calloc(1, sizeof(*desc));
  cublasLtMatmulDesc_t object = calloc(1, sizeof(*object));
  if (!desc || !object) {
    free(desc);
    free(object);
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  desc->object = object;
  desc->compute_type = compute_type;
  desc->scale_type = scale_type;
  desc->pointer_mode = CUBLASLT_POINTER_MODE_HOST;
  desc->transa = CUBLAS_OP_N;
  desc->transb = CUBLAS_OP_N;
  desc->transc = CUBLAS_OP_N;
  desc->fill_mode = CUBLAS_FILL_MODE_FULL;
  desc->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  desc->bias_pointer = NULL;
  desc->bias_batch_stride = 0;
  desc->bias_data_type = -1;
  desc->next = g_matmul_descs;
  g_matmul_descs = desc;
  *desc_out = object;
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t candidate) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtMatmulDescState *desc = find_matmul_desc(candidate);
  if (!desc)
    return CUBLAS_STATUS_INVALID_VALUE;
  struct LtMatmulDescState **link = &g_matmul_descs;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc->object);
  free(desc);
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t candidate,
                               cublasLtMatmulDescAttributes_t attr,
                               const void *buf, size_t size_in_bytes) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtMatmulDescState *desc = find_matmul_desc(candidate);
  if (!desc)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t expected_size = 0;
  if (!matmul_desc_attr_size(attr, &expected_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!buf || size_in_bytes != expected_size)
    return CUBLAS_STATUS_INVALID_VALUE;

  switch (attr) {
  case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: {
    int32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cublasComputeType_t value = (cublasComputeType_t)raw;
    if (!known_compute_type(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    desc->compute_type = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_DESC_SCALE_TYPE: {
    int32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cudaDataType value = (cudaDataType)raw;
    if (!known_data_type(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    desc->scale_type = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_DESC_POINTER_MODE: {
    int32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    if (raw == CUBLASLT_POINTER_MODE_HOST) {
      desc->pointer_mode = CUBLASLT_POINTER_MODE_HOST;
      return CUBLAS_STATUS_SUCCESS;
    }
    if (raw >= CUBLASLT_POINTER_MODE_DEVICE &&
        raw <= CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  case CUBLASLT_MATMUL_DESC_TRANSA:
  case CUBLASLT_MATMUL_DESC_TRANSB:
  case CUBLASLT_MATMUL_DESC_TRANSC: {
    int32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cublasOperation_t value = (cublasOperation_t)raw;
    if (!known_operation(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    if (attr == CUBLASLT_MATMUL_DESC_TRANSC && value != CUBLAS_OP_N)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    if (attr == CUBLASLT_MATMUL_DESC_TRANSA)
      desc->transa = value;
    else if (attr == CUBLASLT_MATMUL_DESC_TRANSB)
      desc->transb = value;
    else
      desc->transc = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_DESC_FILL_MODE: {
    int32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cublasFillMode_t value = (cublasFillMode_t)raw;
    if (value == CUBLAS_FILL_MODE_FULL) {
      desc->fill_mode = value;
      return CUBLAS_STATUS_SUCCESS;
    }
    if (value == CUBLAS_FILL_MODE_LOWER || value == CUBLAS_FILL_MODE_UPPER)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  case CUBLASLT_MATMUL_DESC_EPILOGUE: {
    uint32_t raw = 0;
    memcpy(&raw, buf, sizeof(raw));
    cublasLtEpilogue_t value = (cublasLtEpilogue_t)raw;
    if (!known_epilogue(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    if (value != CUBLASLT_EPILOGUE_DEFAULT &&
        value != CUBLASLT_EPILOGUE_RELU &&
        value != CUBLASLT_EPILOGUE_BIAS &&
        value != CUBLASLT_EPILOGUE_RELU_BIAS &&
        value != CUBLASLT_EPILOGUE_GELU &&
        value != CUBLASLT_EPILOGUE_GELU_BIAS)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    desc->epilogue = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_DESC_BIAS_POINTER: {
    const void *value = NULL;
    memcpy(&value, buf, sizeof(value));
    desc->bias_pointer = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: {
    int64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value < 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    desc->bias_batch_stride = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: {
    int32_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (!known_data_type((cudaDataType)value))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    desc->bias_data_type = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  default:
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t candidate,
                               cublasLtMatmulDescAttributes_t attr, void *buf,
                               size_t size_in_bytes, size_t *size_written) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtMatmulDescState *desc = find_matmul_desc(candidate);
  if (!desc)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t expected_size = 0;
  if (!matmul_desc_attr_size(attr, &expected_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  switch (attr) {
  case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: {
    int32_t value = (int32_t)desc->compute_type;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_SCALE_TYPE: {
    int32_t value = (int32_t)desc->scale_type;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_POINTER_MODE: {
    int32_t value = (int32_t)desc->pointer_mode;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_TRANSA: {
    int32_t value = (int32_t)desc->transa;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_TRANSB: {
    int32_t value = (int32_t)desc->transb;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_TRANSC: {
    int32_t value = (int32_t)desc->transc;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_FILL_MODE: {
    int32_t value = (int32_t)desc->fill_mode;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_EPILOGUE: {
    uint32_t value = (uint32_t)desc->epilogue;
    return get_output(&value, sizeof(value), buf, size_in_bytes, size_written);
  }
  case CUBLASLT_MATMUL_DESC_BIAS_POINTER:
    return get_output(&desc->bias_pointer, sizeof(desc->bias_pointer), buf,
                      size_in_bytes, size_written);
  case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE:
    return get_output(&desc->bias_batch_stride,
                      sizeof(desc->bias_batch_stride), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:
    return get_output(&desc->bias_data_type, sizeof(desc->bias_data_type), buf,
                      size_in_bytes, size_written);
  default:
    (void)expected_size;
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref_out) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  if (!pref_out)
    return CUBLAS_STATUS_INVALID_VALUE;
  *pref_out = NULL;

  struct LtPreferenceState *pref = calloc(1, sizeof(*pref));
  cublasLtMatmulPreference_t object = calloc(1, sizeof(*object));
  if (!pref || !object) {
    free(pref);
    free(object);
    return CUBLAS_STATUS_ALLOC_FAILED;
  }
  pref->object = object;
  pref->search_mode = CUBLASLT_SEARCH_BEST_FIT;
  pref->max_workspace_bytes = 0;
  pref->reduction_scheme_mask = CUBLASLT_REDUCTION_SCHEME_MASK;
  pref->min_alignment_a_bytes = 256;
  pref->min_alignment_b_bytes = 256;
  pref->min_alignment_c_bytes = 256;
  pref->min_alignment_d_bytes = 256;
  pref->max_waves_count = 0.0f;
  pref->impl_mask = UINT64_MAX;
  pref->next = g_preferences;
  g_preferences = pref;
  *pref_out = object;
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t candidate) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtPreferenceState *pref = find_preference(candidate);
  if (!pref)
    return CUBLAS_STATUS_INVALID_VALUE;
  struct LtPreferenceState **link = &g_preferences;
  while (*link && *link != pref)
    link = &(*link)->next;
  *link = pref->next;
  free(pref->object);
  free(pref);
  return CUBLAS_STATUS_SUCCESS;
}

static bool is_power_of_two(uint32_t value) {
  return value != 0 && (value & (value - 1u)) == 0;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulPreferenceSetAttribute(
    cublasLtMatmulPreference_t candidate,
    cublasLtMatmulPreferenceAttributes_t attr, const void *buf,
    size_t size_in_bytes) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtPreferenceState *pref = find_preference(candidate);
  if (!pref)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t expected_size = 0;
  if (!preference_attr_size(attr, &expected_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!buf || size_in_bytes != expected_size)
    return CUBLAS_STATUS_INVALID_VALUE;

  switch (attr) {
  case CUBLASLT_MATMUL_PREF_SEARCH_MODE: {
    uint32_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value == CUBLASLT_SEARCH_BEST_FIT) {
      pref->search_mode = value;
      return CUBLAS_STATUS_SUCCESS;
    }
    if (value == CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
    memcpy(&pref->max_workspace_bytes, buf, sizeof(pref->max_workspace_bytes));
    return CUBLAS_STATUS_SUCCESS;
  case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: {
    uint32_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if ((value & ~CUBLASLT_REDUCTION_SCHEME_MASK) != 0)
      return CUBLAS_STATUS_INVALID_VALUE;
    if (value != CUBLASLT_REDUCTION_SCHEME_MASK)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    pref->reduction_scheme_mask = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES:
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: {
    uint32_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (!is_power_of_two(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    if (attr == CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES)
      pref->min_alignment_a_bytes = value;
    else if (attr == CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES)
      pref->min_alignment_b_bytes = value;
    else if (attr == CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES)
      pref->min_alignment_c_bytes = value;
    else
      pref->min_alignment_d_bytes = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT: {
    float value = 0.0f;
    memcpy(&value, buf, sizeof(value));
    if (!isfinite(value) || value < 0.0f)
      return CUBLAS_STATUS_INVALID_VALUE;
    pref->max_waves_count = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_MATMUL_PREF_IMPL_MASK: {
    uint64_t value = 0;
    memcpy(&value, buf, sizeof(value));
    if (value != UINT64_MAX)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    pref->impl_mask = value;
    return CUBLAS_STATUS_SUCCESS;
  }
  default:
    return CUBLAS_STATUS_INVALID_VALUE;
  }
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasLtMatmulPreferenceGetAttribute(
    cublasLtMatmulPreference_t candidate,
    cublasLtMatmulPreferenceAttributes_t attr, void *buf,
    size_t size_in_bytes, size_t *size_written) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct LtPreferenceState *pref = find_preference(candidate);
  if (!pref)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t expected_size = 0;
  if (!preference_attr_size(attr, &expected_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  switch (attr) {
  case CUBLASLT_MATMUL_PREF_SEARCH_MODE:
    return get_output(&pref->search_mode, sizeof(pref->search_mode), buf,
                      size_in_bytes, size_written);
  case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
    return get_output(&pref->max_workspace_bytes,
                      sizeof(pref->max_workspace_bytes), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK:
    return get_output(&pref->reduction_scheme_mask,
                      sizeof(pref->reduction_scheme_mask), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES:
    return get_output(&pref->min_alignment_a_bytes,
                      sizeof(pref->min_alignment_a_bytes), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES:
    return get_output(&pref->min_alignment_b_bytes,
                      sizeof(pref->min_alignment_b_bytes), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES:
    return get_output(&pref->min_alignment_c_bytes,
                      sizeof(pref->min_alignment_c_bytes), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES:
    return get_output(&pref->min_alignment_d_bytes,
                      sizeof(pref->min_alignment_d_bytes), buf, size_in_bytes,
                      size_written);
  case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT:
    return get_output(&pref->max_waves_count, sizeof(pref->max_waves_count),
                      buf, size_in_bytes, size_written);
  case CUBLASLT_MATMUL_PREF_IMPL_MASK:
    return get_output(&pref->impl_mask, sizeof(pref->impl_mask), buf,
                      size_in_bytes, size_written);
  default:
    (void)expected_size;
    return CUBLAS_STATUS_INVALID_VALUE;
  }
}

static void snapshot_layout(const struct LtLayoutState *layout,
                           nvk_cublaslt_matrix_snapshot *snapshot) {
  snapshot->type = layout->type;
  snapshot->rows = layout->rows;
  snapshot->cols = layout->cols;
  snapshot->ld = layout->ld;
  snapshot->order = layout->order;
  snapshot->batch_count = layout->batch_count;
  snapshot->batch_stride = layout->batch_stride;
}

cublasStatus_t nvk_cublaslt_snapshot_matmul(
    cublasLtHandle_t handle_candidate, cublasLtMatmulDesc_t operation,
    cublasLtMatrixLayout_t a_candidate, cublasLtMatrixLayout_t b_candidate,
    cublasLtMatrixLayout_t c_candidate, cublasLtMatrixLayout_t d_candidate,
    cublasLtMatmulPreference_t preference_candidate,
    nvk_cublaslt_matmul_snapshot *snapshot,
    struct cublasLtContext **state_lease) {
  if (!snapshot || !state_lease)
    return CUBLAS_STATUS_INVALID_VALUE;
  *state_lease = NULL;
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  CUcontext current_context = NULL;
  CUresult driver_result = cuCtxGetCurrent(&current_context);
  if (driver_result == CUDA_ERROR_NOT_SUPPORTED)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (driver_result != CUDA_SUCCESS || !current_context)
    return CUBLAS_STATUS_NOT_INITIALIZED;

  NVK_CUBLASLT_REGISTRY_SCOPE();
  struct cublasLtContext *handle = NULL;
  status = nvk_cublaslt_validate_handle(handle_candidate, current_context,
                                       &handle);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  struct LtMatmulDescState *desc = find_matmul_desc(operation);
  struct LtLayoutState *a = find_layout(a_candidate);
  struct LtLayoutState *b = find_layout(b_candidate);
  struct LtLayoutState *c = find_layout(c_candidate);
  struct LtLayoutState *d = find_layout(d_candidate);
  struct LtPreferenceState *preference =
      preference_candidate ? find_preference(preference_candidate) : NULL;
  if (!desc || !a || !b || !c || !d ||
      (preference_candidate && !preference))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (handle->active_calls == SIZE_MAX)
    return CUBLAS_STATUS_INTERNAL_ERROR;

  nvk_cublaslt_matmul_snapshot local;
  memset(&local, 0, sizeof(local));
  local.handle = handle_candidate;
  local.context = handle->context;
  local.compute_type = desc->compute_type;
  local.scale_type = desc->scale_type;
  local.pointer_mode = desc->pointer_mode;
  local.transa = desc->transa;
  local.transb = desc->transb;
  local.epilogue = desc->epilogue;
  local.bias_pointer = desc->bias_pointer;
  local.bias_batch_stride = desc->bias_batch_stride;
  local.bias_data_type = desc->bias_data_type;
  snapshot_layout(a, &local.a);
  snapshot_layout(b, &local.b);
  snapshot_layout(c, &local.c);
  snapshot_layout(d, &local.d);
  local.max_workspace_bytes =
      preference ? preference->max_workspace_bytes : 0;
  local.max_waves_count = preference ? preference->max_waves_count : 0.0f;
  local.min_alignment_a_bytes = preference ? preference->min_alignment_a_bytes
                                            : 256;
  local.min_alignment_b_bytes = preference ? preference->min_alignment_b_bytes
                                            : 256;
  local.min_alignment_c_bytes = preference ? preference->min_alignment_c_bytes
                                            : 256;
  local.min_alignment_d_bytes = preference ? preference->min_alignment_d_bytes
                                            : 256;
  *snapshot = local;
  ++handle->active_calls;
  *state_lease = handle;
  return CUBLAS_STATUS_SUCCESS;
}
