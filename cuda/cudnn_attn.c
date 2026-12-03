#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn_attn.h"
#include "cudnn_attn_training_internal.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/multihead_attn_f32_abi.h"

#include <dlfcn.h>
#include <math.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

cudnnStatus_t nvk_cudnn_set_empty_weight_tensor(cudnnTensorDescriptor_t descriptor);

#define NVK_CUDNN_ATTN_KERNEL_ENV "NVK_CUDNN_ATTN_F32_CUBIN"
#define NVK_CUDNN_ATTN_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_CUDNN_ATTN_MAX_TASKS UINT64_C(0x80000000)

struct cudnnAttnStruct {
  bool configured;
  unsigned attn_mode;
  int n_heads;
  double sm_scaler;
  cudnnDataType_t data_type;
  cudnnDataType_t compute_prec;
  cudnnMathType_t math_type;
  cudnnDropoutDescriptor_t attn_dropout_desc;
  cudnnDropoutDescriptor_t post_dropout_desc;
  int q_size;
  int k_size;
  int v_size;
  int q_proj_size;
  int k_proj_size;
  int v_proj_size;
  int o_proj_size;
  int qo_max_seq_length;
  int kv_max_seq_length;
  int max_batch_size;
  int max_beam_size;
  struct cudnnAttnStruct *next;
};

static pthread_mutex_t g_attn_lock = PTHREAD_MUTEX_INITIALIZER;
static cudnnAttnDescriptor_t g_attn_descriptors;

struct attn_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction forward;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct attn_module_cache *next;
};

struct attn_seq_info {
  cudnnDataType_t data_type;
  int dimensions[CUDNN_SEQDATA_DIM_COUNT];
  cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT];
  uint64_t strides[CUDNN_SEQDATA_DIM_COUNT];
  size_t sequence_length_count;
  int *sequence_lengths;
};

static pthread_mutex_t g_attn_module_lock = PTHREAD_MUTEX_INITIALIZER;
static struct attn_module_cache *g_attn_modules;

static cudnnAttnDescriptor_t find_attn_descriptor(cudnnAttnDescriptor_t candidate) {
  for (cudnnAttnDescriptor_t descriptor = g_attn_descriptors; descriptor;
       descriptor = descriptor->next) {
    if (descriptor == candidate)
      return descriptor;
  }
  return NULL;
}

static bool checked_mul_size(size_t a, size_t b, size_t *out) {
  if (!out || (b && a > SIZE_MAX / b))
    return false;
  *out = a * b;
  return true;
}

static bool checked_add_size(size_t a, size_t b, size_t *out) {
  if (!out || a > SIZE_MAX - b)
    return false;
  *out = a + b;
  return true;
}

static bool checked_tensor_product(int heads, int rows, int columns,
                                   size_t element_size, size_t *bytes) {
  size_t count = 0;
  return heads >= 0 && rows >= 0 && columns >= 0 &&
         checked_mul_size((size_t)heads, (size_t)rows, &count) &&
         checked_mul_size(count, (size_t)columns, &count) &&
         checked_mul_size(count, element_size, bytes);
}

static cudnnStatus_t validate_handle(cudnnHandle_t handle) {
  cudaStream_t stream = NULL;
  return cudnnGetStream(handle, &stream);
}

static cudnnStatus_t get_weight_layout(const struct cudnnAttnStruct *descriptor,
                                       size_t offsets[CUDNN_ATTN_WKIND_COUNT],
                                       size_t sizes[CUDNN_ATTN_WKIND_COUNT],
                                       size_t *total_size) {
  if (!descriptor || !offsets || !sizes || !total_size)
    return CUDNN_STATUS_BAD_PARAM;

  const size_t element_size = sizeof(float);
  const int projected_rows[CUDNN_ATTN_WKIND_COUNT] = {
      descriptor->q_proj_size, descriptor->k_proj_size,
      descriptor->v_proj_size, descriptor->o_proj_size,
      descriptor->q_proj_size, descriptor->k_proj_size,
      descriptor->v_proj_size, descriptor->o_proj_size};
  const int original_columns[CUDNN_ATTN_WKIND_COUNT] = {
      descriptor->q_size, descriptor->k_size, descriptor->v_size,
      descriptor->v_proj_size > 0 ? descriptor->v_proj_size : descriptor->v_size,
      1, 1, 1, 1};
  size_t cursor = 0;
  for (int kind = 0; kind < CUDNN_ATTN_WKIND_COUNT; ++kind) {
    offsets[kind] = cursor;
    sizes[kind] = 0;
    const bool bias = kind >= CUDNN_MH_ATTN_Q_BIASES;
    const bool biases_enabled =
        (descriptor->attn_mode & CUDNN_ATTN_ENABLE_PROJ_BIASES) != 0;
    if (bias && !biases_enabled)
      continue;
    if (projected_rows[kind] == 0)
      continue;
    if (!checked_tensor_product(descriptor->n_heads, projected_rows[kind],
                                original_columns[kind], element_size,
                                &sizes[kind]) ||
        !checked_add_size(cursor, sizes[kind], &cursor))
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  *total_size = cursor;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateAttnDescriptor(cudnnAttnDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  if (!out)
    return CUDNN_STATUS_BAD_PARAM;
  *out = NULL;
  cudnnAttnDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor)
    return CUDNN_STATUS_ALLOC_FAILED;

  pthread_mutex_lock(&g_attn_lock);
  descriptor->next = g_attn_descriptors;
  g_attn_descriptors = descriptor;
  pthread_mutex_unlock(&g_attn_lock);
  *out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyAttnDescriptor(cudnnAttnDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;

  pthread_mutex_lock(&g_attn_lock);
  cudnnAttnDescriptor_t descriptor = find_attn_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_attn_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  cudnnAttnDescriptor_t *link = &g_attn_descriptors;
  while (*link && *link != descriptor)
    link = &(*link)->next;
  *link = descriptor->next;
  pthread_mutex_unlock(&g_attn_lock);
  free(descriptor);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetAttnDescriptor(cudnnAttnDescriptor_t candidate, unsigned attn_mode,
                       int n_heads, double sm_scaler,
                       cudnnDataType_t data_type,
                       cudnnDataType_t compute_prec,
                       cudnnMathType_t math_type,
                       cudnnDropoutDescriptor_t attn_dropout_desc,
                       cudnnDropoutDescriptor_t post_dropout_desc, int q_size,
                       int k_size, int v_size, int q_proj_size,
                       int k_proj_size, int v_proj_size, int o_proj_size,
                       int qo_max_seq_length, int kv_max_seq_length,
                       int max_batch_size, int max_beam_size) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_BAD_PARAM;
  if ((unsigned)data_type > (unsigned)CUDNN_DATA_FP8_E5M3 ||
      (unsigned)compute_prec > (unsigned)CUDNN_DATA_FP8_E5M3 ||
      (math_type < CUDNN_DEFAULT_MATH || math_type > CUDNN_FMA_MATH))
    return CUDNN_STATUS_BAD_PARAM;
  if ((attn_mode & ~(CUDNN_ATTN_QUERYMAP_ONE_TO_ONE |
                     CUDNN_ATTN_ENABLE_PROJ_BIASES)) != 0 ||
      n_heads <= 0 || !isfinite(sm_scaler) || sm_scaler < 0.0 || q_size <= 0 ||
      k_size <= 0 || v_size <= 0 || q_proj_size < 0 || k_proj_size < 0 ||
      v_proj_size < 0 || o_proj_size < 0 ||
      qo_max_seq_length <= 0 || kv_max_seq_length <= 0 || max_batch_size <= 0 ||
      max_beam_size <= 0 || q_proj_size != k_proj_size)
    return CUDNN_STATUS_BAD_PARAM;
  if ((q_proj_size == 0 && q_size != k_size) ||
      (o_proj_size == 0 &&
       (int64_t)n_heads * (v_proj_size > 0 ? v_proj_size : v_size) > INT_MAX))
    return CUDNN_STATUS_NOT_SUPPORTED;

  if (data_type != CUDNN_DATA_FLOAT || compute_prec != CUDNN_DATA_FLOAT ||
      (math_type != CUDNN_DEFAULT_MATH &&
       math_type != CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION) ||
      attn_dropout_desc || post_dropout_desc)
    return CUDNN_STATUS_NOT_SUPPORTED;

  pthread_mutex_lock(&g_attn_lock);
  cudnnAttnDescriptor_t descriptor = find_attn_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_attn_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  descriptor->attn_mode = attn_mode;
  descriptor->n_heads = n_heads;
  descriptor->sm_scaler = sm_scaler;
  descriptor->data_type = data_type;
  descriptor->compute_prec = compute_prec;
  descriptor->math_type = math_type;
  descriptor->attn_dropout_desc = attn_dropout_desc;
  descriptor->post_dropout_desc = post_dropout_desc;
  descriptor->q_size = q_size;
  descriptor->k_size = k_size;
  descriptor->v_size = v_size;
  descriptor->q_proj_size = q_proj_size;
  descriptor->k_proj_size = k_proj_size;
  descriptor->v_proj_size = v_proj_size;
  descriptor->o_proj_size = o_proj_size;
  descriptor->qo_max_seq_length = qo_max_seq_length;
  descriptor->kv_max_seq_length = kv_max_seq_length;
  descriptor->max_batch_size = max_batch_size;
  descriptor->max_beam_size = max_beam_size;
  descriptor->configured = true;
  pthread_mutex_unlock(&g_attn_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetAttnDescriptor(cudnnAttnDescriptor_t candidate, unsigned *attn_mode,
                       int *n_heads, double *sm_scaler,
                       cudnnDataType_t *data_type,
                       cudnnDataType_t *compute_prec,
                       cudnnMathType_t *math_type,
                       cudnnDropoutDescriptor_t *attn_dropout_desc,
                       cudnnDropoutDescriptor_t *post_dropout_desc,
                       int *q_size, int *k_size, int *v_size, int *q_proj_size,
                       int *k_proj_size, int *v_proj_size, int *o_proj_size,
                       int *qo_max_seq_length, int *kv_max_seq_length,
                       int *max_batch_size, int *max_beam_size) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_BAD_PARAM;
  pthread_mutex_lock(&g_attn_lock);
  cudnnAttnDescriptor_t descriptor = find_attn_descriptor(candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_attn_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
#define COPY_IF_REQUESTED(out, field)                                          \
  do {                                                                          \
    if (out)                                                                    \
      *(out) = descriptor->field;                                               \
  } while (0)
  COPY_IF_REQUESTED(attn_mode, attn_mode);
  COPY_IF_REQUESTED(n_heads, n_heads);
  COPY_IF_REQUESTED(sm_scaler, sm_scaler);
  COPY_IF_REQUESTED(data_type, data_type);
  COPY_IF_REQUESTED(compute_prec, compute_prec);
  COPY_IF_REQUESTED(math_type, math_type);
  COPY_IF_REQUESTED(attn_dropout_desc, attn_dropout_desc);
  COPY_IF_REQUESTED(post_dropout_desc, post_dropout_desc);
  COPY_IF_REQUESTED(q_size, q_size);
  COPY_IF_REQUESTED(k_size, k_size);
  COPY_IF_REQUESTED(v_size, v_size);
  COPY_IF_REQUESTED(q_proj_size, q_proj_size);
  COPY_IF_REQUESTED(k_proj_size, k_proj_size);
  COPY_IF_REQUESTED(v_proj_size, v_proj_size);
  COPY_IF_REQUESTED(o_proj_size, o_proj_size);
  COPY_IF_REQUESTED(qo_max_seq_length, qo_max_seq_length);
  COPY_IF_REQUESTED(kv_max_seq_length, kv_max_seq_length);
  COPY_IF_REQUESTED(max_batch_size, max_batch_size);
  COPY_IF_REQUESTED(max_beam_size, max_beam_size);
#undef COPY_IF_REQUESTED
  pthread_mutex_unlock(&g_attn_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetMultiHeadAttnBuffers(cudnnHandle_t handle,
                             const cudnnAttnDescriptor_t candidate,
                             size_t *weight_size_in_bytes,
                             size_t *work_space_size_in_bytes,
                             size_t *reserve_space_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  if (!weight_size_in_bytes || !work_space_size_in_bytes)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnStatus_t status = validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  pthread_mutex_lock(&g_attn_lock);
  cudnnAttnDescriptor_t descriptor =
      find_attn_descriptor((cudnnAttnDescriptor_t)candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_attn_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  size_t offsets[CUDNN_ATTN_WKIND_COUNT];
  size_t sizes[CUDNN_ATTN_WKIND_COUNT];
  size_t total_size = 0;
  status = get_weight_layout(descriptor, offsets, sizes, &total_size);
  pthread_mutex_unlock(&g_attn_lock);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  if (reserve_space_size_in_bytes) {
    status = nvk_cudnn_mha_training_reserve_size(
        (cudnnAttnDescriptor_t)candidate,
        reserve_space_size_in_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  *weight_size_in_bytes = total_size;
  *work_space_size_in_bytes = 0;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetMultiHeadAttnWeights(cudnnHandle_t handle,
                             const cudnnAttnDescriptor_t candidate,
                             cudnnMultiHeadAttnWeightKind_t weight_kind,
                             size_t weight_size_in_bytes, const void *weights,
                             cudnnTensorDescriptor_t weight_desc,
                             void **weight_address) {
  NVK_CUDNN_API_GUARD();
  if (!weight_desc || !weight_address || weight_kind < CUDNN_MH_ATTN_Q_WEIGHTS ||
      weight_kind >= CUDNN_ATTN_WKIND_COUNT)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnStatus_t status = validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  struct cudnnAttnStruct snapshot;
  pthread_mutex_lock(&g_attn_lock);
  cudnnAttnDescriptor_t descriptor =
      find_attn_descriptor((cudnnAttnDescriptor_t)candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_attn_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  snapshot = *descriptor;
  pthread_mutex_unlock(&g_attn_lock);

  size_t offsets[CUDNN_ATTN_WKIND_COUNT];
  size_t sizes[CUDNN_ATTN_WKIND_COUNT];
  size_t total_size = 0;
  status = get_weight_layout(&snapshot, offsets, sizes, &total_size);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (weight_size_in_bytes < total_size || (total_size && !weights))
    return CUDNN_STATUS_BAD_PARAM;
  if (!sizes[weight_kind]) {
    status = nvk_cudnn_set_empty_weight_tensor(weight_desc);
    if (status == CUDNN_STATUS_SUCCESS)
      *weight_address = NULL;
    return status;
  }

  const bool is_bias = weight_kind >= CUDNN_MH_ATTN_Q_BIASES;
  const int projected_size = is_bias
                                 ? (weight_kind == CUDNN_MH_ATTN_Q_BIASES
                                        ? snapshot.q_proj_size
                                    : weight_kind == CUDNN_MH_ATTN_K_BIASES
                                        ? snapshot.k_proj_size
                                    : weight_kind == CUDNN_MH_ATTN_V_BIASES
                                        ? snapshot.v_proj_size
                                        : snapshot.o_proj_size)
                                 : (weight_kind == CUDNN_MH_ATTN_Q_WEIGHTS
                                        ? snapshot.q_proj_size
                                    : weight_kind == CUDNN_MH_ATTN_K_WEIGHTS
                                        ? snapshot.k_proj_size
                                    : weight_kind == CUDNN_MH_ATTN_V_WEIGHTS
                                        ? snapshot.v_proj_size
                                        : snapshot.o_proj_size);
  const int original_size =
      is_bias ? 1
              : (weight_kind == CUDNN_MH_ATTN_Q_WEIGHTS
                     ? snapshot.q_size
                 : weight_kind == CUDNN_MH_ATTN_K_WEIGHTS
                     ? snapshot.k_size
                 : weight_kind == CUDNN_MH_ATTN_V_WEIGHTS
                     ? snapshot.v_size
                 : (snapshot.v_proj_size > 0 ? snapshot.v_proj_size
                                             : snapshot.v_size));
  const int dimensions[3] = {snapshot.n_heads, projected_size, original_size};
  const int64_t head_stride = (int64_t)projected_size * original_size;
  if (head_stride > INT_MAX || original_size > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const int strides[3] = {(int)head_stride, original_size, 1};
  status = cudnnSetTensorNdDescriptor(weight_desc, CUDNN_DATA_FLOAT, 3,
                                      dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const uintptr_t base = (uintptr_t)weights;
  if (offsets[weight_kind] > UINTPTR_MAX - base)
    return CUDNN_STATUS_BAD_PARAM;
  *weight_address = (void *)(base + offsets[weight_kind]);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t attn_record(cudnnStatus_t status,
                                 const char *operation) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static cudnnStatus_t attn_map_driver_error(CUresult result) {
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

static void attn_discard_destroyed_contexts(void) {
  struct attn_module_cache **link = &g_attn_modules;
  while (*link) {
    struct attn_module_cache *entry = *link;
    unsigned long long live_id = 0;
    CUresult result = cuCtxGetId(entry->context, &live_id);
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

static bool attn_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_ATTN_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnMultiHeadAttnForward, &info) == 0 ||
      !info.dli_fname)
    return false;
  char library_path[PATH_MAX];
  const size_t name_length = strlen(info.dli_fname);
  if (name_length >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, name_length + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/multihead_attn_f32.sm_86.cubin",
      "../../kernels/cudnn/multihead_attn_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/multihead_attn_f32.sm_86.cubin",
      "kernels/cudnn/multihead_attn_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/multihead_attn_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t attn_validate_kernel_abi(CUfunction function) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS)
    return attn_map_driver_error(result);
  if (parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != sizeof(nvk_cudnn_attn_f32_params))
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t attn_ensure_kernel(struct attn_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM;
  *cache_out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return attn_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return attn_map_driver_error(result);

  pthread_mutex_lock(&g_attn_module_lock);
  attn_discard_destroyed_contexts();
  for (struct attn_module_cache *entry = g_attn_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_attn_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!attn_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_attn_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  struct attn_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_attn_module_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->forward, entry->module,
                                 NVK_CUDNN_ATTN_F32_KERNEL);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_attn_module_lock);
    return attn_map_driver_error(result);
  }
  cudnnStatus_t status = attn_validate_kernel_abi(entry->forward);
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_attn_module_lock);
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
      max_threads_per_block < (int)NVK_CUDNN_ATTN_F32_BLOCK_SIZE) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_attn_module_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : attn_map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_attn_modules;
  g_attn_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_attn_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static void attn_free_seq_info(struct attn_seq_info *info) {
  if (!info)
    return;
  free(info->sequence_lengths);
  memset(info, 0, sizeof(*info));
}

static cudnnStatus_t attn_read_seq_info(
    cudnnSeqDataDescriptor_t candidate, struct attn_seq_info *info) {
  if (!candidate || !info)
    return CUDNN_STATUS_BAD_PARAM;
  memset(info, 0, sizeof(*info));
  int dimension_count = 0;
  cudnnStatus_t status = cudnnGetSeqDataDescriptor(
      candidate, &info->data_type, &dimension_count, CUDNN_SEQDATA_DIM_COUNT,
      info->dimensions, info->axes, &info->sequence_length_count, 0, NULL,
      NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (dimension_count != CUDNN_SEQDATA_DIM_COUNT)
    return CUDNN_STATUS_NOT_SUPPORTED;

  unsigned seen_axes = 0;
  for (int index = 0; index < CUDNN_SEQDATA_DIM_COUNT; ++index) {
    const int axis = (int)info->axes[index];
    if (axis < CUDNN_SEQDATA_TIME_DIM || axis > CUDNN_SEQDATA_VECT_DIM ||
        (seen_axes & (1u << (unsigned)axis)) ||
        info->dimensions[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
    seen_axes |= 1u << (unsigned)axis;
  }
  if (seen_axes != (1u << CUDNN_SEQDATA_DIM_COUNT) - 1u ||
      info->axes[CUDNN_SEQDATA_DIM_COUNT - 1] != CUDNN_SEQDATA_VECT_DIM)
    return CUDNN_STATUS_NOT_SUPPORTED;

  const size_t batch = (size_t)info->dimensions[CUDNN_SEQDATA_BATCH_DIM];
  const size_t beam = (size_t)info->dimensions[CUDNN_SEQDATA_BEAM_DIM];
  if (batch > SIZE_MAX / beam ||
      batch * beam != info->sequence_length_count ||
      info->sequence_length_count > SIZE_MAX / sizeof(int))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  info->sequence_lengths =
      malloc(info->sequence_length_count * sizeof(*info->sequence_lengths));
  if (!info->sequence_lengths)
    return CUDNN_STATUS_ALLOC_FAILED;
  status = cudnnGetSeqDataDescriptor(
      candidate, &info->data_type, &dimension_count, CUDNN_SEQDATA_DIM_COUNT,
      info->dimensions, info->axes, &info->sequence_length_count,
      info->sequence_length_count, info->sequence_lengths, NULL);
  if (status != CUDNN_STATUS_SUCCESS) {
    attn_free_seq_info(info);
    return status;
  }

  uint64_t stride = 1;
  uint64_t element_count = 1;
  for (int index = CUDNN_SEQDATA_DIM_COUNT - 1; index >= 0; --index) {
    const int axis = (int)info->axes[index];
    info->strides[axis] = stride;
    const uint64_t dimension = (uint64_t)info->dimensions[axis];
    if (dimension > UINT64_MAX / stride ||
        element_count > NVK_CUDNN_ATTN_MAX_ELEMENTS / dimension) {
      attn_free_seq_info(info);
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    stride *= dimension;
    element_count *= dimension;
  }
  return CUDNN_STATUS_SUCCESS;
}

static bool attn_same_layout(const struct attn_seq_info *a,
                             const struct attn_seq_info *b) {
  for (int index = 0; index < CUDNN_SEQDATA_DIM_COUNT; ++index) {
    if (a->axes[index] != b->axes[index])
      return false;
  }
  return true;
}

static bool attn_same_dim(const struct attn_seq_info *a,
                          const struct attn_seq_info *b,
                          cudnnSeqDataAxis_t axis) {
  return a->dimensions[axis] == b->dimensions[axis];
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMultiHeadAttnForward(cudnnHandle_t handle,
                          const cudnnAttnDescriptor_t attn_desc,
                          int curr_idx, const int lo_window_idx[],
                          const int hi_window_idx[],
                          const int dev_seq_lengths_qo[],
                          const int dev_seq_lengths_kv[],
                          const cudnnSeqDataDescriptor_t q_desc,
                          const void *queries, const void *residuals,
                          const cudnnSeqDataDescriptor_t k_desc,
                          const void *keys,
                          const cudnnSeqDataDescriptor_t v_desc,
                          const void *values,
                          const cudnnSeqDataDescriptor_t o_desc, void *out,
                          size_t weight_size_in_bytes, const void *weights,
                          size_t work_space_size_in_bytes, void *work_space,
                          size_t reserve_space_size_in_bytes,
                          void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  cudaStream_t stream = NULL;
  struct attn_seq_info q = {0}, k = {0}, v = {0}, o = {0};
  struct attn_module_cache *module = NULL;
  unsigned attn_mode = 0;
  int n_heads = 0, q_size = 0, k_size = 0, v_size = 0;
  int q_proj_size = 0, k_proj_size = 0, v_proj_size = 0, o_proj_size = 0;
  int qo_max_seq_length = 0, kv_max_seq_length = 0;
  int max_batch_size = 0, max_beam_size = 0;
  double sm_scaler = 0.0;
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  cudnnDataType_t compute_prec = (cudnnDataType_t)-1;
  cudnnMathType_t math_type = (cudnnMathType_t)-1;
  cudnnDropoutDescriptor_t attn_dropout_desc = NULL;
  cudnnDropoutDescriptor_t post_dropout_desc = NULL;

  if (reserve_space_size_in_bytes != 0 || reserve_space)
    return nvk_cudnn_mha_training_forward(
        handle, attn_desc, curr_idx, lo_window_idx, hi_window_idx,
        dev_seq_lengths_qo, dev_seq_lengths_kv, q_desc, queries, residuals,
        k_desc, keys, v_desc, values, o_desc, out, weight_size_in_bytes,
        weights, work_space_size_in_bytes, work_space,
        reserve_space_size_in_bytes, reserve_space);

  if (!lo_window_idx || !hi_window_idx || !dev_seq_lengths_qo ||
      !dev_seq_lengths_kv || !queries || !keys || !values || !out || !q_desc ||
      !k_desc || !v_desc || !o_desc)
    return attn_record(CUDNN_STATUS_BAD_PARAM, "cudnnMultiHeadAttnForward");
  if (work_space_size_in_bytes != 0 && !work_space)
    return attn_record(CUDNN_STATUS_BAD_PARAM, "cudnnMultiHeadAttnForward");

  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnGetAttnDescriptor(
      (cudnnAttnDescriptor_t)attn_desc, &attn_mode, &n_heads, &sm_scaler,
      &data_type, &compute_prec, &math_type, &attn_dropout_desc,
      &post_dropout_desc, &q_size, &k_size, &v_size, &q_proj_size,
      &k_proj_size, &v_proj_size, &o_proj_size, &qo_max_seq_length,
      &kv_max_seq_length, &max_batch_size, &max_beam_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (data_type != CUDNN_DATA_FLOAT || compute_prec != CUDNN_DATA_FLOAT ||
      (math_type != CUDNN_DEFAULT_MATH &&
       math_type != CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION) ||
      attn_dropout_desc || post_dropout_desc)
    return attn_record(CUDNN_STATUS_NOT_SUPPORTED,
                       "cudnnMultiHeadAttnForward");

  status = attn_read_seq_info(q_desc, &q);
  if (status == CUDNN_STATUS_SUCCESS)
    status = attn_read_seq_info(k_desc, &k);
  if (status == CUDNN_STATUS_SUCCESS)
    status = attn_read_seq_info(v_desc, &v);
  if (status == CUDNN_STATUS_SUCCESS)
    status = attn_read_seq_info(o_desc, &o);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  if (q.data_type != CUDNN_DATA_FLOAT || k.data_type != CUDNN_DATA_FLOAT ||
      v.data_type != CUDNN_DATA_FLOAT || o.data_type != CUDNN_DATA_FLOAT ||
      !attn_same_layout(&q, &k) || !attn_same_layout(&q, &v) ||
      !attn_same_layout(&q, &o)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto cleanup;
  }
  if (!attn_same_dim(&q, &o, CUDNN_SEQDATA_TIME_DIM) ||
      !attn_same_dim(&q, &o, CUDNN_SEQDATA_BATCH_DIM) ||
      !attn_same_dim(&q, &o, CUDNN_SEQDATA_BEAM_DIM) ||
      !attn_same_dim(&k, &v, CUDNN_SEQDATA_TIME_DIM) ||
      !attn_same_dim(&k, &v, CUDNN_SEQDATA_BATCH_DIM) ||
      !attn_same_dim(&k, &v, CUDNN_SEQDATA_BEAM_DIM) ||
      !attn_same_dim(&q, &k, CUDNN_SEQDATA_BATCH_DIM) ||
      q.dimensions[CUDNN_SEQDATA_VECT_DIM] != q_size ||
      k.dimensions[CUDNN_SEQDATA_VECT_DIM] != k_size ||
      v.dimensions[CUDNN_SEQDATA_VECT_DIM] != v_size ||
      (q_proj_size == 0 && q_size != k_size) ||
      q.dimensions[CUDNN_SEQDATA_TIME_DIM] > qo_max_seq_length ||
      o.dimensions[CUDNN_SEQDATA_TIME_DIM] > qo_max_seq_length ||
      k.dimensions[CUDNN_SEQDATA_TIME_DIM] > kv_max_seq_length ||
      v.dimensions[CUDNN_SEQDATA_TIME_DIM] > kv_max_seq_length ||
      q.dimensions[CUDNN_SEQDATA_BATCH_DIM] > max_batch_size ||
      q.dimensions[CUDNN_SEQDATA_BEAM_DIM] > max_beam_size ||
      k.dimensions[CUDNN_SEQDATA_BEAM_DIM] > max_beam_size) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto cleanup;
  }
  if (q.dimensions[CUDNN_SEQDATA_TIME_DIM] > 4096 ||
      k.dimensions[CUDNN_SEQDATA_TIME_DIM] > 4096)
    status = CUDNN_STATUS_NOT_SUPPORTED;
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  if (attn_mode & CUDNN_ATTN_QUERYMAP_ONE_TO_ONE) {
    if (!attn_same_dim(&q, &k, CUDNN_SEQDATA_BEAM_DIM))
      status = CUDNN_STATUS_BAD_PARAM;
  } else if (k.dimensions[CUDNN_SEQDATA_BEAM_DIM] != 1) {
    status = CUDNN_STATUS_BAD_PARAM;
  }
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  if (q.sequence_length_count != o.sequence_length_count ||
      k.sequence_length_count != v.sequence_length_count ||
      memcmp(q.sequence_lengths, o.sequence_lengths,
             q.sequence_length_count * sizeof(int)) != 0 ||
      memcmp(k.sequence_lengths, v.sequence_lengths,
             k.sequence_length_count * sizeof(int)) != 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto cleanup;
  }

  const int value_width = v_proj_size > 0 ? v_proj_size : v_size;
  const int64_t output_width = o_proj_size > 0
                                   ? o_proj_size
                                   : (int64_t)n_heads * value_width;
  if (output_width <= 0 || output_width > INT_MAX ||
      o.dimensions[CUDNN_SEQDATA_VECT_DIM] != output_width ||
      (residuals && q_size != output_width)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto cleanup;
  }

  const int query_time_size = q.dimensions[CUDNN_SEQDATA_TIME_DIM];
  const int kv_time_size = k.dimensions[CUDNN_SEQDATA_TIME_DIM];
  int first_time = 0;
  int end_time = query_time_size;
  if (curr_idx >= 0) {
    if (curr_idx >= query_time_size) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto cleanup;
    }
    first_time = curr_idx;
    end_time = curr_idx + 1;
  }
  for (int time = first_time; time < end_time; ++time) {
    if (lo_window_idx[time] < 0 || hi_window_idx[time] < lo_window_idx[time]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto cleanup;
    }
  }

  size_t offsets[CUDNN_ATTN_WKIND_COUNT];
  size_t sizes[CUDNN_ATTN_WKIND_COUNT];
  size_t required_weight_bytes = 0;
  struct cudnnAttnStruct attn_snapshot = {
      .configured = true,
      .attn_mode = attn_mode,
      .n_heads = n_heads,
      .q_size = q_size,
      .k_size = k_size,
      .v_size = v_size,
      .q_proj_size = q_proj_size,
      .k_proj_size = k_proj_size,
      .v_proj_size = v_proj_size,
      .o_proj_size = o_proj_size};
  status = get_weight_layout(&attn_snapshot, offsets, sizes,
                             &required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (weight_size_in_bytes < required_weight_bytes ||
      (required_weight_bytes && !weights) ||
      (required_weight_bytes && ((uintptr_t)weights & 15u) != 0)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto cleanup;
  }

  status = attn_ensure_kernel(&module);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  uint64_t task_count = (uint64_t)q.dimensions[CUDNN_SEQDATA_BATCH_DIM] *
                        (uint64_t)q.dimensions[CUDNN_SEQDATA_BEAM_DIM] *
                        (uint64_t)output_width;
  if (task_count == 0 || task_count > NVK_CUDNN_ATTN_MAX_TASKS) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto cleanup;
  }
  const uint64_t max_tasks_per_launch =
      (uint64_t)module->max_grid_x * NVK_CUDNN_ATTN_F32_BLOCK_SIZE;
  if (!max_tasks_per_launch) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto cleanup;
  }

  const uint32_t kv_beam_size =
      (uint32_t)k.dimensions[CUDNN_SEQDATA_BEAM_DIM];
  const bool use_biases = (attn_mode & CUDNN_ATTN_ENABLE_PROJ_BIASES) != 0;
  for (int time = first_time; time < end_time; ++time) {
    nvk_cudnn_attn_f32_params params = {0};
    params.queries = (uint64_t)(uintptr_t)queries;
    params.keys = (uint64_t)(uintptr_t)keys;
    params.values = (uint64_t)(uintptr_t)values;
    params.residuals = (uint64_t)(uintptr_t)residuals;
    params.output = (uint64_t)(uintptr_t)out;
    params.weights = (uint64_t)(uintptr_t)weights;
    params.dev_seq_lengths_qo =
        (uint64_t)(uintptr_t)dev_seq_lengths_qo;
    params.dev_seq_lengths_kv =
        (uint64_t)(uintptr_t)dev_seq_lengths_kv;
    params.q_weight_offset = offsets[CUDNN_MH_ATTN_Q_WEIGHTS] / sizeof(float);
    params.k_weight_offset = offsets[CUDNN_MH_ATTN_K_WEIGHTS] / sizeof(float);
    params.v_weight_offset = offsets[CUDNN_MH_ATTN_V_WEIGHTS] / sizeof(float);
    params.o_weight_offset = offsets[CUDNN_MH_ATTN_O_WEIGHTS] / sizeof(float);
    params.q_bias_offset = offsets[CUDNN_MH_ATTN_Q_BIASES] / sizeof(float);
    params.k_bias_offset = offsets[CUDNN_MH_ATTN_K_BIASES] / sizeof(float);
    params.v_bias_offset = offsets[CUDNN_MH_ATTN_V_BIASES] / sizeof(float);
    params.o_bias_offset = offsets[CUDNN_MH_ATTN_O_BIASES] / sizeof(float);
    params.q_stride_time = q.strides[CUDNN_SEQDATA_TIME_DIM];
    params.q_stride_batch = q.strides[CUDNN_SEQDATA_BATCH_DIM];
    params.q_stride_beam = q.strides[CUDNN_SEQDATA_BEAM_DIM];
    params.q_stride_vect = q.strides[CUDNN_SEQDATA_VECT_DIM];
    params.k_stride_time = k.strides[CUDNN_SEQDATA_TIME_DIM];
    params.k_stride_batch = k.strides[CUDNN_SEQDATA_BATCH_DIM];
    params.k_stride_beam = k.strides[CUDNN_SEQDATA_BEAM_DIM];
    params.k_stride_vect = k.strides[CUDNN_SEQDATA_VECT_DIM];
    params.v_stride_time = v.strides[CUDNN_SEQDATA_TIME_DIM];
    params.v_stride_batch = v.strides[CUDNN_SEQDATA_BATCH_DIM];
    params.v_stride_beam = v.strides[CUDNN_SEQDATA_BEAM_DIM];
    params.v_stride_vect = v.strides[CUDNN_SEQDATA_VECT_DIM];
    params.o_stride_time = o.strides[CUDNN_SEQDATA_TIME_DIM];
    params.o_stride_batch = o.strides[CUDNN_SEQDATA_BATCH_DIM];
    params.o_stride_beam = o.strides[CUDNN_SEQDATA_BEAM_DIM];
    params.o_stride_vect = o.strides[CUDNN_SEQDATA_VECT_DIM];
    params.query_time_index = (uint32_t)time;
    params.q_time_size = (uint32_t)query_time_size;
    params.kv_time_size = (uint32_t)kv_time_size;
    params.batch_size = (uint32_t)q.dimensions[CUDNN_SEQDATA_BATCH_DIM];
    params.query_beam_size =
        (uint32_t)q.dimensions[CUDNN_SEQDATA_BEAM_DIM];
    params.kv_beam_size = kv_beam_size;
    params.q_size = (uint32_t)q_size;
    params.k_size = (uint32_t)k_size;
    params.v_size = (uint32_t)v_size;
    params.output_size = (uint32_t)output_width;
    params.n_heads = (uint32_t)n_heads;
    params.q_proj_size = (uint32_t)q_proj_size;
    params.k_proj_size = (uint32_t)k_proj_size;
    params.v_proj_size = (uint32_t)v_proj_size;
    params.o_proj_size = (uint32_t)o_proj_size;
    params.use_biases = use_biases ? 1u : 0u;
    params.lo_window = lo_window_idx[time];
    params.hi_window = hi_window_idx[time];
    params.sm_scaler = (float)sm_scaler;

    for (uint64_t base = 0; base < task_count;) {
      const uint64_t remaining = task_count - base;
      const uint64_t launch_count =
          remaining < max_tasks_per_launch ? remaining : max_tasks_per_launch;
      const uint64_t blocks64 =
          (launch_count + NVK_CUDNN_ATTN_F32_BLOCK_SIZE - 1u) /
          NVK_CUDNN_ATTN_F32_BLOCK_SIZE;
      if (!blocks64 || blocks64 > module->max_grid_x) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }
      params.base_index = base;
      void *kernel_params[] = {&params};
      const CUresult result = cuLaunchKernel(
          module->forward, (unsigned int)blocks64, 1, 1,
          NVK_CUDNN_ATTN_F32_BLOCK_SIZE, 1, 1, 0, (CUstream)stream,
          kernel_params, NULL);
      if (result != CUDA_SUCCESS) {
        status = attn_map_driver_error(result);
        goto cleanup;
      }
      base += blocks64 * NVK_CUDNN_ATTN_F32_BLOCK_SIZE;
    }
  }
  status = CUDNN_STATUS_SUCCESS;

cleanup:
  attn_free_seq_info(&q);
  attn_free_seq_info(&k);
  attn_free_seq_info(&v);
  attn_free_seq_info(&o);
  return attn_record(status, "cudnnMultiHeadAttnForward");
}
