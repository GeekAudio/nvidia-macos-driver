#define _DARWIN_C_SOURCE 1
#include "cudnn_attn_training_internal.h"
#include "cudnn_api_lock.h"
#include "cuda_subset.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/mha_training_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_MHA_TRAINING_CUBIN_ENV "NVK_CUDNN_MHA_TRAINING_F32_CUBIN"
#define NVK_MHA_TRAINING_MAX_TIME 4096
#define NVK_MHA_TRAINING_MAX_VECTOR 2048
#define NVK_MHA_TRAINING_MAX_HEADS 64
#define NVK_MHA_TRAINING_MAX_BATCH 128
#define NVK_MHA_TRAINING_MAX_RESERVE (512u * 1024u * 1024u)

struct mha_seq_snapshot {
  cudnnDataType_t data_type;
  int dimensions[CUDNN_SEQDATA_DIM_COUNT];
  cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT];
  size_t length_count;
  int *lengths;
};

struct mha_reserve_layout {
  size_t queries_projected;
  size_t keys_projected;
  size_t values_projected;
  size_t probabilities;
  size_t contexts;
  size_t dcontexts;
  size_t dscores;
  size_t dq_heads;
  size_t dk_heads;
  size_t dv_heads;
  size_t total;
};

struct mha_weight_layout {
  size_t q;
  size_t k;
  size_t v;
  size_t o;
  size_t q_bias;
  size_t k_bias;
  size_t v_bias;
  size_t o_bias;
  size_t total_elements;
};

struct mha_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction project_kv;
  CUfunction forward;
  CUfunction output;
  CUfunction backward_query;
  CUfunction backward_kv;
  CUfunction reduce_queries;
  CUfunction reduce_keys;
  CUfunction reduce_values;
  CUfunction backward_weights;
  uint32_t max_grid_x;
  struct mha_module_cache *next;
};

struct mha_training_record {
  cudnnAttnDescriptor_t attn_desc;
  void *reserve;
  size_t reserve_size;
  size_t weight_size;
  const void *queries;
  const void *keys;
  const void *values;
  const void *weights;
  const void *query_lengths_device;
  const void *key_lengths_device;
  CUcontext context;
  unsigned long long context_id;
  CUstream stream;
  unsigned attn_mode;
  int heads;
  int query_size;
  int key_size;
  int value_size;
  int query_projection_size;
  int key_projection_size;
  int value_projection_size;
  int output_size;
  int max_query_time;
  int max_key_time;
  int max_batch;
  double scale;
  bool use_projection_biases;
  struct mha_weight_layout weights_layout;
  int *window_lo;
  int *window_hi;
  size_t window_count;
  struct mha_seq_snapshot q;
  struct mha_seq_snapshot k;
  struct mha_seq_snapshot v;
  struct mha_seq_snapshot o;
  struct mha_reserve_layout layout;
  bool forward_submitted;
  bool backward_data_submitted;
  bool backward_weights_submitted;
  struct mha_training_record *next;
};

static pthread_mutex_t g_mha_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_mha_records_lock = PTHREAD_MUTEX_INITIALIZER;
static struct mha_module_cache *g_mha_modules;
static struct mha_training_record *g_mha_records;

static bool checked_mul_size(size_t a, size_t b, size_t *out) {
  if (!out || (b && a > SIZE_MAX / b)) return false;
  *out = a * b;
  return true;
}

static bool checked_add_size(size_t a, size_t b, size_t *out) {
  if (!out || a > SIZE_MAX - b) return false;
  *out = a + b;
  return true;
}

static bool align16_size(size_t value, size_t *out) {
  size_t added = 0;
  if (!checked_add_size(value, 15u, &added)) return false;
  *out = added & ~(size_t)15u;
  return true;
}

static cudnnStatus_t finish(cudnnStatus_t status, const char *operation) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static cudnnStatus_t map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS: return CUDNN_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY: return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT: return CUDNN_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED: return CUDNN_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_IMAGE:
  case CUDA_ERROR_INVALID_PTX: return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND: return CUDNN_STATUS_BAD_PARAM;
  default: return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

static bool descriptor_supported(const cudnnAttnDescriptor_t descriptor,
                                 unsigned *mode, int *heads, double *scale,
                                 int *q_size, int *k_size, int *v_size,
                                 int *q_proj, int *k_proj, int *v_proj,
                                 int *o_size, int *max_q, int *max_k,
                                 int *max_batch, int *max_beam) {
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  cudnnDataType_t compute_type = (cudnnDataType_t)-1;
  cudnnMathType_t math_type = (cudnnMathType_t)-1;
  cudnnDropoutDescriptor_t attn_dropout = NULL, post_dropout = NULL;
  if (cudnnGetAttnDescriptor(descriptor, mode, heads, scale, &data_type,
                             &compute_type, &math_type, &attn_dropout,
                             &post_dropout, q_size, k_size, v_size, q_proj,
                             k_proj, v_proj, o_size, max_q, max_k,
                             max_batch, max_beam) != CUDNN_STATUS_SUCCESS)
    return false;
  return data_type == CUDNN_DATA_FLOAT && compute_type == CUDNN_DATA_FLOAT &&
         (math_type == CUDNN_DEFAULT_MATH ||
          math_type == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION) &&
         !attn_dropout && !post_dropout && *q_proj >= 0 &&
         *q_proj == *k_proj && *v_proj >= 0 &&
         (*q_proj != 0 || *q_size == *k_size) && *o_size > 0 && *heads > 0 &&
         *heads <= NVK_MHA_TRAINING_MAX_HEADS && *q_size > 0 &&
         *q_size <= NVK_MHA_TRAINING_MAX_VECTOR && *k_size > 0 &&
         *k_size <= NVK_MHA_TRAINING_MAX_VECTOR && *v_size > 0 &&
         *v_size <= NVK_MHA_TRAINING_MAX_VECTOR &&
         *q_proj <= NVK_MHA_TRAINING_MAX_VECTOR &&
         *k_proj <= NVK_MHA_TRAINING_MAX_VECTOR &&
         *v_proj <= NVK_MHA_TRAINING_MAX_VECTOR &&
         *o_size <= NVK_MHA_TRAINING_MAX_VECTOR && *max_q > 0 &&
         *max_q <= NVK_MHA_TRAINING_MAX_TIME && *max_k > 0 &&
         *max_k <= NVK_MHA_TRAINING_MAX_TIME && *max_batch > 0 &&
         *max_batch <= NVK_MHA_TRAINING_MAX_BATCH && *max_beam == 1 &&
         (*mode & ~(CUDNN_ATTN_QUERYMAP_ONE_TO_ONE |
                    CUDNN_ATTN_ENABLE_PROJ_BIASES)) == 0;
}

static bool reserve_layout_for(size_t batch, size_t query_time,
                               size_t key_time, size_t heads,
                               size_t query_size, size_t key_size,
                               size_t value_size, size_t query_projection_size,
                               size_t key_projection_size,
                               size_t value_projection_size,
                               struct mha_reserve_layout *layout) {
  const size_t q_width = query_projection_size ? query_projection_size : query_size;
  const size_t k_width = key_projection_size ? key_projection_size : key_size;
  const size_t v_width = value_projection_size ? value_projection_size : value_size;
  size_t rows, p_count, c_count, q_count, k_count, v_count, bytes;
  size_t cursor = 0;
  if (!layout || !checked_mul_size(batch, query_time, &rows) ||
      !checked_mul_size(rows, heads, &rows) ||
      !checked_mul_size(rows, key_time, &p_count) ||
      !checked_mul_size(rows, v_width, &c_count) ||
      !checked_mul_size(rows, q_width, &q_count) ||
      !checked_mul_size(batch, key_time, &rows) ||
      !checked_mul_size(rows, heads, &rows) ||
      !checked_mul_size(rows, k_width, &k_count) ||
      !checked_mul_size(rows, v_width, &v_count)) return false;
  memset(layout, 0, sizeof(*layout));
#define RESERVE_SEGMENT(field, elements)                                      \
  do {                                                                         \
    if (!align16_size(cursor, &cursor)) return false;                          \
    layout->field = cursor;                                                    \
    if (!checked_mul_size((elements), sizeof(float), &bytes) ||                \
        !checked_add_size(cursor, bytes, &cursor)) return false;                \
  } while (0)
  RESERVE_SEGMENT(queries_projected, q_count);
  RESERVE_SEGMENT(keys_projected, k_count);
  RESERVE_SEGMENT(values_projected, v_count);
  RESERVE_SEGMENT(probabilities, p_count);
  RESERVE_SEGMENT(contexts, c_count);
  RESERVE_SEGMENT(dcontexts, c_count);
  RESERVE_SEGMENT(dscores, p_count);
  RESERVE_SEGMENT(dq_heads, q_count);
  RESERVE_SEGMENT(dk_heads, k_count);
  RESERVE_SEGMENT(dv_heads, v_count);
#undef RESERVE_SEGMENT
  if (!align16_size(cursor, &layout->total) ||
      layout->total > NVK_MHA_TRAINING_MAX_RESERVE) return false;
  return layout->total > 0;
}

static void free_seq(struct mha_seq_snapshot *seq) {
  if (!seq) return;
  free(seq->lengths);
  memset(seq, 0, sizeof(*seq));
}

static cudnnStatus_t read_seq(cudnnSeqDataDescriptor_t descriptor,
                              struct mha_seq_snapshot *seq) {
  if (!descriptor || !seq) return CUDNN_STATUS_BAD_PARAM;
  memset(seq, 0, sizeof(*seq));
  int dimension_count = 0;
  cudnnStatus_t status = cudnnGetSeqDataDescriptor(
      descriptor, &seq->data_type, &dimension_count, CUDNN_SEQDATA_DIM_COUNT,
      seq->dimensions, seq->axes, &seq->length_count, 0, NULL, NULL);
  if (status != CUDNN_STATUS_SUCCESS) return status;
  if (dimension_count != CUDNN_SEQDATA_DIM_COUNT ||
      seq->axes[0] != CUDNN_SEQDATA_TIME_DIM ||
      seq->axes[1] != CUDNN_SEQDATA_BATCH_DIM ||
      seq->axes[2] != CUDNN_SEQDATA_BEAM_DIM ||
      seq->axes[3] != CUDNN_SEQDATA_VECT_DIM ||
      seq->dimensions[CUDNN_SEQDATA_TIME_DIM] <= 0 ||
      seq->dimensions[CUDNN_SEQDATA_TIME_DIM] > NVK_MHA_TRAINING_MAX_TIME ||
      seq->dimensions[CUDNN_SEQDATA_BATCH_DIM] <= 0 ||
      seq->dimensions[CUDNN_SEQDATA_BATCH_DIM] > NVK_MHA_TRAINING_MAX_BATCH ||
      seq->dimensions[CUDNN_SEQDATA_BEAM_DIM] != 1 ||
      seq->dimensions[CUDNN_SEQDATA_VECT_DIM] <= 0 ||
      seq->dimensions[CUDNN_SEQDATA_VECT_DIM] > NVK_MHA_TRAINING_MAX_VECTOR ||
      seq->length_count != (size_t)seq->dimensions[CUDNN_SEQDATA_BATCH_DIM])
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (seq->length_count > SIZE_MAX / sizeof(int))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  seq->lengths = malloc(seq->length_count * sizeof(int));
  if (!seq->lengths) return CUDNN_STATUS_ALLOC_FAILED;
  status = cudnnGetSeqDataDescriptor(
      descriptor, &seq->data_type, &dimension_count, CUDNN_SEQDATA_DIM_COUNT,
      seq->dimensions, seq->axes, &seq->length_count, seq->length_count,
      seq->lengths, NULL);
  if (status != CUDNN_STATUS_SUCCESS) {
    free_seq(seq);
    return status;
  }
  for (size_t i = 0; i < seq->length_count; ++i) {
    if (seq->lengths[i] < 0 ||
        seq->lengths[i] > seq->dimensions[CUDNN_SEQDATA_TIME_DIM]) {
      free_seq(seq);
      return CUDNN_STATUS_BAD_PARAM;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static bool same_seq_info(const struct mha_seq_snapshot *a,
                          const struct mha_seq_snapshot *b) {
  if (a->data_type != b->data_type || a->length_count != b->length_count)
    return false;
  for (int i = 0; i < CUDNN_SEQDATA_DIM_COUNT; ++i) {
    if (a->dimensions[i] != b->dimensions[i] || a->axes[i] != b->axes[i])
      return false;
  }
  return memcmp(a->lengths, b->lengths,
                a->length_count * sizeof(int)) == 0;
}

static cudnnStatus_t check_seq_matches(cudnnSeqDataDescriptor_t descriptor,
                                       const struct mha_seq_snapshot *expected) {
  struct mha_seq_snapshot actual = {0};
  cudnnStatus_t status = read_seq(descriptor, &actual);
  if (status == CUDNN_STATUS_SUCCESS && !same_seq_info(&actual, expected))
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
  free_seq(&actual);
  return status;
}

static cudnnStatus_t required_data_bytes(size_t a, size_t b, size_t c,
                                         size_t *bytes) {
  size_t elements = 0;
  if (!checked_mul_size(a, b, &elements) ||
      !checked_mul_size(elements, c, &elements) ||
      !checked_mul_size(elements, sizeof(float), bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_device_range(const void *pointer, size_t bytes) {
  if (!pointer || bytes == 0) return CUDNN_STATUS_BAD_PARAM;
  CUdeviceptr base = 0;
  size_t allocation_size = 0;
  CUresult result = cuMemGetAddressRange_v2(
      &base, &allocation_size, (CUdeviceptr)(uintptr_t)pointer);
  if (result != CUDA_SUCCESS) return map_driver_error(result);
  const uint64_t address = (uint64_t)(uintptr_t)pointer;
  if (address < base || address - base > allocation_size ||
      bytes > allocation_size - (size_t)(address - base))
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  return CUDNN_STATUS_SUCCESS;
}

static bool ranges_overlap(const void *a, size_t a_bytes,
                           const void *b, size_t b_bytes) {
  const uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
  if (a_bytes > UINTPTR_MAX - ap || b_bytes > UINTPTR_MAX - bp) return true;
  return ap < bp + b_bytes && bp < ap + a_bytes;
}

static void free_record(struct mha_training_record *record) {
  if (!record) return;
  free_seq(&record->q); free_seq(&record->k); free_seq(&record->v); free_seq(&record->o);
  free(record->window_lo); free(record->window_hi); free(record);
}

static struct mha_training_record *find_record(void *reserve) {
  for (struct mha_training_record *r = g_mha_records; r; r = r->next)
    if (r->reserve == reserve) return r;
  return NULL;
}

static void remove_record(struct mha_training_record *record) {
  struct mha_training_record **link = &g_mha_records;
  while (*link && *link != record) link = &(*link)->next;
  if (*link == record) *link = record->next;
}

static void prune_completed_records_locked(CUcontext current_context,
                                            unsigned long long current_id) {
  struct mha_training_record **link = &g_mha_records;
  while (*link) {
    struct mha_training_record *record = *link;
    if (record->context != current_context ||
        record->context_id != current_id) {
      unsigned long long live_id = 0;
      const CUresult live = cuCtxGetId(record->context, &live_id);
      if (live == CUDA_ERROR_INVALID_CONTEXT || live == CUDA_ERROR_INVALID_HANDLE ||
          (live == CUDA_SUCCESS && live_id != record->context_id)) {
        *link = record->next;
        free_record(record);
        continue;
      }
      link = &record->next;
      continue;
    }
    if (!record->backward_weights_submitted) {
      link = &record->next;
      continue;
    }
    const CUresult result = cuStreamQuery(record->stream);
    if (result == CUDA_SUCCESS || result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE) {
      *link = record->next;
      free_record(record);
      continue;
    }
    link = &record->next;
  }
}

static bool find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_MHA_TRAINING_CUBIN_ENV);
  if (override && *override) {
    const int n = snprintf(path, capacity, "%s", override);
    return n >= 0 && (size_t)n < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnMultiHeadAttnBackwardWeights,
             &info) == 0 || !info.dli_fname) return false;
  char library_path[PATH_MAX];
  const size_t n = strlen(info.dli_fname);
  if (n >= sizeof(library_path)) return false;
  memcpy(library_path, info.dli_fname, n + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash) return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/mha_training_f32.sm_86.cubin",
      "../../kernels/cudnn/mha_training_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/mha_training_f32.sm_86.cubin",
      "kernels/cudnn/mha_training_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/mha_training_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length = snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t check_kernel_abi(CUfunction function) {
  uint32_t count = 0;
  size_t offset = 0, size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &count);
  if (result == CUDA_SUCCESS && count == 1)
    result = cuFuncGetParamInfo(function, 0, &offset, &size);
  if (result != CUDA_SUCCESS) return map_driver_error(result);
  return count == 1 && offset == 0 &&
                 size == sizeof(nvk_cudnn_mha_training_f32_params)
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
}

static cudnnStatus_t ensure_module(struct mha_module_cache **out) {
  if (!out) return CUDNN_STATUS_BAD_PARAM;
  *out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS) return map_driver_error(result);
  if (!context) return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS) return map_driver_error(result);

  pthread_mutex_lock(&g_mha_lock);
  struct mha_module_cache **link = &g_mha_modules;
  while (*link) {
    struct mha_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult live = cuCtxGetId(entry->context, &live_id);
    if (live == CUDA_ERROR_INVALID_CONTEXT || live == CUDA_ERROR_INVALID_HANDLE ||
        (live == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
      continue;
    }
    if (entry->context == context && entry->context_id == context_id) {
      *out = entry;
      pthread_mutex_unlock(&g_mha_lock);
      return CUDNN_STATUS_SUCCESS;
    }
    link = &entry->next;
  }
  char path[PATH_MAX];
  if (!find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_mha_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  struct mha_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_mha_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
#define GET_KERNEL(field, symbol)                                              \
  do {                                                                         \
    if (result == CUDA_SUCCESS)                                                \
      result = cuModuleGetFunction(&entry->field, entry->module, symbol);       \
    if (result == CUDA_SUCCESS) {                                               \
      const cudnnStatus_t abi_status = check_kernel_abi(entry->field);          \
      if (abi_status != CUDNN_STATUS_SUCCESS) {                                 \
        if (entry->module) (void)cuModuleUnload(entry->module);                 \
        free(entry);                                                            \
        pthread_mutex_unlock(&g_mha_lock);                                      \
        return abi_status;                                                      \
      }                                                                         \
    }                                                                           \
  } while (0)
  GET_KERNEL(project_kv, NVK_CUDNN_MHA_TRAINING_KERNEL_PROJECT_KV);
  GET_KERNEL(forward, NVK_CUDNN_MHA_TRAINING_KERNEL_FORWARD);
  GET_KERNEL(output, NVK_CUDNN_MHA_TRAINING_KERNEL_OUTPUT);
  GET_KERNEL(backward_query, NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_QUERY);
  GET_KERNEL(backward_kv, NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_KV);
  GET_KERNEL(reduce_queries, NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_REDUCE_Q);
  GET_KERNEL(reduce_keys, NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_REDUCE_K);
  GET_KERNEL(reduce_values, NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_REDUCE_V);
  GET_KERNEL(backward_weights, NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_WEIGHTS);
#undef GET_KERNEL
  if (result != CUDA_SUCCESS) {
    if (entry->module) (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_mha_lock);
    return map_driver_error(result);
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
  if (result != CUDA_SUCCESS || max_grid_x <= 0 ||
      max_threads < (int)NVK_CUDNN_MHA_TRAINING_BLOCK_SIZE) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_mha_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_mha_modules;
  g_mha_modules = entry;
  *out = entry;
  pthread_mutex_unlock(&g_mha_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t launch(CUfunction function, uint64_t tasks,
                            uint32_t max_grid_x, CUstream stream,
                            nvk_cudnn_mha_training_f32_params *params) {
  if (!tasks) return CUDNN_STATUS_SUCCESS;
  const uint64_t grid = (tasks + NVK_CUDNN_MHA_TRAINING_BLOCK_SIZE - 1u) /
                        NVK_CUDNN_MHA_TRAINING_BLOCK_SIZE;
  if (grid > max_grid_x || grid > UINT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {params};
  return map_driver_error(cuLaunchKernel(function, (unsigned)grid, 1, 1,
                                         NVK_CUDNN_MHA_TRAINING_BLOCK_SIZE,
                                         1, 1, 0, stream, arguments, NULL));
}

static cudnnStatus_t get_context_and_stream(cudnnHandle_t handle,
                                            CUcontext *context,
                                            unsigned long long *context_id,
                                            CUstream *stream) {
  cudaStream_t cuda_stream = NULL;
  cudnnStatus_t status = cudnnGetStream(handle, &cuda_stream);
  if (status != CUDNN_STATUS_SUCCESS) return status;
  CUresult result = cuCtxGetCurrent(context);
  if (result == CUDA_SUCCESS && !*context) return CUDNN_STATUS_NOT_INITIALIZED;
  if (result == CUDA_SUCCESS) result = cuCtxGetId(*context, context_id);
  if (result != CUDA_SUCCESS) return map_driver_error(result);
  *stream = (CUstream)cuda_stream;
  return CUDNN_STATUS_SUCCESS;
}

static bool append_weight_block(size_t *cursor, size_t heads, size_t rows,
                                size_t columns, bool enabled,
                                size_t *offset) {
  size_t count = 0;
  if (!cursor || !offset) return false;
  *offset = *cursor;
  if (!enabled) return true;
  return checked_mul_size(heads, rows, &count) &&
         checked_mul_size(count, columns, &count) &&
         checked_add_size(*cursor, count, cursor);
}

static bool build_weight_layout(struct mha_training_record *r) {
  if (!r || r->heads <= 0 || r->query_size <= 0 || r->key_size <= 0 ||
      r->value_size <= 0 || r->query_projection_size < 0 ||
      r->key_projection_size < 0 || r->value_projection_size < 0 ||
      r->output_size <= 0)
    return false;
  const size_t heads = (size_t)r->heads;
  const size_t q_width = (size_t)r->query_projection_size;
  const size_t k_width = (size_t)r->key_projection_size;
  const size_t v_width = (size_t)(r->value_projection_size
                                      ? r->value_projection_size
                                      : r->value_size);
  size_t cursor = 0;
  struct mha_weight_layout layout = {0};
  if (!append_weight_block(&cursor, heads, q_width,
                           (size_t)r->query_size, q_width != 0, &layout.q) ||
      !append_weight_block(&cursor, heads, k_width,
                           (size_t)r->key_size, k_width != 0, &layout.k) ||
      !append_weight_block(&cursor, heads, (size_t)r->value_projection_size,
                           (size_t)r->value_size,
                           r->value_projection_size != 0, &layout.v) ||
      !append_weight_block(&cursor, heads, (size_t)r->output_size, v_width,
                           true, &layout.o) ||
      !append_weight_block(&cursor, heads, q_width, 1,
                           r->use_projection_biases && q_width != 0,
                           &layout.q_bias) ||
      !append_weight_block(&cursor, heads, k_width, 1,
                           r->use_projection_biases && k_width != 0,
                           &layout.k_bias) ||
      !append_weight_block(&cursor, heads,
                           (size_t)r->value_projection_size, 1,
                           r->use_projection_biases && r->value_projection_size != 0,
                           &layout.v_bias) ||
      !append_weight_block(&cursor, heads, (size_t)r->output_size, 1,
                           r->use_projection_biases, &layout.o_bias) ||
      cursor > SIZE_MAX / sizeof(float))
    return false;
  layout.total_elements = cursor;
  r->weights_layout = layout;
  return true;
}

static cudnnStatus_t record_attn_descriptor(struct mha_training_record *record,
                                             cudnnAttnDescriptor_t desc) {
  unsigned mode = 0;
  int heads = 0, qs = 0, ks = 0, vs = 0, os = 0, maxq = 0, maxk = 0;
  int maxb = 0, maxbeam = 0, qproj = 0, kproj = 0, vproj = 0;
  double scale = 0.0;
  if (!descriptor_supported(desc, &mode, &heads, &scale, &qs, &ks, &vs,
                            &qproj, &kproj, &vproj, &os, &maxq, &maxk, &maxb,
                            &maxbeam))
    return CUDNN_STATUS_NOT_SUPPORTED;
  record->attn_desc = desc;
  record->attn_mode = mode;
  record->heads = heads;
  record->query_size = qs;
  record->key_size = ks;
  record->value_size = vs;
  record->query_projection_size = qproj;
  record->key_projection_size = kproj;
  record->value_projection_size = vproj;
  record->output_size = os;
  record->max_query_time = maxq;
  record->max_key_time = maxk;
  record->max_batch = maxb;
  record->scale = scale;
  record->use_projection_biases = (mode & CUDNN_ATTN_ENABLE_PROJ_BIASES) != 0;
  if (!build_weight_layout(record)) return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return reserve_layout_for((size_t)maxb, (size_t)maxq, (size_t)maxk,
                            (size_t)heads, (size_t)qs, (size_t)ks,
                            (size_t)vs, (size_t)qproj, (size_t)kproj,
                            (size_t)vproj, &record->layout)
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
}

static size_t attn_weight_bytes(const struct mha_training_record *r) {
  if (!r || r->weights_layout.total_elements > SIZE_MAX / sizeof(float))
    return 0;
  return r->weights_layout.total_elements * sizeof(float);
}

static cudnnStatus_t validate_shapes(const struct mha_training_record *r) {
  if (r->q.data_type != CUDNN_DATA_FLOAT || r->k.data_type != CUDNN_DATA_FLOAT ||
      r->v.data_type != CUDNN_DATA_FLOAT || r->o.data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  const int qtime = r->q.dimensions[CUDNN_SEQDATA_TIME_DIM];
  const int ktime = r->k.dimensions[CUDNN_SEQDATA_TIME_DIM];
  const int batch = r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM];
  if (qtime > r->max_query_time || ktime > r->max_key_time ||
      batch > r->max_batch ||
      r->q.dimensions[CUDNN_SEQDATA_VECT_DIM] != r->query_size ||
      r->k.dimensions[CUDNN_SEQDATA_VECT_DIM] != r->key_size ||
      r->v.dimensions[CUDNN_SEQDATA_VECT_DIM] != r->value_size ||
      r->o.dimensions[CUDNN_SEQDATA_VECT_DIM] != r->output_size ||
      r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM] != batch ||
      r->k.dimensions[CUDNN_SEQDATA_BATCH_DIM] != batch ||
      r->v.dimensions[CUDNN_SEQDATA_BATCH_DIM] != batch ||
      r->o.dimensions[CUDNN_SEQDATA_BATCH_DIM] != batch ||
      r->q.dimensions[CUDNN_SEQDATA_TIME_DIM] !=
          r->o.dimensions[CUDNN_SEQDATA_TIME_DIM] ||
      r->k.dimensions[CUDNN_SEQDATA_TIME_DIM] !=
          r->v.dimensions[CUDNN_SEQDATA_TIME_DIM] ||
      memcmp(r->q.lengths, r->o.lengths, r->q.length_count * sizeof(int)) != 0 ||
      memcmp(r->k.lengths, r->v.lengths, r->k.length_count * sizeof(int)) != 0)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
  if (r->use_projection_biases !=
      ((r->attn_mode & CUDNN_ATTN_ENABLE_PROJ_BIASES) != 0))
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_mha_training_reserve_size(
    const cudnnAttnDescriptor_t attn_desc, size_t *reserve_size) {
  if (!reserve_size) return CUDNN_STATUS_BAD_PARAM;
  struct mha_training_record descriptor = {0};
  cudnnStatus_t status = record_attn_descriptor(&descriptor, attn_desc);
  if (status == CUDNN_STATUS_SUCCESS) *reserve_size = descriptor.layout.total;
  return status;
}

static nvk_cudnn_mha_training_f32_params make_params(
    const struct mha_training_record *r, void *reserve) {
  nvk_cudnn_mha_training_f32_params p = {0};
  p.queries = (uint64_t)(uintptr_t)r->queries;
  p.keys = (uint64_t)(uintptr_t)r->keys;
  p.values = (uint64_t)(uintptr_t)r->values;
  p.output = 0;
  p.weights = (uint64_t)(uintptr_t)r->weights;
  p.query_lengths = (uint64_t)(uintptr_t)r->query_lengths_device;
  p.key_lengths = (uint64_t)(uintptr_t)r->key_lengths_device;
  const uintptr_t base = (uintptr_t)reserve;
  p.queries_projected = base + r->layout.queries_projected;
  p.keys_projected = base + r->layout.keys_projected;
  p.values_projected = base + r->layout.values_projected;
  p.probabilities = base + r->layout.probabilities;
  p.contexts = base + r->layout.contexts;
  p.dcontexts = base + r->layout.dcontexts;
  p.dscores = base + r->layout.dscores;
  p.dq_heads = base + r->layout.dq_heads;
  p.dk_heads = base + r->layout.dk_heads;
  p.dv_heads = base + r->layout.dv_heads;
  p.q_matrix_offset = r->weights_layout.q;
  p.k_matrix_offset = r->weights_layout.k;
  p.v_matrix_offset = r->weights_layout.v;
  p.o_matrix_offset = r->weights_layout.o;
  p.q_bias_offset = r->weights_layout.q_bias;
  p.k_bias_offset = r->weights_layout.k_bias;
  p.v_bias_offset = r->weights_layout.v_bias;
  p.o_bias_offset = r->weights_layout.o_bias;
  p.batch_size = (uint32_t)r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM];
  p.query_time_size = (uint32_t)r->q.dimensions[CUDNN_SEQDATA_TIME_DIM];
  p.key_time_size = (uint32_t)r->k.dimensions[CUDNN_SEQDATA_TIME_DIM];
  p.head_count = (uint32_t)r->heads;
  p.query_size = (uint32_t)r->query_size;
  p.key_size = (uint32_t)r->key_size;
  p.value_size = (uint32_t)r->value_size;
  p.output_size = (uint32_t)r->output_size;
  p.query_projection_size = (uint32_t)r->query_projection_size;
  p.key_projection_size = (uint32_t)r->key_projection_size;
  p.value_projection_size = (uint32_t)r->value_projection_size;
  p.use_projection_biases = r->use_projection_biases ? 1u : 0u;
  p.scale = (float)r->scale;
  return p;
}

cudnnStatus_t nvk_cudnn_mha_training_forward(
    cudnnHandle_t handle, const cudnnAttnDescriptor_t attn_desc, int curr_idx,
    const int lo_window_idx[], const int hi_window_idx[],
    const int dev_seq_lengths_qo[], const int dev_seq_lengths_kv[],
    const cudnnSeqDataDescriptor_t q_desc, const void *queries,
    const void *residuals, const cudnnSeqDataDescriptor_t k_desc,
    const void *keys, const cudnnSeqDataDescriptor_t v_desc,
    const void *values, const cudnnSeqDataDescriptor_t o_desc, void *out,
    size_t weight_size_in_bytes, const void *weights,
    size_t work_space_size_in_bytes, void *work_space,
    size_t reserve_space_size_in_bytes, void *reserve_space) {
  struct mha_training_record *record = calloc(1, sizeof(*record));
  if (!record) return finish(CUDNN_STATUS_ALLOC_FAILED, "cudnnMultiHeadAttnForward");
  cudnnStatus_t status = record_attn_descriptor(record, attn_desc);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  if (curr_idx >= 0) { status = CUDNN_STATUS_NOT_SUPPORTED; goto done; }
  if (!lo_window_idx || !hi_window_idx || !dev_seq_lengths_qo ||
      !dev_seq_lengths_kv || !queries || !keys || !values || !out ||
      !weights || !reserve_space ||
      (work_space_size_in_bytes != 0 || work_space) ||
      reserve_space_size_in_bytes < record->layout.total ||
      weight_size_in_bytes < attn_weight_bytes(record) ||
      ((uintptr_t)reserve_space & 15u) != 0 || ((uintptr_t)weights & 15u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if ((((uintptr_t)queries | (uintptr_t)keys | (uintptr_t)values |
        (uintptr_t)out | (uintptr_t)dev_seq_lengths_qo |
        (uintptr_t)dev_seq_lengths_kv | (uintptr_t)residuals) & 3u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  status = read_seq((cudnnSeqDataDescriptor_t)q_desc, &record->q);
  if (status == CUDNN_STATUS_SUCCESS)
    status = read_seq((cudnnSeqDataDescriptor_t)k_desc, &record->k);
  if (status == CUDNN_STATUS_SUCCESS)
    status = read_seq((cudnnSeqDataDescriptor_t)v_desc, &record->v);
  if (status == CUDNN_STATUS_SUCCESS)
    status = read_seq((cudnnSeqDataDescriptor_t)o_desc, &record->o);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_shapes(record);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  const size_t qtime = (size_t)record->q.dimensions[CUDNN_SEQDATA_TIME_DIM];
  const size_t ktime = (size_t)record->k.dimensions[CUDNN_SEQDATA_TIME_DIM];
  const size_t batch = (size_t)record->q.dimensions[CUDNN_SEQDATA_BATCH_DIM];
  for (size_t qi = 0; qi < qtime; ++qi) {
    if (lo_window_idx[qi] < 0 || hi_window_idx[qi] < lo_window_idx[qi]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  record->window_lo = malloc(qtime * sizeof(int));
  record->window_hi = malloc(qtime * sizeof(int));
  if (!record->window_lo || !record->window_hi) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  memcpy(record->window_lo, lo_window_idx, qtime * sizeof(int));
  memcpy(record->window_hi, hi_window_idx, qtime * sizeof(int));
  record->window_count = qtime;
  record->queries = queries; record->keys = keys; record->values = values;
  record->weights = weights; record->reserve = reserve_space;
  record->reserve_size = reserve_space_size_in_bytes;
  record->weight_size = weight_size_in_bytes;
  record->query_lengths_device = dev_seq_lengths_qo;
  record->key_lengths_device = dev_seq_lengths_kv;

  if (residuals && record->query_size != record->output_size) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  size_t qbytes = 0, kbytes = 0, vbytes = 0, obytes = 0, lbytes = 0;
  status = required_data_bytes(batch, qtime, (size_t)record->query_size, &qbytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = required_data_bytes(batch, ktime, (size_t)record->key_size, &kbytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = required_data_bytes(batch, ktime, (size_t)record->value_size, &vbytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = required_data_bytes(batch, qtime, (size_t)record->output_size, &obytes);
  if (!checked_mul_size(batch, sizeof(int32_t), &lbytes))
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(queries, qbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(keys, kbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(values, vbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(out, obytes);
  if (status == CUDNN_STATUS_SUCCESS && residuals)
    status = validate_device_range(residuals, obytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(weights, attn_weight_bytes(record));
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(reserve_space, record->layout.total);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dev_seq_lengths_qo, lbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dev_seq_lengths_kv, lbytes);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  if (ranges_overlap(reserve_space, record->layout.total, queries, qbytes) ||
      ranges_overlap(reserve_space, record->layout.total, keys, kbytes) ||
      ranges_overlap(reserve_space, record->layout.total, values, vbytes) ||
      ranges_overlap(reserve_space, record->layout.total, weights, attn_weight_bytes(record)) ||
      ranges_overlap(reserve_space, record->layout.total, out, obytes) ||
      ranges_overlap(out, obytes, queries, qbytes) ||
      ranges_overlap(out, obytes, keys, kbytes) ||
      ranges_overlap(out, obytes, values, vbytes) ||
      ranges_overlap(out, obytes, weights, attn_weight_bytes(record)) ||
      ranges_overlap(out, obytes, dev_seq_lengths_qo, lbytes) ||
      ranges_overlap(out, obytes, dev_seq_lengths_kv, lbytes) ||
      (residuals && ranges_overlap(out, obytes, residuals, obytes) &&
       out != residuals) ||
      (residuals && ranges_overlap(reserve_space, record->layout.total, residuals, obytes))) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = get_context_and_stream(handle, &record->context, &record->context_id,
                                  &record->stream);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  struct mha_module_cache *module = NULL;
  status = ensure_module(&module);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  record->next = NULL;
  pthread_mutex_lock(&g_mha_records_lock);
  prune_completed_records_locked(record->context, record->context_id);
  struct mha_training_record *old = find_record(reserve_space);
  if (old && (old->context != record->context ||
              old->context_id != record->context_id ||
              old->stream != record->stream ||
              (old->backward_data_submitted &&
               !old->backward_weights_submitted))) {
    pthread_mutex_unlock(&g_mha_records_lock);
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (old) {
    remove_record(old);
    free_record(old);
  }
  record->next = g_mha_records;
  g_mha_records = record;

  nvk_cudnn_mha_training_f32_params p = make_params(record, reserve_space);
  p.output = (uint64_t)(uintptr_t)out;
  p.residuals = (uint64_t)(uintptr_t)residuals;
  const uint64_t attn_tasks = (uint64_t)batch * (uint64_t)record->heads;
  const uint64_t kv_projection_tasks =
      (uint64_t)batch *
      (uint64_t)record->k.dimensions[CUDNN_SEQDATA_TIME_DIM] *
      (uint64_t)record->heads;
  const uint64_t output_tasks = (uint64_t)batch * (uint64_t)record->output_size;
  status = launch(module->project_kv, kv_projection_tasks,
                  module->max_grid_x, record->stream, &p);
  for (uint32_t qi = 0; qi < qtime; ++qi) {
    if (status != CUDNN_STATUS_SUCCESS) break;
    p.query_time_index = qi;
    p.window_lo = (uint32_t)record->window_lo[qi];
    p.window_hi = (uint32_t)record->window_hi[qi];
    status = launch(module->forward, attn_tasks, module->max_grid_x,
                    record->stream, &p);
    if (status == CUDNN_STATUS_SUCCESS)
      status = launch(module->output, output_tasks, module->max_grid_x,
                      record->stream, &p);
    if (status != CUDNN_STATUS_SUCCESS) break;
  }
  if (status != CUDNN_STATUS_SUCCESS) {
    record->forward_submitted = false;
    record = NULL; /* Retain the invalid record until a same-stream retry. */
    pthread_mutex_unlock(&g_mha_records_lock);
    goto done;
  }
  record->forward_submitted = true;
  record = NULL;
  pthread_mutex_unlock(&g_mha_records_lock);

done:
  free_record(record);
  return finish(status, "cudnnMultiHeadAttnForward");
}

static cudnnStatus_t acquire_record(cudnnHandle_t handle,
                                   cudnnAttnDescriptor_t attn_desc,
                                   void *reserve, size_t reserve_size,
                                   struct mha_training_record **out) {
  if (!reserve || !out) return CUDNN_STATUS_BAD_PARAM;
  *out = NULL;
  CUcontext context = NULL;
  unsigned long long context_id = 0;
  CUstream stream = NULL;
  cudnnStatus_t status = get_context_and_stream(handle, &context, &context_id,
                                                &stream);
  if (status != CUDNN_STATUS_SUCCESS) return status;
  pthread_mutex_lock(&g_mha_records_lock);
  struct mha_training_record *record = find_record(reserve);
  if (!record) {
    pthread_mutex_unlock(&g_mha_records_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (record->attn_desc != attn_desc || record->reserve_size != reserve_size ||
      record->context != context || record->context_id != context_id ||
      record->stream != stream) {
    pthread_mutex_unlock(&g_mha_records_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  struct mha_training_record current = {0};
  status = record_attn_descriptor(&current, attn_desc);
  const bool same_descriptor =
      status == CUDNN_STATUS_SUCCESS && current.attn_mode == record->attn_mode &&
      current.heads == record->heads && current.query_size == record->query_size &&
      current.key_size == record->key_size && current.value_size == record->value_size &&
      current.query_projection_size == record->query_projection_size &&
      current.key_projection_size == record->key_projection_size &&
      current.value_projection_size == record->value_projection_size &&
      current.output_size == record->output_size &&
      current.max_query_time == record->max_query_time &&
      current.max_key_time == record->max_key_time &&
      current.max_batch == record->max_batch && current.scale == record->scale;
  free_seq(&current.q); free_seq(&current.k); free_seq(&current.v); free_seq(&current.o);
  if (!same_descriptor) {
    pthread_mutex_unlock(&g_mha_records_lock);
    return status == CUDNN_STATUS_SUCCESS ? CUDNN_STATUS_BAD_PARAM : status;
  }
  *out = record;
  /* The caller holds the records lock until its final use of the record. */
  return CUDNN_STATUS_SUCCESS;
}

static bool same_windows(const struct mha_training_record *r,
                         const int *lo, const int *hi) {
  return lo && hi && memcmp(r->window_lo, lo,
                             r->window_count * sizeof(int)) == 0 &&
         memcmp(r->window_hi, hi,
                r->window_count * sizeof(int)) == 0;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMultiHeadAttnBackwardData(
    cudnnHandle_t handle, const cudnnAttnDescriptor_t attn_desc,
    const int lo_window_idx[], const int hi_window_idx[],
    const int dev_seq_lengths_dqdo[], const int dev_seq_lengths_dkdv[],
    const cudnnSeqDataDescriptor_t dout_desc, const void *dout,
    const cudnnSeqDataDescriptor_t dqueries_desc, void *dqueries,
    const void *queries, const cudnnSeqDataDescriptor_t dkeys_desc,
    void *dkeys, const void *keys, const cudnnSeqDataDescriptor_t dvalues_desc,
    void *dvalues, const void *values, size_t weight_size_in_bytes,
    const void *weights, size_t work_space_size_in_bytes, void *work_space,
    size_t reserve_space_size_in_bytes, void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  if (work_space_size_in_bytes || work_space)
    return finish(CUDNN_STATUS_NOT_SUPPORTED, "cudnnMultiHeadAttnBackwardData");
  struct mha_training_record *r = NULL;
  cudnnStatus_t status = acquire_record(handle, (cudnnAttnDescriptor_t)attn_desc,
                                        reserve_space, reserve_space_size_in_bytes, &r);
  if (status != CUDNN_STATUS_SUCCESS)
    return finish(status, "cudnnMultiHeadAttnBackwardData");
  if (!r->forward_submitted || r->backward_data_submitted ||
      !same_windows(r, lo_window_idx, hi_window_idx) ||
      !dev_seq_lengths_dqdo || !dev_seq_lengths_dkdv ||
      dev_seq_lengths_dqdo != r->query_lengths_device ||
      dev_seq_lengths_dkdv != r->key_lengths_device ||
      queries != r->queries || keys != r->keys || values != r->values ||
      weights != r->weights || weight_size_in_bytes != r->weight_size) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = check_seq_matches((cudnnSeqDataDescriptor_t)dout_desc, &r->o);
  if (status == CUDNN_STATUS_SUCCESS)
    status = check_seq_matches((cudnnSeqDataDescriptor_t)dqueries_desc, &r->q);
  if (status == CUDNN_STATUS_SUCCESS)
    status = check_seq_matches((cudnnSeqDataDescriptor_t)dkeys_desc, &r->k);
  if (status == CUDNN_STATUS_SUCCESS)
    status = check_seq_matches((cudnnSeqDataDescriptor_t)dvalues_desc, &r->v);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  const size_t b = (size_t)r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM];
  const size_t qt = (size_t)r->q.dimensions[CUDNN_SEQDATA_TIME_DIM];
  const size_t kt = (size_t)r->k.dimensions[CUDNN_SEQDATA_TIME_DIM];
  size_t obytes = 0, qbytes = 0, kbytes = 0, vbytes = 0, lbytes = 0;
  status = required_data_bytes(b, qt, (size_t)r->output_size, &obytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = required_data_bytes(b, qt, (size_t)r->query_size, &qbytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = required_data_bytes(b, kt, (size_t)r->key_size, &kbytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = required_data_bytes(b, kt, (size_t)r->value_size, &vbytes);
  if (!checked_mul_size(b, sizeof(int32_t), &lbytes))
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dout, obytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dqueries, qbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dkeys, kbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dvalues, vbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dev_seq_lengths_dqdo, lbytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dev_seq_lengths_dkdv, lbytes);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  if ((((uintptr_t)dout | (uintptr_t)dqueries | (uintptr_t)dkeys |
        (uintptr_t)dvalues | (uintptr_t)dev_seq_lengths_dqdo |
        (uintptr_t)dev_seq_lengths_dkdv) & 3u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  if (ranges_overlap(dqueries, qbytes, dkeys, kbytes) ||
      ranges_overlap(dqueries, qbytes, dvalues, vbytes) ||
      ranges_overlap(dkeys, kbytes, dvalues, vbytes) ||
      ranges_overlap(dqueries, qbytes, dout, obytes) ||
      ranges_overlap(dkeys, kbytes, dout, obytes) ||
      ranges_overlap(dvalues, vbytes, dout, obytes) ||
      ranges_overlap(dqueries, qbytes, reserve_space, r->layout.total) ||
      ranges_overlap(dkeys, kbytes, reserve_space, r->layout.total) ||
      ranges_overlap(dvalues, vbytes, reserve_space, r->layout.total) ||
      ranges_overlap(dqueries, qbytes, queries, qbytes) ||
      ranges_overlap(dqueries, qbytes, keys, kbytes) ||
      ranges_overlap(dqueries, qbytes, values, vbytes) ||
      ranges_overlap(dkeys, kbytes, queries, qbytes) ||
      ranges_overlap(dkeys, kbytes, keys, kbytes) ||
      ranges_overlap(dkeys, kbytes, values, vbytes) ||
      ranges_overlap(dvalues, vbytes, queries, qbytes) ||
      ranges_overlap(dvalues, vbytes, keys, kbytes) ||
      ranges_overlap(dvalues, vbytes, values, vbytes) ||
      ranges_overlap(dqueries, qbytes, weights, attn_weight_bytes(r)) ||
      ranges_overlap(dkeys, kbytes, weights, attn_weight_bytes(r)) ||
      ranges_overlap(dvalues, vbytes, weights, attn_weight_bytes(r)) ||
      ranges_overlap(dqueries, qbytes, dev_seq_lengths_dqdo, lbytes) ||
      ranges_overlap(dqueries, qbytes, dev_seq_lengths_dkdv, lbytes) ||
      ranges_overlap(dkeys, kbytes, dev_seq_lengths_dqdo, lbytes) ||
      ranges_overlap(dkeys, kbytes, dev_seq_lengths_dkdv, lbytes) ||
      ranges_overlap(dvalues, vbytes, dev_seq_lengths_dqdo, lbytes) ||
      ranges_overlap(dvalues, vbytes, dev_seq_lengths_dkdv, lbytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  struct mha_module_cache *module = NULL;
  status = ensure_module(&module);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  nvk_cudnn_mha_training_f32_params p = make_params(r, reserve_space);
  p.dout = (uint64_t)(uintptr_t)dout;
  p.dqueries = (uint64_t)(uintptr_t)dqueries;
  p.dkeys = (uint64_t)(uintptr_t)dkeys;
  p.dvalues = (uint64_t)(uintptr_t)dvalues;
  p.query_lengths = (uint64_t)(uintptr_t)dev_seq_lengths_dqdo;
  p.key_lengths = (uint64_t)(uintptr_t)dev_seq_lengths_dkdv;
  p.query_time_index = 0;
  status = launch(module->backward_query,
                  (uint64_t)b * (uint64_t)r->heads, module->max_grid_x,
                  r->stream, &p);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch(module->backward_kv,
                    (uint64_t)b * (uint64_t)kt * (uint64_t)r->heads,
                    module->max_grid_x, r->stream, &p);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch(module->reduce_queries,
                    (uint64_t)b * (uint64_t)qt * (uint64_t)r->query_size,
                    module->max_grid_x, r->stream, &p);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch(module->reduce_keys,
                    (uint64_t)b * (uint64_t)kt * (uint64_t)r->key_size,
                    module->max_grid_x, r->stream, &p);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch(module->reduce_values,
                    (uint64_t)b * (uint64_t)kt * (uint64_t)r->value_size,
                    module->max_grid_x, r->stream, &p);
  if (status == CUDNN_STATUS_SUCCESS) r->backward_data_submitted = true;
done:
  pthread_mutex_unlock(&g_mha_records_lock);
  return finish(status, "cudnnMultiHeadAttnBackwardData");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMultiHeadAttnBackwardWeights(
    cudnnHandle_t handle, const cudnnAttnDescriptor_t attn_desc,
    cudnnWgradMode_t add_grad, const cudnnSeqDataDescriptor_t q_desc,
    const void *queries, const cudnnSeqDataDescriptor_t k_desc,
    const void *keys, const cudnnSeqDataDescriptor_t v_desc,
    const void *values, const cudnnSeqDataDescriptor_t dout_desc,
    const void *dout, size_t weight_size_in_bytes, const void *weights,
    void *dweights, size_t work_space_size_in_bytes, void *work_space,
    size_t reserve_space_size_in_bytes, void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  if (work_space_size_in_bytes || work_space)
    return finish(CUDNN_STATUS_NOT_SUPPORTED, "cudnnMultiHeadAttnBackwardWeights");
  if (add_grad != CUDNN_WGRAD_MODE_ADD && add_grad != CUDNN_WGRAD_MODE_SET)
    return finish(CUDNN_STATUS_BAD_PARAM, "cudnnMultiHeadAttnBackwardWeights");
  struct mha_training_record *r = NULL;
  cudnnStatus_t status = acquire_record(handle, (cudnnAttnDescriptor_t)attn_desc,
                                        reserve_space, reserve_space_size_in_bytes, &r);
  if (status != CUDNN_STATUS_SUCCESS)
    return finish(status, "cudnnMultiHeadAttnBackwardWeights");
  if (!r->backward_data_submitted || r->backward_weights_submitted ||
      queries != r->queries || keys != r->keys ||
      values != r->values || weights != r->weights ||
      weight_size_in_bytes != r->weight_size || !dweights) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = check_seq_matches((cudnnSeqDataDescriptor_t)q_desc, &r->q);
  if (status == CUDNN_STATUS_SUCCESS)
    status = check_seq_matches((cudnnSeqDataDescriptor_t)k_desc, &r->k);
  if (status == CUDNN_STATUS_SUCCESS)
    status = check_seq_matches((cudnnSeqDataDescriptor_t)v_desc, &r->v);
  if (status == CUDNN_STATUS_SUCCESS)
    status = check_seq_matches((cudnnSeqDataDescriptor_t)dout_desc, &r->o);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  size_t obytes = 0;
  status = required_data_bytes((size_t)r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM],
                               (size_t)r->q.dimensions[CUDNN_SEQDATA_TIME_DIM],
                               (size_t)r->output_size, &obytes);
  if (status == CUDNN_STATUS_SUCCESS) status = validate_device_range(dout, obytes);
  if (status == CUDNN_STATUS_SUCCESS)
    status = validate_device_range(dweights, attn_weight_bytes(r));
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  if ((((uintptr_t)dout | (uintptr_t)dweights) & 3u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  const size_t qbytes = (size_t)r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM] *
                        (size_t)r->q.dimensions[CUDNN_SEQDATA_TIME_DIM] *
                        (size_t)r->query_size * sizeof(float);
  const size_t kbytes = (size_t)r->k.dimensions[CUDNN_SEQDATA_BATCH_DIM] *
                        (size_t)r->k.dimensions[CUDNN_SEQDATA_TIME_DIM] *
                        (size_t)r->key_size * sizeof(float);
  const size_t vbytes = (size_t)r->v.dimensions[CUDNN_SEQDATA_BATCH_DIM] *
                        (size_t)r->v.dimensions[CUDNN_SEQDATA_TIME_DIM] *
                        (size_t)r->value_size * sizeof(float);
  if (((uintptr_t)dweights & 15u) != 0 ||
      ranges_overlap(dweights, attn_weight_bytes(r), dout, obytes) ||
      ranges_overlap(dweights, attn_weight_bytes(r), reserve_space, r->layout.total) ||
      ranges_overlap(dweights, attn_weight_bytes(r), r->query_lengths_device,
                     (size_t)r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM] * sizeof(int32_t)) ||
      ranges_overlap(dweights, attn_weight_bytes(r), r->key_lengths_device,
                     (size_t)r->q.dimensions[CUDNN_SEQDATA_BATCH_DIM] * sizeof(int32_t)) ||
      ranges_overlap(dweights, attn_weight_bytes(r), queries, qbytes) ||
      ranges_overlap(dweights, attn_weight_bytes(r), keys, kbytes) ||
      ranges_overlap(dweights, attn_weight_bytes(r), values, vbytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  struct mha_module_cache *module = NULL;
  status = ensure_module(&module);
  if (status != CUDNN_STATUS_SUCCESS) goto done;
  nvk_cudnn_mha_training_f32_params p = make_params(r, reserve_space);
  p.dout = (uint64_t)(uintptr_t)dout;
  p.dweights = (uint64_t)(uintptr_t)dweights;
  p.add_grad = add_grad == CUDNN_WGRAD_MODE_ADD ? 1u : 0u;
  const uint64_t tasks = (uint64_t)r->weights_layout.total_elements;
  status = launch(module->backward_weights, tasks, module->max_grid_x,
                  r->stream, &p);
  if (status == CUDNN_STATUS_SUCCESS) {
    r->backward_weights_submitted = true;
    pthread_mutex_unlock(&g_mha_records_lock);
    return finish(status, "cudnnMultiHeadAttnBackwardWeights");
  }
done:
  pthread_mutex_unlock(&g_mha_records_lock);
  return finish(status, "cudnnMultiHeadAttnBackwardWeights");
}
