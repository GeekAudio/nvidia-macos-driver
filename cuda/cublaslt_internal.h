#ifndef NVK_CUBLASLT_INTERNAL_H
#define NVK_CUBLASLT_INTERNAL_H

#include "cuda_subset.h"
#include "include/cublasLt.h"

#include <stdbool.h>
#include <pthread.h>
#include <stdint.h>

#define NVK_CUBLASLT_HANDLE_MAGIC UINT64_C(0x4e564b4355424c54)

/* Private state for the opaque public Lt handle. The GEMM module is lazy so
 * metadata-only users do not load a kernel, and Lt-only users do not load the
 * classic cuBLAS GEMM cubin. */
struct cublasLtContext {
  uint64_t magic;
  CUcontext context;
  CUmodule matmul_module;
  CUfunction matmul_function;
  pthread_mutex_t kernel_mutex;
  size_t active_calls;
  bool destroying;
  struct cublasLtContext *next;
};

typedef struct nvk_cublaslt_matrix_snapshot {
  cudaDataType type;
  uint64_t rows;
  uint64_t cols;
  int64_t ld;
  cublasLtOrder_t order;
  int32_t batch_count;
  int64_t batch_stride;
} nvk_cublaslt_matrix_snapshot;

typedef struct nvk_cublaslt_matmul_snapshot {
  cublasLtHandle_t handle;
  CUcontext context;
  cublasComputeType_t compute_type;
  cudaDataType scale_type;
  cublasLtPointerMode_t pointer_mode;
  cublasOperation_t transa;
  cublasOperation_t transb;
  cublasLtEpilogue_t epilogue;
  const void *bias_pointer;
  int64_t bias_batch_stride;
  int32_t bias_data_type;
  nvk_cublaslt_matrix_snapshot a;
  nvk_cublaslt_matrix_snapshot b;
  nvk_cublaslt_matrix_snapshot c;
  nvk_cublaslt_matrix_snapshot d;
  uint64_t max_workspace_bytes;
  float max_waves_count;
  uint32_t min_alignment_a_bytes;
  uint32_t min_alignment_b_bytes;
  uint32_t min_alignment_c_bytes;
  uint32_t min_alignment_d_bytes;
} nvk_cublaslt_matmul_snapshot;

typedef struct nvk_cublaslt_registry_scope {
  bool locked;
} nvk_cublaslt_registry_scope;

int nvk_cublaslt_registry_lock(void);
void nvk_cublaslt_registry_unlock(void);

static inline void nvk_cublaslt_registry_scope_cleanup(
    nvk_cublaslt_registry_scope *scope) {
  if (scope && scope->locked)
    nvk_cublaslt_registry_unlock();
}

#define NVK_CUBLASLT_REGISTRY_SCOPE()                                      \
  nvk_cublaslt_registry_scope nvk_cublaslt_registry_scope_                 \
      __attribute__((cleanup(nvk_cublaslt_registry_scope_cleanup))) = {0}; \
  if (nvk_cublaslt_registry_lock() != 0)                                   \
    return CUBLAS_STATUS_INTERNAL_ERROR;                                   \
  nvk_cublaslt_registry_scope_.locked = true

int nvk_cublaslt_registry_wait_idle(struct cublasLtContext *state);
cublasStatus_t nvk_cublaslt_require_initialized(void);
void nvk_cublaslt_release_handle(struct cublasLtContext *state);

/* Validate a public Lt handle without dereferencing an untrusted pointer.
 * Caller holds the registry lock and provides the current CUDA context.
 */
cublasStatus_t nvk_cublaslt_validate_handle(
    cublasLtHandle_t candidate, CUcontext current_context,
    struct cublasLtContext **state);

/* Validate all public objects and copy metadata to caller-owned storage. A
 * NULL preference requests NVIDIA's default preference values. */
cublasStatus_t nvk_cublaslt_snapshot_matmul(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t operation,
    cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
    cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d,
    cublasLtMatmulPreference_t preference,
    nvk_cublaslt_matmul_snapshot *snapshot,
    struct cublasLtContext **state_lease);

#endif
