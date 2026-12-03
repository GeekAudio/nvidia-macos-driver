#include "cublasLt.h"
#include "cuda.h"
#include "cuda_runtime_api.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { HOST_THREADS = 8, HOST_ITERATIONS = 300 };

typedef cublasStatus_t(CUBLASWINAPI *preference_set_signature)(
    cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t,
    const void *, size_t);
typedef cublasStatus_t(CUBLASWINAPI *preference_get_signature)(
    cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, void *,
    size_t, size_t *);

_Static_assert(_Generic(&cublasLtMatmulPreferenceSetAttribute,
                        preference_set_signature : 1, default : 0),
               "cuBLASLt preference setter ABI");
_Static_assert(_Generic(&cublasLtMatmulPreferenceGetAttribute,
                        preference_get_signature : 1, default : 0),
               "cuBLASLt preference getter ABI");

static int expect_status(cublasStatus_t status, const char *operation) {
  if (status == CUBLAS_STATUS_SUCCESS)
    return 1;
  fprintf(stderr, "%s returned cuBLASLt status %d\n", operation,
          (int)status);
  return 0;
}

/* These stubs isolate registry behavior from the NVIDIA driver and GPU. */
CUresult cuInit(unsigned int flags) {
  (void)flags;
  return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext *context) {
  if (!context)
    return CUDA_ERROR_INVALID_VALUE;
  *context = (CUcontext)(uintptr_t)0x1234;
  return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void) { return CUDA_SUCCESS; }

CUresult cuModuleUnload(CUmodule module) {
  (void)module;
  return CUDA_SUCCESS;
}

cudaError_t cudaFree(void *device_pointer) {
  (void)device_pointer;
  return cudaSuccess;
}

typedef struct {
  unsigned int index;
  cublasLtMatmulPreference_t shared_preference;
  int failed;
} WorkerState;

static void *exercise_registries(void *opaque) {
  WorkerState *worker = opaque;
  for (unsigned int iteration = 0; iteration < HOST_ITERATIONS; ++iteration) {
    cublasLtHandle_t handle = NULL;
    cublasLtMatrixLayout_t layout = NULL;
    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatmulPreference_t preference = NULL;
    uint64_t workspace = ((uint64_t)worker->index << 32) | iteration;
    uint64_t observed_workspace = 0;
    size_t size_written = 0;
    int32_t batch_count = (int32_t)(iteration % 7u) + 1;
    int32_t observed_batch_count = 0;
    int32_t transpose = CUBLAS_OP_T;
    int32_t observed_transpose = CUBLAS_OP_N;

    if (!expect_status(cublasLtCreate(&handle), "cublasLtCreate") ||
        !expect_status(cublasLtMatrixLayoutCreate(
                           &layout, CUDA_R_32F, 8, 8, 8),
                       "cublasLtMatrixLayoutCreate") ||
        !expect_status(cublasLtMatrixLayoutSetAttribute(
                           layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                           &batch_count, sizeof(batch_count)),
                       "cublasLtMatrixLayoutSetAttribute") ||
        !expect_status(cublasLtMatrixLayoutGetAttribute(
                           layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                           &observed_batch_count, sizeof(observed_batch_count),
                           &size_written),
                       "cublasLtMatrixLayoutGetAttribute") ||
        observed_batch_count != batch_count ||
        size_written != sizeof(batch_count) ||
        !expect_status(cublasLtMatmulDescCreate(
                           &desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                       "cublasLtMatmulDescCreate") ||
        !expect_status(cublasLtMatmulDescSetAttribute(
                           desc, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                           sizeof(transpose)),
                       "cublasLtMatmulDescSetAttribute") ||
        !expect_status(cublasLtMatmulDescGetAttribute(
                           desc, CUBLASLT_MATMUL_DESC_TRANSA,
                           &observed_transpose, sizeof(observed_transpose),
                           &size_written),
                       "cublasLtMatmulDescGetAttribute") ||
        observed_transpose != transpose ||
        size_written != sizeof(transpose) ||
        !expect_status(cublasLtMatmulPreferenceCreate(&preference),
                       "cublasLtMatmulPreferenceCreate") ||
        !expect_status(cublasLtMatmulPreferenceSetAttribute(
                           preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                           &workspace, sizeof(workspace)),
                       "cublasLtMatmulPreferenceSetAttribute") ||
        !expect_status(cublasLtMatmulPreferenceGetAttribute(
                           preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                           &observed_workspace, sizeof(observed_workspace),
                           &size_written),
                       "cublasLtMatmulPreferenceGetAttribute") ||
        observed_workspace != workspace ||
        size_written != sizeof(workspace)) {
      worker->failed = 1;
      goto cleanup;
    }

    workspace ^= UINT64_C(0x55aa55aa);
    if (!expect_status(cublasLtMatmulPreferenceSetAttribute(
                           worker->shared_preference,
                           CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                           &workspace, sizeof(workspace)),
                       "cross-thread shared preference set") ||
        !expect_status(cublasLtMatmulPreferenceGetAttribute(
                           worker->shared_preference,
                           CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                           &observed_workspace, sizeof(observed_workspace),
                           &size_written),
                       "cross-thread shared preference get") ||
        size_written != sizeof(workspace)) {
      worker->failed = 1;
      goto cleanup;
    }

  cleanup:
    if (preference &&
        !expect_status(cublasLtMatmulPreferenceDestroy(preference),
                       "cublasLtMatmulPreferenceDestroy"))
      worker->failed = 1;
    if (desc && !expect_status(cublasLtMatmulDescDestroy(desc),
                               "cublasLtMatmulDescDestroy"))
      worker->failed = 1;
    if (layout && !expect_status(cublasLtMatrixLayoutDestroy(layout),
                                 "cublasLtMatrixLayoutDestroy"))
      worker->failed = 1;
    if (handle && !expect_status(cublasLtDestroy(handle), "cublasLtDestroy"))
      worker->failed = 1;
    if (worker->failed)
      return (void *)(uintptr_t)1;
  }
  return NULL;
}

int main(void) {
  pthread_t threads[HOST_THREADS];
  WorkerState workers[HOST_THREADS] = {0};
  cublasLtMatmulPreference_t shared_preference = NULL;
  if (!expect_status(cublasLtMatmulPreferenceCreate(&shared_preference),
                     "shared preference create"))
    return 1;

  unsigned int started = 0;
  for (; started < HOST_THREADS; ++started) {
    workers[started].index = started;
    workers[started].shared_preference = shared_preference;
    if (pthread_create(&threads[started], NULL, exercise_registries,
                       &workers[started]) != 0) {
      fprintf(stderr, "pthread_create failed at worker %u\n", started);
      break;
    }
  }

  int failed = started != HOST_THREADS;
  for (unsigned int index = 0; index < started; ++index) {
    void *result = NULL;
    if (pthread_join(threads[index], &result) != 0 || result != NULL ||
        workers[index].failed)
      failed = 1;
  }
  if (!expect_status(cublasLtMatmulPreferenceDestroy(shared_preference),
                     "shared preference destroy"))
    failed = 1;
  if (failed)
    return 1;
  puts("PASS cuBLASLt host registry concurrency: 8 threads x 300 iterations");
  return 0;
}
