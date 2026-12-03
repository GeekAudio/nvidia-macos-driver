#define _DARWIN_C_SOURCE 1
#include "cudnn_error_internal.h"
#include "cudnn_api_lock.h"
#include "include/cudnn_graph.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

#define NVK_CUDNN_LAST_ERROR_CAPACITY 1024u
#define NVK_CUDNN_CALLBACK_ABI_VERSION 92801u

static _Thread_local char nvk_cudnn_last_error[NVK_CUDNN_LAST_ERROR_CAPACITY];
static _Thread_local int nvk_cudnn_callback_active;

static pthread_mutex_t nvk_cudnn_callback_lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned nvk_cudnn_callback_mask;
static void *nvk_cudnn_callback_udata;
static cudnnCallback_t nvk_cudnn_callback;

static const char *status_name(cudnnStatus_t status)
{
  switch (status) {
  case CUDNN_STATUS_SUCCESS:
    return "CUDNN_STATUS_SUCCESS";
  case CUDNN_STATUS_NOT_INITIALIZED:
    return "CUDNN_STATUS_NOT_INITIALIZED";
  case CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH:
    return "CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH";
  case CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH:
    return "CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH";
  case CUDNN_STATUS_DEPRECATED:
    return "CUDNN_STATUS_DEPRECATED";
  case CUDNN_STATUS_LICENSE_ERROR:
    return "CUDNN_STATUS_LICENSE_ERROR";
  case CUDNN_STATUS_RUNTIME_IN_PROGRESS:
    return "CUDNN_STATUS_RUNTIME_IN_PROGRESS";
  case CUDNN_STATUS_RUNTIME_FP_OVERFLOW:
    return "CUDNN_STATUS_RUNTIME_FP_OVERFLOW";
  case CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED:
    return "CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED";
  case CUDNN_STATUS_BAD_PARAM:
    return "CUDNN_STATUS_BAD_PARAM";
  case CUDNN_STATUS_INVALID_VALUE:
    return "CUDNN_STATUS_INVALID_VALUE";
  case CUDNN_STATUS_BAD_PARAM_NULL_POINTER:
    return "CUDNN_STATUS_BAD_PARAM_NULL_POINTER";
  case CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER:
    return "CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER";
  case CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED:
    return "CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED";
  case CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND:
    return "CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND";
  case CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT:
    return "CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT";
  case CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH:
    return "CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH";
  case CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH:
    return "CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH";
  case CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES:
    return "CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES";
  case CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE:
    return "CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE";
  case CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH:
    return "CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH";
  case CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE:
    return "CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE";
  case CUDNN_STATUS_NOT_SUPPORTED:
    return "CUDNN_STATUS_NOT_SUPPORTED";
  case CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN:
    return "CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN";
  case CUDNN_STATUS_NOT_SUPPORTED_SHAPE:
    return "CUDNN_STATUS_NOT_SUPPORTED_SHAPE";
  case CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE:
    return "CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE";
  case CUDNN_STATUS_NOT_SUPPORTED_LAYOUT:
    return "CUDNN_STATUS_NOT_SUPPORTED_LAYOUT";
  case CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER:
    return "CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER";
  case CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART:
    return "CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART";
  case CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH:
    return "CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH";
  case CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING:
    return "CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING";
  case CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE:
    return "CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE";
  case CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT:
    return "CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT";
  case CUDNN_STATUS_NOT_SUPPORTED_PADDING:
    return "CUDNN_STATUS_NOT_SUPPORTED_PADDING";
  case CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM:
    return "CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM";
  case CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API:
    return "CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API";
  case CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE:
    return "CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE";
  case CUDNN_STATUS_INTERNAL_ERROR:
    return "CUDNN_STATUS_INTERNAL_ERROR";
  case CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED:
    return "CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED";
  case CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE:
    return "CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE";
  case CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED:
    return "CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED";
  case CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED:
    return "CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED";
  case CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM:
    return "CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM";
  case CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED:
    return "CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED";
  case CUDNN_STATUS_EXECUTION_FAILED:
    return "CUDNN_STATUS_EXECUTION_FAILED";
  case CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER:
    return "CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER";
  case CUDNN_STATUS_EXECUTION_FAILED_CUBLAS:
    return "CUDNN_STATUS_EXECUTION_FAILED_CUBLAS";
  case CUDNN_STATUS_EXECUTION_FAILED_CUDART:
    return "CUDNN_STATUS_EXECUTION_FAILED_CUDART";
  case CUDNN_STATUS_EXECUTION_FAILED_CURAND:
    return "CUDNN_STATUS_EXECUTION_FAILED_CURAND";
  default:
    return "CUDNN_STATUS_UNKNOWN";
  }
}

void nvk_cudnn_error_record(cudnnStatus_t status, const char *operation,
                            const char *detail)
{
  if (status == CUDNN_STATUS_SUCCESS)
    return;

  const char *name = status_name(status);
  const char *api = operation && operation[0] ? operation : "cuDNN operation";
  if (detail && detail[0]) {
    (void)snprintf(nvk_cudnn_last_error, sizeof(nvk_cudnn_last_error),
                   "%s failed: %s (%d): %s", api, name, (int)status,
                   detail);
  } else {
    (void)snprintf(nvk_cudnn_last_error, sizeof(nvk_cudnn_last_error),
                   "%s failed: %s (%d)", api, name, (int)status);
  }
  nvk_cudnn_last_error[sizeof(nvk_cudnn_last_error) - 1u] = '\0';

  /* This compatibility implementation has real status diagnostics, but no
   * NVIDIA internal logging source. Emit only its own ERROR event, after
   * taking and releasing the configuration lock so callbacks may reenter. */
  if (nvk_cudnn_callback_active)
    return;

  pthread_mutex_lock(&nvk_cudnn_callback_lock);
  unsigned mask = nvk_cudnn_callback_mask;
  void *udata = nvk_cudnn_callback_udata;
  cudnnCallback_t callback = nvk_cudnn_callback;
  pthread_mutex_unlock(&nvk_cudnn_callback_lock);

  if (!callback || !(mask & CUDNN_SEV_ERROR_EN))
    return;

  char callback_message[NVK_CUDNN_LAST_ERROR_CAPACITY + 1u];
  (void)snprintf(callback_message, NVK_CUDNN_LAST_ERROR_CAPACITY,
                 "NVK cuDNN compatibility diagnostic: %s",
                 nvk_cudnn_last_error);
  size_t message_length = strnlen(callback_message,
                                  NVK_CUDNN_LAST_ERROR_CAPACITY);
  callback_message[message_length + 1u] = '\0';

  struct timeval now = {0, 0};
  (void)gettimeofday(&now, NULL);

  cudnnDebug_t debug;
  memset(&debug, 0, sizeof(debug));
  debug.cudnn_version = NVK_CUDNN_CALLBACK_ABI_VERSION;
  debug.cudnnStatus = status;
  debug.time_sec = (unsigned)now.tv_sec;
  debug.time_usec = (unsigned)now.tv_usec;
  debug.handle = NULL;
  debug.stream = NULL;
  debug.pid = (unsigned long long)getpid();
  uint64_t thread_id = 0;
  if (pthread_threadid_np(NULL, &thread_id) == 0)
    debug.tid = (unsigned long long)thread_id;
  debug.cudaDeviceId = -1;

  nvk_cudnn_callback_active = 1;
  /* User callbacks may reenter cuDNN directly or on a worker thread. All
   * registry work for the failing call is complete before diagnostics are
   * emitted, so do not hold the component API mutex across arbitrary user
   * callback code. The callback configuration mutex was already released. */
  const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
  callback(CUDNN_SEV_ERROR, udata, &debug, callback_message);
  nvk_cudnn_api_lock_resume(lock_depth);
  nvk_cudnn_callback_active = 0;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetCallback(
    unsigned mask, void *udata, cudnnCallback_t fptr)
{
  NVK_CUDNN_API_GUARD();
  pthread_mutex_lock(&nvk_cudnn_callback_lock);
  nvk_cudnn_callback_mask = mask;
  nvk_cudnn_callback_udata = fptr ? udata : NULL;
  nvk_cudnn_callback = fptr;
  pthread_mutex_unlock(&nvk_cudnn_callback_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetCallback(
    unsigned *mask, void **udata, cudnnCallback_t *fptr)
{
  NVK_CUDNN_API_GUARD();
  if (!mask || !udata || !fptr) {
    nvk_cudnn_error_record(CUDNN_STATUS_BAD_PARAM_NULL_POINTER,
                           "cudnnGetCallback", "output pointer is NULL");
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  }

  pthread_mutex_lock(&nvk_cudnn_callback_lock);
  *mask = nvk_cudnn_callback_mask;
  *udata = nvk_cudnn_callback_udata;
  *fptr = nvk_cudnn_callback;
  pthread_mutex_unlock(&nvk_cudnn_callback_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI void CUDNNWINAPI cudnnGetLastErrorString(char *message,
                                                   size_t max_size)
{
  NVK_CUDNN_API_GUARD();
  if (!message || max_size == 0)
    return;

  size_t length = strnlen(nvk_cudnn_last_error,
                          sizeof(nvk_cudnn_last_error));
  size_t copy_size = length < max_size - 1u ? length : max_size - 1u;
  if (copy_size)
    memcpy(message, nvk_cudnn_last_error, copy_size);
  message[copy_size] = '\0';
  nvk_cudnn_last_error[0] = '\0';
}
