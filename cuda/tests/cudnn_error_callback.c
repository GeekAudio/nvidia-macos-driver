#include "../include/cudnn.h"

#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(cudnnDebug_t) == 120,
               "cudnnDebug_t must retain the 9.28.1 64-bit ABI size");
_Static_assert(offsetof(cudnnDebug_t, handle) == 24,
               "cudnnDebug_t handle offset must match cuDNN 9.28.1");
_Static_assert(offsetof(cudnnDebug_t, reserved) == 60,
               "cudnnDebug_t reserved offset must match cuDNN 9.28.1");

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,    \
              #condition);                                                    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

typedef struct CallbackCapture {
  unsigned calls;
  cudnnStatus_t status;
  unsigned version;
  unsigned time_sec;
  unsigned time_usec;
  unsigned long long pid;
  int device_id;
  int null_context;
  cudnnStatus_t reentrant_status;
  int saw_compatibility_label;
  int saw_double_nul;
} CallbackCapture;

static void capture_error(cudnnSeverity_t severity, void *udata,
                          const cudnnDebug_t *debug, const char *message)
{
  CallbackCapture *capture = (CallbackCapture *)udata;
  if (!capture || !debug || !message)
    return;

  capture->calls++;
  capture->status = debug->cudnnStatus;
  capture->version = debug->cudnn_version;
  capture->time_sec = debug->time_sec;
  capture->time_usec = debug->time_usec;
  capture->pid = debug->pid;
  capture->device_id = debug->cudaDeviceId;
  capture->null_context = debug->handle == NULL && debug->stream == NULL;
  capture->saw_compatibility_label =
      severity == CUDNN_SEV_ERROR &&
      strstr(message, "NVK cuDNN compatibility diagnostic:") == message;
  size_t length = strlen(message);
  capture->saw_double_nul = message[length] == '\0' && message[length + 1u] == '\0';

  /* Both configuration APIs and the error path may be reentered from a
   * callback. Nested errors update TLS state but must not recurse into it. */
  unsigned mask = 0;
  void *current_udata = NULL;
  cudnnCallback_t current_callback = NULL;
  (void)cudnnGetCallback(&mask, &current_udata, &current_callback);
  (void)cudnnSetCallback(mask, current_udata, current_callback);
  capture->reentrant_status =
      cudnnGetCallback(NULL, &current_udata, &current_callback);
}

int main(void)
{
  unsigned mask = ~0u;
  void *udata = (void *)1;
  cudnnCallback_t callback = capture_error;
  CHECK(cudnnGetCallback(&mask, &udata, &callback) == CUDNN_STATUS_SUCCESS);
  CHECK(mask == 0u);
  CHECK(udata == NULL);
  CHECK(callback == NULL);
  CHECK(cudnnGetCallback(NULL, &udata, &callback) ==
        CUDNN_STATUS_BAD_PARAM_NULL_POINTER);

  CallbackCapture capture = {0};
  CHECK(cudnnSetCallback(CUDNN_SEV_WARNING_EN, &capture, capture_error) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(cudnnBackendFinalize(NULL) == CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
  CHECK(capture.calls == 0u);

  CHECK(cudnnSetCallback(CUDNN_SEV_ERROR_EN, &capture, capture_error) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(cudnnBackendFinalize(NULL) == CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
  CHECK(capture.calls == 1u);
  CHECK(capture.status == CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
  CHECK(capture.reentrant_status == CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
  CHECK(capture.version == 92801u);
  CHECK(capture.time_sec > 0u);
  CHECK(capture.time_usec < 1000000u);
  CHECK(capture.pid > 0u);
  CHECK(capture.device_id == -1);
  CHECK(capture.null_context);
  CHECK(capture.saw_compatibility_label);
  CHECK(capture.saw_double_nul);

  char error[256];
  cudnnGetLastErrorString(error, sizeof(error));
  CHECK(strstr(error, "cudnnGetCallback failed:") == error);

  /* NULL restores this SDK's existing silent default path: errors remain
   * available through TLS, and the supplied userdata is discarded. */
  CHECK(cudnnSetCallback(CUDNN_SEV_ERROR_EN, &capture, NULL) ==
        CUDNN_STATUS_SUCCESS);
  mask = 0;
  udata = (void *)1;
  callback = capture_error;
  CHECK(cudnnGetCallback(&mask, &udata, &callback) == CUDNN_STATUS_SUCCESS);
  CHECK(mask == CUDNN_SEV_ERROR_EN);
  CHECK(udata == NULL);
  CHECK(callback == NULL);
  CHECK(cudnnBackendFinalize(NULL) == CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
  CHECK(capture.calls == 1u);
  cudnnGetLastErrorString(error, sizeof(error));
  CHECK(strstr(error, "cudnnBackendFinalize failed:") == error);

  puts("cudnn error callback tests passed");
  return 0;
}
