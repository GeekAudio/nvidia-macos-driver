#include <cudnn_subquadratic_ops.h>

#include <stdio.h>
#include <stdlib.h>

static size_t mock_cudnn_version = 92801;
static cudnnStatus_t last_recorded_status = CUDNN_STATUS_SUCCESS;
static unsigned record_count;

size_t cudnnGetVersion(void) { return mock_cudnn_version; }

void nvk_cudnn_error_record(cudnnStatus_t status, const char *operation,
                            const char *detail) {
  (void)operation;
  (void)detail;
  last_recorded_status = status;
  ++record_count;
}

int main(void) {
  if (cudnnSubquadraticOpsVersionCheck() != CUDNN_STATUS_SUCCESS ||
      last_recorded_status != CUDNN_STATUS_SUCCESS || record_count != 1) {
    fputs("cuDNN 9.28.1 version check failed\n", stderr);
    return EXIT_FAILURE;
  }

  mock_cudnn_version = 92800;
  if (cudnnSubquadraticOpsVersionCheck() !=
          CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH ||
      last_recorded_status != CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH ||
      record_count != 2) {
    fputs("cuDNN subquadratic version mismatch was not reported\n", stderr);
    return EXIT_FAILURE;
  }

  puts("causal convolution version check passed (9.28.1 and mismatch)");
  return EXIT_SUCCESS;
}
