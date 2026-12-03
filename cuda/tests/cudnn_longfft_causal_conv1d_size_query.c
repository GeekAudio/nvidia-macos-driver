#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>

#include <stdio.h>

int main(void) {
  size_t workspace_bytes = 0, reserve_bytes = 0;
  cudnnStatus_t status = cudnnLongFFTCausalConv1dGetBufferSizes(
      2, 2, 4096, 4096, CUDNN_DATA_FLOAT, &workspace_bytes, &reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS || workspace_bytes != 458816u ||
      reserve_bytes != 196704u) {
    fprintf(stderr,
            "LongFFT size query: status=%d workspace=%zu reserve=%zu\n",
            (int)status, workspace_bytes, reserve_bytes);
    return 1;
  }

  workspace_bytes = 7;
  reserve_bytes = 9;
  status = cudnnLongFFTCausalConv1dGetBufferSizes(
      2, 2, 8192, 4096, CUDNN_DATA_FLOAT, &workspace_bytes, &reserve_bytes);
  if (status != CUDNN_STATUS_NOT_SUPPORTED_SHAPE || workspace_bytes != 0 ||
      reserve_bytes != 0) {
    fputs("LongFFT size query did not reject a non-full-sequence shape\n",
          stderr);
    return 1;
  }

  workspace_bytes = 7;
  reserve_bytes = 9;
  status = cudnnLongFFTCausalConv1dGetBufferSizes(
      2, 2, 4096, 4096, CUDNN_DATA_DOUBLE, &workspace_bytes, &reserve_bytes);
  if (status != CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE || workspace_bytes != 0 ||
      reserve_bytes != 0) {
    fputs("LongFFT size query did not reject FP64\n", stderr);
    return 1;
  }

  if (cudnnLongFFTCausalConv1dGetBufferSizes(
          1, 1, 4096, 4096, CUDNN_DATA_FLOAT, NULL, &reserve_bytes) !=
      CUDNN_STATUS_BAD_PARAM_NULL_POINTER) {
    fputs("LongFFT size query did not reject a null output\n", stderr);
    return 1;
  }
  printf("PASS LongFFT size query: workspace=%zu reserve=%zu bytes\n",
         (size_t)458816, (size_t)196704);
  return 0;
}
