#include "cudnn.h"

#include <stdio.h>

#define CHECK(condition, message)                                               \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "FAIL %s\n", message);                                  \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

int main(void) {
  int value = -1;
  CHECK(cudnnGetVersion() == 92801, "cuDNN ABI version");
  CHECK(cudnnGetMaxDeviceVersion() == 860, "native sm_86 limit");
  CHECK(cudnnGetProperty(MAJOR_VERSION, &value) == CUDNN_STATUS_SUCCESS &&
            value == 9,
        "major version property");
  CHECK(cudnnGetProperty(MINOR_VERSION, &value) == CUDNN_STATUS_SUCCESS &&
            value == 28,
        "minor version property");
  CHECK(cudnnGetProperty(PATCH_LEVEL, &value) == CUDNN_STATUS_SUCCESS &&
            value == 1,
        "patch version property");
  value = 77;
  CHECK(cudnnGetProperty((libraryPropertyType)3, &value) ==
            CUDNN_STATUS_INVALID_VALUE &&
            value == 77,
        "invalid property leaves output untouched");
  CHECK(cudnnGetProperty(MAJOR_VERSION, NULL) ==
            CUDNN_STATUS_BAD_PARAM_NULL_POINTER,
        "null property output");
  CHECK(cudnnGraphVersionCheck() == CUDNN_STATUS_SUCCESS,
        "graph component version");
  CHECK(cudnnCnnVersionCheck() == CUDNN_STATUS_SUCCESS,
        "CNN component version");
  CHECK(cudnnOpsVersionCheck() == CUDNN_STATUS_SUCCESS,
        "ops component version");

  cudnnConvolutionDescriptor_t convolution = NULL;
  CHECK(cudnnCreateConvolutionDescriptor(&convolution) == CUDNN_STATUS_SUCCESS,
        "create convolution descriptor");
  cudnnReorderType_t reorder = (cudnnReorderType_t)-1;
  CHECK(cudnnGetConvolutionReorderType(convolution, &reorder) ==
            CUDNN_STATUS_SUCCESS &&
            reorder == CUDNN_DEFAULT_REORDER,
        "default reorder type");
  CHECK(cudnnSetConvolutionReorderType(convolution, CUDNN_NO_REORDER) ==
            CUDNN_STATUS_SUCCESS &&
            cudnnGetConvolutionReorderType(convolution, &reorder) ==
                CUDNN_STATUS_SUCCESS &&
            reorder == CUDNN_NO_REORDER,
        "explicit no-reorder type");
  CHECK(cudnnSetConvolutionReorderType(convolution, CUDNN_DEFAULT_REORDER) ==
            CUDNN_STATUS_SUCCESS &&
            cudnnGetConvolutionReorderType(convolution, &reorder) ==
                CUDNN_STATUS_SUCCESS &&
            reorder == CUDNN_DEFAULT_REORDER,
        "explicit default reorder type");
  CHECK(cudnnSetConvolutionReorderType(convolution, (cudnnReorderType_t)2) ==
            CUDNN_STATUS_BAD_PARAM &&
            cudnnGetConvolutionReorderType(convolution, &reorder) ==
                CUDNN_STATUS_SUCCESS &&
            reorder == CUDNN_DEFAULT_REORDER,
        "reject unsupported reorder enum without changing descriptor");
  CHECK(cudnnGetConvolutionReorderType(convolution, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "null reorder output");
  CHECK(cudnnDestroyConvolutionDescriptor(convolution) == CUDNN_STATUS_SUCCESS,
        "destroy convolution descriptor");
  puts("PASS cuDNN version metadata and convolution reorder descriptors");
  return 0;
}
