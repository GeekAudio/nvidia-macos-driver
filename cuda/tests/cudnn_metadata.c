#include "cudnn.h"

#include <stdio.h>

#define CHECK(condition, message)                                               \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "FAIL %s\n", message);                                  \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

static int test_rank_three_tensor(void) {
  cudnnTensorDescriptor_t desc = NULL;
  const int shape[] = {7, 3, 11};
  const int steps[] = {43, 13, 1};
  const int invalid_steps[] = {43, -13, 1};
  CHECK(cudnnCreateTensorDescriptor(&desc) == CUDNN_STATUS_SUCCESS,
        "create rank-3 descriptor");
  CHECK(cudnnSetTensorNdDescriptor(desc, CUDNN_DATA_FLOAT, 3, shape, steps) ==
            CUDNN_STATUS_SUCCESS,
        "set explicit rank-3 dimensions and strides");
  CHECK(cudnnSetTensorNdDescriptor(desc, CUDNN_DATA_FLOAT, 3, shape, invalid_steps) ==
            CUDNN_STATUS_BAD_PARAM,
        "reject invalid rank-3 stride");

  cudnnDataType_t type = CUDNN_DATA_DOUBLE;
  int rank = 0, dimensions[4] = {-1, -1, -1, -1};
  int strides[4] = {-1, -1, -1, -1};
  CHECK(cudnnGetTensorNdDescriptor(desc, 4, &type, &rank, dimensions, strides) ==
            CUDNN_STATUS_SUCCESS && rank == 3 && type == CUDNN_DATA_FLOAT,
        "get exact rank-3 metadata after rejected edit");
  for (int axis = 0; axis < rank; ++axis)
    CHECK(dimensions[axis] == shape[axis] && strides[axis] == steps[axis],
          "rank-3 shape and strides round-trip");
  CHECK(dimensions[3] == -1 && strides[3] == -1, "preserve extra output slot");

  size_t bytes = 0;
  CHECK(cudnnGetTensorSizeInBytes(desc, &bytes) == CUDNN_STATUS_SUCCESS &&
            bytes == 295u * sizeof(float), "rank-3 strided address span");
  CHECK(cudnnSetTensorNdDescriptorEx(desc, CUDNN_TENSOR_NHWC,
            CUDNN_DATA_FLOAT, 3, shape) == CUDNN_STATUS_SUCCESS,
        "set packed rank-3 channel-last descriptor");
  CHECK(cudnnGetTensorNdDescriptor(desc, 3, &type, &rank, dimensions, strides) ==
            CUDNN_STATUS_SUCCESS && rank == 3 && strides[0] == 33 &&
            strides[1] == 1 && strides[2] == 3,
        "rank-3 channel-last packing");
  CHECK(cudnnDestroyTensorDescriptor(desc) == CUDNN_STATUS_SUCCESS,
        "destroy rank-3 descriptor");
  puts("PASS cuDNN rank-3 tensor metadata for ATen CTC");
  return 0;
}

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
  CHECK(cudnnAdvVersionCheck() == CUDNN_STATUS_SUCCESS,
        "advanced component version");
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
  return test_rank_three_tensor();
}
