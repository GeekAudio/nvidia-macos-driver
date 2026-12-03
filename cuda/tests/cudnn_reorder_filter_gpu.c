#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(call) do { \
  if ((call) != 0) { \
    fprintf(stderr, "Filter reorder: %s failed\n", #call); \
    return 1; \
  } \
} while (0)

int main(void) {
  enum { BYTES = 2 * 64 * 2 * 3 };
  const int dimensions[4] = {2, 64, 2, 3};
  uint8_t input[BYTES], output[BYTES + 2];
  for (size_t i = 0; i < sizeof(input); ++i)
    input[i] = (uint8_t)(i * 37u + 11u);
  memset(output, 0xad, sizeof(output));

  cudnnHandle_t handle = NULL;
  cudnnFilterDescriptor_t filter = NULL;
  cudaStream_t stream = NULL;
  uint8_t *device_input = NULL, *device_output = NULL;
  CHECK(cudnnCreate(&handle));
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK(cudnnSetStream(handle, stream));
  CHECK(cudnnCreateFilterDescriptor(&filter));
  CHECK(cudnnSetFilterNdDescriptor(filter, CUDNN_DATA_INT8x32,
                                    CUDNN_TENSOR_NCHW_VECT_C, 4, dimensions));
  size_t bytes = 0;
  CHECK(cudnnGetFilterSizeInBytes(filter, &bytes));
  if (bytes != sizeof(input))
    return 1;

  CHECK(cudaMalloc((void **)&device_input, sizeof(input)));
  CHECK(cudaMalloc((void **)&device_output, sizeof(output)));
  CHECK(cudaMemcpyAsync(device_input, input, sizeof(input),
                        cudaMemcpyHostToDevice, stream));
  CHECK(cudaMemcpyAsync(device_output, output, sizeof(output),
                        cudaMemcpyHostToDevice, stream));
  CHECK(cudnnReorderFilterAndBias(handle, filter, CUDNN_NO_REORDER,
                                 device_input, device_output + 1, 0, NULL, NULL));
  CHECK(cudnnReorderFilterAndBias(handle, filter, CUDNN_NO_REORDER,
                                 device_output + 1, device_output + 1,
                                 0, NULL, NULL));
  if (cudnnReorderFilterAndBias(handle, filter, CUDNN_DEFAULT_REORDER,
                                device_input, device_output + 1, 0, NULL, NULL)
          != CUDNN_STATUS_NOT_SUPPORTED ||
      cudnnReorderFilterAndBias(handle, filter, CUDNN_NO_REORDER,
                                device_input, device_output + 1, 1,
                                device_input, device_output)
          != CUDNN_STATUS_NOT_SUPPORTED ||
      cudnnReorderFilterAndBias(handle, filter, CUDNN_NO_REORDER,
                                device_output + 1, device_output, 0, NULL, NULL)
          != CUDNN_STATUS_BAD_PARAM ||
      cudnnReorderFilterAndBias(handle, filter, CUDNN_NO_REORDER,
                                device_input + 1, device_input + 1,
                                0, NULL, NULL) == CUDNN_STATUS_SUCCESS) {
    fputs("Filter reorder accepted an unsupported mode or invalid span\n", stderr);
    return 1;
  }
  CHECK(cudaMemcpyAsync(output, device_output, sizeof(output),
                        cudaMemcpyDeviceToHost, stream));
  CHECK(cudaStreamSynchronize(stream));
  if (output[0] != 0xad || output[BYTES + 1] != 0xad ||
      memcmp(input, output + 1, sizeof(input)))
    return 1;
  CHECK(cudaFree(device_output));
  CHECK(cudaFree(device_input));
  CHECK(cudnnDestroyFilterDescriptor(filter));
  CHECK(cudnnDestroy(handle));
  CHECK(cudaStreamDestroy(stream));
  puts("PASS cuDNN INT8x32 NO_REORDER filter copy and output guards");
  return 0;
}
