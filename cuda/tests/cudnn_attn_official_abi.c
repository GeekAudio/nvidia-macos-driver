#include <cudnn_adv_v9.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                       \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__,     \
              #condition);                                                      \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

struct cudnnContext {
  int marker;
};

struct cudnnTensorStruct {
  cudnnDataType_t type;
  int rank;
  int dimensions[8];
  int strides[8];
  int configured;
};

int main(void) {
  struct cudnnContext fake_handle = {1};
  cudnnHandle_t handle = &fake_handle;
  cudnnAttnDescriptor_t descriptor = NULL;
  CHECK(cudnnCreateAttnDescriptor(&descriptor) == CUDNN_STATUS_SUCCESS);
  CHECK(descriptor != NULL);
  CHECK(cudnnGetAttnDescriptor(descriptor, NULL, NULL, NULL, NULL, NULL, NULL,
                               NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                               NULL, NULL, NULL, NULL, NULL) ==
        CUDNN_STATUS_BAD_PARAM);

  CHECK(cudnnSetAttnDescriptor(
            descriptor,
            CUDNN_ATTN_QUERYMAP_ONE_TO_ONE | CUDNN_ATTN_ENABLE_PROJ_BIASES,
            2, 0.5, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH,
            NULL, NULL, 3, 2, 4, 2, 2, 3, 5, 8, 6, 2, 1) ==
        CUDNN_STATUS_SUCCESS);

  unsigned mode = 0;
  int heads = 0;
  double scaler = 0.0;
  cudnnDataType_t data_type = CUDNN_DATA_DOUBLE;
  cudnnDataType_t compute_prec = CUDNN_DATA_DOUBLE;
  cudnnMathType_t math_type = CUDNN_TENSOR_OP_MATH;
  int q_size = 0, k_size = 0, v_size = 0;
  int q_proj = 0, k_proj = 0, v_proj = 0, o_proj = 0;
  int qo_max = 0, kv_max = 0, batch = 0, beam = 0;
  CHECK(cudnnGetAttnDescriptor(
            descriptor, &mode, &heads, &scaler, &data_type, &compute_prec,
            &math_type, NULL, NULL, &q_size, &k_size, &v_size, &q_proj,
            &k_proj, &v_proj, &o_proj, &qo_max, &kv_max, &batch, &beam) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(mode == (CUDNN_ATTN_QUERYMAP_ONE_TO_ONE |
                 CUDNN_ATTN_ENABLE_PROJ_BIASES));
  CHECK(heads == 2 && scaler == 0.5);
  CHECK(data_type == CUDNN_DATA_FLOAT && compute_prec == CUDNN_DATA_FLOAT);
  CHECK(math_type == CUDNN_DEFAULT_MATH);
  CHECK(q_size == 3 && k_size == 2 && v_size == 4);
  CHECK(q_proj == 2 && k_proj == 2 && v_proj == 3 && o_proj == 5);
  CHECK(qo_max == 8 && kv_max == 6 && batch == 2 && beam == 1);

  size_t weight_bytes = 0, workspace_bytes = 1;
  CHECK(cudnnGetMultiHeadAttnBuffers(handle, descriptor, &weight_bytes,
                                     &workspace_bytes, NULL) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(weight_bytes == 392 && workspace_bytes == 0);
  size_t reserve_bytes = 0;
  CHECK(cudnnGetMultiHeadAttnBuffers(handle, descriptor, &weight_bytes,
                                     &workspace_bytes, &reserve_bytes) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(weight_bytes == 392 && workspace_bytes == 0 &&
        reserve_bytes == 3776);

  unsigned char storage[392];
  struct cudnnTensorStruct tensor = {0};
  cudnnTensorDescriptor_t weight_desc = (cudnnTensorDescriptor_t)&tensor;
  void *weight_address = NULL;
  const size_t offsets[CUDNN_ATTN_WKIND_COUNT] = {
      0, 48, 80, 176, 296, 312, 328, 352};
  for (int kind = 0; kind < CUDNN_ATTN_WKIND_COUNT; ++kind) {
    CHECK(cudnnGetMultiHeadAttnWeights(
              handle, descriptor, (cudnnMultiHeadAttnWeightKind_t)kind,
              sizeof(storage), storage, weight_desc, &weight_address) ==
          CUDNN_STATUS_SUCCESS);
    CHECK(weight_address == storage + offsets[kind]);
    CHECK(tensor.configured && tensor.type == CUDNN_DATA_FLOAT &&
          tensor.rank == 3);
    CHECK(tensor.dimensions[0] == 2);
    CHECK(tensor.strides[2] == 1);
  }
  CHECK(tensor.dimensions[1] == 5 && tensor.dimensions[2] == 1);
  CHECK(tensor.strides[0] == 5 && tensor.strides[1] == 1);

  CHECK(cudnnGetMultiHeadAttnWeights(
            handle, descriptor, CUDNN_MH_ATTN_O_WEIGHTS,
            sizeof(storage) - 1, storage, weight_desc, &weight_address) ==
        CUDNN_STATUS_BAD_PARAM);
  CHECK(cudnnGetMultiHeadAttnWeights(
            handle, descriptor, (cudnnMultiHeadAttnWeightKind_t)-1,
            sizeof(storage), storage, weight_desc, &weight_address) ==
        CUDNN_STATUS_BAD_PARAM);
  CHECK(cudnnGetMultiHeadAttnWeights(
            handle, descriptor, CUDNN_MH_ATTN_O_BIASES,
            sizeof(storage), (const void *)(uintptr_t)(UINTPTR_MAX - 8),
            weight_desc, &weight_address) == CUDNN_STATUS_BAD_PARAM);

  CHECK(cudnnSetAttnDescriptor(
            descriptor, 0, 2, 0.5, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
            CUDNN_DEFAULT_MATH, NULL, NULL, 3, 3, 4, 1, 2, 3, 5, 8, 6, 2,
            1) == CUDNN_STATUS_BAD_PARAM);
  CHECK(cudnnGetAttnDescriptor(descriptor, &mode, NULL, NULL, NULL, NULL, NULL,
                               NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                               NULL, NULL, NULL, NULL, NULL) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(mode == (CUDNN_ATTN_QUERYMAP_ONE_TO_ONE |
                 CUDNN_ATTN_ENABLE_PROJ_BIASES));
  CHECK(cudnnMultiHeadAttnForward(
            handle, descriptor, -1, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
            NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, 0, NULL, 0, NULL) ==
        CUDNN_STATUS_BAD_PARAM);

  CHECK(cudnnDestroyAttnDescriptor(descriptor) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnDestroyAttnDescriptor(descriptor) == CUDNN_STATUS_BAD_PARAM);
  CHECK(cudnnDestroyAttnDescriptor(NULL) == CUDNN_STATUS_SUCCESS);

  cudnnAttnDescriptor_t training_descriptor = NULL;
  CHECK(cudnnCreateAttnDescriptor(&training_descriptor) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnSetAttnDescriptor(
            training_descriptor, CUDNN_ATTN_ENABLE_PROJ_BIASES, 2, 0.5,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, NULL, NULL,
            2, 2, 2, 0, 0, 0, 3, 4, 5, 2, 1) == CUDNN_STATUS_SUCCESS);
  reserve_bytes = 0;
  weight_bytes = 0;
  workspace_bytes = SIZE_MAX;
  CHECK(cudnnGetMultiHeadAttnBuffers(handle, training_descriptor, &weight_bytes,
                                     &workspace_bytes, &reserve_bytes) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(weight_bytes == 72 && workspace_bytes == 0 && reserve_bytes == 1792);
  CHECK(cudnnMultiHeadAttnForward(
            handle, training_descriptor, 0, NULL, NULL, NULL, NULL, NULL,
            NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, 0, NULL,
            reserve_bytes, (void *)(uintptr_t)0x10000) ==
        CUDNN_STATUS_NOT_SUPPORTED);
  CHECK(cudnnMultiHeadAttnBackwardData(
            handle, training_descriptor, NULL, NULL, NULL, NULL, NULL, NULL,
            NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL,
            0, NULL, 0, NULL) == CUDNN_STATUS_BAD_PARAM);
  CHECK(cudnnMultiHeadAttnBackwardWeights(
            handle, training_descriptor, (cudnnWgradMode_t)-1, NULL, NULL,
            NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, 0,
            NULL) == CUDNN_STATUS_BAD_PARAM);
  CHECK(cudnnDestroyAttnDescriptor(training_descriptor) == CUDNN_STATUS_SUCCESS);
  return 0;
}
