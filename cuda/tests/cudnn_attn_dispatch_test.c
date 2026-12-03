#include "include/cudnn_attn.h"
#include "kernels/cudnn/multihead_attn_f32_abi.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct fake_launch {
  nvk_cudnn_attn_f32_params params;
  unsigned int grid_x;
  unsigned int block_x;
};

void nvk_attn_fake_reset(void);
size_t nvk_attn_fake_launch_count(void);
int nvk_attn_fake_get_launch(size_t index, struct fake_launch *out);

#define CHECK(condition)                                                       \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__,     \
              #condition);                                                      \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

struct cudnnContext { int marker; };

static cudnnStatus_t set_seq(cudnnSeqDataDescriptor_t descriptor, int time,
                             int batch, int beam, int vector,
                             const int lengths[]) {
  const int dims[CUDNN_SEQDATA_DIM_COUNT] = {time, batch, beam, vector};
  const cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT] = {
      CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_TIME_DIM,
      CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_VECT_DIM};
  return cudnnSetSeqDataDescriptor(
      descriptor, CUDNN_DATA_FLOAT, CUDNN_SEQDATA_DIM_COUNT, dims, axes,
      (size_t)batch * beam, lengths, NULL);
}

int main(int argc, char **argv) {
  if (argc != 2 || !argv[1])
    return 2;
  CHECK(setenv("NVK_CUDNN_ATTN_F32_CUBIN", argv[1], 1) == 0);

  struct cudnnContext handle_storage = {1};
  cudnnHandle_t handle = &handle_storage;
  cudnnAttnDescriptor_t attn = NULL;
  cudnnSeqDataDescriptor_t q = NULL, k = NULL, v = NULL, o = NULL;
  CHECK(cudnnCreateAttnDescriptor(&attn) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnSetAttnDescriptor(
            attn, CUDNN_ATTN_ENABLE_PROJ_BIASES, 1, 0.5,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, NULL, NULL,
            2, 2, 2, 2, 2, 2, 2, 3, 4, 1, 2) == CUDNN_STATUS_SUCCESS);

  CHECK(cudnnCreateSeqDataDescriptor(&q) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnCreateSeqDataDescriptor(&k) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnCreateSeqDataDescriptor(&v) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnCreateSeqDataDescriptor(&o) == CUDNN_STATUS_SUCCESS);
  const int qo_lengths[] = {3, 2};
  const int kv_lengths[] = {3};
  CHECK(set_seq(q, 3, 1, 2, 2, qo_lengths) == CUDNN_STATUS_SUCCESS);
  CHECK(set_seq(o, 3, 1, 2, 2, qo_lengths) == CUDNN_STATUS_SUCCESS);
  CHECK(set_seq(k, 4, 1, 1, 2, kv_lengths) == CUDNN_STATUS_SUCCESS);
  CHECK(set_seq(v, 4, 1, 1, 2, kv_lengths) == CUDNN_STATUS_SUCCESS);

  size_t weight_bytes = 0, workspace_bytes = SIZE_MAX;
  CHECK(cudnnGetMultiHeadAttnBuffers(handle, attn, &weight_bytes,
                                     &workspace_bytes, NULL) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(weight_bytes == 96 && workspace_bytes == 0);

  const int device_qo_lengths[] = {3, 2};
  const int device_kv_lengths[] = {3};
  const void *queries = (const void *)(uintptr_t)0x10000;
  const void *keys = (const void *)(uintptr_t)0x11000;
  const void *values = (const void *)(uintptr_t)0x12000;
  const void *residual = (const void *)(uintptr_t)0x13000;
  void *output = (void *)(uintptr_t)0x14000;
  const void *weights = (const void *)(uintptr_t)0x20000;
  const int lo_all[] = {0, 0, 1};
  const int hi_all[] = {0, 1, INT_MAX};
  nvk_attn_fake_reset();
  CHECK(cudnnMultiHeadAttnForward(
            handle, attn, -1, lo_all, hi_all, device_qo_lengths,
            device_kv_lengths, q, queries, residual, k, keys, v, values, o,
            output, weight_bytes, weights, 0, NULL, 0, NULL) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(nvk_attn_fake_launch_count() == 3);
  const int expected_lo[] = {0, 0, 1};
  const int expected_hi[] = {0, 1, INT_MAX};
  for (size_t index = 0; index < 3; ++index) {
    struct fake_launch launch;
    CHECK(nvk_attn_fake_get_launch(index, &launch));
    CHECK(launch.params.query_time_index == index);
    CHECK(launch.params.lo_window == expected_lo[index]);
    CHECK(launch.params.hi_window == expected_hi[index]);
    CHECK(launch.params.q_time_size == 3 && launch.params.kv_time_size == 4);
    CHECK(launch.params.query_beam_size == 2 &&
          launch.params.kv_beam_size == 1);
    CHECK(launch.params.q_stride_time == 4 &&
          launch.params.q_stride_batch == 12 &&
          launch.params.q_stride_beam == 2 &&
          launch.params.q_stride_vect == 1);
    CHECK(launch.params.k_stride_time == 2 &&
          launch.params.k_stride_beam == 2 &&
          launch.params.k_stride_vect == 1);
    CHECK(launch.params.q_weight_offset == 0 &&
          launch.params.k_weight_offset == 4 &&
          launch.params.v_weight_offset == 8 &&
          launch.params.o_weight_offset == 12 &&
          launch.params.q_bias_offset == 16 &&
          launch.params.k_bias_offset == 18 &&
          launch.params.v_bias_offset == 20 &&
          launch.params.o_bias_offset == 22);
    CHECK(launch.params.use_biases == 1);
    CHECK(launch.grid_x == 1 &&
          launch.block_x == NVK_CUDNN_ATTN_F32_BLOCK_SIZE);
  }

  const int lo_step[] = {0, 1, -100};
  const int hi_step[] = {0, INT_MAX, -100};
  nvk_attn_fake_reset();
  CHECK(cudnnMultiHeadAttnForward(
            handle, attn, 1, lo_step, hi_step, device_qo_lengths,
            device_kv_lengths, q, queries, residual, k, keys, v, values, o,
            output, weight_bytes, weights, 0, NULL, 0, NULL) ==
        CUDNN_STATUS_SUCCESS);
  CHECK(nvk_attn_fake_launch_count() == 1);
  struct fake_launch step_launch;
  CHECK(nvk_attn_fake_get_launch(0, &step_launch));
  CHECK(step_launch.params.query_time_index == 1 &&
        step_launch.params.lo_window == 1 &&
        step_launch.params.hi_window == INT_MAX);

  nvk_attn_fake_reset();
  CHECK(cudnnMultiHeadAttnForward(
            handle, attn, 3, lo_all, hi_all, device_qo_lengths,
            device_kv_lengths, q, queries, residual, k, keys, v, values, o,
            output, weight_bytes, weights, 0, NULL, 0, NULL) ==
        CUDNN_STATUS_BAD_PARAM);
  CHECK(nvk_attn_fake_launch_count() == 0);

  const int lo_bad[] = {0, 0, 2};
  const int hi_bad[] = {0, 1, 1};
  CHECK(cudnnMultiHeadAttnForward(
            handle, attn, -1, lo_bad, hi_bad, device_qo_lengths,
            device_kv_lengths, q, queries, residual, k, keys, v, values, o,
            output, weight_bytes, weights, 0, NULL, 0, NULL) ==
        CUDNN_STATUS_BAD_PARAM);
  CHECK(nvk_attn_fake_launch_count() == 0);

  void *reserve = (void *)(uintptr_t)0x30000;
  CHECK(cudnnMultiHeadAttnForward(
            handle, attn, 0, lo_all, hi_all, device_qo_lengths,
            device_kv_lengths, q, queries, residual, k, keys, v, values, o,
            output, weight_bytes, weights, 0, NULL, 0, reserve) ==
        CUDNN_STATUS_NOT_SUPPORTED);
  CHECK(nvk_attn_fake_launch_count() == 0);

  CHECK(cudnnDestroySeqDataDescriptor(q) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnDestroySeqDataDescriptor(k) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnDestroySeqDataDescriptor(v) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnDestroySeqDataDescriptor(o) == CUDNN_STATUS_SUCCESS);
  CHECK(cudnnDestroyAttnDescriptor(attn) == CUDNN_STATUS_SUCCESS);
  return 0;
}
