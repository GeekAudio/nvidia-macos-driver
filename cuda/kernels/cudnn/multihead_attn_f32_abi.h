#ifndef NVK_CUDNN_MULTIHEAD_ATTN_F32_ABI_H
#define NVK_CUDNN_MULTIHEAD_ATTN_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_ATTN_F32_BLOCK_SIZE 128u
#define NVK_CUDNN_ATTN_F32_KERNEL "nvk_cudnn_attn_f32_forward_v1"

/* One launch handles one query time step and a flat batch/beam/output tile.
 * Weight offsets are measured in FP32 elements in Q,K,V,O,Qb,Kb,Vb,Ob order. */
typedef struct nvk_cudnn_attn_f32_params {
  uint64_t base_index;
  uint64_t queries;
  uint64_t keys;
  uint64_t values;
  uint64_t residuals;
  uint64_t output;
  uint64_t weights;
  uint64_t dev_seq_lengths_qo;
  uint64_t dev_seq_lengths_kv;
  uint64_t q_weight_offset;
  uint64_t k_weight_offset;
  uint64_t v_weight_offset;
  uint64_t o_weight_offset;
  uint64_t q_bias_offset;
  uint64_t k_bias_offset;
  uint64_t v_bias_offset;
  uint64_t o_bias_offset;
  uint64_t q_stride_time;
  uint64_t q_stride_batch;
  uint64_t q_stride_beam;
  uint64_t q_stride_vect;
  uint64_t k_stride_time;
  uint64_t k_stride_batch;
  uint64_t k_stride_beam;
  uint64_t k_stride_vect;
  uint64_t v_stride_time;
  uint64_t v_stride_batch;
  uint64_t v_stride_beam;
  uint64_t v_stride_vect;
  uint64_t o_stride_time;
  uint64_t o_stride_batch;
  uint64_t o_stride_beam;
  uint64_t o_stride_vect;
  uint32_t query_time_index;
  uint32_t q_time_size;
  uint32_t kv_time_size;
  uint32_t batch_size;
  uint32_t query_beam_size;
  uint32_t kv_beam_size;
  uint32_t q_size;
  uint32_t k_size;
  uint32_t v_size;
  uint32_t output_size;
  uint32_t n_heads;
  uint32_t q_proj_size;
  uint32_t k_proj_size;
  uint32_t v_proj_size;
  uint32_t o_proj_size;
  uint32_t use_biases;
  int32_t lo_window;
  int32_t hi_window;
  float sm_scaler;
} nvk_cudnn_attn_f32_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_attn_f32_params) == 344,
              "legacy MHA kernel parameter ABI size");
static_assert(offsetof(nvk_cudnn_attn_f32_params, query_time_index) == 264,
              "legacy MHA kernel parameter ABI offset");
static_assert(offsetof(nvk_cudnn_attn_f32_params, lo_window) == 328,
              "legacy MHA window parameter ABI offset");
static_assert(offsetof(nvk_cudnn_attn_f32_params, sm_scaler) == 336,
              "legacy MHA scaler parameter ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_attn_f32_params) == 344,
               "legacy MHA kernel parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_attn_f32_params, query_time_index) == 264,
               "legacy MHA kernel parameter ABI offset");
_Static_assert(offsetof(nvk_cudnn_attn_f32_params, lo_window) == 328,
               "legacy MHA window parameter ABI offset");
_Static_assert(offsetof(nvk_cudnn_attn_f32_params, sm_scaler) == 336,
               "legacy MHA scaler parameter ABI offset");
#endif

#endif
