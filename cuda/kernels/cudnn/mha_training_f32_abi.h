#ifndef NVK_CUDNN_MHA_TRAINING_F32_ABI_H
#define NVK_CUDNN_MHA_TRAINING_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_MHA_TRAINING_BLOCK_SIZE 128u
#define NVK_CUDNN_MHA_TRAINING_KERNEL_FORWARD "nvk_cudnn_mha_train_forward_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_OUTPUT "nvk_cudnn_mha_train_output_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_QUERY "nvk_cudnn_mha_train_bwd_query_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_KV "nvk_cudnn_mha_train_bwd_kv_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_REDUCE_Q "nvk_cudnn_mha_train_bwd_reduce_q_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_REDUCE_K "nvk_cudnn_mha_train_bwd_reduce_k_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_REDUCE_V "nvk_cudnn_mha_train_bwd_reduce_v_v1"
#define NVK_CUDNN_MHA_TRAINING_KERNEL_BWD_WEIGHTS "nvk_cudnn_mha_train_bwd_weights_v1"

/* All sequence tensors are packed [time, batch, vector] with beam size one.
 * Intermediate offsets are separate 16-byte-aligned addresses in user reserve. */
typedef struct nvk_cudnn_mha_training_f32_params {
  uint64_t queries;
  uint64_t keys;
  uint64_t values;
  uint64_t residuals;
  uint64_t output;
  uint64_t weights;
  uint64_t dout;
  uint64_t dqueries;
  uint64_t dkeys;
  uint64_t dvalues;
  uint64_t dweights;
  uint64_t query_lengths;
  uint64_t key_lengths;
  uint64_t probabilities;
  uint64_t contexts;
  uint64_t dcontexts;
  uint64_t dscores;
  uint64_t dq_heads;
  uint64_t dk_heads;
  uint64_t dv_heads;
  uint32_t batch_size;
  uint32_t query_time_size;
  uint32_t key_time_size;
  uint32_t head_count;
  uint32_t query_size;
  uint32_t key_size;
  uint32_t value_size;
  uint32_t output_size;
  uint32_t query_time_index;
  uint32_t window_lo;
  uint32_t window_hi;
  uint32_t use_output_bias;
  uint32_t add_grad;
  float scale;
} nvk_cudnn_mha_training_f32_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_mha_training_f32_params) == 216,
              "MHA training parameter ABI size");
static_assert(offsetof(nvk_cudnn_mha_training_f32_params, batch_size) == 160,
              "MHA training parameter ABI scalar offset");
#else
_Static_assert(sizeof(nvk_cudnn_mha_training_f32_params) == 216,
               "MHA training parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_mha_training_f32_params, batch_size) == 160,
               "MHA training parameter ABI scalar offset");
#endif

#endif
