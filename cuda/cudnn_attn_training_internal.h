#ifndef NVK_CUDNN_ATTN_TRAINING_INTERNAL_H
#define NVK_CUDNN_ATTN_TRAINING_INTERNAL_H

#include "include/cudnn_attn.h"

cudnnStatus_t nvk_cudnn_mha_training_reserve_size(
    const cudnnAttnDescriptor_t attn_desc, size_t *reserve_size);

cudnnStatus_t nvk_cudnn_mha_training_forward(
    cudnnHandle_t handle, const cudnnAttnDescriptor_t attn_desc, int curr_idx,
    const int lo_window_idx[], const int hi_window_idx[],
    const int dev_seq_lengths_qo[], const int dev_seq_lengths_kv[],
    const cudnnSeqDataDescriptor_t q_desc, const void *queries,
    const void *residuals, const cudnnSeqDataDescriptor_t k_desc,
    const void *keys, const cudnnSeqDataDescriptor_t v_desc,
    const void *values, const cudnnSeqDataDescriptor_t o_desc, void *out,
    size_t weight_size_in_bytes, const void *weights,
    size_t work_space_size_in_bytes, void *work_space,
    size_t reserve_space_size_in_bytes, void *reserve_space);

#endif
