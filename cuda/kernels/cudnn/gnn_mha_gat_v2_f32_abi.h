#ifndef NVK_CUDNN_GNN_MHA_GAT_V2_F32_ABI_H_
#define NVK_CUDNN_GNN_MHA_GAT_V2_F32_ABI_H_

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_GNN_MHA_GAT_V2_BLOCK_SIZE 128u

typedef struct {
  uint64_t csc_offsets;
  uint64_t csc_indices;
  uint64_t map_csc_to_coo;
  uint64_t src_features;
  uint64_t dst_features;
  uint64_t edge_features;
  uint64_t attn_weights;
  uint64_t dropout_mask;
  uint64_t output;
  uint64_t sm_scores;
  uint64_t act_scores;
  int64_t n_src_nodes;
  int64_t n_dst_nodes;
  int64_t n_indices;
  uint32_t dim_node;
  uint32_t num_heads;
  uint32_t dim_head;
  uint32_t index_width;
  uint32_t activation;
  uint32_t concat_heads;
  float activation_alpha;
} nvk_cudnn_gnn_mha_gat_v2_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_gnn_mha_gat_v2_params) == 144,
              "cuDNN GNN MHA GATv2 launch ABI");
static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_params, n_src_nodes) == 88,
              "cuDNN GNN MHA GATv2 count ABI offset");
static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_params, activation_alpha) == 136,
              "cuDNN GNN MHA GATv2 activation ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_gnn_mha_gat_v2_params) == 144,
               "cuDNN GNN MHA GATv2 launch ABI");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_params, n_src_nodes) == 88,
               "cuDNN GNN MHA GATv2 count ABI offset");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_params, activation_alpha) == 136,
               "cuDNN GNN MHA GATv2 activation ABI offset");
#endif

#endif
