#ifndef NVK_CUDNN_GNN_MHA_GAT_V2_BACKWARD_F32_ABI_H_
#define NVK_CUDNN_GNN_MHA_GAT_V2_BACKWARD_F32_ABI_H_

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_GNN_MHA_GAT_V2_BWD_BLOCK_SIZE 128u

typedef struct {
  uint64_t csc_offsets;
  uint64_t csc_indices;
  uint64_t map_csc_to_coo;
  uint64_t csc_rev_offsets;
  uint64_t map_rev_to_coo;
  uint64_t grad_out;
  uint64_t src_features;
  uint64_t dst_features;
  uint64_t edge_features;
  uint64_t attn_weights;
  uint64_t sm_scores;
  uint64_t act_scores;
  uint64_t dropout_mask;
  uint64_t grad_attention;
  uint64_t grad_src_features;
  uint64_t grad_dst_features;
  uint64_t grad_edge_features;
  uint64_t grad_weights;
  uint64_t grad_sm_scores;
  uint64_t grad_wspace_feat;
  uint64_t grad_wspace_weights;
  uint64_t init_output;
  uint64_t init_count;
  int64_t n_src_nodes;
  int64_t n_dst_nodes;
  int64_t n_indices;
  uint32_t dim_node;
  uint32_t num_heads;
  uint32_t dim_head;
  uint32_t index_width;
  uint32_t output_width;
  uint32_t activation;
  uint32_t concat_heads;
  uint32_t deterministic;
  uint32_t aliased_node_gradients;
  float activation_alpha;
} nvk_cudnn_gnn_mha_gat_v2_backward_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_gnn_mha_gat_v2_backward_params) == 248,
              "cuDNN GNN MHA GATv2 backward launch ABI");
static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_backward_params,
                       n_src_nodes) == 184,
              "cuDNN GNN MHA GATv2 backward count ABI offset");
static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_backward_params,
                       activation_alpha) == 244,
              "cuDNN GNN MHA GATv2 backward activation ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_gnn_mha_gat_v2_backward_params) == 248,
               "cuDNN GNN MHA GATv2 backward launch ABI");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_backward_params,
                        n_src_nodes) == 184,
               "cuDNN GNN MHA GATv2 backward count ABI offset");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_backward_params,
                        activation_alpha) == 244,
               "cuDNN GNN MHA GATv2 backward activation ABI offset");
#endif

#endif
