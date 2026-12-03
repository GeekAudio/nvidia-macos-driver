#ifndef NVK_CUDNN_GNN_AGG_SIMPLE_ABI_H
#define NVK_CUDNN_GNN_AGG_SIMPLE_ABI_H

#include <stdint.h>

#define NVK_CUDNN_GNN_AGG_BLOCK_SIZE 128u

enum nvk_cudnn_gnn_agg_operation {
  NVK_CUDNN_GNN_AGG_FORWARD = 0,
  NVK_CUDNN_GNN_AGG_BACKWARD = 1
};

typedef struct {
  uint64_t offsets;
  uint64_t indices;
  uint64_t map_csc_to_coo;
  uint64_t node_features;
  uint64_t edge_features;
  uint64_t concat_features;
  uint64_t output;
  uint64_t grad_output;
  uint64_t grad_node_features;
  uint64_t grad_edge_features;
  uint64_t grad_concat_features;
  int64_t n_src_nodes;
  int64_t n_dst_nodes;
  int64_t n_indices;
  uint32_t node_feat_dim;
  uint32_t edge_feat_dim;
  uint32_t concat_feat_dim;
  uint32_t index_width;
  uint32_t aggregation;
  uint32_t operation;
} nvk_cudnn_gnn_agg_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_gnn_agg_params) == 136,
              "cuDNN GNN aggregation launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_gnn_agg_params) == 136,
               "cuDNN GNN aggregation launch ABI");
#endif

#endif
