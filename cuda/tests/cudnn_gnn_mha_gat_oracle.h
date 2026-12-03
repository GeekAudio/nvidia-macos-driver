#ifndef NVK_CUDNN_GNN_MHA_GAT_ORACLE_H_
#define NVK_CUDNN_GNN_MHA_GAT_ORACLE_H_

#include <cudnn.h>

int nvk_cudnn_gnn_mha_gat_reference(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask, float *output,
    float *sm_scores, int dim_node, int dim_edge,
    const cudnnGnnMhaParams_t *params);

#endif
