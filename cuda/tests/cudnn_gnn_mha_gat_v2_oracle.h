#ifndef NVK_CUDNN_GNN_MHA_GAT_V2_ORACLE_H_
#define NVK_CUDNN_GNN_MHA_GAT_V2_ORACLE_H_

#ifdef NVK_TEST_OFFICIAL_HEADERS
#include <cudnn_gnn_ops_v9.h>
#else
#include <cudnn_gnn_mha_gat_v2.h>
#endif

int nvk_cudnn_gnn_mha_gat_v2_reference(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask, float *output,
    float *sm_scores, float *act_scores, int dim_node,
    const cudnnGnnMhaParams_t *params);

#endif
