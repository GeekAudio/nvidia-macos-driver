#ifndef NVK_CUDNN_GNN_MHA_GAT_V2_BACKWARD_ORACLE_H_
#define NVK_CUDNN_GNN_MHA_GAT_V2_BACKWARD_ORACLE_H_

#ifdef NVK_TEST_OFFICIAL_HEADERS
#include <cudnn_gnn_ops_v9.h>
#else
#include <cudnn_gnn_mha_gat_v2_backward.h>
#endif

int nvk_cudnn_gnn_mha_gat_v2_backward_reference(
    const cudnnGnnCscGraph_t *graph, const float *grad_out,
    const float *src_features, const float *dst_features,
    const float *edge_features, const float *attn_weights,
    const float *sm_scores, const float *act_scores,
    const float *dropout_mask, const float *grad_attention,
    float *grad_src_features, float *grad_dst_features,
    float *grad_edge_features, float *grad_weights, float *grad_sm_scores,
    float *grad_wspace_feat, float *grad_wspace_weights, int dim_node,
    const cudnnGnnMhaParams_t *params);

float nvk_cudnn_gnn_mha_gat_v2_backward_loss(
    const cudnnGnnCscGraph_t *graph, const float *src_features,
    const float *dst_features, const float *edge_features,
    const float *attn_weights, const float *dropout_mask,
    const float *grad_attention, const float *grad_out, int dim_node,
    const cudnnGnnMhaParams_t *params);

#endif
