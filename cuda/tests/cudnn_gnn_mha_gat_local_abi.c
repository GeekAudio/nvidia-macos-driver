#include "../include/cudnn_gnn_mha_gat.h"
#include "../kernels/cudnn/gnn_mha_gat_f32_abi.h"

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *local_gat_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, const void *, const float *, void *, void *, int, int,
    const cudnnGnnMhaParams_t *, cudnnDataType_t);

_Static_assert(CUDNN_GNN_ACT_LINEAR == 0 && CUDNN_GNN_ACT_RELU == 1 &&
                   CUDNN_GNN_ACT_SIGMOID == 2 && CUDNN_GNN_ACT_TANH == 3 &&
                   CUDNN_GNN_ACT_ELU == 4 && CUDNN_GNN_ACT_SCALAR == 5 &&
                   CUDNN_GNN_ACT_LEAKY_RELU == 6,
               "cuDNN 9.28.1 GAT activation enum ABI");
_Static_assert(offsetof(cudnnGnnMhaParams_t, activation) == 0 &&
                   offsetof(cudnnGnnMhaParams_t, activationAlpha) == 4 &&
                   offsetof(cudnnGnnMhaParams_t, numHeads) == 8 &&
                   offsetof(cudnnGnnMhaParams_t, concatHeads) == 12 &&
                   sizeof(cudnnGnnMhaParams_t) == 16,
               "cuDNN 9.28.1 GAT parameter struct ABI");
_Static_assert(_Generic(&cudnnGnnMhaGatForward,
                        local_gat_forward_signature: 1, default: 0),
               "local cuDNN GAT forward declaration ABI");
_Static_assert(sizeof(nvk_cudnn_gnn_mha_gat_params) == 136,
               "GAT kernel launch parameter ABI");

int main(void) { return 0; }
