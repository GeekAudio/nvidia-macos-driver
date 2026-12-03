#include <cudnn_gnn_ops_v9.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *official_gat_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, const void *, const float *, void *, void *, int, int,
    const cudnnGnnMhaParams_t *, cudnnDataType_t);

_Static_assert(CUDNN_GNN_ACT_LINEAR == 0 && CUDNN_GNN_ACT_RELU == 1 &&
                   CUDNN_GNN_ACT_SIGMOID == 2 && CUDNN_GNN_ACT_TANH == 3 &&
                   CUDNN_GNN_ACT_ELU == 4 && CUDNN_GNN_ACT_SCALAR == 5 &&
                   CUDNN_GNN_ACT_LEAKY_RELU == 6,
               "NVIDIA cuDNN 9.28.1 GAT activation enum ABI");
_Static_assert(offsetof(cudnnGnnMhaParams_t, activation) == 0 &&
                   offsetof(cudnnGnnMhaParams_t, activationAlpha) == 4 &&
                   offsetof(cudnnGnnMhaParams_t, numHeads) == 8 &&
                   offsetof(cudnnGnnMhaParams_t, concatHeads) == 12 &&
                   sizeof(cudnnGnnMhaParams_t) == 16,
               "NVIDIA cuDNN 9.28.1 GAT parameter struct ABI");
_Static_assert(offsetof(cudnnGnnCscGraph_t, cscOffsets) == 0 &&
                   offsetof(cudnnGnnCscGraph_t, cscIndices) == 8 &&
                   offsetof(cudnnGnnCscGraph_t, mapCscToCoo) == 16 &&
                   offsetof(cudnnGnnCscGraph_t, mapRevToCoo) == 24 &&
                   offsetof(cudnnGnnCscGraph_t, nSrcNodes) == 32 &&
                   offsetof(cudnnGnnCscGraph_t, nDstNodes) == 40 &&
                   offsetof(cudnnGnnCscGraph_t, nIndices) == 48 &&
                   offsetof(cudnnGnnCscGraph_t, idxType) == 56 &&
                   offsetof(cudnnGnnCscGraph_t, cscRevOffsets) == 64 &&
                   sizeof(cudnnGnnCscGraph_t) == 72,
               "NVIDIA cuDNN 9.28.1 GNN CSC descriptor ABI");
_Static_assert(__builtin_types_compatible_p(
                   __typeof__(&cudnnGnnMhaGatForward),
                   official_gat_forward_signature),
               "NVIDIA cuDNN 9.28.1 GAT forward declaration ABI");

int main(void) { return 0; }
