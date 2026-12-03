#include <cudnn_gnn_ops_v9.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *official_gat_v2_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, const void *, const float *, void *, void *, void *, int,
    const cudnnGnnMhaParams_t *, cudnnDataType_t);

_Static_assert(sizeof(cudnnGnnMhaParams_t) == 16,
               "NVIDIA cuDNN 9.28.1 GATv2 parameter struct ABI");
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
                   __typeof__(&cudnnGnnMhaGatV2Forward),
                   official_gat_v2_forward_signature),
               "NVIDIA cuDNN 9.28.1 GATv2 forward declaration ABI");

int main(void) { return 0; }
