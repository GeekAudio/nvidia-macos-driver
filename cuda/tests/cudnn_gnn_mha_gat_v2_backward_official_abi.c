#include <cudnn_gnn_ops_v9.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *official_gat_v2_backward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, const void *, const void *, const void *, const void *,
    const float *, const float *, void *, void *, void *, void *, void *, void *,
    void *, int, const cudnnGnnMhaParams_t *, cudnnDataType_t,
    cudnnDataType_t);

_Static_assert(offsetof(cudnnGnnCscGraph_t, cscRevOffsets) == 64 &&
                   sizeof(cudnnGnnCscGraph_t) == 72,
               "NVIDIA cuDNN 9.28.1 GNN graph descriptor ABI");
_Static_assert(__builtin_types_compatible_p(
                   __typeof__(&cudnnGnnMhaGatV2Backward),
                   official_gat_v2_backward_signature),
               "NVIDIA cuDNN 9.28.1 GATv2 backward declaration ABI");

int main(void) { return 0; }
