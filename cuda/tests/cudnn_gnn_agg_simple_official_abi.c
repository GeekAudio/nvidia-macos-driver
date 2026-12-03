#include <cudnn.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *gnn_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, void *, void *, int, int, int, cudnnDataType_t,
    cudnnGnnAggOp_t);
typedef cudnnStatus_t(CUDNNWINAPI *gnn_backward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    void *, void *, void *, int, int, int, cudnnDataType_t, cudnnGnnAggOp_t);

_Static_assert(_Generic(&cudnnGnnAggSimpleForward,
                        gnn_forward_signature: 1, default: 0),
               "official cuDNN 9.28.1 forward signature");
_Static_assert(_Generic(&cudnnGnnAggSimpleBackward,
                        gnn_backward_signature: 1, default: 0),
               "official cuDNN 9.28.1 backward signature");
_Static_assert(offsetof(cudnnGnnCscGraph_t, cscOffsets) == 0,
               "official graph ABI: cscOffsets");
_Static_assert(offsetof(cudnnGnnCscGraph_t, cscIndices) == 8,
               "official graph ABI: cscIndices");
_Static_assert(offsetof(cudnnGnnCscGraph_t, mapCscToCoo) == 16,
               "official graph ABI: mapCscToCoo");
_Static_assert(offsetof(cudnnGnnCscGraph_t, mapRevToCoo) == 24,
               "official graph ABI: mapRevToCoo");
_Static_assert(offsetof(cudnnGnnCscGraph_t, nSrcNodes) == 32,
               "official graph ABI: nSrcNodes");
_Static_assert(offsetof(cudnnGnnCscGraph_t, nDstNodes) == 40,
               "official graph ABI: nDstNodes");
_Static_assert(offsetof(cudnnGnnCscGraph_t, nIndices) == 48,
               "official graph ABI: nIndices");
_Static_assert(offsetof(cudnnGnnCscGraph_t, idxType) == 56,
               "official graph ABI: idxType");
_Static_assert(offsetof(cudnnGnnCscGraph_t, cscRevOffsets) == 64,
               "official graph ABI: cscRevOffsets");
_Static_assert(sizeof(cudnnGnnCscGraph_t) == 72,
               "official cuDNN 9.28.1 graph descriptor ABI");
_Static_assert(CUDNN_GNN_AGG_SUM == 0 && CUDNN_GNN_AGG_MEAN == 1 &&
                   CUDNN_GNN_AGG_MAX == 2 && CUDNN_GNN_AGG_MIN == 3,
               "official aggregation enum values");
_Static_assert(CUDNN_DATA_INT32 == 4 && CUDNN_DATA_INT64 == 10,
               "official graph index data type values");
_Static_assert(CUDNN_VERSION == 92801, "official cuDNN 9.28.1 headers");
