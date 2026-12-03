#include <cudnn_gnn_ops.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *official_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, void *, void *, int, int, int, cudnnDataType_t,
    cudnnGnnAggOp_t);
typedef cudnnStatus_t(CUDNNWINAPI *official_backward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    void *, void *, void *, int, int, int, cudnnDataType_t, cudnnGnnAggOp_t);

_Static_assert(_Generic(&cudnnGnnAggSimpleForward,
                        official_forward_signature: 1, default: 0),
               "cuDNN 9.28.1 GNN forward ABI");
_Static_assert(_Generic(&cudnnGnnAggSimpleBackward,
                        official_backward_signature: 1, default: 0),
               "cuDNN 9.28.1 GNN backward ABI");
_Static_assert(CUDNN_GNN_AGG_SUM == 0 && CUDNN_GNN_AGG_MEAN == 1 &&
                   CUDNN_GNN_AGG_MAX == 2 && CUDNN_GNN_AGG_MIN == 3,
               "cuDNN 9.28.1 aggregation enum ABI");
_Static_assert(sizeof(cudnnGnnCscGraph_t) == 72,
               "cuDNN 9.28.1 CSC graph ABI");
_Static_assert(CUDNN_VERSION == 92801, "cuDNN 9.28.1 headers");
