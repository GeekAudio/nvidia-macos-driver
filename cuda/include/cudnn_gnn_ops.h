#ifndef CUDNN_GNN_OPS_H_
#define CUDNN_GNN_OPS_H_

#include "cudnn.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  CUDNN_GNN_AGG_SUM = 0,
  CUDNN_GNN_AGG_MEAN = 1,
  CUDNN_GNN_AGG_MAX = 2,
  CUDNN_GNN_AGG_MIN = 3
} cudnnGnnAggOp_t;

/* CSC graph ABI from cuDNN 9.28.1. All non-NULL arrays are device memory and
 * use idxType. mapCscToCoo maps each CSC edge row to its feature-table row.
 * The reverse mapping fields are unused by the nondeterministic SUM/MEAN path.
 */
typedef struct {
  const void *cscOffsets;
  const void *cscIndices;
  const void *mapCscToCoo;
  const void *mapRevToCoo;
  int64_t nSrcNodes;
  int64_t nDstNodes;
  int64_t nIndices;
  cudnnDataType_t idxType;
  const void *cscRevOffsets;
} cudnnGnnCscGraph_t;

#if defined(__cplusplus)
static_assert(offsetof(cudnnGnnCscGraph_t, cscOffsets) == 0 &&
                  offsetof(cudnnGnnCscGraph_t, cscIndices) == 8 &&
                  offsetof(cudnnGnnCscGraph_t, mapCscToCoo) == 16 &&
                  offsetof(cudnnGnnCscGraph_t, mapRevToCoo) == 24 &&
                  offsetof(cudnnGnnCscGraph_t, nSrcNodes) == 32 &&
                  offsetof(cudnnGnnCscGraph_t, nDstNodes) == 40 &&
                  offsetof(cudnnGnnCscGraph_t, nIndices) == 48 &&
                  offsetof(cudnnGnnCscGraph_t, idxType) == 56 &&
                  offsetof(cudnnGnnCscGraph_t, cscRevOffsets) == 64 &&
                  sizeof(cudnnGnnCscGraph_t) == 72,
              "cuDNN GNN CSC descriptor ABI");
#else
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
               "cuDNN GNN CSC descriptor ABI");
#endif

/* This backend implements FP32 SUM and MEAN with int32/int64 CSC indices on
 * SM 8.6-compatible devices. Features and output are dense row-major arrays.
 * For SUM/MEAN, outPositions must be NULL. The graph must contain valid CSC
 * offsets: offsets[0] == 0, offsets[nDstNodes] == nIndices, and offsets must
 * be nondecreasing. A graph with destination nodes but no edges is rejected
 * to match the cuDNN GNN backend contract; zero-degree destinations are
 * accepted when the graph contains edges for other destinations.
 * For zero-degree destinations, SUM is zero and MEAN follows IEEE-754 division
 * (zero divided by zero produces NaN).
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnAggSimpleForward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *nodeFeatures, const void *edgeFeatures,
    const void *concatFeatures, void *output, void *outPositions,
    int nodeFeatDim, int edgeFeatDim, int concatFeatDim,
    cudnnDataType_t dataType, cudnnGnnAggOp_t aggOp);

/* gradNodeFeatures and gradEdgeFeatures must be zero-initialized. Their
 * accumulation uses FP32 atomics and is therefore nondeterministic in order.
 * gradConcatFeatures is overwritten directly. No host/device synchronization
 * is introduced; work is enqueued on stream.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnAggSimpleBackward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *gradOutput, const void *outPositions,
    void *gradNodeFeatures, void *gradEdgeFeatures,
    void *gradConcatFeatures, int nodeFeatDim, int edgeFeatDim,
    int concatFeatDim, cudnnDataType_t dataType, cudnnGnnAggOp_t aggOp);

#ifdef __cplusplus
}
#endif

#endif
