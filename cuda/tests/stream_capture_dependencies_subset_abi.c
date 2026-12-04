#include "cuda_subset.h"
#include "include/cuda_runtime_api.h"

#include <stddef.h>

#define ASSERT_API_TYPE(symbol, type) \
    _Static_assert(__builtin_types_compatible_p(__typeof__(&(symbol)), type), \
                   #symbol " ABI signature changed")

typedef CUresult (*DriverUpdateV1)(CUstream, CUgraphNode *, size_t, unsigned int);
typedef CUresult (*DriverUpdateV2)(CUstream, CUgraphNode *,
                                   const CUgraphEdgeData *, size_t, unsigned int);
typedef CUresult (*DriverBeginCaptureToGraph)(CUstream, CUgraph,
    const CUgraphNode *, const CUgraphEdgeData *, size_t, CUstreamCaptureMode);
typedef cudaError_t (*RuntimeUpdateV1)(cudaStream_t, cudaGraphNode_t *, size_t,
                                       unsigned int);
typedef cudaError_t (*RuntimeUpdateV2)(cudaStream_t, cudaGraphNode_t *,
                                       const cudaGraphEdgeData *, size_t,
                                       unsigned int);
typedef cudaError_t (*RuntimeBeginCaptureToGraph)(cudaStream_t, cudaGraph_t,
    const cudaGraphNode_t *, const cudaGraphEdgeData *, size_t,
    enum cudaStreamCaptureMode);

ASSERT_API_TYPE(cuStreamUpdateCaptureDependencies, DriverUpdateV1);
ASSERT_API_TYPE(cuStreamUpdateCaptureDependencies_v2, DriverUpdateV2);
ASSERT_API_TYPE(cuStreamUpdateCaptureDependencies_ptsz, DriverUpdateV1);
ASSERT_API_TYPE(cuStreamUpdateCaptureDependencies_v2_ptsz, DriverUpdateV2);
ASSERT_API_TYPE(cuStreamBeginCaptureToGraph, DriverBeginCaptureToGraph);
ASSERT_API_TYPE(cuStreamBeginCaptureToGraph_ptsz, DriverBeginCaptureToGraph);
ASSERT_API_TYPE(cudaStreamUpdateCaptureDependencies, RuntimeUpdateV1);
ASSERT_API_TYPE(cudaStreamUpdateCaptureDependencies_v2, RuntimeUpdateV2);
ASSERT_API_TYPE(cudaStreamUpdateCaptureDependencies_ptsz, RuntimeUpdateV1);
ASSERT_API_TYPE(cudaStreamUpdateCaptureDependencies_v2_ptsz, RuntimeUpdateV2);
ASSERT_API_TYPE(cudaStreamBeginCaptureToGraph, RuntimeBeginCaptureToGraph);
ASSERT_API_TYPE(cudaStreamBeginCaptureToGraph_ptsz, RuntimeBeginCaptureToGraph);

_Static_assert(CU_STREAM_ADD_CAPTURE_DEPENDENCIES == 0, "add flag must be zero");
_Static_assert(CU_STREAM_SET_CAPTURE_DEPENDENCIES == 1, "set flag must be one");
_Static_assert(cudaStreamAddCaptureDependencies == 0, "Runtime add flag must be zero");
_Static_assert(cudaStreamSetCaptureDependencies == 1, "Runtime set flag must be one");
