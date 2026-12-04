#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime_api.h>

#include <stddef.h>

typedef CUresult (CUDAAPI *DriverUpdateV1)(CUstream, CUgraphNode *, size_t,
                                           unsigned int);
typedef CUresult (CUDAAPI *DriverUpdateV2)(CUstream, CUgraphNode *,
                                           const CUgraphEdgeData *, size_t,
                                           unsigned int);
typedef cudaError_t (CUDARTAPI *RuntimeUpdateV1)(cudaStream_t, cudaGraphNode_t *,
                                                 size_t, unsigned int);
typedef cudaError_t (CUDARTAPI *RuntimeUpdateV2)(cudaStream_t, cudaGraphNode_t *,
                                                 const cudaGraphEdgeData *,
                                                 size_t, unsigned int);

_Static_assert(__builtin_types_compatible_p(PFN_cuStreamUpdateCaptureDependencies_v11030,
                                            DriverUpdateV1),
               "official Driver v1 typedef changed");
_Static_assert(__builtin_types_compatible_p(PFN_cuStreamUpdateCaptureDependencies_v12030,
                                            DriverUpdateV2),
               "official Driver v2 typedef changed");
_Static_assert(__builtin_types_compatible_p(PFN_cuStreamUpdateCaptureDependencies_v11030_ptsz,
                                            DriverUpdateV1),
               "official Driver v1 PTDS typedef changed");
_Static_assert(__builtin_types_compatible_p(PFN_cuStreamUpdateCaptureDependencies_v12030_ptsz,
                                            DriverUpdateV2),
               "official Driver v2 PTDS typedef changed");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cuStreamUpdateCaptureDependencies),
                                            DriverUpdateV1),
               "official Driver v1 declaration changed");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cuStreamUpdateCaptureDependencies_v2),
                                            DriverUpdateV2),
               "official Driver v2 declaration changed");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cudaStreamUpdateCaptureDependencies),
                                            RuntimeUpdateV1),
               "official Runtime v1 declaration changed");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cudaStreamUpdateCaptureDependencies_v2),
                                            RuntimeUpdateV2),
               "official Runtime v2 declaration changed");
