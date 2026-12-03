/* cuSOLVER batched real Cholesky ABI contract for CUDA 12.9 headers. */
#include <cusolverDn.h>

typedef cusolverStatus_t(CUSOLVERAPI *spotrf_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, float **, int, int *, int);
typedef cusolverStatus_t(CUSOLVERAPI *dpotrf_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, double **, int, int *, int);
typedef cusolverStatus_t(CUSOLVERAPI *spotrs_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, int, float **, int, float **,
    int, int *, int);
typedef cusolverStatus_t(CUSOLVERAPI *dpotrs_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, int, double **, int, double **,
    int, int *, int);

_Static_assert(_Generic(&cusolverDnSpotrfBatched,
                        spotrf_batched_signature: 1, default: 0),
               "SpotrfBatched signature");
_Static_assert(_Generic(&cusolverDnDpotrfBatched,
                        dpotrf_batched_signature: 1, default: 0),
               "DpotrfBatched signature");
_Static_assert(_Generic(&cusolverDnSpotrsBatched,
                        spotrs_batched_signature: 1, default: 0),
               "SpotrsBatched signature");
_Static_assert(_Generic(&cusolverDnDpotrsBatched,
                        dpotrs_batched_signature: 1, default: 0),
               "DpotrsBatched signature");
