#include <cusolverDn.h>

static void verify_gesvda_abi(void)
{
    cusolverStatus_t (CUSOLVERAPI *s_query)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int, const float *,
        int, long long int, const float *, long long int, const float *, int,
        long long int, const float *, int, long long int, int *, int) =
        cusolverDnSgesvdaStridedBatched_bufferSize;
    cusolverStatus_t (CUSOLVERAPI *d_query)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int, const double *,
        int, long long int, const double *, long long int, const double *, int,
        long long int, const double *, int, long long int, int *, int) =
        cusolverDnDgesvdaStridedBatched_bufferSize;
    cusolverStatus_t (CUSOLVERAPI *c_query)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int,
        const cuComplex *, int, long long int, const float *, long long int,
        const cuComplex *, int, long long int, const cuComplex *, int,
        long long int, int *, int) =
        cusolverDnCgesvdaStridedBatched_bufferSize;
    cusolverStatus_t (CUSOLVERAPI *z_query)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int,
        const cuDoubleComplex *, int, long long int, const double *,
        long long int, const cuDoubleComplex *, int, long long int,
        const cuDoubleComplex *, int, long long int, int *, int) =
        cusolverDnZgesvdaStridedBatched_bufferSize;
    cusolverStatus_t (CUSOLVERAPI *s_solve)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int, const float *,
        int, long long int, float *, long long int, float *, int, long long int,
        float *, int, long long int, float *, int, int *, double *, int) =
        cusolverDnSgesvdaStridedBatched;
    cusolverStatus_t (CUSOLVERAPI *d_solve)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int, const double *,
        int, long long int, double *, long long int, double *, int,
        long long int, double *, int, long long int, double *, int, int *,
        double *, int) = cusolverDnDgesvdaStridedBatched;
    cusolverStatus_t (CUSOLVERAPI *c_solve)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int,
        const cuComplex *, int, long long int, float *, long long int,
        cuComplex *, int, long long int, cuComplex *, int, long long int,
        cuComplex *, int, int *, double *, int) =
        cusolverDnCgesvdaStridedBatched;
    cusolverStatus_t (CUSOLVERAPI *z_solve)(
        cusolverDnHandle_t, cusolverEigMode_t, int, int, int,
        const cuDoubleComplex *, int, long long int, double *, long long int,
        cuDoubleComplex *, int, long long int, cuDoubleComplex *, int,
        long long int, cuDoubleComplex *, int, int *, double *, int) =
        cusolverDnZgesvdaStridedBatched;

    (void)s_query;
    (void)d_query;
    (void)c_query;
    (void)z_query;
    (void)s_solve;
    (void)d_solve;
    (void)c_solve;
    (void)z_solve;
}

int main(void)
{
    verify_gesvda_abi();
    return 0;
}
