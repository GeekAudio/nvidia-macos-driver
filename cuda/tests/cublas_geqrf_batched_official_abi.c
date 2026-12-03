#include <cublas_v2.h>

/* Compile against NVIDIA's header so callers see the official signatures. */
static cublasStatus_t (CUBLASWINAPI *const s_geqrf)(cublasHandle_t, int, int,
    float *const [], int, float *const [], int *, int) = cublasSgeqrfBatched;
static cublasStatus_t (CUBLASWINAPI *const d_geqrf)(cublasHandle_t, int, int,
    double *const [], int, double *const [], int *, int) = cublasDgeqrfBatched;
static cublasStatus_t (CUBLASWINAPI *const c_geqrf)(cublasHandle_t, int, int,
    cuComplex *const [], int, cuComplex *const [], int *, int) = cublasCgeqrfBatched;
static cublasStatus_t (CUBLASWINAPI *const z_geqrf)(cublasHandle_t, int, int,
    cuDoubleComplex *const [], int, cuDoubleComplex *const [], int *, int) =
    cublasZgeqrfBatched;

int main(void)
{
    return !(s_geqrf && d_geqrf && c_geqrf && z_geqrf);
}
