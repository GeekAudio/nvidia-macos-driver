#include <cublas_v2.h>

/* Compile these assignments against NVIDIA's official cuBLAS declarations. */
static cublasStatus_t (CUBLASWINAPI *const s_gels)(
    cublasHandle_t, cublasOperation_t, int, int, int,
    float *const [], int, float *const [], int, int *, int *, int) =
    cublasSgelsBatched;
static cublasStatus_t (CUBLASWINAPI *const d_gels)(
    cublasHandle_t, cublasOperation_t, int, int, int,
    double *const [], int, double *const [], int, int *, int *, int) =
    cublasDgelsBatched;
static cublasStatus_t (CUBLASWINAPI *const c_gels)(
    cublasHandle_t, cublasOperation_t, int, int, int,
    cuComplex *const [], int, cuComplex *const [], int, int *, int *, int) =
    cublasCgelsBatched;
static cublasStatus_t (CUBLASWINAPI *const z_gels)(
    cublasHandle_t, cublasOperation_t, int, int, int,
    cuDoubleComplex *const [], int, cuDoubleComplex *const [], int,
    int *, int *, int) = cublasZgelsBatched;

int main(void)
{
    return !(s_gels && d_gels && c_gels && z_gels);
}
