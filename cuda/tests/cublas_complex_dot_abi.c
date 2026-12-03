#include <cublas_v2.h>

/* CUDA Toolkit 12.9 public cuBLAS complex level-1 signatures. */
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_cdotu_v2_t)(
    cublasHandle_t, int, const cuComplex *, int,
    const cuComplex *, int, cuComplex *);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_cdotc_v2_t)(
    cublasHandle_t, int, const cuComplex *, int,
    const cuComplex *, int, cuComplex *);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_zdotu_v2_t)(
    cublasHandle_t, int, const cuDoubleComplex *, int,
    const cuDoubleComplex *, int, cuDoubleComplex *);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_zdotc_v2_t)(
    cublasHandle_t, int, const cuDoubleComplex *, int,
    const cuDoubleComplex *, int, cuDoubleComplex *);

_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasCdotu_v2),
                                            cuda129_cublas_cdotu_v2_t),
               "cublasCdotu_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasCdotc_v2),
                                            cuda129_cublas_cdotc_v2_t),
               "cublasCdotc_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasZdotu_v2),
                                            cuda129_cublas_zdotu_v2_t),
               "cublasZdotu_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasZdotc_v2),
                                            cuda129_cublas_zdotc_v2_t),
               "cublasZdotc_v2 must retain the CUDA 12.9 ABI");

_Static_assert(sizeof(cuComplex) == 8 && _Alignof(cuComplex) == 8,
               "CUDA cuComplex storage ABI");
_Static_assert(sizeof(cuDoubleComplex) == 16 && _Alignof(cuDoubleComplex) == 16,
               "CUDA cuDoubleComplex storage ABI");
