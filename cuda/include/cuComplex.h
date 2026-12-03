#ifndef NVK_CU_COMPLEX_H
#define NVK_CU_COMPLEX_H

/* CUDA complex storage is the interleaved real/imaginary vector pair ABI. */
typedef struct __attribute__((aligned(8))) cuComplex {
    float x;
    float y;
} cuComplex;

typedef cuComplex cuFloatComplex;

typedef struct __attribute__((aligned(16))) cuDoubleComplex {
    double x;
    double y;
} cuDoubleComplex;

#if defined(__cplusplus)
static_assert(sizeof(cuComplex) == 8, "cuComplex ABI size");
static_assert(alignof(cuComplex) == 8, "cuComplex ABI alignment");
static_assert(sizeof(cuDoubleComplex) == 16, "cuDoubleComplex ABI size");
static_assert(alignof(cuDoubleComplex) == 16, "cuDoubleComplex ABI alignment");
#else
_Static_assert(sizeof(cuComplex) == 8, "cuComplex ABI size");
_Static_assert(_Alignof(cuComplex) == 8, "cuComplex ABI alignment");
_Static_assert(sizeof(cuDoubleComplex) == 16, "cuDoubleComplex ABI size");
_Static_assert(_Alignof(cuDoubleComplex) == 16, "cuDoubleComplex ABI alignment");
#endif

#endif
