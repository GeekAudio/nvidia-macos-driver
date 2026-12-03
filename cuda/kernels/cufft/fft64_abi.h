#ifndef NVK_CUFFT_FFT64_ABI_H
#define NVK_CUFFT_FFT64_ABI_H

#include <stdint.h>

typedef struct __attribute__((aligned(16))) nvk_cufft_double_complex {
    double x;
    double y;
} nvk_cufft_double_complex;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cufft_double_complex) == 16,
              "cuFFT double-precision complex element ABI");
static_assert(alignof(nvk_cufft_double_complex) == 16,
              "cuFFT double-precision complex alignment ABI");
#else
_Static_assert(sizeof(nvk_cufft_double_complex) == 16,
               "cuFFT double-precision complex element ABI");
_Static_assert(_Alignof(nvk_cufft_double_complex) == 16,
               "cuFFT double-precision complex alignment ABI");
#endif

#endif
