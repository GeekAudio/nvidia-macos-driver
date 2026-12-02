#ifndef NVK_CUFFT_FFT32_ABI_H
#define NVK_CUFFT_FFT32_ABI_H

#include <stdint.h>

typedef struct nvk_cufft_complex {
    float x;
    float y;
} nvk_cufft_complex;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cufft_complex) == 8,
              "cuFFT single-precision complex element ABI");
#else
_Static_assert(sizeof(nvk_cufft_complex) == 8,
               "cuFFT single-precision complex element ABI");
#endif

#endif
