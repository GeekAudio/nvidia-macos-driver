#ifndef NVK_CUFFT_FFT_EMBEDDED_ABI_H
#define NVK_CUFFT_FFT_EMBEDDED_ABI_H

#include <stdint.h>

/* Shared by the cuFFT host planner and the CUDA copy kernel. `count` is the
 * number of batches; strides and distances count logical elements, not 32-bit
 * words or bytes. Dense storage is row-major [count][nx][ny][nz]. */
typedef struct __attribute__((aligned(8))) nvk_cufft_copy_embedded_params {
    uint64_t embedded;
    uint64_t dense;
    uint64_t x_stride;
    uint64_t y_stride;
    uint64_t z_stride;
    uint64_t batch_distance;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t count;
    uint32_t words;
    uint32_t to_dense;
} nvk_cufft_copy_embedded_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cufft_copy_embedded_params) == 72,
              "cuFFT embedded-copy ABI size changed");
static_assert(alignof(nvk_cufft_copy_embedded_params) == 8,
              "cuFFT embedded-copy ABI alignment changed");
#else
_Static_assert(sizeof(nvk_cufft_copy_embedded_params) == 72,
               "cuFFT embedded-copy ABI size changed");
_Static_assert(_Alignof(nvk_cufft_copy_embedded_params) == 8,
               "cuFFT embedded-copy ABI alignment changed");
#endif

#endif
