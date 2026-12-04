#ifndef NVK_CUFFT_RANK3_INTERNAL_H
#define NVK_CUFFT_RANK3_INTERNAL_H

#include <cufft.h>

#include <stddef.h>
#include <stdint.h>

struct nvk_cufft_rank3_geometry {
    int dimensions[3];
    int axis_batches[3];
    uint32_t elements;
    size_t complex_bytes;
    size_t work_area_bytes;
};

cufftResult nvk_cufft_rank3_geometry(
    const int dimensions[3], int batch, size_t complex_element_bytes,
    struct nvk_cufft_rank3_geometry *geometry);

#endif
