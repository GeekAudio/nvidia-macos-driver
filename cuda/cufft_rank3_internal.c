#include "cufft_rank3_internal.h"

#include <limits.h>
#include <stdbool.h>
#include <string.h>

cufftResult nvk_cufft_rank3_geometry(
    const int dimensions[3], int batch, size_t complex_element_bytes,
    struct nvk_cufft_rank3_geometry *geometry)
{
    if (!geometry)
        return CUFFT_INVALID_VALUE;
    memset(geometry, 0, sizeof(*geometry));
    if (!dimensions || complex_element_bytes == 0)
        return CUFFT_INVALID_VALUE;
    if (batch <= 0)
        return CUFFT_INVALID_SIZE;

    uint64_t elements = (uint64_t)(unsigned int)batch;
    for (int axis = 0; axis < 3; ++axis) {
        if (dimensions[axis] <= 0 ||
            elements > UINT32_MAX / (uint64_t)(unsigned int)dimensions[axis])
            return CUFFT_INVALID_SIZE;
        geometry->dimensions[axis] = dimensions[axis];
        elements *= (uint64_t)(unsigned int)dimensions[axis];
    }

    if (elements > SIZE_MAX / complex_element_bytes)
        return CUFFT_INVALID_SIZE;
    for (int axis = 0; axis < 3; ++axis) {
        uint64_t axis_batch = elements /
            (uint64_t)(unsigned int)dimensions[axis];
        if (axis_batch > INT_MAX)
            return CUFFT_INVALID_SIZE;
        geometry->axis_batches[axis] = (int)axis_batch;
    }

    geometry->elements = (uint32_t)elements;
    geometry->complex_bytes = (size_t)elements * complex_element_bytes;
    const bool unit_transform = dimensions[0] == 1 && dimensions[1] == 1 &&
                                dimensions[2] == 1;
    if (!unit_transform) {
        if (geometry->complex_bytes > SIZE_MAX / 3u)
            return CUFFT_INVALID_SIZE;
        geometry->work_area_bytes = geometry->complex_bytes * 3u;
    }
    return CUFFT_SUCCESS;
}
