#ifndef NVK_CUFFT_ESTIMATE_INTERNAL_H
#define NVK_CUFFT_ESTIMATE_INTERNAL_H

#include <cufft.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct nvk_cufft_estimate_geometry {
    int dimensions[3];
    int axis_batches[3];
    uint32_t elements;
    size_t complex_bytes;
    size_t real_bytes;
    size_t work_area_bytes;
};

enum nvk_cufft_rank3_layout {
    NVK_CUFFT_RANK3_DEFAULT,
    NVK_CUFFT_RANK3_COMPACT,
    NVK_CUFFT_RANK3_PADDED_REAL,
};

struct nvk_cufft_embedded_layout {
    uint64_t x_stride;
    uint64_t y_stride;
    uint64_t z_stride;
    uint64_t batch_distance;
    size_t span_bytes;
    bool packed;
};

bool nvk_cufft_valid_length(int length);
cufftResult nvk_cufft_checked_transform_geometry(
    int length, int batch, bool double_precision,
    uint32_t *elements_out, size_t *complex_bytes_out,
    size_t *real_bytes_out);
cufftResult nvk_cufft_rank2_geometry(
    const int dimensions[2], int batch, bool double_precision,
    struct nvk_cufft_estimate_geometry *geometry);
cufftResult nvk_cufft_work_area_size(
    int rank, const int dimensions[3], cufftType type,
    size_t complex_bytes, size_t real_bytes, size_t *work_area_bytes);
cufftResult nvk_cufft_validate_rank3_layout(
    const int dimensions[3], int batch, cufftType type,
    const int *input_embed, int input_stride, int input_distance,
    const int *output_embed, int output_stride, int output_distance,
    enum nvk_cufft_rank3_layout *layout);
cufftResult nvk_cufft_complex_embedded_layout(
    int rank, const int *dimensions, const int *embed,
    int stride, int distance, int batch, size_t element_bytes,
    bool output, struct nvk_cufft_embedded_layout *layout);
cufftResult nvk_cufft_estimate_many(
    int rank, const int *dimensions, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance, cufftType type, int batch,
    size_t *work_area_bytes);

#endif
