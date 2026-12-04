#include "cufft_estimate_internal.h"

#include "cufft_rank3_internal.h"

#include <limits.h>
#include <string.h>

#define CUFFT_MAX_FALLBACK_LENGTH 512

static bool is_double_precision(cufftType type)
{
    return type == CUFFT_Z2Z || type == CUFFT_D2Z || type == CUFFT_Z2D;
}

static bool is_complex_type(cufftType type)
{
    return type == CUFFT_C2C || type == CUFFT_Z2Z;
}

static bool is_real_type(cufftType type)
{
    return type == CUFFT_R2C || type == CUFFT_C2R ||
           type == CUFFT_D2Z || type == CUFFT_Z2D;
}

static bool is_real_forward(cufftType type)
{
    return type == CUFFT_R2C || type == CUFFT_D2Z;
}

static bool is_real_inverse(cufftType type)
{
    return type == CUFFT_C2R || type == CUFFT_Z2D;
}

static bool is_supported_type(cufftType type)
{
    return is_complex_type(type) || is_real_type(type);
}

bool nvk_cufft_valid_length(int length)
{
    if (length <= 0)
        return false;
    const unsigned int value = (unsigned int)length;
    return (value & (value - 1u)) == 0 ||
           value <= CUFFT_MAX_FALLBACK_LENGTH;
}

cufftResult nvk_cufft_checked_transform_geometry(
    int length, int batch, bool double_precision,
    uint32_t *elements_out, size_t *complex_bytes_out,
    size_t *real_bytes_out)
{
    if (!elements_out || !complex_bytes_out || !real_bytes_out)
        return CUFFT_INVALID_VALUE;
    *elements_out = 0;
    *complex_bytes_out = 0;
    *real_bytes_out = 0;
    if (length <= 0 || batch <= 0 || !nvk_cufft_valid_length(length))
        return CUFFT_INVALID_SIZE;

    const uint64_t elements = (uint64_t)(unsigned int)length *
                              (uint64_t)(unsigned int)batch;
    const size_t complex_element_bytes = double_precision
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    const size_t real_element_bytes = double_precision
        ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
    if (elements > UINT32_MAX ||
        elements > SIZE_MAX / complex_element_bytes ||
        elements > SIZE_MAX / real_element_bytes)
        return CUFFT_INVALID_SIZE;
    *elements_out = (uint32_t)elements;
    *complex_bytes_out = (size_t)elements * complex_element_bytes;
    *real_bytes_out = (size_t)elements * real_element_bytes;
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_rank2_geometry(
    const int dimensions[2], int batch, bool double_precision,
    struct nvk_cufft_estimate_geometry *geometry)
{
    if (!geometry)
        return CUFFT_INVALID_VALUE;
    memset(geometry, 0, sizeof(*geometry));
    if (!dimensions)
        return CUFFT_INVALID_VALUE;
    const int nx = dimensions[0];
    const int ny = dimensions[1];
    if (!nvk_cufft_valid_length(nx) || !nvk_cufft_valid_length(ny))
        return CUFFT_INVALID_SIZE;
    if (batch <= 0)
        return CUFFT_INVALID_SIZE;

    const uint64_t matrix_elements = (uint64_t)(unsigned int)nx *
                                    (uint64_t)(unsigned int)ny;
    if (matrix_elements > UINT32_MAX / (uint64_t)(unsigned int)batch)
        return CUFFT_INVALID_SIZE;
    const uint64_t elements = matrix_elements * (uint64_t)(unsigned int)batch;
    const uint64_t row_batch = (uint64_t)(unsigned int)nx *
                               (uint64_t)(unsigned int)batch;
    const uint64_t column_batch = (uint64_t)(unsigned int)ny *
                                  (uint64_t)(unsigned int)batch;
    if (elements > UINT32_MAX || row_batch > INT_MAX ||
        column_batch > INT_MAX)
        return CUFFT_INVALID_SIZE;

    uint32_t checked_elements = 0;
    cufftResult status = nvk_cufft_checked_transform_geometry(
        nx, (int)column_batch, double_precision, &checked_elements,
        &geometry->complex_bytes, &geometry->real_bytes);
    if (status != CUFFT_SUCCESS || checked_elements != elements) {
        memset(geometry, 0, sizeof(*geometry));
        return status != CUFFT_SUCCESS ? status : CUFFT_INVALID_SIZE;
    }
    geometry->dimensions[0] = nx;
    geometry->dimensions[1] = ny;
    geometry->axis_batches[0] = (int)column_batch;
    geometry->axis_batches[1] = (int)row_batch;
    geometry->elements = (uint32_t)elements;
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_work_area_size(
    int rank, const int dimensions[3], cufftType type,
    size_t complex_bytes, size_t real_bytes, size_t *work_area_bytes)
{
    if (!work_area_bytes)
        return CUFFT_INVALID_VALUE;
    *work_area_bytes = 0;
    if (!dimensions || rank < 1 || rank > 3)
        return CUFFT_INVALID_VALUE;
    const bool unit_complex = is_complex_type(type) &&
        ((rank == 1 && dimensions[0] == 1) ||
         (rank == 2 && dimensions[0] == 1 && dimensions[1] == 1) ||
         (rank == 3 && dimensions[0] == 1 && dimensions[1] == 1 &&
          dimensions[2] == 1));
    if (unit_complex)
        return CUFFT_SUCCESS;

    const size_t complex_buffers = rank == 1 ? 2u : 3u;
    if (complex_bytes > SIZE_MAX / complex_buffers)
        return CUFFT_INVALID_SIZE;
    size_t bytes = complex_bytes * complex_buffers;
    if (is_real_type(type)) {
        if (real_bytes > SIZE_MAX - bytes)
            return CUFFT_INVALID_SIZE;
        bytes += real_bytes;
    }
    *work_area_bytes = bytes;
    return CUFFT_SUCCESS;
}

static bool layout_span_elements(int batch, int distance, int count,
                                 int stride, uint64_t *span_out)
{
    if (batch <= 0 || distance <= 0 || count <= 0 || stride <= 0)
        return false;
    const uint64_t row_span = (uint64_t)(unsigned int)(count - 1) *
                              (uint64_t)(unsigned int)stride + 1u;
    if (batch > 1 && (uint64_t)(unsigned int)distance < row_span)
        return false;
    const uint64_t last_batch = (uint64_t)(unsigned int)(batch - 1) *
                                (uint64_t)(unsigned int)distance;
    if (last_batch > UINT64_MAX - row_span)
        return false;
    *span_out = last_batch + row_span;
    return true;
}

static cufftResult validate_rank1_layout(
    int length, int batch, cufftType type, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance)
{
    if (!input_embed || !output_embed)
        return CUFFT_SUCCESS;
    const int half = length / 2 + 1;
    const int input_count = is_real_inverse(type) ? half : length;
    const int output_count = is_real_forward(type) ? half : length;
    if (input_embed[0] < input_count || output_embed[0] < output_count)
        return CUFFT_INVALID_SIZE;

    uint64_t input_span = 0, output_span = 0;
    if (!layout_span_elements(batch, input_distance, input_count,
                              input_stride, &input_span) ||
        !layout_span_elements(batch, output_distance, output_count,
                              output_stride, &output_span))
        return CUFFT_INVALID_SIZE;
    const bool double_precision = is_double_precision(type);
    const size_t complex_element_bytes = double_precision
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    const size_t real_element_bytes = double_precision
        ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
    const size_t input_element_bytes = is_real_inverse(type)
        ? complex_element_bytes
        : (is_real_forward(type) ? real_element_bytes : complex_element_bytes);
    const size_t output_element_bytes = is_real_forward(type)
        ? complex_element_bytes
        : (is_real_inverse(type) ? real_element_bytes : complex_element_bytes);
    if (input_span > SIZE_MAX / input_element_bytes ||
        output_span > SIZE_MAX / output_element_bytes)
        return CUFFT_INVALID_SIZE;
    return CUFFT_SUCCESS;
}

static cufftResult validate_rank2_layout(
    const int dimensions[2], cufftType type, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance)
{
    if (!input_embed || !output_embed)
        return CUFFT_SUCCESS;
    const int nx = dimensions[0], ny = dimensions[1];
    const bool real_forward = is_real_forward(type);
    const bool real_inverse = is_real_inverse(type);
    const int input_y = real_inverse ? ny / 2 + 1 : ny;
    const int output_y = real_forward ? ny / 2 + 1 : ny;
    if (nx <= 0 || ny <= 0 || input_embed[0] <= 0 ||
        input_embed[1] <= 0 || output_embed[0] <= 0 || output_embed[1] <= 0 ||
        input_stride <= 0 || output_stride <= 0 || input_distance <= 0 ||
        output_distance <= 0)
        return CUFFT_INVALID_VALUE;
    if (input_embed[0] < nx || input_embed[1] < input_y ||
        output_embed[0] < nx || output_embed[1] < output_y)
        return CUFFT_INVALID_SIZE;
    const uint64_t expected_input_distance =
        (uint64_t)(unsigned int)nx * (uint64_t)(unsigned int)input_y;
    const uint64_t expected_output_distance =
        (uint64_t)(unsigned int)nx * (uint64_t)(unsigned int)output_y;
    if (input_embed[0] != nx || input_embed[1] != input_y ||
        output_embed[0] != nx || output_embed[1] != output_y ||
        input_stride != 1 || output_stride != 1 ||
        expected_input_distance > INT_MAX ||
        expected_output_distance > INT_MAX ||
        input_distance != (int)expected_input_distance ||
        output_distance != (int)expected_output_distance)
        return CUFFT_NOT_SUPPORTED;
    return CUFFT_SUCCESS;
}

static cufftResult validate_rank3_layout(
    const int dimensions[3], int batch, cufftType type,
    const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance)
{
    if (!input_embed || !output_embed)
        return CUFFT_SUCCESS;
    const bool real_forward = is_real_forward(type);
    const bool real_inverse = is_real_inverse(type);
    int input_dimensions[3] = {
        dimensions[0], dimensions[1],
        real_inverse ? dimensions[2] / 2 + 1 : dimensions[2]};
    int output_dimensions[3] = {
        dimensions[0], dimensions[1],
        real_forward ? dimensions[2] / 2 + 1 : dimensions[2]};
    for (int axis = 0; axis < 3; ++axis) {
        if (dimensions[axis] <= 0 || input_embed[axis] <= 0 ||
            output_embed[axis] <= 0 || input_stride <= 0 ||
            output_stride <= 0 || input_distance <= 0 || output_distance <= 0)
            return CUFFT_INVALID_VALUE;
        if (input_embed[axis] < input_dimensions[axis] ||
            output_embed[axis] < output_dimensions[axis])
            return CUFFT_INVALID_SIZE;
    }
    struct nvk_cufft_rank3_geometry geometry;
    const size_t element_bytes = type == CUFFT_Z2Z
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    cufftResult status = nvk_cufft_rank3_geometry(
        dimensions, batch, element_bytes, &geometry);
    if (status != CUFFT_SUCCESS)
        return status;
    const uint64_t transform_elements = geometry.elements / (uint64_t)batch;
    const uint64_t expected_input_distance = real_inverse
        ? (transform_elements / (uint64_t)(unsigned int)dimensions[2]) *
              (uint64_t)(unsigned int)input_dimensions[2]
        : transform_elements;
    const uint64_t expected_output_distance = real_forward
        ? (transform_elements / (uint64_t)(unsigned int)dimensions[2]) *
              (uint64_t)(unsigned int)output_dimensions[2]
        : transform_elements;
    if (input_embed[0] != input_dimensions[0] ||
        input_embed[1] != input_dimensions[1] ||
        input_embed[2] != input_dimensions[2] ||
        output_embed[0] != output_dimensions[0] ||
        output_embed[1] != output_dimensions[1] ||
        output_embed[2] != output_dimensions[2] ||
        input_stride != 1 || output_stride != 1 ||
        expected_input_distance > INT_MAX ||
        expected_output_distance > INT_MAX ||
        input_distance != (int)expected_input_distance ||
        output_distance != (int)expected_output_distance)
        return CUFFT_NOT_SUPPORTED;
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_estimate_many(
    int rank, const int *dimensions, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance, cufftType type, int batch,
    size_t *work_area_bytes)
{
    if (!work_area_bytes)
        return CUFFT_INVALID_VALUE;
    *work_area_bytes = 0;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!dimensions)
        return CUFFT_INVALID_VALUE;
    if (rank == 3 && type != CUFFT_C2C && type != CUFFT_Z2Z &&
        type != CUFFT_R2C && type != CUFFT_C2R &&
        type != CUFFT_D2Z && type != CUFFT_Z2D)
        return is_supported_type(type) ? CUFFT_NOT_SUPPORTED : CUFFT_INVALID_TYPE;
    if (rank < 3 && !is_supported_type(type))
        return CUFFT_INVALID_TYPE;

    struct nvk_cufft_estimate_geometry geometry;
    memset(&geometry, 0, sizeof(geometry));
    cufftResult status;
    if (rank == 1) {
        geometry.dimensions[0] = dimensions[0];
        status = nvk_cufft_checked_transform_geometry(
            dimensions[0], batch, is_double_precision(type),
            &geometry.elements, &geometry.complex_bytes,
            &geometry.real_bytes);
        if (status != CUFFT_SUCCESS)
            return status;
        status = validate_rank1_layout(
            dimensions[0], batch, type, input_embed, input_stride,
            input_distance, output_embed, output_stride, output_distance);
        if (status != CUFFT_SUCCESS)
            return status;
    } else if (rank == 2) {
        status = validate_rank2_layout(
            dimensions, type, input_embed, input_stride, input_distance,
            output_embed, output_stride, output_distance);
        if (status != CUFFT_SUCCESS)
            return status;
        status = nvk_cufft_rank2_geometry(
            dimensions, batch, is_double_precision(type), &geometry);
        if (status != CUFFT_SUCCESS)
            return status;
    } else {
        for (int axis = 0; axis < 3; ++axis)
            if (!nvk_cufft_valid_length(dimensions[axis]))
                return CUFFT_INVALID_SIZE;
        status = validate_rank3_layout(
            dimensions, batch, type, input_embed, input_stride, input_distance,
            output_embed, output_stride, output_distance);
        if (status != CUFFT_SUCCESS)
            return status;
        struct nvk_cufft_rank3_geometry rank3;
        const size_t element_bytes = is_double_precision(type)
            ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
        status = nvk_cufft_rank3_geometry(
            dimensions, batch, element_bytes, &rank3);
        if (status != CUFFT_SUCCESS)
            return status;
        memcpy(geometry.dimensions, rank3.dimensions,
               sizeof(rank3.dimensions));
        geometry.elements = rank3.elements;
        geometry.complex_bytes = rank3.complex_bytes;
        if (is_real_type(type)) {
            const size_t real_element_bytes = is_double_precision(type)
                ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
            if ((size_t)geometry.elements > SIZE_MAX / real_element_bytes)
                return CUFFT_INVALID_SIZE;
            geometry.real_bytes =
                (size_t)geometry.elements * real_element_bytes;
        }
        return nvk_cufft_work_area_size(
            rank, geometry.dimensions, type, geometry.complex_bytes,
            geometry.real_bytes, work_area_bytes);
    }

    return nvk_cufft_work_area_size(
        rank, geometry.dimensions, type, geometry.complex_bytes,
        geometry.real_bytes, work_area_bytes);
}
