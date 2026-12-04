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

static bool add_extent(uint64_t *offset, uint64_t stride, uint64_t count)
{
    if (count && stride > (UINT64_MAX - *offset) / count)
        return false;
    *offset += stride * count;
    return true;
}

static uint64_t greatest_common_divisor(uint64_t left, uint64_t right)
{
    while (right) {
        const uint64_t remainder = left % right;
        left = right;
        right = remainder;
    }
    return left;
}

cufftResult nvk_cufft_complex_embedded_layout(
    int rank, const int *dimensions, const int *embed,
    int stride, int distance, int batch, size_t element_bytes,
    bool output, struct nvk_cufft_embedded_layout *layout)
{
    if (!dimensions || !embed || !layout || (rank != 2 && rank != 3) ||
        !element_bytes || stride <= 0 || distance <= 0)
        return CUFFT_INVALID_VALUE;
    if (batch <= 0)
        return CUFFT_INVALID_SIZE;
    for (int axis = 0; axis < rank; ++axis) {
        if (embed[axis] <= 0)
            return CUFFT_INVALID_VALUE;
        if (!nvk_cufft_valid_length(dimensions[axis]) ||
            embed[axis] < dimensions[axis])
            return CUFFT_INVALID_SIZE;
    }

    const uint64_t nx = rank == 3 ? (uint64_t)dimensions[0] : 1u;
    const uint64_t ny = (uint64_t)dimensions[rank - 2];
    const uint64_t nz = (uint64_t)dimensions[rank - 1];
    const uint64_t z_stride = (uint64_t)stride;
    const uint64_t y_stride = (uint64_t)embed[rank - 1] * z_stride;
    const uint64_t batch_distance = (uint64_t)distance;
    uint64_t x_stride = 0;
    if (nx > 1 && !add_extent(&x_stride, y_stride, (uint64_t)embed[1]))
        return CUFFT_INVALID_SIZE;
    uint64_t row_span = 1;
    if (!add_extent(&row_span, x_stride, nx - 1) ||
        !add_extent(&row_span, y_stride, ny - 1) ||
        !add_extent(&row_span, z_stride, nz - 1))
        return CUFFT_INVALID_SIZE;
    if (output && batch > 1) {
        /* Distinct stride residues cannot alias. For equal residues, demand
         * disjoint spans so separate batches cannot write the same element. */
        const uint64_t period = z_stride /
            greatest_common_divisor(z_stride, batch_distance);
        if (period < (uint64_t)batch && period * batch_distance < row_span)
            return CUFFT_NOT_SUPPORTED;
    }
    uint64_t span = row_span;
    if (!add_extent(&span, batch_distance, (uint64_t)(batch - 1)) ||
        span > SIZE_MAX / element_bytes)
        return CUFFT_INVALID_SIZE;
    *layout = (struct nvk_cufft_embedded_layout){
        .x_stride = x_stride,
        .y_stride = y_stride,
        .z_stride = z_stride,
        .batch_distance = batch_distance,
        .span_bytes = (size_t)span * element_bytes,
        .packed = (nz == 1 || z_stride == 1) &&
                  (ny == 1 || y_stride == nz) &&
                  (nx == 1 || x_stride == ny * nz) &&
                  (batch == 1 || batch_distance == row_span),
    };
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_validate_rank3_layout(
    const int dimensions[3], int batch, cufftType type,
    const int *input_embed, int input_stride, int input_distance,
    const int *output_embed, int output_stride, int output_distance,
    enum nvk_cufft_rank3_layout *layout)
{
    if (layout)
        *layout = NVK_CUFFT_RANK3_DEFAULT;
    if (!is_supported_type(type))
        return CUFFT_INVALID_TYPE;
    for (int axis = 0; axis < 3; ++axis)
        if (!nvk_cufft_valid_length(dimensions[axis]))
            return CUFFT_INVALID_SIZE;
    if (!input_embed || !output_embed)
        return CUFFT_SUCCESS;
    struct nvk_cufft_rank3_geometry geometry;
    const size_t element_bytes = is_double_precision(type)
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    cufftResult status = nvk_cufft_rank3_geometry(
        dimensions, batch, element_bytes, &geometry);
    if (status != CUFFT_SUCCESS)
        return status;
    const bool real_forward = is_real_forward(type);
    const bool real_inverse = is_real_inverse(type);
    const int packed_depth = dimensions[2] / 2 + 1;
    const int input_depth = real_inverse ? packed_depth : dimensions[2];
    const int output_depth = real_forward ? packed_depth : dimensions[2];
    if (input_stride <= 0 || output_stride <= 0 ||
        input_distance <= 0 || output_distance <= 0)
        return CUFFT_INVALID_VALUE;
    for (int axis = 0; axis < 3; ++axis) {
        if (input_embed[axis] <= 0 || output_embed[axis] <= 0)
            return CUFFT_INVALID_VALUE;
        const int input_min = axis == 2 ? input_depth : dimensions[axis];
        const int output_min = axis == 2 ? output_depth : dimensions[axis];
        if (input_embed[axis] < input_min || output_embed[axis] < output_min)
            return CUFFT_INVALID_SIZE;
    }
    const int64_t padded_depth = 2LL * packed_depth;
    const bool padded_input = real_forward && input_embed[2] == padded_depth;
    const bool padded_output = real_inverse && output_embed[2] == padded_depth;
    const uint64_t rows = (uint64_t)geometry.axis_batches[2] / (uint64_t)batch;
    const uint64_t expected_input = rows * (uint64_t)input_embed[2];
    const uint64_t expected_output = rows * (uint64_t)output_embed[2];
    if (input_embed[0] != dimensions[0] || input_embed[1] != dimensions[1] ||
        output_embed[0] != dimensions[0] || output_embed[1] != dimensions[1] ||
        (input_embed[2] != input_depth && !padded_input) ||
        (output_embed[2] != output_depth && !padded_output) ||
        input_stride != 1 || output_stride != 1 ||
        expected_input != (uint64_t)input_distance ||
        expected_output != (uint64_t)output_distance)
        return CUFFT_NOT_SUPPORTED;
    if (layout)
        *layout = padded_input || padded_output
            ? NVK_CUFFT_RANK3_PADDED_REAL : NVK_CUFFT_RANK3_COMPACT;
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
    if (!is_supported_type(type))
        return CUFFT_INVALID_TYPE;

    struct nvk_cufft_estimate_geometry geometry;
    memset(&geometry, 0, sizeof(geometry));
    cufftResult status;
    const bool embedded_complex =
        rank >= 2 && is_complex_type(type) && input_embed && output_embed;
    if (embedded_complex) {
        const size_t element_bytes = is_double_precision(type)
            ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
        struct nvk_cufft_embedded_layout layout;
        status = nvk_cufft_complex_embedded_layout(
            rank, dimensions, input_embed, input_stride, input_distance,
            batch, element_bytes, false, &layout);
        if (status != CUFFT_SUCCESS)
            return status;
        status = nvk_cufft_complex_embedded_layout(
            rank, dimensions, output_embed, output_stride, output_distance,
            batch, element_bytes, true, &layout);
        if (status != CUFFT_SUCCESS)
            return status;
    }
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
        if (!embedded_complex) {
            status = validate_rank2_layout(
                dimensions, type, input_embed, input_stride, input_distance,
                output_embed, output_stride, output_distance);
            if (status != CUFFT_SUCCESS)
                return status;
        }
        status = nvk_cufft_rank2_geometry(
            dimensions, batch, is_double_precision(type), &geometry);
        if (status != CUFFT_SUCCESS)
            return status;
    } else {
        if (!embedded_complex) {
            status = nvk_cufft_validate_rank3_layout(
                dimensions, batch, type, input_embed, input_stride, input_distance,
                output_embed, output_stride, output_distance, NULL);
            if (status != CUFFT_SUCCESS)
                return status;
        }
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
