#include "cufft_rank3_internal.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct complex_value {
    double real;
    double imaginary;
};

static struct complex_value multiply(struct complex_value left,
                                     struct complex_value right)
{
    return (struct complex_value){
        left.real * right.real - left.imaginary * right.imaginary,
        left.real * right.imaginary + left.imaginary * right.real};
}

static int check_geometry(const int dimensions[3], int batch,
                          cufftResult expected_status,
                          uint32_t expected_elements,
                          size_t expected_bytes,
                          size_t expected_workspace)
{
    struct nvk_cufft_rank3_geometry geometry;
    cufftResult status = nvk_cufft_rank3_geometry(
        dimensions, batch, sizeof(cufftComplex), &geometry);
    if (status != expected_status ||
        geometry.elements != expected_elements ||
        geometry.complex_bytes != expected_bytes ||
        geometry.work_area_bytes != expected_workspace) {
        fprintf(stderr,
                "rank-3 geometry returned status %d, elements %u, bytes %zu, workspace %zu\n",
                (int)status, geometry.elements, geometry.complex_bytes,
                geometry.work_area_bytes);
        return 0;
    }
    return 1;
}

static void direct_dft_last_axis(const struct complex_value *input,
                                 struct complex_value *output,
                                 int x, int y, int z, int batch_count,
                                 int inverse)
{
    const double sign = inverse ? 1.0 : -1.0;
    for (int row = 0; row < x * y * batch_count; ++row) {
        for (int frequency = 0; frequency < z; ++frequency) {
            struct complex_value sum = {0.0, 0.0};
            for (int sample = 0; sample < z; ++sample) {
                double angle = sign * 6.283185307179586476925286766559 *
                               (double)(frequency * sample) / (double)z;
                struct complex_value root = {cos(angle), sin(angle)};
                struct complex_value term = multiply(
                    input[(size_t)row * (size_t)z + (size_t)sample], root);
                sum.real += term.real;
                sum.imaginary += term.imaginary;
            }
            output[(size_t)row * (size_t)z + (size_t)frequency] = sum;
        }
    }
}

static void permute_3d(const struct complex_value *input,
                       struct complex_value *output,
                       const int input_dimensions[3],
                       const int order[3], int batch_count)
{
    const int output_dimensions[3] = {
        input_dimensions[order[0]], input_dimensions[order[1]],
        input_dimensions[order[2]]};
    const size_t volume = (size_t)input_dimensions[0] *
                          (size_t)input_dimensions[1] *
                          (size_t)input_dimensions[2];
    const size_t count = volume * (size_t)batch_count;
    for (size_t output_index = 0; output_index < count; ++output_index) {
        size_t remainder = output_index % volume;
        int output_coordinates[3];
        output_coordinates[2] = (int)(remainder %
                                      (size_t)output_dimensions[2]);
        remainder /= (size_t)output_dimensions[2];
        output_coordinates[1] = (int)(remainder %
                                      (size_t)output_dimensions[1]);
        output_coordinates[0] = (int)(remainder /
                                      (size_t)output_dimensions[1]);
        int input_coordinates[3] = {0, 0, 0};
        for (int axis = 0; axis < 3; ++axis)
            input_coordinates[order[axis]] = output_coordinates[axis];
        size_t input_index = ((size_t)input_coordinates[0] *
                              (size_t)input_dimensions[1] +
                              (size_t)input_coordinates[1]) *
                             (size_t)input_dimensions[2] +
                             (size_t)input_coordinates[2] +
                             (output_index / volume) * volume;
        output[output_index] = input[input_index];
    }
}

static void separable_rank3(const struct complex_value *input,
                            struct complex_value *output,
                            const int dimensions[3], int batch_count,
                            int inverse)
{
    const int x = dimensions[0], y = dimensions[1], z = dimensions[2];
    const size_t count = (size_t)x * (size_t)y * (size_t)z *
                         (size_t)batch_count;
    struct complex_value *a = calloc(count, sizeof(*a));
    struct complex_value *b = calloc(count, sizeof(*b));
    struct complex_value *c = calloc(count, sizeof(*c));
    if (!a || !b || !c) {
        free(a);
        free(b);
        free(c);
        return;
    }
    memcpy(a, input, count * sizeof(*a));

    /* Transform z, permute to [z,y,x], then transform x. */
    direct_dft_last_axis(a, b, x, y, z, batch_count, inverse);
    const int xyz_to_zyx[3] = {2, 1, 0};
    permute_3d(b, c, dimensions, xyz_to_zyx, batch_count);
    int zyx_dimensions[3] = {z, y, x};
    direct_dft_last_axis(c, a, z, y, x, batch_count, inverse);

    /* Move y last as [z,x,y], transform it, and restore [x,y,z]. */
    const int zyx_to_zxy[3] = {0, 2, 1};
    permute_3d(a, c, zyx_dimensions, zyx_to_zxy, batch_count);
    int zxy_dimensions[3] = {z, x, y};
    direct_dft_last_axis(c, a, z, x, y, batch_count, inverse);
    const int zxy_to_xyz[3] = {1, 2, 0};
    permute_3d(a, output, zxy_dimensions, zxy_to_xyz, batch_count);

    free(a);
    free(b);
    free(c);
}

static int compare_direct_dft(const int dimensions[3], int batch_count,
                              int inverse)
{
    const int x = dimensions[0], y = dimensions[1], z = dimensions[2];
    const size_t volume = (size_t)x * (size_t)y * (size_t)z;
    const size_t count = volume * (size_t)batch_count;
    struct complex_value *input = calloc(count, sizeof(*input));
    struct complex_value *actual = calloc(count, sizeof(*actual));
    if (!input || !actual) {
        free(input);
        free(actual);
        return 0;
    }
    for (size_t index = 0; index < count; ++index)
        input[index] = (struct complex_value){
            (double)((index * 3u) % 11u) - 4.0,
            (double)((index * 5u + 2u) % 13u) - 6.0};
    separable_rank3(input, actual, dimensions, batch_count, inverse);

    const double sign = inverse ? 1.0 : -1.0;
    int passed = 1;
    for (int batch = 0; batch < batch_count && passed; ++batch) {
      for (int kx = 0; kx < x && passed; ++kx) {
        for (int ky = 0; ky < y && passed; ++ky) {
          for (int kz = 0; kz < z; ++kz) {
                struct complex_value expected = {0.0, 0.0};
                for (int ix = 0; ix < x; ++ix) {
                    for (int iy = 0; iy < y; ++iy) {
                        for (int iz = 0; iz < z; ++iz) {
                            double phase = (double)kx * (double)ix / x +
                                           (double)ky * (double)iy / y +
                                           (double)kz * (double)iz / z;
                            double angle = sign *
                                6.283185307179586476925286766559 * phase;
                            struct complex_value root = {
                                cos(angle), sin(angle)};
                            size_t input_index = (size_t)batch * volume +
                                ((size_t)ix * (size_t)y + (size_t)iy) *
                                (size_t)z + (size_t)iz;
                            struct complex_value term =
                                multiply(input[input_index], root);
                            expected.real += term.real;
                            expected.imaginary += term.imaginary;
                        }
                    }
                }
                size_t output_index =
                    (size_t)batch * volume +
                    ((size_t)kx * (size_t)y + (size_t)ky) * (size_t)z +
                    (size_t)kz;
                if (fabs(actual[output_index].real - expected.real) > 1e-8 ||
                    fabs(actual[output_index].imaginary -
                         expected.imaginary) > 1e-8) {
                    fprintf(stderr,
                            "rank-3 DFT mismatch at [%d,%d,%d], inverse=%d\n",
                            kx, ky, kz, inverse);
                    passed = 0;
                    break;
                }
            }
          }
        }
      }
    free(input);
    free(actual);
    return passed;
}

int main(void)
{
    const int valid[] = {2, 3, 4};
    const int unit[] = {1, 1, 1};
    const int zero[] = {2, 0, 4};
    const int overflow[] = {INT_MAX, INT_MAX, INT_MAX};
    const int batch_overflow[] = {65536, 2, 1};
    struct nvk_cufft_rank3_geometry geometry;
    struct nvk_cufft_rank3_geometry double_geometry;
    const int expected_axis_batches[] = {24, 16, 12};
    struct nvk_cufft_rank3_geometry byte_overflow_geometry;
    if (!check_geometry(valid, 2, CUFFT_SUCCESS, 48, 48u * 8u, 48u * 8u * 3u) ||
        !check_geometry(unit, 3, CUFFT_SUCCESS, 3, 3u * 8u, 0) ||
        !check_geometry(valid, 0, CUFFT_INVALID_SIZE, 0, 0, 0) ||
        !check_geometry(zero, 1, CUFFT_INVALID_SIZE, 0, 0, 0) ||
        !check_geometry(overflow, 1, CUFFT_INVALID_SIZE, 0, 0, 0) ||
        !check_geometry(batch_overflow, 32768, CUFFT_INVALID_SIZE, 0, 0, 0) ||
        nvk_cufft_rank3_geometry(valid, 1, SIZE_MAX,
                                 &byte_overflow_geometry) !=
            CUFFT_INVALID_SIZE ||
        nvk_cufft_rank3_geometry(valid, 2, sizeof(cufftComplex),
                                 &geometry) != CUFFT_SUCCESS ||
        nvk_cufft_rank3_geometry(valid, 2, sizeof(cufftDoubleComplex),
                                 &double_geometry) != CUFFT_SUCCESS ||
        double_geometry.elements != 48 ||
        double_geometry.complex_bytes != 48u * sizeof(cufftDoubleComplex) ||
        double_geometry.work_area_bytes !=
            3u * 48u * sizeof(cufftDoubleComplex) ||
        memcmp(geometry.axis_batches, expected_axis_batches,
               sizeof(expected_axis_batches)) != 0 ||
        !compare_direct_dft(valid, 2, 0) ||
        !compare_direct_dft(valid, 2, 1) ||
        !compare_direct_dft((int[]){3, 5, 2}, 1, 0))
        return 1;
    puts("PASS rank-3 FP32/FP64 geometry overflow and separable CPU DFT oracle");
    return 0;
}
