#include "cufft_estimate_internal.h"
#include "cufft_rank3_internal.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

struct complex_value {
    double real;
    double imaginary;
};

static int expect_estimate(cufftResult actual, cufftResult expected_status,
                           size_t actual_bytes, size_t expected_bytes,
                           const char *label)
{
    if (actual == expected_status && actual_bytes == expected_bytes)
        return 1;
    fprintf(stderr, "%s: status %d, workspace %zu; expected %d, %zu\n",
            label, (int)actual, actual_bytes, (int)expected_status,
            expected_bytes);
    return 0;
}

static size_t full_index(int batch, int x, int y, int z,
                         int x_size, int y_size, int z_size)
{
    const size_t volume = (size_t)x_size * (size_t)y_size * (size_t)z_size;
    return (size_t)batch * volume +
        ((size_t)x * (size_t)y_size + (size_t)y) * (size_t)z_size +
        (size_t)z;
}

static size_t packed_index(int batch, int x, int y, int z,
                           int x_size, int y_size, int half_z)
{
    return (size_t)batch * (size_t)x_size * (size_t)y_size * (size_t)half_z +
        ((size_t)x * (size_t)y_size + (size_t)y) * (size_t)half_z +
        (size_t)z;
}

static int check_workspace(int z_size, int batch_count)
{
    const int x_size = 2;
    const int y_size = 3;
    const int half_z = z_size / 2 + 1;
    const int volume = x_size * y_size * z_size;
    const int packed_volume = x_size * y_size * half_z;
    const int full_count = volume * batch_count;
    const int packed_count = packed_volume * batch_count;
    const size_t complex_bytes =
        (size_t)full_count * sizeof(cufftDoubleComplex);
    const size_t real_bytes =
        (size_t)full_count * sizeof(cufftDoubleReal);
    const size_t workspace_bytes = 3u * complex_bytes + real_bytes;
    const int dimensions[3] = {x_size, y_size, z_size};
    const int forward_input[3] = {x_size, y_size, z_size};
    const int forward_output[3] = {x_size, y_size, half_z};
    const int inverse_input[3] = {x_size, y_size, half_z};
    const int inverse_output[3] = {x_size, y_size, z_size};
    struct nvk_cufft_rank3_geometry geometry;
    cufftResult status = nvk_cufft_rank3_geometry(
        dimensions, batch_count, sizeof(cufftDoubleComplex), &geometry);
    if (status != CUFFT_SUCCESS || geometry.elements != (uint32_t)full_count ||
        geometry.complex_bytes != complex_bytes ||
        geometry.work_area_bytes != 3u * complex_bytes) {
        fprintf(stderr, "FP64 rank-3 base geometry failed for z=%d (%d)\n",
                z_size, (int)status);
        return 0;
    }

    size_t work_bytes = SIZE_MAX;
    int ok = 1;
    status = nvk_cufft_estimate_many(
        3, dimensions, forward_input, 1, volume,
        forward_output, 1, packed_volume, CUFFT_D2Z, batch_count,
        &work_bytes);
    if (!expect_estimate(status, CUFFT_SUCCESS, work_bytes, workspace_bytes,
                         "rank-3 D2Z packed workspace"))
        ok = 0;
    work_bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, dimensions, inverse_input, 1, packed_volume,
        inverse_output, 1, volume, CUFFT_Z2D, batch_count, &work_bytes);
    if (!expect_estimate(status, CUFFT_SUCCESS, work_bytes, workspace_bytes,
                         "rank-3 Z2D packed workspace"))
        ok = 0;
    work_bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, dimensions, NULL, INT_MIN, INT_MIN,
        forward_output, INT_MAX, INT_MAX, CUFFT_D2Z, batch_count,
        &work_bytes);
    if (!expect_estimate(status, CUFFT_SUCCESS, work_bytes, workspace_bytes,
                         "rank-3 D2Z lone NULL embed ignores layout"))
        ok = 0;
    work_bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, dimensions, forward_input, 1, volume,
        inverse_output, 1, volume, CUFFT_D2Z, batch_count, &work_bytes);
    if (!expect_estimate(status, CUFFT_NOT_SUPPORTED, work_bytes, 0,
                         "rank-3 D2Z incorrect packed embed"))
        ok = 0;
    (void)packed_count;
    return ok;
}

static int check_dft_hermitian(int z_size, int batch_count)
{
    const int x_size = 2;
    const int y_size = 3;
    const int half_z = z_size / 2 + 1;
    const int volume = x_size * y_size * z_size;
    const size_t full_count = (size_t)volume * (size_t)batch_count;
    const size_t packed_count = (size_t)x_size * (size_t)y_size *
                                (size_t)half_z * (size_t)batch_count;
    double *input = calloc(full_count, sizeof(*input));
    struct complex_value *full = calloc(full_count, sizeof(*full));
    struct complex_value *packed = calloc(packed_count, sizeof(*packed));
    struct complex_value *expanded = calloc(full_count, sizeof(*expanded));
    if (!input || !full || !packed || !expanded) {
        free(input);
        free(full);
        free(packed);
        free(expanded);
        return 0;
    }

    const double tau = 6.283185307179586476925286766559;
    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < x_size; ++x)
            for (int y = 0; y < y_size; ++y)
                for (int z = 0; z < z_size; ++z) {
                    const size_t index = full_index(
                        batch, x, y, z, x_size, y_size, z_size);
                    input[index] = 0.375 * (double)(index + 1u) +
                                   sin(0.19 * (double)(x + 2 * y + 3 * z));
                }

    for (int batch = 0; batch < batch_count; ++batch)
        for (int kx = 0; kx < x_size; ++kx)
            for (int ky = 0; ky < y_size; ++ky)
                for (int kz = 0; kz < z_size; ++kz) {
                    double real = 0.0;
                    double imaginary = 0.0;
                    for (int x = 0; x < x_size; ++x)
                        for (int y = 0; y < y_size; ++y)
                            for (int z = 0; z < z_size; ++z) {
                                const double phase =
                                    (double)kx * (double)x / x_size +
                                    (double)ky * (double)y / y_size +
                                    (double)kz * (double)z / z_size;
                                const double angle = -tau * phase;
                                const double sample = input[full_index(
                                    batch, x, y, z, x_size, y_size, z_size)];
                                real += sample * cos(angle);
                                imaginary += sample * sin(angle);
                            }
                    const size_t index = full_index(
                        batch, kx, ky, kz, x_size, y_size, z_size);
                    full[index] = (struct complex_value){real, imaginary};
                    if (kz < half_z)
                        packed[packed_index(batch, kx, ky, kz,
                                            x_size, y_size, half_z)] =
                            full[index];
                }

    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < x_size; ++x)
            for (int y = 0; y < y_size; ++y)
                for (int z = 0; z < z_size; ++z) {
                    struct complex_value value;
                    if (z < half_z) {
                        value = packed[packed_index(
                            batch, x, y, z, x_size, y_size, half_z)];
                    } else {
                        const int mirror_x = (x_size - x) % x_size;
                        const int mirror_y = (y_size - y) % y_size;
                        const int mirror_z = z_size - z;
                        value = packed[packed_index(
                            batch, mirror_x, mirror_y, mirror_z,
                            x_size, y_size, half_z)];
                        value.imaginary = -value.imaginary;
                    }
                    const size_t index = full_index(
                        batch, x, y, z, x_size, y_size, z_size);
                    expanded[index] = value;
                    if (fabs(value.real - full[index].real) > 1.0e-9 ||
                        fabs(value.imaginary - full[index].imaginary) > 1.0e-9) {
                        fprintf(stderr,
                                "FP64 Hermitian expansion mismatch z=%d at %zu\n",
                                z_size, index);
                        goto fail;
                    }
                }

    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < x_size; ++x)
            for (int y = 0; y < y_size; ++y)
                for (int z = 0; z < z_size; ++z) {
                    double real = 0.0;
                    double imaginary = 0.0;
                    for (int kx = 0; kx < x_size; ++kx)
                        for (int ky = 0; ky < y_size; ++ky)
                            for (int kz = 0; kz < z_size; ++kz) {
                                const double phase =
                                    (double)kx * (double)x / x_size +
                                    (double)ky * (double)y / y_size +
                                    (double)kz * (double)z / z_size;
                                const double angle = tau * phase;
                                const struct complex_value value = expanded[
                                    full_index(batch, kx, ky, kz,
                                               x_size, y_size, z_size)];
                                real += value.real * cos(angle) -
                                        value.imaginary * sin(angle);
                                imaginary += value.real * sin(angle) +
                                             value.imaginary * cos(angle);
                            }
                    const size_t index = full_index(
                        batch, x, y, z, x_size, y_size, z_size);
                    if (fabs(real - input[index] * (double)volume) > 1.0e-8 ||
                        fabs(imaginary) > 1.0e-8) {
                        fprintf(stderr,
                                "FP64 inverse DFT mismatch z=%d at %zu\n",
                                z_size, index);
                        goto fail;
                    }
                }

    free(input);
    free(full);
    free(packed);
    free(expanded);
    return 1;

fail:
    free(input);
    free(full);
    free(packed);
    free(expanded);
    return 0;
}

int main(void)
{
    const int overflow_dimensions[3] = {65536, 65536, 1};
    struct nvk_cufft_rank3_geometry overflow_geometry;
    if (!check_workspace(5, 1) || !check_workspace(4, 2) ||
        !check_dft_hermitian(5, 1) || !check_dft_hermitian(4, 2) ||
        nvk_cufft_rank3_geometry(overflow_dimensions, 1,
                                 sizeof(cufftDoubleComplex),
                                 &overflow_geometry) != CUFFT_INVALID_SIZE)
        return 1;
    puts("PASS CPU-only FP64 rank-3 D2Z/Z2D odd/even Hermitian and workspace oracle");
    return 0;
}
