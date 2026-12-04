#include "cufft_estimate_internal.h"
#include "cufft_rank3_internal.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum {
    kX = 2,
    kY = 3,
    kZ = 5,
    kBatch = 2,
    kVolume = kX * kY * kZ,
    kHalfZ = kZ / 2 + 1,
    kPackedCount = kX * kY * kHalfZ * kBatch,
    kFullCount = kVolume * kBatch
};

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

static size_t full_index(int batch, int x, int y, int z)
{
    return (size_t)batch * kVolume +
        ((size_t)x * kY + (size_t)y) * kZ + (size_t)z;
}

static size_t packed_index(int batch, int x, int y, int z)
{
    return (size_t)batch * kX * kY * kHalfZ +
        ((size_t)x * kY + (size_t)y) * kHalfZ + (size_t)z;
}

static int check_odd_depth_oracle(void)
{
    double input[kFullCount];
    struct complex_value full[kFullCount];
    struct complex_value packed[kPackedCount];
    struct complex_value reconstructed[kFullCount];
    const double tau = 6.283185307179586476925286766559;

    for (int batch = 0; batch < kBatch; ++batch)
        for (int x = 0; x < kX; ++x)
            for (int y = 0; y < kY; ++y)
                for (int z = 0; z < kZ; ++z) {
                    const size_t index = full_index(batch, x, y, z);
                    input[index] = 0.25 * (double)(index + 1u) +
                                   (double)(batch * 3 - x + y);
                }

    for (int batch = 0; batch < kBatch; ++batch)
        for (int kx = 0; kx < kX; ++kx)
            for (int ky = 0; ky < kY; ++ky)
                for (int kz = 0; kz < kZ; ++kz) {
                    double real = 0.0;
                    double imaginary = 0.0;
                    for (int x = 0; x < kX; ++x)
                        for (int y = 0; y < kY; ++y)
                            for (int z = 0; z < kZ; ++z) {
                                const double phase =
                                    (double)kx * (double)x / kX +
                                    (double)ky * (double)y / kY +
                                    (double)kz * (double)z / kZ;
                                const double angle = -tau * phase;
                                const double sample =
                                    input[full_index(batch, x, y, z)];
                                real += sample * cos(angle);
                                imaginary += sample * sin(angle);
                            }
                    full[full_index(batch, kx, ky, kz)] =
                        (struct complex_value){real, imaginary};
                    if (kz < kHalfZ)
                        packed[packed_index(batch, kx, ky, kz)] =
                            (struct complex_value){real, imaginary};
                }

    for (int batch = 0; batch < kBatch; ++batch)
        for (int x = 0; x < kX; ++x)
            for (int y = 0; y < kY; ++y)
                for (int z = 0; z < kZ; ++z) {
                    struct complex_value actual;
                    if (z < kHalfZ) {
                        actual = packed[packed_index(batch, x, y, z)];
                    } else {
                        const int mirror_x = (kX - x) % kX;
                        const int mirror_y = (kY - y) % kY;
                        const int mirror_z = kZ - z;
                        actual = packed[packed_index(
                            batch, mirror_x, mirror_y, mirror_z)];
                        actual.imaginary = -actual.imaginary;
                    }
                    const size_t index = full_index(batch, x, y, z);
                    reconstructed[index] = actual;
                    if (fabs(actual.real - full[index].real) > 1.0e-9 ||
                        fabs(actual.imaginary - full[index].imaginary) > 1.0e-9) {
                        fprintf(stderr,
                                "odd-depth Hermitian reconstruction mismatch at (%d,%d,%d,%d)\n",
                                batch, x, y, z);
                        return 0;
                    }
                }

    for (int batch = 0; batch < kBatch; ++batch)
        for (int x = 0; x < kX; ++x)
            for (int y = 0; y < kY; ++y)
                for (int z = 0; z < kZ; ++z) {
                    double real = 0.0;
                    double imaginary = 0.0;
                    for (int kx = 0; kx < kX; ++kx)
                        for (int ky = 0; ky < kY; ++ky)
                            for (int kz = 0; kz < kZ; ++kz) {
                                const double phase =
                                    (double)kx * (double)x / kX +
                                    (double)ky * (double)y / kY +
                                    (double)kz * (double)z / kZ;
                                const double angle = tau * phase;
                                const struct complex_value value =
                                    reconstructed[full_index(
                                        batch, kx, ky, kz)];
                                real += value.real * cos(angle) -
                                        value.imaginary * sin(angle);
                                imaginary += value.real * sin(angle) +
                                             value.imaginary * cos(angle);
                            }
                    const double expected =
                        input[full_index(batch, x, y, z)] * kVolume;
                    if (fabs(real - expected) > 1.0e-8 ||
                        fabs(imaginary) > 1.0e-8) {
                        fprintf(stderr,
                                "odd-depth inverse DFT mismatch at (%d,%d,%d,%d)\n",
                                batch, x, y, z);
                        return 0;
                    }
                }
    return 1;
}

static int check_rank3_workspace(void)
{
    const int dimensions[3] = {kX, kY, kZ};
    const int forward_input[3] = {kX, kY, kZ};
    const int forward_output[3] = {kX, kY, kHalfZ};
    const int inverse_input[3] = {kX, kY, kHalfZ};
    const int inverse_output[3] = {kX, kY, kZ};
    const int padded_output[3] = {kX, kY, kHalfZ + 1};
    struct nvk_cufft_rank3_geometry geometry;
    cufftResult status = nvk_cufft_rank3_geometry(
        dimensions, kBatch, sizeof(cufftComplex), &geometry);
    if (status != CUFFT_SUCCESS || geometry.elements != kFullCount ||
        geometry.complex_bytes != (size_t)kFullCount * sizeof(cufftComplex) ||
        geometry.work_area_bytes != 3u * geometry.complex_bytes) {
        fprintf(stderr, "rank-3 real base geometry failed (%d)\n", (int)status);
        return 0;
    }

    size_t bytes = SIZE_MAX;
    int ok = 1;
    status = nvk_cufft_estimate_many(
        3, dimensions, forward_input, 1, kVolume,
        forward_output, 1, kX * kY * kHalfZ,
        CUFFT_R2C, kBatch, &bytes);
    if (!expect_estimate(status, CUFFT_SUCCESS, bytes, 1680u,
                         "rank-3 R2C packed workspace"))
        ok = 0;
    bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, dimensions, inverse_input, 1, kX * kY * kHalfZ,
        inverse_output, 1, kVolume,
        CUFFT_C2R, kBatch, &bytes);
    if (!expect_estimate(status, CUFFT_SUCCESS, bytes, 1680u,
                         "rank-3 C2R packed workspace"))
        ok = 0;
    bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, dimensions, forward_input, 1, kVolume,
        padded_output, 1, kX * kY * kHalfZ,
        CUFFT_R2C, kBatch, &bytes);
    if (!expect_estimate(status, CUFFT_NOT_SUPPORTED, bytes, 0,
                         "rank-3 padded packed output rejection"))
        ok = 0;
    bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, dimensions, NULL, INT_MIN, INT_MIN,
        forward_output, INT_MAX, INT_MAX,
        CUFFT_R2C, kBatch, &bytes);
    if (!expect_estimate(status, CUFFT_SUCCESS, bytes, 1680u,
                         "rank-3 R2C lone NULL embed ignores layout"))
        ok = 0;

    const int overflow_dimensions[3] = {65536, 65536, 1};
    bytes = SIZE_MAX;
    status = nvk_cufft_estimate_many(
        3, overflow_dimensions, NULL, 1, 1, NULL, 1, 1,
        CUFFT_R2C, 1, &bytes);
    if (!expect_estimate(status, CUFFT_INVALID_SIZE, bytes, 0,
                         "rank-3 R2C geometry overflow"))
        ok = 0;
    return ok;
}

int main(void)
{
    if (!check_rank3_workspace() || !check_odd_depth_oracle())
        return 1;
    puts("PASS CPU-only rank-3 FP32 R2C/C2R workspace and odd-depth Hermitian oracle");
    return 0;
}
