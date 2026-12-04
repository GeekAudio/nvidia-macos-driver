#include <cufft.h>

#include <limits.h>
#include <stdio.h>
#include <stdint.h>

typedef cufftResult (*estimate_1d_fn)(int, cufftType, int, size_t *);
typedef cufftResult (*estimate_2d_fn)(int, int, cufftType, size_t *);
typedef cufftResult (*estimate_3d_fn)(int, int, int, cufftType, size_t *);
typedef cufftResult (*estimate_many_fn)(
    int, int *, int *, int, int, int *, int, int, cufftType, int, size_t *);
_Static_assert(_Generic(&cufftEstimate1d, estimate_1d_fn: 1, default: 0),
               "CUDA 12.9 cufftEstimate1d ABI");
_Static_assert(_Generic(&cufftEstimate2d, estimate_2d_fn: 1, default: 0),
               "CUDA 12.9 cufftEstimate2d ABI");
_Static_assert(_Generic(&cufftEstimate3d, estimate_3d_fn: 1, default: 0),
               "CUDA 12.9 cufftEstimate3d ABI");
_Static_assert(_Generic(&cufftEstimateMany, estimate_many_fn: 1, default: 0),
               "CUDA 12.9 cufftEstimateMany ABI");

static int expect(cufftResult actual, cufftResult wanted,
                  size_t work_size, size_t wanted_work_size,
                  const char *label)
{
    if (actual == wanted && work_size == wanted_work_size)
        return 1;
    fprintf(stderr, "%s: status %d (wanted %d), size %zu (wanted %zu)\n",
            label, (int)actual, (int)wanted, work_size, wanted_work_size);
    return 0;
}

#define CHECK(call, wanted_status, wanted_size, label) do { \
    work_size = SIZE_MAX; \
    const cufftResult actual_status = (call); \
    if (!expect(actual_status, (wanted_status), work_size, (wanted_size), \
                (label))) \
        ok = 0; \
} while (0)

int main(void)
{
    size_t work_size = SIZE_MAX;
    int ok = 1;
    int one_dim[] = {8};
    int one_embed[] = {8};
    int real_out_embed[] = {5};
    int two_dim[] = {2, 3};
    int two_embed[] = {2, 3};
    int padded_two_embed[] = {2, 4};
    int three_dim[] = {2, 3, 4};
    int three_embed[] = {2, 3, 4};
    int three_half_embed[] = {2, 3, 3};
    int three_padded_embed[] = {2, 3, 6};
    int huge_embed[] = {2, INT_MAX, INT_MAX};
    int too_large[] = {65536};

    CHECK(cufftEstimate1d(8, CUFFT_C2C, 2, &work_size),
          CUFFT_SUCCESS, 256, "Estimate1d C2C batch");
    CHECK(cufftEstimate1d(1, CUFFT_C2C, 3, &work_size), CUFFT_SUCCESS, 0, "Estimate1d unit C2C");
    CHECK(cufftEstimate1d(8, CUFFT_R2C, 2, &work_size), CUFFT_SUCCESS, 320, "Estimate1d R2C batch");
    CHECK(cufftEstimate1d(8, CUFFT_Z2Z, 1, &work_size), CUFFT_SUCCESS, 256, "Estimate1d Z2Z");
    CHECK(cufftEstimate1d(1, CUFFT_R2C, 3, &work_size), CUFFT_SUCCESS, 60, "Estimate1d unit real");

    CHECK(cufftEstimate2d(2, 3, CUFFT_C2C, &work_size), CUFFT_SUCCESS, 144, "Estimate2d C2C");
    CHECK(cufftEstimate2d(2, 4, CUFFT_R2C, &work_size), CUFFT_SUCCESS, 224, "Estimate2d R2C");
    CHECK(cufftEstimate2d(1, 1, CUFFT_Z2Z, &work_size), CUFFT_SUCCESS, 0, "Estimate2d unit Z2Z");
    CHECK(cufftEstimate3d(2, 3, 4, CUFFT_C2C, &work_size), CUFFT_SUCCESS, 576, "Estimate3d packed C2C");
    CHECK(cufftEstimate3d(2, 3, 4, CUFFT_Z2Z, &work_size), CUFFT_SUCCESS, 1152, "Estimate3d packed Z2Z");
    CHECK(cufftEstimate3d(2, 3, 5, CUFFT_D2Z, &work_size), CUFFT_SUCCESS, 1680, "Estimate3d packed odd D2Z");
    CHECK(cufftEstimate3d(2, 3, 4, CUFFT_Z2D, &work_size), CUFFT_SUCCESS, 1344, "Estimate3d packed even Z2D");

    CHECK(cufftEstimateMany(1, one_dim, one_embed, 2, 16,
                                   one_embed, 1, 8, CUFFT_C2C, 2,
                                   &work_size), CUFFT_SUCCESS, 256, "EstimateMany rank1 strided batch");
    CHECK(cufftEstimateMany(1, one_dim, NULL, INT_MIN, INT_MIN,
                                   one_embed, INT_MAX, INT_MAX, CUFFT_C2C,
                                   2, &work_size), CUFFT_SUCCESS, 256, "EstimateMany lone NULL embed ignores layout");
    CHECK(cufftEstimateMany(1, one_dim, one_embed, 1, 8,
                                   real_out_embed, 1, 5, CUFFT_R2C, 2,
                                   &work_size), CUFFT_SUCCESS, 320, "EstimateMany rank1 real layout");

    CHECK(cufftEstimateMany(2, two_dim, two_embed, 1, 6,
                                   two_embed, 1, 6, CUFFT_C2C, 2,
                                   &work_size), CUFFT_SUCCESS, 288, "EstimateMany rank2 packed batch");
    CHECK(cufftEstimateMany(2, two_dim, padded_two_embed, 2, 16,
                           two_embed, 2, 1, CUFFT_C2C, 2,
                           &work_size), CUFFT_SUCCESS, 288, "EstimateMany rank2 pitched and interleaved");
    CHECK(cufftEstimateMany(3, three_dim, three_embed, 2, 1,
                           three_embed, 2, 1, CUFFT_Z2Z, 2,
                           &work_size), CUFFT_SUCCESS, 2304, "EstimateMany rank3 interleaved");
    CHECK(cufftEstimateMany(3, three_dim, three_embed, 2, 1,
                           three_embed, 2, 2, CUFFT_Z2Z, 2,
                           &work_size), CUFFT_NOT_SUPPORTED, 0, "EstimateMany rank3 overlapping output rejected");
    CHECK(cufftEstimateMany(3, three_dim, huge_embed, INT_MAX, 24,
                           three_embed, 1, 24, CUFFT_Z2Z, 2,
                           &work_size), CUFFT_INVALID_SIZE, 0, "EstimateMany rank3 pitch overflow");

    CHECK(cufftEstimateMany(3, three_dim, three_embed, 1, 24,
                                   three_embed, 1, 24, CUFFT_C2C, 2,
                                   &work_size), CUFFT_SUCCESS, 1152, "EstimateMany rank3 packed batch");
    CHECK(cufftEstimateMany(3, three_dim, three_embed, 1, 24,
                                   three_embed, 1, 24, CUFFT_Z2Z, 2,
                                   &work_size), CUFFT_SUCCESS, 2304, "EstimateMany rank3 packed Z2Z batch");
    CHECK(cufftEstimateMany(3, three_dim, three_embed, 1, 24,
                                   three_half_embed, 1, 18, CUFFT_D2Z, 2,
                                   &work_size), CUFFT_SUCCESS, 2688, "EstimateMany rank3 packed D2Z batch");
    CHECK(cufftEstimateMany(3, three_dim, three_half_embed, 1, 18,
                                   three_embed, 1, 24, CUFFT_Z2D, 2,
                                   &work_size), CUFFT_SUCCESS, 2688, "EstimateMany rank3 packed Z2D batch");
    CHECK(cufftEstimateMany(3, three_dim, three_padded_embed, 1, 36,
                           three_half_embed, 1, 18, CUFFT_R2C, 2,
                           &work_size), CUFFT_SUCCESS, 1344, "EstimateMany padded rank3 FP32");
    CHECK(cufftEstimateMany(3, three_dim, three_half_embed, 1, 18,
                           three_padded_embed, 1, 36, CUFFT_Z2D, 2,
                           &work_size), CUFFT_SUCCESS, 2688, "EstimateMany padded rank3 FP64");
    CHECK(cufftEstimateMany(3, three_dim, three_padded_embed, 1, 24,
                           three_half_embed, 1, 18, CUFFT_D2Z, 2,
                           &work_size), CUFFT_NOT_SUPPORTED, 0, "Reject overlapping padded batches");
    CHECK(cufftEstimateMany(3, three_dim, NULL, INT_MIN, INT_MIN,
                                   three_embed, INT_MAX, INT_MAX,
                                   CUFFT_C2C, 2, &work_size), CUFFT_SUCCESS, 1152, "EstimateMany rank3 lone NULL embed ignores layout");
    CHECK(cufftEstimateMany(3, three_dim, NULL, INT_MIN, INT_MIN,
                                   three_embed, INT_MAX, INT_MAX,
                                   CUFFT_Z2Z, 2, &work_size), CUFFT_SUCCESS, 2304, "EstimateMany rank3 Z2Z lone NULL embed");
    CHECK(cufftEstimateMany(3, three_dim, three_embed, INT_MIN, INT_MAX,
                                   NULL, INT_MAX, INT_MIN, CUFFT_Z2Z, 2,
                                   &work_size), CUFFT_SUCCESS, 2304, "EstimateMany rank3 Z2Z lone NULL output embed");
    CHECK(cufftEstimateMany(3, three_dim, NULL, INT_MIN, INT_MIN,
                                   three_half_embed, INT_MAX, INT_MAX,
                                   CUFFT_D2Z, 2, &work_size), CUFFT_SUCCESS, 2688, "EstimateMany rank3 D2Z lone NULL embed");

    CHECK(cufftEstimateMany(1, too_large, NULL, 1, 1, NULL, 1, 1,
                                   CUFFT_C2C, 65536, &work_size), CUFFT_INVALID_SIZE, 0, "EstimateMany overflow");
    CHECK(cufftEstimateMany(3, three_dim, NULL, 1, 1, NULL, 1, 1,
                                   (cufftType)100, 1, &work_size), CUFFT_INVALID_TYPE, 0, "EstimateMany rank3 invalid type");
    CHECK(cufftEstimateMany(4, three_dim, NULL, 1, 1, NULL, 1, 1,
                                   CUFFT_C2C, 1, &work_size), CUFFT_NOT_SUPPORTED, 0, "EstimateMany rank limit");
    if (cufftEstimate1d(8, CUFFT_C2C, 1, NULL) != CUFFT_INVALID_VALUE)
        ok = 0;

    if (!ok)
        return 1;
    puts("PASS CPU-only cuFFT Estimate1d/2d/3d/Many geometry and layout oracle");
    return 0;
}
