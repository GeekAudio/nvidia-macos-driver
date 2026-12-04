#include <cufft.h>

#include <stdio.h>
#include <stdint.h>

typedef cufftResult (*cufft_plan3d_fn)(
    cufftHandle *, int, int, int, cufftType);
typedef cufftResult (*cufft_size3d_fn)(
    cufftHandle, int, int, int, cufftType, size_t *);
typedef cufftResult (*cufft_estimate3d_fn)(
    int, int, int, cufftType, size_t *);
typedef cufftResult (*cufft_plan_many_fn)(
    cufftHandle *, int, int *, int *, int, int, int *, int, int,
    cufftType, int);
typedef cufftResult (*cufft_make_plan_many_fn)(
    cufftHandle, int, int *, int *, int, int, int *, int, int,
    cufftType, int, size_t *);
typedef cufftResult (*cufft_get_size_many_fn)(
    cufftHandle, int, int *, int *, int, int, int *, int, int,
    cufftType, int, size_t *);
typedef cufftResult (*cufft_make_plan_many64_fn)(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, long long int *, long long int, long long int,
    cufftType, long long int, size_t *);
typedef cufftResult (*cufft_get_size_many64_fn)(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, long long int *, long long int, long long int,
    cufftType, long long int, size_t *);

_Static_assert(_Generic(&cufftPlan3d,
                        cufft_plan3d_fn: 1, default: 0),
               "CUDA 12.9 cufftPlan3d ABI");
_Static_assert(_Generic(&cufftGetSize3d, cufft_size3d_fn: 1, default: 0),
               "CUDA 12.9 cufftGetSize3d ABI");
_Static_assert(_Generic(&cufftMakePlan3d, cufft_size3d_fn: 1, default: 0),
               "CUDA 12.9 cufftMakePlan3d ABI");
_Static_assert(_Generic(&cufftEstimate3d, cufft_estimate3d_fn: 1, default: 0),
               "CUDA 12.9 cufftEstimate3d ABI");
_Static_assert(_Generic(&cufftPlanMany,
                        cufft_plan_many_fn: 1, default: 0),
               "CUDA 12.9 cufftPlanMany ABI");
_Static_assert(_Generic(&cufftMakePlanMany,
                        cufft_make_plan_many_fn: 1, default: 0),
               "CUDA 12.9 cufftMakePlanMany ABI");
_Static_assert(_Generic(&cufftGetSizeMany,
                        cufft_get_size_many_fn: 1, default: 0),
               "CUDA 12.9 cufftGetSizeMany ABI");
_Static_assert(_Generic(&cufftMakePlanMany64,
                        cufft_make_plan_many64_fn: 1, default: 0),
               "CUDA 12.9 cufftMakePlanMany64 ABI");
_Static_assert(_Generic(&cufftGetSizeMany64,
                        cufft_get_size_many64_fn: 1, default: 0),
               "CUDA 12.9 cufftGetSizeMany64 ABI");

static cufft_plan3d_fn volatile plan3d_api = &cufftPlan3d;
static cufft_size3d_fn volatile size3d_api = &cufftGetSize3d;
static cufft_size3d_fn volatile make3d_api = &cufftMakePlan3d;
static cufft_plan_many_fn volatile plan_many_api = &cufftPlanMany;
static cufft_make_plan_many_fn volatile make_plan_many_api =
    &cufftMakePlanMany;
static cufft_get_size_many_fn volatile get_size_many_api =
    &cufftGetSizeMany;
static cufft_make_plan_many64_fn volatile make_plan_many64_api =
    &cufftMakePlanMany64;
static cufft_get_size_many64_fn volatile get_size_many64_api =
    &cufftGetSizeMany64;

int main(void)
{
    if (!plan3d_api || !size3d_api || !make3d_api ||
        !plan_many_api || !make_plan_many_api ||
        !get_size_many_api || !make_plan_many64_api ||
        !get_size_many64_api) {
        fputs("A rank-3 cuFFT API entry point is missing\n", stderr);
        return 1;
    }
    size_t estimate = SIZE_MAX;
    if (cufftEstimate3d(2, 3, 4, CUFFT_C2C, &estimate) != CUFFT_SUCCESS ||
        estimate != 24 * 3 * sizeof(cufftComplex) ||
        cufftEstimate3d(1, 1, 1, CUFFT_C2C, &estimate) != CUFFT_SUCCESS ||
        estimate != 0 ||
        cufftEstimate3d(2, 3, 4, CUFFT_Z2Z, &estimate) != CUFFT_SUCCESS ||
        estimate != 3 * 2 * 3 * 4 * sizeof(cufftDoubleComplex) ||
        cufftEstimate3d(65536, 65536, 1, CUFFT_C2C, &estimate) != CUFFT_INVALID_SIZE ||
        estimate != 0) {
        fputs("rank-3 workspace estimate does not match the packed plan\n", stderr);
        return 1;
    }
    puts("PASS CUDA 12.9 rank-3 cuFFT planning and query ABIs");
    return 0;
}
