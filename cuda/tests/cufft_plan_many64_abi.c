#include <cufft.h>

#include <stdio.h>

typedef cufftResult (*cufft_make_plan_many64_fn)(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, long long int *, long long int, long long int,
    cufftType, long long int, size_t *);
typedef cufftResult (*cufft_get_size_many64_fn)(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, long long int *, long long int, long long int,
    cufftType, long long int, size_t *);
typedef cufftResult (*cufft_get_size_many_fn)(
    cufftHandle, int, int *, int *, int, int, int *, int, int,
    cufftType, int, size_t *);

_Static_assert(_Generic(&cufftMakePlanMany64,
                        cufft_make_plan_many64_fn: 1, default: 0),
               "CUDA 12.9 cufftMakePlanMany64 ABI");
_Static_assert(_Generic(&cufftGetSizeMany64,
                        cufft_get_size_many64_fn: 1, default: 0),
               "CUDA 12.9 cufftGetSizeMany64 ABI");
_Static_assert(_Generic(&cufftGetSizeMany,
                        cufft_get_size_many_fn: 1, default: 0),
               "CUDA 12.9 cufftGetSizeMany ABI");

static cufft_make_plan_many64_fn volatile make_plan_api =
    &cufftMakePlanMany64;
static cufft_get_size_many64_fn volatile get_size_api =
    &cufftGetSizeMany64;
static cufft_get_size_many_fn volatile get_size32_api = &cufftGetSizeMany;

int main(void)
{
    if (!make_plan_api || !get_size_api || !get_size32_api) {
        fputs("A cuFFT plan or workspace query entry point is missing\n", stderr);
        return 1;
    }
    puts("PASS CUDA 12.9 cuFFT 64-bit plan, 32/64-bit query ABI and dynamic exports");
    return 0;
}
