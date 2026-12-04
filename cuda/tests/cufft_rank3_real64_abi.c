#include <cufft.h>
#include <cufftXt.h>

#include <stdio.h>

typedef cufftResult (*exec_d2z_fn)(
    cufftHandle, cufftDoubleReal *, cufftDoubleComplex *);
typedef cufftResult (*exec_z2d_fn)(
    cufftHandle, cufftDoubleComplex *, cufftDoubleReal *);
typedef cufftResult (*plan3d_fn)(
    cufftHandle *, int, int, int, cufftType);
typedef cufftResult (*make_plan3d_fn)(
    cufftHandle, int, int, int, cufftType, size_t *);
typedef cufftResult (*xt_make_plan_many_fn)(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, cudaDataType, long long int *, long long int,
    long long int, cudaDataType, long long int, size_t *, cudaDataType);

_Static_assert(_Generic(&cufftExecD2Z, exec_d2z_fn: 1, default: 0),
               "CUDA 12.9 cufftExecD2Z ABI");
_Static_assert(_Generic(&cufftExecZ2D, exec_z2d_fn: 1, default: 0),
               "CUDA 12.9 cufftExecZ2D ABI");
_Static_assert(_Generic(&cufftPlan3d, plan3d_fn: 1, default: 0),
               "CUDA 12.9 cufftPlan3d ABI");
_Static_assert(_Generic(&cufftMakePlan3d, make_plan3d_fn: 1, default: 0),
               "CUDA 12.9 cufftMakePlan3d ABI");
_Static_assert(_Generic(&cufftXtMakePlanMany,
                        xt_make_plan_many_fn: 1, default: 0),
               "CUDA 12.9 cufftXtMakePlanMany ABI");
_Static_assert(sizeof(cufftDoubleReal) == sizeof(double),
               "cuFFT FP64 real element ABI");
_Static_assert(sizeof(cufftDoubleComplex) == 2u * sizeof(double),
               "cuFFT FP64 complex element ABI");

static exec_d2z_fn volatile d2z_api = &cufftExecD2Z;
static exec_z2d_fn volatile z2d_api = &cufftExecZ2D;
static plan3d_fn volatile plan3d_api = &cufftPlan3d;
static make_plan3d_fn volatile make_plan3d_api = &cufftMakePlan3d;
static xt_make_plan_many_fn volatile xt_make_plan_many_api =
    &cufftXtMakePlanMany;

int main(void)
{
    if (!d2z_api || !z2d_api || !plan3d_api || !make_plan3d_api ||
        !xt_make_plan_many_api) {
        fputs("A rank-3 FP64 real cuFFT API entry point is missing\n", stderr);
        return 1;
    }
    puts("PASS CUDA 12.9 rank-3 FP64 real cuFFT API ABIs");
    return 0;
}
