#ifndef _CUFFT_H_
#define _CUFFT_H_

#include "cuda_runtime_api.h"
#include "library_types.h"
#include <stddef.h>

#ifndef CUFFTAPI
#if defined(_WIN32)
#define CUFFTAPI __stdcall
#elif defined(__GNUC__) && __GNUC__ >= 4
#define CUFFTAPI __attribute__((visibility("default")))
#else
#define CUFFTAPI
#endif
#endif

#if defined(_MSC_VER)
#define NVK_CUFFT_ALIGN(N) __declspec(align(N))
#elif defined(__GNUC__)
#define NVK_CUFFT_ALIGN(N) __attribute__((aligned(N)))
#else
#define NVK_CUFFT_ALIGN(N)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA 12.9 packages cuFFT 11.4.1. */
#define CUFFT_VER_MAJOR 11
#define CUFFT_VER_MINOR 4
#define CUFFT_VER_PATCH 1
#define CUFFT_VER_BUILD 4
#define CUFFT_VERSION 11401

typedef int cufftHandle;
typedef float cufftReal;
typedef double cufftDoubleReal;
typedef struct NVK_CUFFT_ALIGN(8) cufftComplex_t {
    float x;
    float y;
} cufftComplex;
typedef struct NVK_CUFFT_ALIGN(16) cufftDoubleComplex_t {
    double x;
    double y;
} cufftDoubleComplex;

#undef NVK_CUFFT_ALIGN

typedef enum cufftResult_t {
    CUFFT_SUCCESS = 0,
    CUFFT_INVALID_PLAN = 1,
    CUFFT_ALLOC_FAILED = 2,
    CUFFT_INVALID_TYPE = 3,
    CUFFT_INVALID_VALUE = 4,
    CUFFT_INTERNAL_ERROR = 5,
    CUFFT_EXEC_FAILED = 6,
    CUFFT_SETUP_FAILED = 7,
    CUFFT_INVALID_SIZE = 8,
    CUFFT_UNALIGNED_DATA = 9,
    CUFFT_INCOMPLETE_PARAMETER_LIST = 10,
    CUFFT_INVALID_DEVICE = 11,
    CUFFT_PARSE_ERROR = 12,
    CUFFT_NO_WORKSPACE = 13,
    CUFFT_NOT_IMPLEMENTED = 14,
    CUFFT_LICENSE_ERROR = 15,
    CUFFT_NOT_SUPPORTED = 16
} cufftResult;
typedef cufftResult cufftResult_t;

typedef enum cufftType_t {
    CUFFT_R2C = 0x2a,
    CUFFT_C2R = 0x2c,
    CUFFT_C2C = 0x29,
    CUFFT_D2Z = 0x6a,
    CUFFT_Z2D = 0x6c,
    CUFFT_Z2Z = 0x69
} cufftType;
typedef cufftType cufftType_t;

#define CUFFT_FORWARD (-1)
#define CUFFT_INVERSE (1)

cufftResult CUFFTAPI cufftPlan1d(cufftHandle *plan,
                                 int nx,
                                 cufftType type,
                                 int batch);
cufftResult CUFFTAPI cufftPlan2d(cufftHandle *plan,
                                 int nx,
                                 int ny,
                                 cufftType type);
cufftResult CUFFTAPI cufftPlan3d(cufftHandle *plan,
                                 int nx,
                                 int ny,
                                 int nz,
                                 cufftType type);
cufftResult CUFFTAPI cufftMakePlan3d(cufftHandle plan, int nx, int ny, int nz,
                                     cufftType type, size_t *workSize);
cufftResult CUFFTAPI cufftGetSize3d(cufftHandle plan, int nx, int ny, int nz,
                                    cufftType type, size_t *workSize);
cufftResult CUFFTAPI cufftEstimate1d(int nx, cufftType type, int batch,
                                     size_t *workSize);
cufftResult CUFFTAPI cufftEstimate2d(int nx, int ny, cufftType type,
                                     size_t *workSize);
cufftResult CUFFTAPI cufftEstimate3d(int nx, int ny, int nz, cufftType type,
                                     size_t *workSize);
cufftResult CUFFTAPI cufftEstimateMany(int rank, int *n, int *inembed,
                                       int istride, int idist, int *onembed,
                                       int ostride, int odist, cufftType type,
                                       int batch, size_t *workSize);
cufftResult CUFFTAPI cufftCreate(cufftHandle *plan);
cufftResult CUFFTAPI cufftPlanMany(cufftHandle *plan,
                                   int rank,
                                   int *n,
                                   int *inembed, int istride, int idist,
                                   int *onembed, int ostride, int odist,
                                   cufftType type,
                                   int batch);
cufftResult CUFFTAPI cufftMakePlanMany(cufftHandle plan,
                                       int rank,
                                       int *n,
                                       int *inembed, int istride, int idist,
                                       int *onembed, int ostride, int odist,
                                       cufftType type,
                                       int batch,
                                       size_t *workSize);
cufftResult CUFFTAPI cufftMakePlanMany64(cufftHandle plan,
                                         int rank,
                                         long long int *n,
                                         long long int *inembed,
                                         long long int istride,
                                         long long int idist,
                                         long long int *onembed,
                                         long long int ostride,
                                         long long int odist,
                                         cufftType type,
                                         long long int batch,
                                         size_t *workSize);
cufftResult CUFFTAPI cufftGetSizeMany(cufftHandle handle,
                                      int rank, int *n,
                                      int *inembed, int istride, int idist,
                                      int *onembed, int ostride, int odist,
                                      cufftType type, int batch,
                                      size_t *workArea);

cufftResult CUFFTAPI cufftGetSizeMany64(cufftHandle plan,
                                        int rank,
                                        long long int *n,
                                        long long int *inembed,
                                        long long int istride,
                                        long long int idist,
                                        long long int *onembed,
                                        long long int ostride,
                                        long long int odist,
                                        cufftType type,
                                        long long int batch,
                                        size_t *workSize);
cufftResult CUFFTAPI cufftSetAutoAllocation(cufftHandle plan, int autoAllocate);
cufftResult CUFFTAPI cufftGetSize(cufftHandle plan, size_t *workSize);
cufftResult CUFFTAPI cufftSetWorkArea(cufftHandle plan, void *workArea);
cufftResult CUFFTAPI cufftSetStream(cufftHandle plan,
                                    cudaStream_t stream);
cufftResult CUFFTAPI cufftGetVersion(int *version);
cufftResult CUFFTAPI cufftGetProperty(libraryPropertyType type, int *value);
cufftResult CUFFTAPI cufftDestroy(cufftHandle plan);
cufftResult CUFFTAPI cufftExecC2C(cufftHandle plan,
                                  cufftComplex *input,
                                  cufftComplex *output,
                                  int direction);
cufftResult CUFFTAPI cufftExecR2C(cufftHandle plan,
                                  cufftReal *input,
                                  cufftComplex *output);
cufftResult CUFFTAPI cufftExecC2R(cufftHandle plan,
                                  cufftComplex *input,
                                  cufftReal *output);
cufftResult CUFFTAPI cufftExecZ2Z(cufftHandle plan,
                                  cufftDoubleComplex *input,
                                  cufftDoubleComplex *output,
                                  int direction);
cufftResult CUFFTAPI cufftExecD2Z(cufftHandle plan,
                                  cufftDoubleReal *input,
                                  cufftDoubleComplex *output);
cufftResult CUFFTAPI cufftExecZ2D(cufftHandle plan,
                                  cufftDoubleComplex *input,
                                  cufftDoubleReal *output);

#if defined(__cplusplus)
static_assert(sizeof(cufftComplex) == 8, "cuFFT complex float ABI");
static_assert(alignof(cufftComplex) == 8, "cuFFT complex float alignment ABI");
static_assert(offsetof(cufftComplex, y) == 4, "cuFFT complex float ABI");
static_assert(sizeof(cufftDoubleComplex) == 16, "cuFFT complex double ABI");
static_assert(alignof(cufftDoubleComplex) == 16, "cuFFT complex double alignment ABI");
static_assert(offsetof(cufftDoubleComplex, y) == 8, "cuFFT complex double ABI");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(cufftComplex) == 8, "cuFFT complex float ABI");
_Static_assert(_Alignof(cufftComplex) == 8, "cuFFT complex float alignment ABI");
_Static_assert(offsetof(cufftComplex, y) == 4, "cuFFT complex float ABI");
_Static_assert(sizeof(cufftDoubleComplex) == 16, "cuFFT complex double ABI");
_Static_assert(_Alignof(cufftDoubleComplex) == 16, "cuFFT complex double alignment ABI");
_Static_assert(offsetof(cufftDoubleComplex, y) == 8, "cuFFT complex double ABI");
#endif

#ifdef __cplusplus
}
#endif

#endif
