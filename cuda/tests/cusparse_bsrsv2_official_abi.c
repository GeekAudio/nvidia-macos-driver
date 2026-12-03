#include <cuda_runtime_api.h>
#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *create_info_signature)(bsrsv2Info_t *);
typedef cusparseStatus_t (CUSPARSEAPI *destroy_info_signature)(bsrsv2Info_t);
typedef cusparseStatus_t (CUSPARSEAPI *buffer_s_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, float *, const int *, const int *, int,
    bsrsv2Info_t, int *);
typedef cusparseStatus_t (CUSPARSEAPI *buffer_d_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, double *, const int *, const int *, int,
    bsrsv2Info_t, int *);
typedef cusparseStatus_t (CUSPARSEAPI *buffer_c_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, cuComplex *, const int *, const int *, int,
    bsrsv2Info_t, int *);
typedef cusparseStatus_t (CUSPARSEAPI *buffer_z_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, cuDoubleComplex *, const int *, const int *, int,
    bsrsv2Info_t, int *);
typedef cusparseStatus_t (CUSPARSEAPI *buffer_ext_c_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, cuComplex *, const int *, const int *, int,
    bsrsv2Info_t, size_t *);
typedef cusparseStatus_t (CUSPARSEAPI *buffer_ext_z_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, cuDoubleComplex *, const int *, const int *, int,
    bsrsv2Info_t, size_t *);
typedef cusparseStatus_t (CUSPARSEAPI *analysis_s_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, const float *, const int *, const int *, int,
    bsrsv2Info_t, cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *analysis_d_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, const double *, const int *, const int *, int,
    bsrsv2Info_t, cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *analysis_c_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, const cuComplex *, const int *, const int *, int,
    bsrsv2Info_t, cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *analysis_z_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cusparseMatDescr_t, const cuDoubleComplex *, const int *,
    const int *, int, bsrsv2Info_t, cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *solve_s_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const float *, const cusparseMatDescr_t, const float *, const int *,
    const int *, int, bsrsv2Info_t, const float *, float *,
    cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *solve_d_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const double *, const cusparseMatDescr_t, const double *, const int *,
    const int *, int, bsrsv2Info_t, const double *, double *,
    cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *solve_c_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cuComplex *, const cusparseMatDescr_t, const cuComplex *,
    const int *, const int *, int, bsrsv2Info_t, const cuComplex *,
    cuComplex *, cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *solve_z_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, int, int,
    const cuDoubleComplex *, const cusparseMatDescr_t,
    const cuDoubleComplex *, const int *, const int *, int, bsrsv2Info_t,
    const cuDoubleComplex *, cuDoubleComplex *, cusparseSolvePolicy_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *zero_pivot_signature)(
    cusparseHandle_t, bsrsv2Info_t, int *);

#ifdef NVK_BSRSV2_ASSERT_OFFICIAL_VERSION
_Static_assert(CUSPARSE_VER_MAJOR == 12 && CUSPARSE_VER_MINOR == 5 &&
               CUSPARSE_VER_PATCH == 10 && CUSPARSE_VER_BUILD == 65,
               "expected CUDA 12.9 Update 1 cuSPARSE 12.5.10.65 headers");
#endif
#ifndef NVK_CUSPARSE_BSRSV2_LOCAL_HEADERS
_Static_assert(CUDART_VERSION == 12090,
               "expected CUDA Toolkit 12.9 runtime headers");
#endif
_Static_assert(_Generic(&cusparseCreateBsrsv2Info,
                        create_info_signature: 1, default: 0),
               "BSRsv2 info creation official ABI");
_Static_assert(_Generic(&cusparseDestroyBsrsv2Info,
                        destroy_info_signature: 1, default: 0),
               "BSRsv2 info destruction official ABI");
_Static_assert(_Generic(&cusparseSbsrsv2_bufferSize,
                        buffer_s_signature: 1, default: 0),
               "FP32 BSRsv2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseDbsrsv2_bufferSize,
                        buffer_d_signature: 1, default: 0),
               "FP64 BSRsv2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseCbsrsv2_bufferSize,
                        buffer_c_signature: 1, default: 0),
               "complex FP32 BSRsv2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseZbsrsv2_bufferSize,
                        buffer_z_signature: 1, default: 0),
               "complex FP64 BSRsv2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseCbsrsv2_bufferSizeExt,
                        buffer_ext_c_signature: 1, default: 0),
               "complex FP32 BSRsv2 extended buffer-size official ABI");
_Static_assert(_Generic(&cusparseZbsrsv2_bufferSizeExt,
                        buffer_ext_z_signature: 1, default: 0),
               "complex FP64 BSRsv2 extended buffer-size official ABI");
_Static_assert(_Generic(&cusparseSbsrsv2_analysis,
                        analysis_s_signature: 1, default: 0),
               "FP32 BSRsv2 analysis official ABI");
_Static_assert(_Generic(&cusparseDbsrsv2_analysis,
                        analysis_d_signature: 1, default: 0),
               "FP64 BSRsv2 analysis official ABI");
_Static_assert(_Generic(&cusparseCbsrsv2_analysis,
                        analysis_c_signature: 1, default: 0),
               "complex FP32 BSRsv2 analysis official ABI");
_Static_assert(_Generic(&cusparseZbsrsv2_analysis,
                        analysis_z_signature: 1, default: 0),
               "complex FP64 BSRsv2 analysis official ABI");
_Static_assert(_Generic(&cusparseSbsrsv2_solve,
                        solve_s_signature: 1, default: 0),
               "FP32 BSRsv2 solve official ABI");
_Static_assert(_Generic(&cusparseDbsrsv2_solve,
                        solve_d_signature: 1, default: 0),
               "FP64 BSRsv2 solve official ABI");
_Static_assert(_Generic(&cusparseCbsrsv2_solve,
                        solve_c_signature: 1, default: 0),
               "complex FP32 BSRsv2 solve official ABI");
_Static_assert(_Generic(&cusparseZbsrsv2_solve,
                        solve_z_signature: 1, default: 0),
               "complex FP64 BSRsv2 solve official ABI");
_Static_assert(_Generic(&cusparseXbsrsv2_zeroPivot,
                        zero_pivot_signature: 1, default: 0),
               "BSRsv2 zero-pivot official ABI");
