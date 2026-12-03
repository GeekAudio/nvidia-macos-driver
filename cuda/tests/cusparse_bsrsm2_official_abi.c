#include <cuda_runtime_api.h>
#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *create_info_signature)(bsrsm2Info_t *);
typedef cusparseStatus_t (CUSPARSEAPI *destroy_info_signature)(bsrsm2Info_t);
typedef cusparseStatus_t (CUSPARSEAPI *zero_pivot_signature)(
    cusparseHandle_t, bsrsm2Info_t, int *);

#define DEFINE_BUFFER_SIGNATURE(NAME, TYPE) \
  typedef cusparseStatus_t (CUSPARSEAPI *NAME)( \
      cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, \
      cusparseOperation_t, int, int, int, const cusparseMatDescr_t, TYPE *, \
      const int *, const int *, int, bsrsm2Info_t, int *)

#define DEFINE_ANALYSIS_SIGNATURE(NAME, TYPE) \
  typedef cusparseStatus_t (CUSPARSEAPI *NAME)( \
      cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, \
      cusparseOperation_t, int, int, int, const cusparseMatDescr_t, \
      const TYPE *, const int *, const int *, int, bsrsm2Info_t, \
      cusparseSolvePolicy_t, void *)

#define DEFINE_SOLVE_SIGNATURE(NAME, TYPE) \
  typedef cusparseStatus_t (CUSPARSEAPI *NAME)( \
      cusparseHandle_t, cusparseDirection_t, cusparseOperation_t, \
      cusparseOperation_t, int, int, int, const TYPE *, \
      const cusparseMatDescr_t, const TYPE *, const int *, const int *, int, \
      bsrsm2Info_t, const TYPE *, int, TYPE *, int, cusparseSolvePolicy_t, \
      void *)

DEFINE_BUFFER_SIGNATURE(buffer_s_signature, float);
DEFINE_BUFFER_SIGNATURE(buffer_d_signature, double);
DEFINE_BUFFER_SIGNATURE(buffer_c_signature, cuComplex);
DEFINE_BUFFER_SIGNATURE(buffer_z_signature, cuDoubleComplex);
DEFINE_ANALYSIS_SIGNATURE(analysis_s_signature, float);
DEFINE_ANALYSIS_SIGNATURE(analysis_d_signature, double);
DEFINE_ANALYSIS_SIGNATURE(analysis_c_signature, cuComplex);
DEFINE_ANALYSIS_SIGNATURE(analysis_z_signature, cuDoubleComplex);
DEFINE_SOLVE_SIGNATURE(solve_s_signature, float);
DEFINE_SOLVE_SIGNATURE(solve_d_signature, double);
DEFINE_SOLVE_SIGNATURE(solve_c_signature, cuComplex);
DEFINE_SOLVE_SIGNATURE(solve_z_signature, cuDoubleComplex);

#undef DEFINE_BUFFER_SIGNATURE
#undef DEFINE_ANALYSIS_SIGNATURE
#undef DEFINE_SOLVE_SIGNATURE

_Static_assert(CUSPARSE_VER_MAJOR == 12 && CUSPARSE_VER_MINOR == 5 &&
               CUSPARSE_VER_PATCH == 10 && CUSPARSE_VER_BUILD == 65,
               "expected CUDA 12.9 Update 1 cuSPARSE 12.5.10.65 headers");
#ifndef NVK_CUSPARSE_BSRSM2_LOCAL_HEADERS
_Static_assert(CUDART_VERSION == 12090,
               "expected CUDA Toolkit 12.9 runtime headers");
#endif
_Static_assert(_Generic(&cusparseCreateBsrsm2Info,
                        create_info_signature: 1, default: 0),
               "BSRSM2 info creation official ABI");
_Static_assert(_Generic(&cusparseDestroyBsrsm2Info,
                        destroy_info_signature: 1, default: 0),
               "BSRSM2 info destruction official ABI");
_Static_assert(_Generic(&cusparseXbsrsm2_zeroPivot,
                        zero_pivot_signature: 1, default: 0),
               "BSRSM2 zero-pivot official ABI");
_Static_assert(_Generic(&cusparseSbsrsm2_bufferSize,
                        buffer_s_signature: 1, default: 0),
               "FP32 BSRSM2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseDbsrsm2_bufferSize,
                        buffer_d_signature: 1, default: 0),
               "FP64 BSRSM2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseCbsrsm2_bufferSize,
                        buffer_c_signature: 1, default: 0),
               "complex FP32 BSRSM2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseZbsrsm2_bufferSize,
                        buffer_z_signature: 1, default: 0),
               "complex FP64 BSRSM2 buffer-size official ABI");
_Static_assert(_Generic(&cusparseSbsrsm2_analysis,
                        analysis_s_signature: 1, default: 0),
               "FP32 BSRSM2 analysis official ABI");
_Static_assert(_Generic(&cusparseDbsrsm2_analysis,
                        analysis_d_signature: 1, default: 0),
               "FP64 BSRSM2 analysis official ABI");
_Static_assert(_Generic(&cusparseCbsrsm2_analysis,
                        analysis_c_signature: 1, default: 0),
               "complex FP32 BSRSM2 analysis official ABI");
_Static_assert(_Generic(&cusparseZbsrsm2_analysis,
                        analysis_z_signature: 1, default: 0),
               "complex FP64 BSRSM2 analysis official ABI");
_Static_assert(_Generic(&cusparseSbsrsm2_solve,
                        solve_s_signature: 1, default: 0),
               "FP32 BSRSM2 solve official ABI");
_Static_assert(_Generic(&cusparseDbsrsm2_solve,
                        solve_d_signature: 1, default: 0),
               "FP64 BSRSM2 solve official ABI");
_Static_assert(_Generic(&cusparseCbsrsm2_solve,
                        solve_c_signature: 1, default: 0),
               "complex FP32 BSRSM2 solve official ABI");
_Static_assert(_Generic(&cusparseZbsrsm2_solve,
                        solve_z_signature: 1, default: 0),
               "complex FP64 BSRSM2 solve official ABI");

int nvk_cusparse_bsrsm2_official_abi_fixture(void) { return 0; }
