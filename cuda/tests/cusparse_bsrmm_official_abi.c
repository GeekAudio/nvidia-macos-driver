#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *bsrmm_s_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t,
    cusparseOperation_t, int, int, int, int, const float *,
    const cusparseMatDescr_t, const float *, const int *, const int *, int,
    const float *, int, const float *, float *, int);
typedef cusparseStatus_t (CUSPARSEAPI *bsrmm_d_signature)(
    cusparseHandle_t, cusparseDirection_t, cusparseOperation_t,
    cusparseOperation_t, int, int, int, int, const double *,
    const cusparseMatDescr_t, const double *, const int *, const int *, int,
    const double *, int, const double *, double *, int);

_Static_assert(CUSPARSE_VER_MAJOR == 12 && CUSPARSE_VER_MINOR == 5 &&
               CUSPARSE_VER_PATCH == 10 && CUSPARSE_VER_BUILD == 65,
               "expected CUDA 12.9 Update 1 cuSPARSE 12.5.10.65 headers");
_Static_assert(CUDART_VERSION == 12090,
               "expected CUDA Toolkit 12.9 runtime headers");
_Static_assert(_Generic(&cusparseSbsrmm, bsrmm_s_signature: 1, default: 0),
               "FP32 BSRMM official ABI");
_Static_assert(_Generic(&cusparseDbsrmm, bsrmm_d_signature: 1, default: 0),
               "FP64 BSRMM official ABI");
