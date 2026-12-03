#include <cusparse.h>

typedef cusparseStatus_t (*SBufferFn)(cusparseHandle_t, int, int,
    const float *, const cusparseMatDescr_t, int, const float *, const int *,
    const int *, const float *, const cusparseMatDescr_t, int, const float *,
    const int *, const int *, const cusparseMatDescr_t, const float *,
    const int *, const int *, size_t *);
typedef cusparseStatus_t (*DBufferFn)(cusparseHandle_t, int, int,
    const double *, const cusparseMatDescr_t, int, const double *, const int *,
    const int *, const double *, const cusparseMatDescr_t, int, const double *,
    const int *, const int *, const cusparseMatDescr_t, const double *,
    const int *, const int *, size_t *);
typedef cusparseStatus_t (*CBufferFn)(cusparseHandle_t, int, int,
    const cuComplex *, const cusparseMatDescr_t, int, const cuComplex *,
    const int *, const int *, const cuComplex *, const cusparseMatDescr_t, int,
    const cuComplex *, const int *, const int *, const cusparseMatDescr_t,
    const cuComplex *, const int *, const int *, size_t *);
typedef cusparseStatus_t (*ZBufferFn)(cusparseHandle_t, int, int,
    const cuDoubleComplex *, const cusparseMatDescr_t, int,
    const cuDoubleComplex *, const int *, const int *, const cuDoubleComplex *,
    const cusparseMatDescr_t, int, const cuDoubleComplex *, const int *,
    const int *, const cusparseMatDescr_t, const cuDoubleComplex *,
    const int *, const int *, size_t *);
typedef cusparseStatus_t (*NnzFn)(cusparseHandle_t, int, int,
    const cusparseMatDescr_t, int, const int *, const int *,
    const cusparseMatDescr_t, int, const int *, const int *,
    const cusparseMatDescr_t, int *, int *, void *);
typedef cusparseStatus_t (*SNumericFn)(cusparseHandle_t, int, int,
    const float *, const cusparseMatDescr_t, int, const float *, const int *,
    const int *, const float *, const cusparseMatDescr_t, int, const float *,
    const int *, const int *, const cusparseMatDescr_t, float *, int *, int *,
    void *);
typedef cusparseStatus_t (*DNumericFn)(cusparseHandle_t, int, int,
    const double *, const cusparseMatDescr_t, int, const double *, const int *,
    const int *, const double *, const cusparseMatDescr_t, int, const double *,
    const int *, const int *, const cusparseMatDescr_t, double *, int *, int *,
    void *);
typedef cusparseStatus_t (*CNumericFn)(cusparseHandle_t, int, int,
    const cuComplex *, const cusparseMatDescr_t, int, const cuComplex *,
    const int *, const int *, const cuComplex *, const cusparseMatDescr_t, int,
    const cuComplex *, const int *, const int *, const cusparseMatDescr_t,
    cuComplex *, int *, int *, void *);
typedef cusparseStatus_t (*ZNumericFn)(cusparseHandle_t, int, int,
    const cuDoubleComplex *, const cusparseMatDescr_t, int,
    const cuDoubleComplex *, const int *, const int *, const cuDoubleComplex *,
    const cusparseMatDescr_t, int, const cuDoubleComplex *, const int *,
    const int *, const cusparseMatDescr_t, cuDoubleComplex *, int *, int *,
    void *);

_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseScsrgeam2_bufferSizeExt),
                                            SBufferFn), "S bufferSizeExt ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseDcsrgeam2_bufferSizeExt),
                                            DBufferFn), "D bufferSizeExt ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseCcsrgeam2_bufferSizeExt),
                                            CBufferFn), "C bufferSizeExt ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseZcsrgeam2_bufferSizeExt),
                                            ZBufferFn), "Z bufferSizeExt ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseXcsrgeam2Nnz),
                                            NnzFn), "X Nnz ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseScsrgeam2),
                                            SNumericFn), "S numeric ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseDcsrgeam2),
                                            DNumericFn), "D numeric ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseCcsrgeam2),
                                            CNumericFn), "C numeric ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cusparseZcsrgeam2),
                                            ZNumericFn), "Z numeric ABI");

int main(void) { return 0; }
