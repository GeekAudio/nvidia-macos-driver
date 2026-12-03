#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *sddmm_buffer_signature)(
    cusparseHandle_t, cusparseOperation_t, cusparseOperation_t, const void *,
    cusparseConstDnMatDescr_t, cusparseConstDnMatDescr_t, const void *,
    cusparseSpMatDescr_t, cudaDataType, cusparseSDDMMAlg_t, size_t *);
typedef cusparseStatus_t (CUSPARSEAPI *sddmm_preprocess_signature)(
    cusparseHandle_t, cusparseOperation_t, cusparseOperation_t, const void *,
    cusparseConstDnMatDescr_t, cusparseConstDnMatDescr_t, const void *,
    cusparseSpMatDescr_t, cudaDataType, cusparseSDDMMAlg_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *sddmm_signature)(
    cusparseHandle_t, cusparseOperation_t, cusparseOperation_t, const void *,
    cusparseConstDnMatDescr_t, cusparseConstDnMatDescr_t, const void *,
    cusparseSpMatDescr_t, cudaDataType, cusparseSDDMMAlg_t, void *);

_Static_assert(CUSPARSE_SDDMM_ALG_DEFAULT == 0, "SDDMM default algorithm ABI");
_Static_assert(_Generic(&cusparseSDDMM_bufferSize,
                        sddmm_buffer_signature: 1, default: 0),
               "SDDMM bufferSize official ABI");
_Static_assert(_Generic(&cusparseSDDMM_preprocess,
                        sddmm_preprocess_signature: 1, default: 0),
               "SDDMM preprocess official ABI");
_Static_assert(_Generic(&cusparseSDDMM, sddmm_signature: 1, default: 0),
               "SDDMM execute official ABI");
