#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *spsm_create_signature)(cusparseSpSMDescr_t *);
typedef cusparseStatus_t (CUSPARSEAPI *spsm_destroy_signature)(cusparseSpSMDescr_t);
typedef cusparseStatus_t (CUSPARSEAPI *spsm_buffer_signature)(
    cusparseHandle_t, cusparseOperation_t, cusparseOperation_t, const void *,
    cusparseConstSpMatDescr_t, cusparseConstDnMatDescr_t, cusparseDnMatDescr_t,
    cudaDataType, cusparseSpSMAlg_t, cusparseSpSMDescr_t, size_t *);
typedef cusparseStatus_t (CUSPARSEAPI *spsm_analysis_signature)(
    cusparseHandle_t, cusparseOperation_t, cusparseOperation_t, const void *,
    cusparseConstSpMatDescr_t, cusparseConstDnMatDescr_t, cusparseDnMatDescr_t,
    cudaDataType, cusparseSpSMAlg_t, cusparseSpSMDescr_t, void *);
typedef cusparseStatus_t (CUSPARSEAPI *spsm_solve_signature)(
    cusparseHandle_t, cusparseOperation_t, cusparseOperation_t, const void *,
    cusparseConstSpMatDescr_t, cusparseConstDnMatDescr_t, cusparseDnMatDescr_t,
    cudaDataType, cusparseSpSMAlg_t, cusparseSpSMDescr_t);

_Static_assert(CUSPARSE_SPSM_ALG_DEFAULT == 0, "SpSM default algorithm ABI");
_Static_assert(_Generic(&cusparseSpSM_createDescr,
                        spsm_create_signature: 1, default: 0),
               "SpSM create official ABI");
_Static_assert(_Generic(&cusparseSpSM_destroyDescr,
                        spsm_destroy_signature: 1, default: 0),
               "SpSM destroy official ABI");
_Static_assert(_Generic(&cusparseSpSM_bufferSize,
                        spsm_buffer_signature: 1, default: 0),
               "SpSM bufferSize official ABI");
_Static_assert(_Generic(&cusparseSpSM_analysis,
                        spsm_analysis_signature: 1, default: 0),
               "SpSM analysis official ABI");
_Static_assert(_Generic(&cusparseSpSM_solve,
                        spsm_solve_signature: 1, default: 0),
               "SpSM solve official ABI");
