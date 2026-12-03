#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *create_descr_fn)(cusparseMatDescr_t *);
typedef cusparseStatus_t (CUSPARSEAPI *destroy_descr_fn)(cusparseMatDescr_t);
typedef cusparseStatus_t (CUSPARSEAPI *set_type_fn)(cusparseMatDescr_t,
                                                     cusparseMatrixType_t);
typedef cusparseStatus_t (CUSPARSEAPI *set_fill_fn)(cusparseMatDescr_t,
                                                     cusparseFillMode_t);
typedef cusparseStatus_t (CUSPARSEAPI *set_diag_fn)(cusparseMatDescr_t,
                                                     cusparseDiagType_t);
typedef cusparseStatus_t (CUSPARSEAPI *set_base_fn)(cusparseMatDescr_t,
                                                     cusparseIndexBase_t);
typedef cusparseMatrixType_t (CUSPARSEAPI *get_type_fn)(const cusparseMatDescr_t);
typedef cusparseFillMode_t (CUSPARSEAPI *get_fill_fn)(const cusparseMatDescr_t);
typedef cusparseDiagType_t (CUSPARSEAPI *get_diag_fn)(const cusparseMatDescr_t);
typedef cusparseIndexBase_t (CUSPARSEAPI *get_base_fn)(const cusparseMatDescr_t);
typedef cusparseStatus_t (CUSPARSEAPI *identity_fn)(cusparseHandle_t, int, int *);
typedef cusparseStatus_t (CUSPARSEAPI *coo2csr_fn)(cusparseHandle_t, const int *, int,
                                                    int, int *, cusparseIndexBase_t);

static create_descr_fn const create_descr_api = cusparseCreateMatDescr;
static destroy_descr_fn const destroy_descr_api = cusparseDestroyMatDescr;
static set_type_fn const set_type_api = cusparseSetMatType;
static set_fill_fn const set_fill_api = cusparseSetMatFillMode;
static set_diag_fn const set_diag_api = cusparseSetMatDiagType;
static set_base_fn const set_base_api = cusparseSetMatIndexBase;
static get_type_fn const get_type_api = cusparseGetMatType;
static get_fill_fn const get_fill_api = cusparseGetMatFillMode;
static get_diag_fn const get_diag_api = cusparseGetMatDiagType;
static get_base_fn const get_base_api = cusparseGetMatIndexBase;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static identity_fn const identity_api = cusparseCreateIdentityPermutation;
#pragma clang diagnostic pop
static coo2csr_fn const coo2csr_api = cusparseXcoo2csr;

_Static_assert(sizeof(cusparseMatDescr_t) == sizeof(void *),
               "CUDA 12.9 matrix descriptor remains opaque");
_Static_assert(CUSPARSE_MATRIX_TYPE_GENERAL == 0 &&
               CUSPARSE_MATRIX_TYPE_TRIANGULAR == 3,
               "CUDA 12.9 matrix type ABI changed");
_Static_assert(CUSPARSE_FILL_MODE_LOWER == 0 && CUSPARSE_FILL_MODE_UPPER == 1 &&
               CUSPARSE_DIAG_TYPE_NON_UNIT == 0 && CUSPARSE_DIAG_TYPE_UNIT == 1 &&
               CUSPARSE_INDEX_BASE_ZERO == 0 && CUSPARSE_INDEX_BASE_ONE == 1,
               "CUDA 12.9 legacy descriptor enum ABI changed");

int main(void)
{
    return !(create_descr_api && destroy_descr_api && set_type_api && set_fill_api &&
             set_diag_api && set_base_api && get_type_api && get_fill_api && get_diag_api &&
             get_base_api && identity_api && coo2csr_api);
}
