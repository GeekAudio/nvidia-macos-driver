#include <cusparse.h>

#include <stdint.h>
#include <stdio.h>

static int check(cusparseStatus_t actual, cusparseStatus_t expected, const char *operation)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s: expected cuSPARSE status %d, got %d\n", operation,
            (int)expected, (int)actual);
    return 0;
}

int main(void)
{
    cusparseMatDescr_t descr = NULL;
    if (!check(cusparseCreateMatDescr(&descr), CUSPARSE_STATUS_SUCCESS, "create") || !descr)
        return 1;
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_GENERAL ||
        cusparseGetMatFillMode(descr) != CUSPARSE_FILL_MODE_LOWER ||
        cusparseGetMatDiagType(descr) != CUSPARSE_DIAG_TYPE_NON_UNIT ||
        cusparseGetMatIndexBase(descr) != CUSPARSE_INDEX_BASE_ZERO) {
        fprintf(stderr, "descriptor defaults do not match the CUDA legacy API\n");
        return 1;
    }
    if (!check(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_HERMITIAN),
               CUSPARSE_STATUS_SUCCESS, "set type") ||
        !check(cusparseSetMatFillMode(descr, CUSPARSE_FILL_MODE_UPPER),
               CUSPARSE_STATUS_SUCCESS, "set fill mode") ||
        !check(cusparseSetMatDiagType(descr, CUSPARSE_DIAG_TYPE_UNIT),
               CUSPARSE_STATUS_SUCCESS, "set diagonal type") ||
        !check(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ONE),
               CUSPARSE_STATUS_SUCCESS, "set index base"))
        return 1;
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_HERMITIAN ||
        cusparseGetMatFillMode(descr) != CUSPARSE_FILL_MODE_UPPER ||
        cusparseGetMatDiagType(descr) != CUSPARSE_DIAG_TYPE_UNIT ||
        cusparseGetMatIndexBase(descr) != CUSPARSE_INDEX_BASE_ONE) {
        fprintf(stderr, "descriptor getters did not return the values set\n");
        return 1;
    }

    if (!check(cusparseSetMatType(descr, (cusparseMatrixType_t)99),
               CUSPARSE_STATUS_INVALID_VALUE, "reject invalid matrix type") ||
        !check(cusparseSetMatFillMode(descr, (cusparseFillMode_t)99),
               CUSPARSE_STATUS_INVALID_VALUE, "reject invalid fill mode") ||
        !check(cusparseSetMatDiagType(descr, (cusparseDiagType_t)99),
               CUSPARSE_STATUS_INVALID_VALUE, "reject invalid diagonal type") ||
        !check(cusparseSetMatIndexBase(descr, (cusparseIndexBase_t)99),
               CUSPARSE_STATUS_INVALID_VALUE, "reject invalid index base") ||
        !check(cusparseCreateMatDescr(NULL), CUSPARSE_STATUS_INVALID_VALUE,
               "reject null create output") ||
        !check(cusparseSetMatType(NULL, CUSPARSE_MATRIX_TYPE_GENERAL),
               CUSPARSE_STATUS_INVALID_VALUE, "reject null descriptor"))
        return 1;

    cusparseMatDescr_t foreign = (cusparseMatDescr_t)(uintptr_t)1;
    if (!check(cusparseSetMatType(foreign, CUSPARSE_MATRIX_TYPE_GENERAL),
               CUSPARSE_STATUS_INVALID_VALUE, "reject foreign descriptor"))
        return 1;
    if (!check(cusparseDestroyMatDescr(descr), CUSPARSE_STATUS_SUCCESS, "destroy") ||
        !check(cusparseDestroyMatDescr(descr), CUSPARSE_STATUS_INVALID_VALUE,
               "reject double destroy"))
        return 1;
    return 0;
}
