#include <cusparse.h>

typedef cusparseStatus_t (CUSPARSEAPI *buffer_size_fn)(cusparseHandle_t, int, int,
    int, const int *, const int *, size_t *);
typedef cusparseStatus_t (CUSPARSEAPI *sort_fn)(cusparseHandle_t, int, int, int,
    int *, int *, int *, void *);

static buffer_size_fn const buffer_size_api = cusparseXcoosort_bufferSizeExt;
static sort_fn const sort_by_row_api = cusparseXcoosortByRow;
static sort_fn const sort_by_column_api = cusparseXcoosortByColumn;

int main(void)
{
    return !(buffer_size_api && sort_by_row_api && sort_by_column_api);
}
