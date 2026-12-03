#include <cusparse.h>

_Static_assert(CUSPARSE_VER_MAJOR == 12 && CUSPARSE_VER_MINOR == 5 &&
               CUSPARSE_VER_PATCH == 10 && CUSPARSE_VER_BUILD == 65,
               "CUDA Toolkit 12.9.1 cuSPARSE component 12.5.10.65");

typedef cusparseStatus_t (CUSPARSEAPI *buffer_size_fn)(cusparseHandle_t, int, int,
    int, const int *, const int *, size_t *);
typedef cusparseStatus_t (CUSPARSEAPI *sort_fn)(cusparseHandle_t, int, int, int,
    const cusparseMatDescr_t, const int *, int *, int *, void *);
typedef cusparseIndexBase_t (CUSPARSEAPI *get_index_base_fn)(
    const cusparseMatDescr_t);

static buffer_size_fn const buffer_size_api = cusparseXcsrsort_bufferSizeExt;
static sort_fn const sort_api = cusparseXcsrsort;
static get_index_base_fn const get_index_base_api = cusparseGetMatIndexBase;

int main(void)
{
    return !(buffer_size_api && sort_api && get_index_base_api);
}
