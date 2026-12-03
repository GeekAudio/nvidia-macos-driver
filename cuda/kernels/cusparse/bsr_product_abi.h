#ifndef NVK_CUSPARSE_BSR_PRODUCT_ABI_H
#define NVK_CUSPARSE_BSR_PRODUCT_ABI_H

#include <stdint.h>

enum {
    NVK_BSR_COLUMN_BLOCKS = 1,
    NVK_BSR_TRANSPOSE_DENSE = 2,
    NVK_BSR_PRODUCT_THREADS = 128
};

typedef struct {
    uint64_t low;
    uint64_t high;
} NvkBsrScalar;

typedef struct {
    uint64_t row_offsets, column_indices, blocks, input, output;
    uint64_t alpha_device, beta_device;
    NvkBsrScalar alpha, beta;
    uint32_t block_rows, block_columns, block_size, block_nnz;
    uint32_t index_base, output_columns, ld_input, ld_output;
    uint32_t flags;
} NvkBsrProduct;

#if defined(__cplusplus)
static_assert(sizeof(NvkBsrProduct) == 128, "BSR product argument layout");
#else
_Static_assert(sizeof(NvkBsrProduct) == 128, "BSR product argument layout");
#endif

#endif
