#ifndef NVK_CUSPARSE_LEGACY_ABI_H
#define NVK_CUSPARSE_LEGACY_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t length;
    int *permutation;
} nvk_cusparse_identity_params;

typedef struct {
    const int *coo_row_indices;
    int32_t nnz;
    int32_t rows;
    int *csr_row_offsets;
    int32_t index_base;
} nvk_cusparse_xcoo2csr_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_identity_params) == 16,
              "identity kernel parameter ABI must remain 16 bytes");
static_assert(offsetof(nvk_cusparse_identity_params, permutation) == 8,
              "identity output pointer ABI offset changed");
static_assert(offsetof(nvk_cusparse_xcoo2csr_params, nnz) == 8,
              "COO-to-CSR nnz ABI offset changed");
static_assert(offsetof(nvk_cusparse_xcoo2csr_params, rows) == 12,
              "COO-to-CSR row-count ABI offset changed");
static_assert(offsetof(nvk_cusparse_xcoo2csr_params, csr_row_offsets) == 16,
              "COO-to-CSR output pointer ABI offset changed");
static_assert(offsetof(nvk_cusparse_xcoo2csr_params, index_base) == 24,
              "COO-to-CSR index-base ABI offset changed");
static_assert(sizeof(nvk_cusparse_xcoo2csr_params) == 32,
              "COO-to-CSR kernel parameter ABI must remain 32 bytes");
#else
_Static_assert(sizeof(nvk_cusparse_identity_params) == 16,
               "identity kernel parameter ABI must remain 16 bytes");
_Static_assert(offsetof(nvk_cusparse_identity_params, permutation) == 8,
               "identity output pointer ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_xcoo2csr_params, nnz) == 8,
               "COO-to-CSR nnz ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_xcoo2csr_params, rows) == 12,
               "COO-to-CSR row-count ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_xcoo2csr_params, csr_row_offsets) == 16,
               "COO-to-CSR output pointer ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_xcoo2csr_params, index_base) == 24,
               "COO-to-CSR index-base ABI offset changed");
_Static_assert(sizeof(nvk_cusparse_xcoo2csr_params) == 32,
               "COO-to-CSR kernel parameter ABI must remain 32 bytes");
#endif

#endif
