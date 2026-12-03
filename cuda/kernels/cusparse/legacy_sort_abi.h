#ifndef NVK_CUSPARSE_LEGACY_SORT_ABI_H
#define NVK_CUSPARSE_LEGACY_SORT_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const int *input_rows;
    const int *input_cols;
    const int *input_permutation;
    int *output_rows;
    int *output_cols;
    int *output_permutation;
    int32_t nnz;
    int32_t run_width;
    int32_t by_column;
    int32_t has_permutation;
} nvk_cusparse_coosort_pass_params;

#if defined(__cplusplus)
static_assert(offsetof(nvk_cusparse_coosort_pass_params, nnz) == 48,
              "COO sort nnz ABI offset changed");
static_assert(offsetof(nvk_cusparse_coosort_pass_params, run_width) == 52,
              "COO sort run-width ABI offset changed");
static_assert(offsetof(nvk_cusparse_coosort_pass_params, by_column) == 56,
              "COO sort order ABI offset changed");
static_assert(offsetof(nvk_cusparse_coosort_pass_params, has_permutation) == 60,
              "COO sort permutation flag ABI offset changed");
static_assert(sizeof(nvk_cusparse_coosort_pass_params) == 64,
              "COO sort kernel parameter ABI must remain 64 bytes");
#else
_Static_assert(offsetof(nvk_cusparse_coosort_pass_params, nnz) == 48,
               "COO sort nnz ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_coosort_pass_params, run_width) == 52,
               "COO sort run-width ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_coosort_pass_params, by_column) == 56,
               "COO sort order ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_coosort_pass_params, has_permutation) == 60,
               "COO sort permutation flag ABI offset changed");
_Static_assert(sizeof(nvk_cusparse_coosort_pass_params) == 64,
               "COO sort kernel parameter ABI must remain 64 bytes");
#endif

typedef struct {
    const int *row_offsets;
    const int *input_columns;
    const int *input_permutation;
    int *output_columns;
    int *output_permutation;
    int32_t rows;
    int32_t nnz;
    int32_t run_width;
    int32_t index_base;
    int32_t has_permutation;
} nvk_cusparse_csrsort_pass_params;

#if defined(__cplusplus)
static_assert(offsetof(nvk_cusparse_csrsort_pass_params, rows) == 40,
              "CSR sort row-count ABI offset changed");
static_assert(offsetof(nvk_cusparse_csrsort_pass_params, nnz) == 44,
              "CSR sort nnz ABI offset changed");
static_assert(offsetof(nvk_cusparse_csrsort_pass_params, run_width) == 48,
              "CSR sort run-width ABI offset changed");
static_assert(offsetof(nvk_cusparse_csrsort_pass_params, index_base) == 52,
              "CSR sort index-base ABI offset changed");
static_assert(offsetof(nvk_cusparse_csrsort_pass_params, has_permutation) == 56,
              "CSR sort permutation flag ABI offset changed");
static_assert(sizeof(nvk_cusparse_csrsort_pass_params) == 64,
              "CSR sort kernel parameter ABI must remain 64 bytes");
#else
_Static_assert(offsetof(nvk_cusparse_csrsort_pass_params, rows) == 40,
               "CSR sort row-count ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_csrsort_pass_params, nnz) == 44,
               "CSR sort nnz ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_csrsort_pass_params, run_width) == 48,
               "CSR sort run-width ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_csrsort_pass_params, index_base) == 52,
               "CSR sort index-base ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_csrsort_pass_params, has_permutation) == 56,
               "CSR sort permutation flag ABI offset changed");
_Static_assert(sizeof(nvk_cusparse_csrsort_pass_params) == 64,
               "CSR sort kernel parameter ABI must remain 64 bytes");
#endif

#endif
