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

#endif
