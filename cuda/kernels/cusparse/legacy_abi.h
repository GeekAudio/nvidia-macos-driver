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

typedef struct {
    int32_t rows;
    int32_t nnz_a;
    int32_t nnz_b;
    int32_t base_a;
    int32_t base_b;
    const int *row_a;
    const int *col_a;
    const int *row_b;
    const int *col_b;
    int *row_counts;
} nvk_cusparse_geam2_count_params;

typedef struct {
    int32_t rows;
    int32_t base_c;
    const int *row_counts;
    int *row_c;
    int *nnz_device;
} nvk_cusparse_geam2_scan_params;

typedef struct {
    int32_t rows;
    int32_t base_a;
    int32_t base_b;
    int32_t base_c;
    int32_t scalars_on_device;
    int32_t nnz_a;
    int32_t nnz_b;
    int32_t output_capacity;
    const int *row_a;
    const int *col_a;
    const int *row_b;
    const int *col_b;
    int *row_c;
    int *col_c;
    const void *values_a;
    const void *values_b;
    void *values_c;
    const void *alpha_device;
    const void *beta_device;
    double alpha_real;
    double alpha_imag;
    double beta_real;
    double beta_imag;
} nvk_cusparse_geam2_numeric_params;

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
static_assert(sizeof(nvk_cusparse_geam2_count_params) == 64,
              "CSRGEAM2 count kernel parameter ABI must remain 64 bytes");
static_assert(offsetof(nvk_cusparse_geam2_count_params, row_a) == 24,
              "CSRGEAM2 first row pointer ABI offset changed");
static_assert(offsetof(nvk_cusparse_geam2_count_params, row_counts) == 56,
              "CSRGEAM2 row-count pointer ABI offset changed");
static_assert(sizeof(nvk_cusparse_geam2_scan_params) == 32,
              "CSRGEAM2 scan kernel parameter ABI must remain 32 bytes");
static_assert(offsetof(nvk_cusparse_geam2_scan_params, nnz_device) == 24,
              "CSRGEAM2 total pointer ABI offset changed");
static_assert(sizeof(nvk_cusparse_geam2_numeric_params) == 152,
              "CSRGEAM2 numeric kernel parameter ABI must remain 152 bytes");
static_assert(offsetof(nvk_cusparse_geam2_numeric_params, row_a) == 32,
              "CSRGEAM2 numeric row pointer ABI offset changed");
static_assert(offsetof(nvk_cusparse_geam2_numeric_params, values_a) == 80,
              "CSRGEAM2 numeric value pointer ABI offset changed");
static_assert(offsetof(nvk_cusparse_geam2_numeric_params, alpha_device) == 104,
              "CSRGEAM2 device alpha pointer ABI offset changed");
static_assert(offsetof(nvk_cusparse_geam2_numeric_params, alpha_real) == 120,
              "CSRGEAM2 host scalar ABI offset changed");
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
_Static_assert(sizeof(nvk_cusparse_geam2_count_params) == 64,
               "CSRGEAM2 count kernel parameter ABI must remain 64 bytes");
_Static_assert(offsetof(nvk_cusparse_geam2_count_params, row_a) == 24,
               "CSRGEAM2 first row pointer ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_geam2_count_params, row_counts) == 56,
               "CSRGEAM2 row-count pointer ABI offset changed");
_Static_assert(sizeof(nvk_cusparse_geam2_scan_params) == 32,
               "CSRGEAM2 scan kernel parameter ABI must remain 32 bytes");
_Static_assert(offsetof(nvk_cusparse_geam2_scan_params, nnz_device) == 24,
               "CSRGEAM2 total pointer ABI offset changed");
_Static_assert(sizeof(nvk_cusparse_geam2_numeric_params) == 152,
               "CSRGEAM2 numeric kernel parameter ABI must remain 152 bytes");
_Static_assert(offsetof(nvk_cusparse_geam2_numeric_params, row_a) == 32,
               "CSRGEAM2 numeric row pointer ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_geam2_numeric_params, values_a) == 80,
               "CSRGEAM2 numeric value pointer ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_geam2_numeric_params, alpha_device) == 104,
               "CSRGEAM2 device alpha pointer ABI offset changed");
_Static_assert(offsetof(nvk_cusparse_geam2_numeric_params, alpha_real) == 120,
               "CSRGEAM2 host scalar ABI offset changed");
#endif

#endif
