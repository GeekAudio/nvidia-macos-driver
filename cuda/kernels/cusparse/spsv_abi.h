#ifndef NVK_CUSPARSE_SPSV_ABI_H
#define NVK_CUSPARSE_SPSV_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cusparse_spsv_host_params {
    uint64_t row_offsets;
    uint64_t column_indices;
    uint64_t values;
    uint64_t x;
    uint64_t y;
    double alpha;
    uint64_t rows;
    uint64_t nonzeros;
    uint32_t offsets_64;
    uint32_t indices_64;
    uint32_t index_base;
    uint32_t use_fp64;
    uint32_t fill_mode;
    uint32_t diagonal_type;
    uint32_t transpose;
} nvk_cusparse_spsv_host_params;

typedef struct nvk_cusparse_spsv_device_params {
    uint64_t row_offsets;
    uint64_t column_indices;
    uint64_t values;
    uint64_t x;
    uint64_t y;
    uint64_t alpha;
    uint64_t rows;
    uint64_t nonzeros;
    uint32_t offsets_64;
    uint32_t indices_64;
    uint32_t index_base;
    uint32_t use_fp64;
    uint32_t fill_mode;
    uint32_t diagonal_type;
    uint32_t transpose;
} nvk_cusparse_spsv_device_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_spsv_host_params) == 96,
              "cuSPARSE SpSV host parameter ABI");
static_assert(sizeof(nvk_cusparse_spsv_device_params) == 96,
              "cuSPARSE SpSV device parameter ABI");
#else
_Static_assert(sizeof(nvk_cusparse_spsv_host_params) == 96,
               "cuSPARSE SpSV host parameter ABI");
_Static_assert(sizeof(nvk_cusparse_spsv_device_params) == 96,
               "cuSPARSE SpSV device parameter ABI");
#endif

#endif
