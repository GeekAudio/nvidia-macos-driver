#ifndef NVK_CUSPARSE_INTERNAL_H
#define NVK_CUSPARSE_INTERNAL_H

#include "include/cusparse.h"
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

bool nvk_cusparse_device_span(const void *data, uint64_t count, size_t width,
                             size_t *bytes);
bool nvk_cusparse_overlaps(const void *a, size_t a_bytes,
                          const void *b, size_t b_bytes);
bool nvk_cusparse_kernel_path(char path[PATH_MAX], const char *environment,
                              const char *fixture);
cusparseStatus_t nvk_cusparse_legacy_general_base(
    cusparseMatDescr_t descriptor, cusparseIndexBase_t *base);
cusparseStatus_t nvk_cusparse_sddmm_launch(cusparseHandle_t handle,
                                          void *parameters, uint64_t count);

#endif
