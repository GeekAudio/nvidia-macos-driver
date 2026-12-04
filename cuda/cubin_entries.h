#ifndef NVK_CUDA_CUBIN_ENTRIES_H
#define NVK_CUDA_CUBIN_ENTRIES_H

#include "cuda_subset.h"

#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Return the names of defined CUDA kernel entry symbols in an sm_86 cubin.
 * This is CPU-only metadata parsing: it does not import a module or contact a
 * device. On success, the caller owns each string and the array and must free
 * every names[i] followed by names. On failure, any non-null output is reset
 * to NULL / 0, and no allocation is retained by the caller.
 */
CUresult nvk_cuda_cubin_kernel_names(const uint8_t *bytes,
                                     size_t size,
                                     char ***names,
                                     unsigned int *count);

/* A checked library image can prove absence even when the renderer has no
 * queryable global storage for that module. */
bool nvk_cuda_cubin_has_data_symbol(const uint8_t *bytes, size_t size, const char *name);

/* Return an owned NVK-specific view only when debug relocations must be
 * skipped during import. The caller keeps the original cubin unchanged. */
CUresult nvk_cuda_cubin_nvk_import_view(const uint8_t *bytes, size_t size,
                                        uint8_t **view);

#ifdef __cplusplus
}
#endif

#endif
