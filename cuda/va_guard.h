#ifndef NVK_CUDA_VA_GUARD_H
#define NVK_CUDA_VA_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct nvkCudaVaGuard {
    uint64_t base;
    uint64_t size;
    bool active;
} nvkCudaVaGuard;

/* Parse `base:size` values such as `0x200000000:0x1000000000`. */
int nvkCudaVaGuardParseRange(const char *text, uint64_t *base,
                             uint64_t *size, char *error,
                             size_t error_capacity);

/* Reserve a fixed CPU VM range without replacing mappings and leave it
 * inaccessible at both the current and maximum protection levels. */
int nvkCudaVaGuardReserve(nvkCudaVaGuard *guard, uint64_t base,
                          uint64_t size, char *error,
                          size_t error_capacity);
int nvkCudaVaGuardRelease(nvkCudaVaGuard *guard, char *error,
                          size_t error_capacity);

/* True only when the complete nonempty address interval is inside a live
 * reservation. Callers must separately handle an inactive optional guard. */
bool nvkCudaVaGuardContains(const nvkCudaVaGuard *guard,
                            uint64_t address, uint64_t size);

#endif
