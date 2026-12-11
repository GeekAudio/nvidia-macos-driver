#ifndef NVK_CUDA_DEVICE_TARGET_H
#define NVK_CUDA_DEVICE_TARGET_H

#include <stdint.h>

/* NVIDIA publishes distinct PCI IDs for the supported board variants. */
static inline unsigned nvk_cuda_device_sm(uint32_t vendor, uint32_t device)
{
    if (vendor != 0x10de)
        return 0;
    switch (device) {
    case 0x2206: return 86; /* GeForce RTX 3080 10 GB (GA102) */
    case 0x2803:
    case 0x2805: return 89; /* GeForce RTX 4060 Ti (AD106) */
    case 0x2c02: return 120; /* GeForce RTX 5080 (GB203) */
    case 0x2f06: return 120; /* GeForce RTX 5060 (GB206) */
    default: return 0;
    }
}

/* GA102 and AD106 allow at most 99 KiB per block after opt-in.
 * The active NVK implementation can expose a lower workgroup limit. */
static inline uint32_t nvk_cuda_device_optin_shared_limit(
    unsigned sm, uint32_t backend_limit)
{
    if (sm != 86 && sm != 89)
        return 0;
    const uint32_t architectural_limit = 99u * 1024u;
    return backend_limit < architectural_limit ? backend_limit : architectural_limit;
}

/* The supported NVIDIA architectures allocate 100 KiB of shared memory
 * to each SM. Unknown identities retain the backend's workgroup limit. */
static inline uint32_t nvk_cuda_device_shared_memory_per_sm(
    unsigned sm, uint32_t backend_limit)
{
    switch (sm) {
    case 86:
    case 89:
    case 120:
        return 100u * 1024u;
    default:
        return backend_limit;
    }
}

#endif
