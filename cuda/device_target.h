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

#endif
