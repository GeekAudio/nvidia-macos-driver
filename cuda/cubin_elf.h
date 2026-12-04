#ifndef NVK_CUDA_CUBIN_ELF_H
#define NVK_CUDA_CUBIN_ELF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Public NVPTX ELF e_flags values (LLVM ELF.h): EF_CUDA_SM86 is 0x56 and
 * EF_CUDA_VIRTUAL_SM occupies bits 16-23. ELF ABI 7 stores the physical-SM
 * code in the low byte; ELF ABI 8 stores it in bits 8-15. Those physical
 * fields are distinct from the virtual-SM byte for both formats. */
/* The SDK build's target is also the Runtime's pre-initialization default. */
#ifndef NVK_CUDA_BUNDLED_SM
#define NVK_CUDA_BUNDLED_SM 86
#endif
#define NVK_CUDA_STRINGIFY_IMPL(value) #value
#define NVK_CUDA_STRINGIFY(value) NVK_CUDA_STRINGIFY_IMPL(value)
#define NVK_CUDA_BUNDLED_SM_STRING NVK_CUDA_STRINGIFY(NVK_CUDA_BUNDLED_SM)

#define NVK_EF_CUDA_SM_MASK UINT32_C(0x000000ff)
#define NVK_EF_CUDA_SM86 UINT32_C(0x00000056)
#define NVK_EF_CUDA_SM_V2_MASK UINT32_C(0x0000ff00)
#define NVK_EF_CUDA_VIRTUAL_SM_MASK UINT32_C(0x00ff0000)

#define NVK_CUDA_ELF_ABI_VERSION_V1 7u
#define NVK_CUDA_ELF_ABI_VERSION_V2 8u

static inline uint16_t
nvk_cubin_read_u16_le(const uint8_t *bytes)
{
    return (uint16_t)bytes[0] | (uint16_t)((uint16_t)bytes[1] << 8);
}

static inline uint32_t
nvk_cubin_read_u32_le(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] |
           ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) |
           ((uint32_t)bytes[3] << 24);
}

/* The physical target is independent of the virtual SM in e_flags. */
static inline unsigned
nvk_cubin_elf_physical_sm(const void *image_pointer, size_t image_size)
{
    const uint8_t *image = (const uint8_t *)image_pointer;
    if (!image || image_size < 64 ||
        memcmp(image, "\x7f" "ELF", 4) != 0 ||
        image[4] != 2 || image[5] != 1 || image[6] != 1 ||
        nvk_cubin_read_u16_le(image + 0x10) != 2 ||
        nvk_cubin_read_u16_le(image + 0x12) != 190)
        return 0;

    const uint32_t e_flags = nvk_cubin_read_u32_le(image + 0x30);
    switch (image[8]) { /* EI_ABIVERSION */
    case NVK_CUDA_ELF_ABI_VERSION_V1:
        return e_flags & NVK_EF_CUDA_SM_MASK;
    case NVK_CUDA_ELF_ABI_VERSION_V2:
        return (e_flags & NVK_EF_CUDA_SM_V2_MASK) >> 8;
    default:
        return 0;
    }
}

static inline bool nvk_cubin_elf_is_sm86(const void *image, size_t size)
{
    return nvk_cubin_elf_physical_sm(image, size) == NVK_EF_CUDA_SM86;
}

static inline bool nvk_cuda_supports_native_sm(unsigned sm)
{
    return sm == 86 || sm == 89 || sm == 120;
}

static inline bool nvk_cubin_elf_has_native_target(const void *image, size_t size)
{
    return nvk_cuda_supports_native_sm(nvk_cubin_elf_physical_sm(image, size));
}

#endif
