#include "../cubin_elf.h"

#include <stdio.h>
#include <string.h>

static void make_cubin_header(uint8_t image[64], uint8_t abi_version,
                              uint32_t flags)
{
    memset(image, 0, 64);
    image[0] = 0x7f;
    image[1] = 'E';
    image[2] = 'L';
    image[3] = 'F';
    image[4] = 2; /* ELFCLASS64 */
    image[5] = 1; /* ELFDATA2LSB */
    image[6] = 1; /* EV_CURRENT */
    image[8] = abi_version; /* EI_ABIVERSION */
    image[0x10] = 2; /* ET_EXEC */
    image[0x12] = 190; /* EM_CUDA */
    image[0x30] = (uint8_t)flags;
    image[0x31] = (uint8_t)(flags >> 8);
    image[0x32] = (uint8_t)(flags >> 16);
    image[0x33] = (uint8_t)(flags >> 24);
}

int main(void)
{
    uint8_t image[64];

    /* ABI 7: low-byte EF_CUDA_SM86, virtual SM 52 in bits 16-23. */
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x00340556));
    if (!nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 7 physical sm_86 / virtual sm_52 was rejected\n", stderr);
        return 1;
    }
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x00560534));
    if (nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 7 physical sm_52 / virtual sm_86 was accepted\n", stderr);
        return 1;
    }

    /* ABI 8: physical-SM field moves to bits 8-15; virtual SM stays high. */
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06345604));
    if (!nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 8 physical sm_86 / virtual sm_52 was rejected\n", stderr);
        return 1;
    }
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06563404));
    if (nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 8 physical sm_52 / virtual sm_86 was accepted\n", stderr);
        return 1;
    }

    make_cubin_header(image, 6, UINT32_C(0x00560556));
    if (nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("unsupported ELF ABI version was accepted\n", stderr);
        return 1;
    }

    puts("PASS ABI 7/8 physical and virtual SM selection");
    return 0;
}
