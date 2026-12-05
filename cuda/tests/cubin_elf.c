#include "../cubin_elf.h"
#include "../device_target.h"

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

int main(int argc, char **argv)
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

    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x004b0559));
    if (nvk_cubin_elf_physical_sm(image, sizeof(image)) != 89 ||
        !nvk_cubin_elf_has_native_target(image, sizeof(image)) ||
        nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 7 sm_89 Gist header was misidentified\n", stderr);
        return 1;
    }
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06565904));
    if (nvk_cubin_elf_physical_sm(image, sizeof(image)) != 89 ||
        !nvk_cubin_elf_has_native_target(image, sizeof(image)) ||
        nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 8 sm_89 with an sm_86 PTX marker was misidentified\n", stderr);
        return 1;
    }
    if (nvk_cuda_device_sm(0x10de, 0x2206) != 86 ||
        nvk_cuda_device_sm(0x10de, 0x2803) != 89 ||
        nvk_cuda_device_sm(0x10de, 0x2805) != 89 ||
        nvk_cuda_device_sm(0x10de, 0x2c02) != 120 ||
        nvk_cuda_device_sm(0x10de, 0x2f06) != 120 ||
        nvk_cuda_device_sm(0x10de, 0x2804) != 0 ||
        nvk_cuda_device_sm(0x1002, 0x2803) != 0 ||
        nvk_cuda_device_sm(0x1002, 0x2f06) != 0) {
        fputs("PCI-to-SM mapping mismatch\n", stderr);
        return 1;
    }
    puts("PASS ABI 7/8 physical and virtual SM selection and PCI mapping");
    if (nvk_cuda_device_optin_shared_limit(nvk_cuda_device_sm(0x10de, 0x2803),
                                          96u * 1024u) != 96u * 1024u ||
        nvk_cuda_device_optin_shared_limit(nvk_cuda_device_sm(0x10de, 0x2805),
                                          128u * 1024u) != 99u * 1024u ||
        nvk_cuda_device_optin_shared_limit(86, 128u * 1024u) != 99u * 1024u ||
        nvk_cuda_device_optin_shared_limit(89, 0) != 0 ||
        nvk_cuda_device_optin_shared_limit(120, 128u * 1024u) != 0) {
        fputs("device opt-in shared-memory limit mismatch\n", stderr);
        return 1;
    }
    puts("PASS Ada and Ampere shared-memory limits respect NVK and architecture");
    if (argc == 2) {
        FILE *input = fopen(argv[1], "rb");
        if (!input) {
            perror(argv[1]);
            return 1;
        }
        size_t count = fread(image, 1, sizeof(image), input);
        fclose(input);
        if (nvk_cubin_elf_physical_sm(image, count) != 89) {
            fputs("expected a native sm_89 cubin\n", stderr);
            return 1;
        }
        puts("PASS sample ELF header reports native sm_89");
    }
    return 0;
}
