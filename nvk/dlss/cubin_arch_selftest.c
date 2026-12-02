/* CPU regression for Mesa's cubin architecture decoder. */
#include "nv_cubin.h"
#include "nv_cubin_defs.h"
#include "util/log.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t
read_u32_le(const uint8_t *p)
{
   return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
          ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static bool
check_fixture(const char *path, uint8_t expected_abi_version,
              uint32_t expected_flags, uint32_t expected_sm,
              const char *label)
{
   FILE *file = fopen(path, "rb");
   if (!file) {
      fprintf(stderr, "FAIL %s: cannot open cubin: %s\n", label, path);
      return false;
   }
   if (fseek(file, 0, SEEK_END) != 0) {
      fclose(file);
      fprintf(stderr, "FAIL %s: cannot seek cubin: %s\n", label, path);
      return false;
   }
   const long file_size = ftell(file);
   if (file_size < 64 || fseek(file, 0, SEEK_SET) != 0) {
      fclose(file);
      fprintf(stderr, "FAIL %s: invalid cubin size: %s\n", label, path);
      return false;
   }
   uint8_t *image = malloc((size_t)file_size);
   if (!image || fread(image, 1, (size_t)file_size, file) != (size_t)file_size) {
      free(image);
      fclose(file);
      fprintf(stderr, "FAIL %s: cannot read cubin: %s\n", label, path);
      return false;
   }
   fclose(file);

   if (memcmp(image, "\x7f" "ELF", 4) != 0 || image[4] != 2 ||
       image[5] != 1 || image[6] != 1) {
      free(image);
      fprintf(stderr, "FAIL %s: invalid ELF64 little-endian cubin: %s\n", label, path);
      return false;
   }

   const uint32_t flags = read_u32_le(image + 0x30);
   if (image[8] != expected_abi_version || flags != expected_flags) {
      fprintf(stderr,
              "FAIL %s: fixture identity changed (ABI %u, e_flags 0x%08x)\n",
              label, image[8], flags);
      free(image);
      return false;
   }

   struct nv_cubin_module module = {0};
   if (!nv_cubin_module_init(&module, image, (size_t)file_size)) {
      fprintf(stderr, "FAIL %s: generated Mesa parser rejected cubin\n", label);
      free(image);
      return false;
   }
   if (module.sm != expected_sm) {
      fprintf(stderr, "FAIL %s: generated Mesa parser decoded sm_%u, expected sm_%u\n",
              label, module.sm, expected_sm);
      nv_cubin_module_fini(&module);
      free(image);
      return false;
   }

   printf("PASS %s: ABI %u e_flags 0x%08x -> physical sm_%u\n",
          label, image[8], flags, module.sm);
   nv_cubin_module_fini(&module);
   free(image);
   return true;
}

void
mesa_log(enum mesa_log_level level, const char *tag, const char *format, ...)
{
   (void)level;
   (void)tag;
   (void)format;
}

int
main(int argc, char **argv)
{
   if (argc != 4) {
      fprintf(stderr,
              "usage: %s ABI7_PHYSICAL86_VIRTUAL52.cubin ABI7_PHYSICAL86_VIRTUAL86.cubin ABI8_PHYSICAL86.cubin\n",
              argv[0]);
      return 2;
   }

   /* Captured from real nvJitLink/vendor, shipped CUDA-kernel, and ABI-8 GEMM cubins. */
   if (!check_fixture(argv[1], 7, UINT32_C(0x00340556), 86,
                      "ABI 7 physical sm_86 / virtual sm_52") ||
       !check_fixture(argv[2], 7, UINT32_C(0x00560556), 86,
                      "ABI 7 physical sm_86 / virtual sm_86") ||
       !check_fixture(argv[3], 8, UINT32_C(0x06005604), 86,
                      "ABI 8 physical sm_86 / virtual sm_96"))
      return 1;

   /* Unknown ABI versions retain Mesa's former OSABI-based interpretation. */
   if (nv_cubin_arch_from_elf_flags(0x33, 6, UINT32_C(0x00340556)) != 52 ||
       nv_cubin_arch_from_elf_flags(0x41, 6, UINT32_C(0x06005604)) != 86) {
      fputs("FAIL unknown ABI fallback changed\n", stderr);
      return 1;
   }
   puts("PASS unknown ABI compatibility fallback");
   return 0;
}
