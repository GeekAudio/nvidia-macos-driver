#include "cubin_elf.h"
#include "cuda_subset.h"

#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* Link the Driver's real module loader and PTX sidecar without a GPU backend.
 * The importer verifies the exact native cubin or checks the JIT output for a
 * CUDA sm_86 ELF and the vector_add kernel name. */
static struct CUctx_st { int unused; } test_context;
static struct CUmod_st { int unused; } test_module;
static uint8_t *native_cubin;
static size_t native_size;
static bool expect_native;
static unsigned int import_count;

static const uint8_t *find_text(const uint8_t *data, size_t size, const char *text)
{
    size_t length = strlen(text);
    if (length > size)
        return NULL;
    for (size_t i = 0; i <= size - length; ++i)
        if (!memcmp(data + i, text, length))
            return data + i;
    return NULL;
}

unsigned nvk_cuda_module_sm(void)
{
    return 86;
}

CUresult cuCtxGetCurrent(CUcontext *context)
{
    *context = &test_context;
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char **description)
{
    (void)error;
    *description = "module load failed";
    return CUDA_SUCCESS;
}

CUresult nvkCuModuleLoadCubin(CUmodule *module, const void *image, size_t size)
{
    assert(nvk_cubin_elf_is_sm86(image, size));
    assert(find_text(image, size, "vector_add"));
    if (expect_native) {
        assert(size == native_size);
        assert(!memcmp(image, native_cubin, size));
    }
    ++import_count;
    *module = &test_module;
    return CUDA_SUCCESS;
}

static uint8_t *read_fixture(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        perror(path);
    assert(file);
    assert(!fseek(file, 0, SEEK_END));
    long length = ftell(file);
    assert(length > 0 && length <= (1 << 20));
    rewind(file);
    uint8_t *data = malloc((size_t)length);
    assert(data && fread(data, 1, (size_t)length, file) == (size_t)length);
    assert(!fclose(file));
    *size = (size_t)length;
    return data;
}

static void load_with_logs(const void *data, CUresult expected)
{
    char error[512] = {0}, info[32] = {0};
    CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                              CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                              CU_JIT_LOG_VERBOSE};
    void *values[] = {error, (void *)(uintptr_t)sizeof(error),
                      info, (void *)(uintptr_t)sizeof(info), (void *)(uintptr_t)1};
    unsigned int old_count = import_count;
    CUmodule module = &test_module;
    CUresult result = cuModuleLoadDataEx(&module, data, sizeof(options) / sizeof(options[0]),
                                         options, values);
    if (result != expected)
        fprintf(stderr, "module load returned %d, expected %d (%s)\n", result, expected, error);
    assert(result == expected);
    const size_t info_length = strnlen(info, sizeof(info));
    assert(info_length < sizeof(info));
    assert((uintptr_t)values[3] == (info_length ? info_length + 1 : 0));
    if (result == CUDA_SUCCESS) {
        assert(module == &test_module && import_count == old_count + 1);
        assert(!error[0] && (uintptr_t)values[1] == 0);
        assert(expect_native ? strcmp(info, "Loaded CUDA module.") == 0
                             : strncmp(info, "ptxas ", 6) == 0);
    } else {
        assert(!module && import_count == old_count);
        assert(error[0] && (uintptr_t)values[1] == strlen(error) + 1);
        assert(result == CUDA_ERROR_INVALID_PTX || !info[0]);
    }
    if (result == CUDA_ERROR_JIT_COMPILER_NOT_FOUND)
        assert(strstr(error, "NVK_CUDA_NVJITLINK"));
}

static bool test_fatbin_crosses_readable_regions(const uint8_t *fatbin,
                                                  size_t fatbin_size)
{
    long page_length = sysconf(_SC_PAGESIZE);
    if (page_length <= 0 || fatbin_size > (size_t)page_length)
        return false;
    size_t page_size = (size_t)page_length;
    uint8_t *mapping = mmap(NULL, page_size * 2, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mapping == MAP_FAILED)
        return false;

    uint8_t *image = mapping + page_size - 128;
    memcpy(image, fatbin, fatbin_size);
    if (mprotect(mapping + page_size, page_size, PROT_READ) != 0) {
        munmap(mapping, page_size * 2);
        return false;
    }

    expect_native = true;
    CUmodule module = NULL;
    CUresult result = cuModuleLoadData(&module, image);
    if (result != CUDA_SUCCESS || module != &test_module) {
        fprintf(stderr, "raw fatbin crossing RW/R Mach regions returned %d\n", result);
        munmap(mapping, page_size * 2);
        return false;
    }
    struct {
        uint32_t magic;
        uint32_t version;
        const void *data;
        const void *reserved;
    } wrapper = {UINT32_C(0x466243b1), 1, image, NULL};
    load_with_logs(&wrapper, CUDA_SUCCESS);

    if (mprotect(mapping + page_size, page_size, PROT_NONE) != 0) {
        munmap(mapping, page_size * 2);
        return false;
    }
    module = NULL;
    result = cuModuleLoadData(&module, image);
    if (result != CUDA_ERROR_INVALID_IMAGE || module) {
        fprintf(stderr, "raw fatbin crossing into PROT_NONE returned %d\n", result);
        munmap(mapping, page_size * 2);
        return false;
    }
    load_with_logs(&wrapper, CUDA_ERROR_INVALID_IMAGE);
    munmap(mapping, page_size * 2);
    puts("PASS CPU Driver fatbin across adjacent RW/R regions and PROT_NONE guard");
    return true;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s <fixture-dir> <vector_add.sm_86.cubin>\n", argv[0]);
        return EXIT_FAILURE;
    }
    native_cubin = read_fixture(argv[2], &native_size);
    struct {
        const char *name;
        CUresult result_without_jit;
    } fixtures[] = {
        {"ptx-only-uncompressed.fatbin", CUDA_ERROR_JIT_COMPILER_NOT_FOUND},
        {"ptx-only-compressed.fatbin", CUDA_ERROR_JIT_COMPILER_NOT_FOUND},
        {"cubin-compressed.fatbin", CUDA_SUCCESS},
        {"mixed-compressed.fatbin", CUDA_SUCCESS},
        {"ptx-only-size.fatbin", CUDA_ERROR_JIT_COMPILER_NOT_FOUND},
        {"cubin-only-size.fatbin", CUDA_SUCCESS},
        {"mixed-size.fatbin", CUDA_SUCCESS},
        {"ptx-only-options.fatbin", CUDA_ERROR_NOT_SUPPORTED},
    };
    const char *linker = getenv("NVK_CUDA_NVJITLINK");
    bool have_linker = linker && linker[0];
    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); ++i) {
        char path[PATH_MAX];
        int length = snprintf(path, sizeof(path), "%s/%s", argv[1], fixtures[i].name);
        assert(length > 0 && (size_t)length < sizeof(path));
        size_t size = 0;
        uint8_t *data = read_fixture(path, &size);
        assert(size >= 16);

        CUresult expected = fixtures[i].result_without_jit;
        expect_native = expected == CUDA_SUCCESS;
        if (expected == CUDA_ERROR_JIT_COMPILER_NOT_FOUND && have_linker)
            expected = CUDA_SUCCESS;
        CUmodule module = NULL;
        assert(cuModuleLoadData(&module, data) == expected);
        assert(module == (expected == CUDA_SUCCESS ? &test_module : NULL));

        struct {
            uint32_t magic;
            uint32_t version;
            const void *data;
            const void *reserved;
        } wrapper = {UINT32_C(0x466243b1), 1, data, NULL};
        load_with_logs(&wrapper, expected);

        if (!i && have_linker) {
            const uint8_t *directive = find_text(data, size, ".target");
            assert(directive);
            data[directive - data] = '!';
            load_with_logs(data, CUDA_ERROR_INVALID_PTX);
        }
        memset(data + 8, 0xff, 8);
        load_with_logs(data, CUDA_ERROR_INVALID_IMAGE);
        printf("PASS CPU Driver raw blob and wrapper %s\n", fixtures[i].name);
        free(data);
    }
    printf("PTX sidecar %s\n", have_linker ? "compiled PTX to sm_86 cubin" : "unconfigured error verified");
    char cross_region_path[PATH_MAX];
    int path_length = snprintf(cross_region_path, sizeof(cross_region_path),
                               "%s/cubin-only-size.fatbin", argv[1]);
    assert(path_length > 0 && (size_t)path_length < sizeof(cross_region_path));
    size_t cross_region_size = 0;
    uint8_t *cross_region_fatbin = read_fixture(cross_region_path, &cross_region_size);
    bool region_test_passed = test_fatbin_crosses_readable_regions(cross_region_fatbin,
                                                                  cross_region_size);
    free(cross_region_fatbin);
    free(native_cubin);
    assert(region_test_passed);
    return EXIT_SUCCESS;
}
