#include "elfhost.h"
#include "../cubin_elf.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* The utility resolves nvFatbin dynamically. Keep only the small ABI surface
 * used below so it can be built with the macOS Command Line Tools alone. */
typedef enum { NVFATBIN_SUCCESS = 0 } nvFatbinResult;
typedef struct _nvFatbinHandle *nvFatbinHandle;

typedef nvFatbinResult (*NvFatbinCreateFn)(nvFatbinHandle *, const char **, size_t);
typedef nvFatbinResult (*NvFatbinAddCubinFn)(nvFatbinHandle, const void *, size_t,
                                              const char *, const char *);
typedef nvFatbinResult (*NvFatbinSizeFn)(nvFatbinHandle, size_t *);
typedef nvFatbinResult (*NvFatbinGetFn)(nvFatbinHandle, void *);
typedef nvFatbinResult (*NvFatbinDestroyFn)(nvFatbinHandle *);
typedef const char *(*NvFatbinGetErrorStringFn)(nvFatbinResult);

static unsigned char *read_file(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return NULL;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return NULL;
    }
    long length = ftell(file);
    if (length <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return NULL;
    }

    unsigned char *bytes = malloc((size_t)length);
    if (!bytes || fread(bytes, 1, (size_t)length, file) != (size_t)length) {
        free(bytes);
        fclose(file);
        return NULL;
    }
    fclose(file);
    *size = (size_t)length;
    return bytes;
}

static int report_error(NvFatbinGetErrorStringFn get_error,
                        nvFatbinResult result,
                        const char *operation)
{
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            get_error(result), (int)result);
    return EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 5) {
        fprintf(stderr,
                "usage: %s libnvfatbin.so.12 input.cubin output.fatbin [metadata-name]\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    const char *metadata_name = argc == 5 ? argv[4] : "vector_add";
    if (!metadata_name[0]) {
        fprintf(stderr, "metadata name must not be empty\n");
        return EXIT_FAILURE;
    }

    char error[512] = {0};
    elfhost_module *module = elfhost_load(argv[1], NULL, NULL,
                                           error, sizeof(error));
    if (!module) {
        fprintf(stderr, "could not load nvFatbin: %s\n", error);
        return EXIT_FAILURE;
    }

    NvFatbinCreateFn create = (NvFatbinCreateFn)elfhost_sym(module, "nvFatbinCreate");
    NvFatbinAddCubinFn add_cubin = (NvFatbinAddCubinFn)elfhost_sym(module, "nvFatbinAddCubin");
    NvFatbinSizeFn get_size = (NvFatbinSizeFn)elfhost_sym(module, "nvFatbinSize");
    NvFatbinGetFn get = (NvFatbinGetFn)elfhost_sym(module, "nvFatbinGet");
    NvFatbinDestroyFn destroy = (NvFatbinDestroyFn)elfhost_sym(module, "nvFatbinDestroy");
    NvFatbinGetErrorStringFn get_error =
        (NvFatbinGetErrorStringFn)elfhost_sym(module, "nvFatbinGetErrorString");
    if (!create || !add_cubin || !get_size || !get || !destroy || !get_error) {
        fprintf(stderr, "nvFatbin API symbols are incomplete\n");
        return EXIT_FAILURE;
    }

    const char *options[] = {
        "-compress=false",
        "-compress-mode=none",
        "-64",
        "-cuda",
    };
    nvFatbinHandle handle = NULL;
    nvFatbinResult result = create(&handle, options,
                                   sizeof(options) / sizeof(options[0]));
    if (result != NVFATBIN_SUCCESS)
        return report_error(get_error, result, "nvFatbinCreate");

    size_t cubin_size = 0;
    unsigned char *cubin = read_file(argv[2], &cubin_size);
    if (!cubin) {
        fprintf(stderr, "could not read cubin %s\n", argv[2]);
        (void)destroy(&handle);
        return EXIT_FAILURE;
    }

    unsigned sm = nvk_cubin_elf_physical_sm(cubin, cubin_size);
    if (!nvk_cuda_supports_native_sm(sm)) {
        free(cubin);
        (void)destroy(&handle);
        fprintf(stderr, "unsupported CUDA cubin target\n");
        return EXIT_FAILURE;
    }
    char target[8];
    snprintf(target, sizeof(target), "%u", sm);
    result = add_cubin(handle, cubin, cubin_size, target, metadata_name);
    free(cubin);
    if (result != NVFATBIN_SUCCESS) {
        (void)destroy(&handle);
        return report_error(get_error, result, "nvFatbinAddCubin");
    }

    size_t fatbin_size = 0;
    result = get_size(handle, &fatbin_size);
    if (result != NVFATBIN_SUCCESS) {
        (void)destroy(&handle);
        return report_error(get_error, result, "nvFatbinSize");
    }
    unsigned char *fatbin = malloc(fatbin_size);
    if (!fatbin) {
        (void)destroy(&handle);
        fprintf(stderr, "fatbin allocation failed\n");
        return EXIT_FAILURE;
    }

    result = get(handle, fatbin);
    (void)destroy(&handle);
    if (result != NVFATBIN_SUCCESS) {
        free(fatbin);
        return report_error(get_error, result, "nvFatbinGet");
    }

    FILE *output = fopen(argv[3], "wb");
    if (!output) {
        free(fatbin);
        fprintf(stderr, "could not open output %s\n", argv[3]);
        return EXIT_FAILURE;
    }
    bool write_failed = fwrite(fatbin, 1, fatbin_size, output) != fatbin_size;
    bool close_failed = fclose(output) != 0;
    if (write_failed || close_failed) {
        free(fatbin);
        fprintf(stderr, "could not write fatbin %s\n", argv[3]);
        return EXIT_FAILURE;
    }

    free(fatbin);
    printf("PASS NVIDIA nvFatbin sm_%u output: %zu bytes\n", sm, fatbin_size);
    return EXIT_SUCCESS;
}
