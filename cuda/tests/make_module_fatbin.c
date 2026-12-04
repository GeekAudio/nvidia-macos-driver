#include "elfhost.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Keep the small nvFatbin ABI used here local so the fixture generator can be
 * built with the macOS Command Line Tools and an explicitly supplied library. */
typedef enum { NVFATBIN_SUCCESS = 0 } nvFatbinResult;
typedef struct _nvFatbinHandle *nvFatbinHandle;

typedef nvFatbinResult (*NvFatbinCreateFn)(nvFatbinHandle *, const char **, size_t);
typedef nvFatbinResult (*NvFatbinAddCubinFn)(nvFatbinHandle, const void *, size_t,
                                              const char *, const char *);
typedef nvFatbinResult (*NvFatbinAddPTXFn)(nvFatbinHandle, const char *, size_t,
                                            const char *, const char *, const char *);
typedef nvFatbinResult (*NvFatbinSizeFn)(nvFatbinHandle, size_t *);
typedef nvFatbinResult (*NvFatbinGetFn)(nvFatbinHandle, void *);
typedef nvFatbinResult (*NvFatbinDestroyFn)(nvFatbinHandle *);
typedef const char *(*NvFatbinGetErrorStringFn)(nvFatbinResult);

typedef struct {
    NvFatbinCreateFn create;
    NvFatbinAddCubinFn add_cubin;
    NvFatbinAddPTXFn add_ptx;
    NvFatbinSizeFn get_size;
    NvFatbinGetFn get;
    NvFatbinDestroyFn destroy;
    NvFatbinGetErrorStringFn get_error;
} NvFatbinApi;

static unsigned char *read_file(const char *path, size_t *size_out, bool append_nul)
{
    FILE *file = fopen(path, "rb");
    unsigned char *bytes = NULL;
    long length;

    if (!file) {
        perror(path);
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) <= 0 ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "%s is empty or cannot be measured\n", path);
        fclose(file);
        return NULL;
    }
    if ((uint64_t)length > 64u * 1024u * 1024u ||
        (append_nul && (uint64_t)length == SIZE_MAX)) {
        fprintf(stderr, "%s exceeds the fixture input size limit\n", path);
        fclose(file);
        return NULL;
    }

    size_t length_size = (size_t)length;
    size_t allocation_size = length_size + (append_nul ? 1u : 0u);
    bytes = malloc(allocation_size);
    if (!bytes) {
        fprintf(stderr, "out of memory reading %s\n", path);
        fclose(file);
        return NULL;
    }
    if (fread(bytes, 1, length_size, file) != length_size || ferror(file)) {
        fprintf(stderr, "could not read complete file %s\n", path);
        free(bytes);
        fclose(file);
        return NULL;
    }
    if (fclose(file) != 0) {
        fprintf(stderr, "could not close %s\n", path);
        free(bytes);
        return NULL;
    }
    if (append_nul) {
        if (memchr(bytes, '\0', length_size)) {
            fprintf(stderr, "%s contains an embedded NUL byte\n", path);
            free(bytes);
            return NULL;
        }
        bytes[length_size] = '\0';
    }
    *size_out = length_size;
    return bytes;
}

static int load_api(elfhost_module *module, NvFatbinApi *api)
{
    api->create = (NvFatbinCreateFn)elfhost_sym(module, "nvFatbinCreate");
    api->add_cubin = (NvFatbinAddCubinFn)elfhost_sym(module, "nvFatbinAddCubin");
    api->add_ptx = (NvFatbinAddPTXFn)elfhost_sym(module, "nvFatbinAddPTX");
    api->get_size = (NvFatbinSizeFn)elfhost_sym(module, "nvFatbinSize");
    api->get = (NvFatbinGetFn)elfhost_sym(module, "nvFatbinGet");
    api->destroy = (NvFatbinDestroyFn)elfhost_sym(module, "nvFatbinDestroy");
    api->get_error = (NvFatbinGetErrorStringFn)elfhost_sym(module,
                                                           "nvFatbinGetErrorString");
    if (api->create && api->add_cubin && api->add_ptx && api->get_size &&
        api->get && api->destroy && api->get_error)
        return 1;
    fprintf(stderr, "nvFatbin API symbols are incomplete\n");
    return 0;
}

static int report_error(const NvFatbinApi *api, nvFatbinResult result,
                        const char *operation)
{
    const char *message = api->get_error ? api->get_error(result) : NULL;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            message ? message : "unknown nvFatbin error", (int)result);
    return 0;
}

static int write_file(const char *directory, const char *name,
                      const void *bytes, size_t size)
{
    char path[4096];
    int length = snprintf(path, sizeof(path), "%s/%s", directory, name);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        fprintf(stderr, "output path is too long for %s\n", name);
        return 0;
    }
    FILE *file = fopen(path, "wb");
    if (!file) {
        perror(path);
        return 0;
    }
    bool failed = fwrite(bytes, 1, size, file) != size;
    if (fclose(file) != 0)
        failed = true;
    if (failed) {
        fprintf(stderr, "could not write complete fixture %s\n", path);
        return 0;
    }
    printf("PASS %s (%zu bytes)\n", path, size);
    return 1;
}

static int build_fixture(const NvFatbinApi *api,
                         const unsigned char *ptx, size_t ptx_size,
                         const unsigned char *cubin, size_t cubin_size,
                         const char *directory, const char *filename,
                         const char *compression_mode,
                         const char *ptx_options,
                         bool include_ptx, bool include_cubin)
{
    const char *plain_options[] = {
        "-compress=false", "-compress-mode=none", "-64", "-cuda",
    };
    const char *speed_options[] = {
        "-compress=true", "-compress-all", "-compress-mode=speed", "-64", "-cuda",
    };
    const char *size_options[] = {
        "-compress=true", "-compress-all", "-compress-mode=size", "-64", "-cuda",
    };
    const char **options = plain_options;
    size_t option_count = sizeof(plain_options) / sizeof(plain_options[0]);
    if (strcmp(compression_mode, "speed") == 0) {
        options = speed_options;
        option_count = sizeof(speed_options) / sizeof(speed_options[0]);
    } else if (strcmp(compression_mode, "size") == 0) {
        options = size_options;
        option_count = sizeof(size_options) / sizeof(size_options[0]);
    }
    nvFatbinHandle handle = NULL;
    nvFatbinResult result = api->create(&handle, options, option_count);
    unsigned char *fatbin = NULL;
    int success = 0;

    if (result != NVFATBIN_SUCCESS)
        return report_error(api, result, "nvFatbinCreate");
    if (!handle) {
        fprintf(stderr, "nvFatbinCreate returned an empty handle\n");
        return 0;
    }

    if (include_ptx) {
        result = api->add_ptx(handle, (const char *)ptx, ptx_size + 1u,
                              "86", "vector_add_ptx", ptx_options);
        if (result != NVFATBIN_SUCCESS) {
            (void)report_error(api, result, "nvFatbinAddPTX");
            goto done;
        }
    }
    if (include_cubin) {
        result = api->add_cubin(handle, cubin, cubin_size, "86", "vector_add_cubin");
        if (result != NVFATBIN_SUCCESS) {
            (void)report_error(api, result, "nvFatbinAddCubin");
            goto done;
        }
    }

    size_t fatbin_size = 0;
    result = api->get_size(handle, &fatbin_size);
    if (result != NVFATBIN_SUCCESS) {
        (void)report_error(api, result, "nvFatbinSize");
        goto done;
    }
    if (fatbin_size == 0 || fatbin_size > 256u * 1024u * 1024u) {
        fprintf(stderr, "nvFatbinSize returned an invalid size (%zu)\n", fatbin_size);
        goto done;
    }
    fatbin = malloc(fatbin_size);
    if (!fatbin) {
        fprintf(stderr, "could not allocate %zu-byte fatbin\n", fatbin_size);
        goto done;
    }
    result = api->get(handle, fatbin);
    if (result != NVFATBIN_SUCCESS) {
        (void)report_error(api, result, "nvFatbinGet");
        goto done;
    }
    success = write_file(directory, filename, fatbin, fatbin_size);

done:
    free(fatbin);
    if (api->destroy(&handle) != NVFATBIN_SUCCESS) {
        fprintf(stderr, "nvFatbinDestroy failed\n");
        success = 0;
    }
    return success;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr,
                "usage: %s libnvfatbin.so.12 vector_add.ptx vector_add.sm_86.cubin output-directory\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    char error[512] = {0};
    elfhost_module *module = elfhost_load(argv[1], NULL, NULL, error, sizeof(error));
    if (!module) {
        fprintf(stderr, "could not load nvFatbin: %s\n", error);
        return EXIT_FAILURE;
    }
    NvFatbinApi api = {0};
    if (!load_api(module, &api))
        return EXIT_FAILURE;

    size_t ptx_size = 0;
    size_t cubin_size = 0;
    unsigned char *ptx = read_file(argv[2], &ptx_size, true);
    unsigned char *cubin = read_file(argv[3], &cubin_size, false);
    if (!ptx || !cubin) {
        free(ptx);
        free(cubin);
        return EXIT_FAILURE;
    }

    bool success = true;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "ptx-only-uncompressed.fatbin",
                            "none", NULL, true, false) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "ptx-only-compressed.fatbin",
                            "speed", NULL, true, false) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "cubin-compressed.fatbin",
                            "speed", NULL, false, true) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "mixed-compressed.fatbin",
                            "speed", NULL, true, true) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "ptx-only-size.fatbin",
                            "size", NULL, true, false) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "cubin-only-size.fatbin",
                            "size", NULL, false, true) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "mixed-size.fatbin",
                            "size", NULL, true, true) && success;
    success = build_fixture(&api, ptx, ptx_size, cubin, cubin_size,
                            argv[4], "ptx-only-options.fatbin",
                            "none", "-ftz=true", true, false) && success;

    free(ptx);
    free(cubin);
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
