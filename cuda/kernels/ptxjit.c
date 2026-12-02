/* Build a PTX input into a linked cubin using the pinned nvJitLink via the repo's ELF loader. */
#include "elfhost.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *jl_handle;
typedef int (*jl_create_t)(jl_handle *, unsigned, const char **);
typedef int (*jl_add_t)(jl_handle, int, const void *, size_t, const char *);
typedef int (*jl_complete_t)(jl_handle);
typedef int (*jl_size_t)(jl_handle, size_t *);
typedef int (*jl_get_t)(jl_handle, void *);
typedef int (*jl_destroy_t)(jl_handle *);

enum { JL_INPUT_PTX = 2 };
#define PTX_MAX_SIZE (16u * 1024u * 1024u)
#define CUBIN_MAX_SIZE (256u * 1024u * 1024u)
static jl_create_t jl_create;
static jl_add_t jl_add;
static jl_complete_t jl_complete;
static jl_destroy_t jl_destroy;
static jl_size_t jl_cubin_size;
static jl_get_t jl_cubin;
static jl_size_t jl_error_size;
static jl_get_t jl_error;

static void *required_symbol(elfhost_module *module, const char *base) {
    char name[128];
    snprintf(name, sizeof name, "__%s_12_9", base);
    void *symbol = elfhost_sym(module, name);
    if (!symbol) {
        fprintf(stderr, "ptxjit: missing nvJitLink symbol %s\n", name);
        exit(2);
    }
    return symbol;
}

static unsigned char *read_file(const char *path, size_t *size_out) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        perror("fseek");
        fclose(file);
        return NULL;
    }
    long end = ftell(file);
    if (end < 0 || fseek(file, 0, SEEK_SET) != 0) {
        perror("ftell/fseek");
        fclose(file);
        return NULL;
    }
    size_t size = (size_t)end;
    if (size == 0 || size > PTX_MAX_SIZE) {
        fprintf(stderr, "ptxjit: PTX must contain 1 to %u bytes\n", PTX_MAX_SIZE);
        fclose(file);
        return NULL;
    }
    unsigned char *data = malloc(size + 1);
    if (!data || fread(data, 1, size, file) != size) {
        fprintf(stderr, "ptxjit: failed to read %s\n", path);
        free(data);
        fclose(file);
        return NULL;
    }
    fclose(file);
    data[size] = 0;
    *size_out = size;
    return data;
}

static int write_file(const char *path, const void *data, size_t size) {
    FILE *file = fopen(path, "wb");
    if (!file) {
        perror(path);
        return -1;
    }
    if (fwrite(data, 1, size, file) != size) {
        perror("fwrite");
        fclose(file);
        return -1;
    }
    if (fclose(file) != 0) {
        perror("fclose");
        return -1;
    }
    return 0;
}

static void print_error_log(jl_handle handle) {
    size_t size = 0;
    if (!jl_error_size(handle, &size) && size > 0 && size < (1u << 20)) {
        char *log = calloc(size + 1, 1);
        if (log && !jl_error(handle, log))
            fprintf(stderr, "%s\n", log);
        free(log);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: ptxjit <libnvJitLink.so.12> <input.ptx> <output.cubin>\n");
        return 2;
    }

    char load_error[512] = {0};
    elfhost_module *module = elfhost_load(argv[1], NULL, NULL, load_error, sizeof load_error);
    if (!module || elfhost_unresolved(module)) {
        fprintf(stderr, "ptxjit: cannot load nvJitLink: %s\n", load_error);
        return 2;
    }

    jl_create = (jl_create_t)required_symbol(module, "nvJitLinkCreate");
    jl_add = (jl_add_t)required_symbol(module, "nvJitLinkAddData");
    jl_complete = (jl_complete_t)required_symbol(module, "nvJitLinkComplete");
    jl_destroy = (jl_destroy_t)required_symbol(module, "nvJitLinkDestroy");
    jl_cubin_size = (jl_size_t)required_symbol(module, "nvJitLinkGetLinkedCubinSize");
    jl_cubin = (jl_get_t)required_symbol(module, "nvJitLinkGetLinkedCubin");
    jl_error_size = (jl_size_t)required_symbol(module, "nvJitLinkGetErrorLogSize");
    jl_error = (jl_get_t)required_symbol(module, "nvJitLinkGetErrorLog");

    size_t ptx_size = 0;
    unsigned char *ptx = read_file(argv[2], &ptx_size);
    if (!ptx || ptx_size == 0) {
        fprintf(stderr, "ptxjit: PTX input is empty or unreadable\n");
        free(ptx);
        return 2;
    }

    const char *options[] = {"-arch=sm_86"};
    jl_handle handle = NULL;
    int result = jl_create(&handle, 1, options);
    if (!result)
        result = jl_add(handle, JL_INPUT_PTX, ptx, ptx_size + 1, "vector_add.ptx");
    if (!result)
        result = jl_complete(handle);
    free(ptx);

    int exit_code = 0;
    if (result) {
        fprintf(stderr, "ptxjit: nvJitLink failed with code %d\n", result);
        if (handle)
            print_error_log(handle);
        exit_code = 1;
    } else {
        size_t cubin_size = 0;
        result = jl_cubin_size(handle, &cubin_size);
        if (result || cubin_size == 0 || cubin_size > CUBIN_MAX_SIZE) {
            fprintf(stderr, "ptxjit: could not get linked cubin size (code %d)\n", result);
            print_error_log(handle);
            exit_code = 1;
        } else {
            void *cubin = malloc(cubin_size);
            if (!cubin) {
                fprintf(stderr, "ptxjit: allocation failed for %zu-byte cubin\n", cubin_size);
                exit_code = 1;
            } else {
                result = jl_cubin(handle, cubin);
                if (result) {
                    fprintf(stderr, "ptxjit: could not get linked cubin (code %d)\n", result);
                    print_error_log(handle);
                    exit_code = 1;
                } else if (write_file(argv[3], cubin, cubin_size)) {
                    exit_code = 1;
                } else {
                    printf("linked sm_86 cubin: %s (%zu bytes)\n", argv[3], cubin_size);
                }
                free(cubin);
            }
        }
    }

    if (handle)
        jl_destroy(&handle);
    return exit_code;
}
