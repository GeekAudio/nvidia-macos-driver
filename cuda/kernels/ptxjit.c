/* Link bounded ordered PTX/cubin inputs using the pinned nvJitLink through
 * the repository's ELF loader. */
#include "elfhost.h"
#include "../cubin_elf.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef void *jl_handle;
typedef int (*jl_create_t)(jl_handle *, unsigned, const char **);
typedef int (*jl_add_t)(jl_handle, int, const void *, size_t, const char *);
typedef int (*jl_complete_t)(jl_handle);
typedef int (*jl_size_t)(jl_handle, size_t *);
typedef int (*jl_get_t)(jl_handle, void *);
typedef int (*jl_destroy_t)(jl_handle *);

enum {
    JL_INPUT_CUBIN = 1,
    JL_INPUT_PTX = 2,
    JL_MAX_INPUTS = 64
};

#define PTX_MAX_SIZE (64u * 1024u * 1024u)
#define CUBIN_MAX_SIZE (256u * 1024u * 1024u)
#define LINK_LOG_MAX (1024u * 1024u)
#define NAME_MAX_SIZE 255u

typedef struct link_input {
    int type;
    char *name;
    unsigned char *data;
    size_t size;
} link_input;

static jl_create_t jl_create;
static jl_add_t jl_add;
static jl_complete_t jl_complete;
static jl_destroy_t jl_destroy;
static jl_size_t jl_cubin_size;
static jl_get_t jl_cubin;
static jl_size_t jl_error_size;
static jl_get_t jl_error;
static jl_size_t jl_info_size;
static jl_get_t jl_info;

static uint32_t read_u32_le(const uint8_t *data) {
    return (uint32_t)data[0] | ((uint32_t)data[1] << 8) |
           ((uint32_t)data[2] << 16) | ((uint32_t)data[3] << 24);
}

static void store_u32_le(uint8_t *data, uint32_t value) {
    data[0] = (uint8_t)value;
    data[1] = (uint8_t)(value >> 8);
    data[2] = (uint8_t)(value >> 16);
    data[3] = (uint8_t)(value >> 24);
}

static bool skip_space_and_comments(const unsigned char *data, size_t size,
                                    size_t *offset) {
    for (;;) {
        while (*offset < size &&
               (data[*offset] == ' ' || data[*offset] == '\t' ||
                data[*offset] == '\r' || data[*offset] == '\n' ||
                data[*offset] == '\f' || data[*offset] == '\v'))
            ++*offset;
        if (*offset + 1u < size && data[*offset] == '/' &&
            data[*offset + 1u] == '/') {
            *offset += 2u;
            while (*offset < size && data[*offset] != '\n')
                ++*offset;
            continue;
        }
        if (*offset + 1u < size && data[*offset] == '/' &&
            data[*offset + 1u] == '*') {
            *offset += 2u;
            while (*offset + 1u < size &&
                   !(data[*offset] == '*' && data[*offset + 1u] == '/'))
                ++*offset;
            if (*offset + 1u >= size)
                return false;
            *offset += 2u;
            continue;
        }
        return true;
    }
}

static bool looks_like_ptx(const unsigned char *data, size_t size,
                           bool has_terminator) {
    if (!data || size == 0)
        return false;
    size_t payload_size = size;
    if (has_terminator) {
        if (data[size - 1] != '\0')
            return false;
        payload_size--;
    }
    if (payload_size == 0 || memchr(data, '\0', payload_size) != NULL)
        return false;
    size_t offset = 0;
    if (!skip_space_and_comments(data, payload_size, &offset))
        return false;
    if (payload_size - offset < 8 || memcmp(data + offset, ".version", 8) != 0)
        return false;
    if (payload_size - offset == 8)
        return true;
    unsigned char next = data[offset + 8];
    return next == ' ' || next == '\t' || next == '\r' || next == '\n';
}

static void *required_symbol(elfhost_module *module, const char *base) {
    char name[128];
    int count = snprintf(name, sizeof(name), "__%s_12_9", base);
    if (count < 0 || (size_t)count >= sizeof(name))
        return NULL;
    void *symbol = elfhost_sym(module, name);
    if (!symbol)
        fprintf(stderr, "ptxjit: missing nvJitLink symbol %s\n", name);
    return symbol;
}

static bool read_regular_file(const char *path, size_t max_size,
                              unsigned char **data_out, size_t *size_out) {
    int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0) {
        fprintf(stderr, "ptxjit: cannot open input %s: %s\n", path,
                strerror(errno));
        return false;
    }
    struct stat status;
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size <= 0 || (uint64_t)status.st_size > max_size) {
        fprintf(stderr, "ptxjit: input %s is not a regular file within its size limit\n",
                path);
        close(descriptor);
        return false;
    }
    size_t size = (size_t)status.st_size;
    unsigned char *data = malloc(size + 1u);
    if (!data) {
        fprintf(stderr, "ptxjit: out of memory reading %s\n", path);
        close(descriptor);
        return false;
    }
    size_t read_count = 0;
    while (read_count < size) {
        ssize_t amount = read(descriptor, data + read_count, size - read_count);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            fprintf(stderr, "ptxjit: could not read complete input %s\n", path);
            free(data);
            close(descriptor);
            return false;
        }
        read_count += (size_t)amount;
    }
    close(descriptor);
    data[size] = '\0';
    *data_out = data;
    *size_out = size;
    return true;
}

static bool read_u32(int descriptor, uint32_t *value_out) {
    uint8_t bytes[4];
    size_t received = 0;
    while (received < sizeof(bytes)) {
        ssize_t amount = read(descriptor, bytes + received,
                              sizeof(bytes) - received);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            return false;
        received += (size_t)amount;
    }
    *value_out = read_u32_le(bytes);
    return true;
}

static bool read_exact(int descriptor, void *buffer, size_t size) {
    unsigned char *data = buffer;
    size_t received = 0;
    while (received < size) {
        ssize_t amount = read(descriptor, data + received, size - received);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            return false;
        received += (size_t)amount;
    }
    return true;
}

static bool parse_manifest(const char *path, link_input inputs[JL_MAX_INPUTS],
                           size_t *input_count_out) {
    static const unsigned char expected_magic[8] = {
        'N', 'V', 'K', 'L', 'I', 'N', 'K', '1'
    };
    int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0) {
        fprintf(stderr, "ptxjit: cannot open linker manifest: %s\n",
                strerror(errno));
        return false;
    }
    struct stat status;
    unsigned char magic[sizeof(expected_magic)];
    uint32_t input_count = 0;
    bool valid = fstat(descriptor, &status) == 0 && S_ISREG(status.st_mode) &&
                 status.st_size >= 12 && status.st_size <= 32 * 1024 &&
                 read_exact(descriptor, magic, sizeof(magic)) &&
                 memcmp(magic, expected_magic, sizeof(magic)) == 0 &&
                 read_u32(descriptor, &input_count) && input_count > 0 &&
                 input_count <= JL_MAX_INPUTS;
    if (!valid) {
        fprintf(stderr, "ptxjit: invalid linker manifest header\n");
        close(descriptor);
        return false;
    }

    for (uint32_t index = 0; index < input_count; ++index) {
        uint32_t type = 0, name_size = 0;
        if (!read_u32(descriptor, &type) || !read_u32(descriptor, &name_size) ||
            (type != JL_INPUT_CUBIN && type != JL_INPUT_PTX) ||
            name_size == 0 || name_size > NAME_MAX_SIZE) {
            fprintf(stderr, "ptxjit: invalid linker manifest entry %u\n", index);
            valid = false;
            break;
        }
        char *name = calloc((size_t)name_size + 1u, 1);
        if (!name || !read_exact(descriptor, name, name_size) ||
            memchr(name, '\0', name_size) != NULL) {
            fprintf(stderr, "ptxjit: invalid linker input name at %u\n", index);
            free(name);
            valid = false;
            break;
        }
        inputs[index].type = (int)type;
        inputs[index].name = name;
    }

    if (valid) {
        unsigned char trailing;
        ssize_t amount;
        do {
            amount = read(descriptor, &trailing, sizeof(trailing));
        } while (amount < 0 && errno == EINTR);
        if (amount != 0) {
            fprintf(stderr, "ptxjit: trailing data in linker manifest\n");
            valid = false;
        }
    }
    close(descriptor);
    if (!valid) {
        for (size_t i = 0; i < input_count; ++i) {
            free(inputs[i].name);
            inputs[i].name = NULL;
        }
        return false;
    }
    *input_count_out = input_count;
    return true;
}

static bool load_manifest_inputs(const char *directory,
                                 link_input inputs[JL_MAX_INPUTS],
                                 size_t input_count) {
    size_t total_input_size = 0;
    size_t total_ptx_payload = 0;
    for (size_t index = 0; index < input_count; ++index) {
        char path[4096];
        const char *extension = inputs[index].type == JL_INPUT_PTX
                                    ? "ptx" : "cubin";
        int count = snprintf(path, sizeof(path), "%s/input-%04zu.%s",
                             directory, index, extension);
        if (count < 0 || (size_t)count >= sizeof(path)) {
            fprintf(stderr, "ptxjit: linker input path is too long\n");
            return false;
        }
        size_t limit = inputs[index].type == JL_INPUT_PTX
                           ? PTX_MAX_SIZE + 1u : CUBIN_MAX_SIZE;
        if (!read_regular_file(path, limit, &inputs[index].data,
                               &inputs[index].size))
            return false;
        if (inputs[index].size > CUBIN_MAX_SIZE - total_input_size) {
            fprintf(stderr, "ptxjit: aggregate linker inputs exceed %u bytes\n",
                    CUBIN_MAX_SIZE);
            return false;
        }
        total_input_size += inputs[index].size;
        if (inputs[index].type == JL_INPUT_PTX) {
            if (!looks_like_ptx(inputs[index].data, inputs[index].size, true)) {
                fprintf(stderr, "ptxjit: invalid PTX input %s\n", inputs[index].name);
                return false;
            }
            size_t payload = inputs[index].size - 1u;
            if (payload > PTX_MAX_SIZE - total_ptx_payload) {
                fprintf(stderr, "ptxjit: aggregate PTX exceeds %u bytes\n",
                        PTX_MAX_SIZE);
                return false;
            }
            total_ptx_payload += payload;
        } else if (!nvk_cubin_elf_is_sm86(inputs[index].data,
                                          inputs[index].size)) {
            fprintf(stderr, "ptxjit: input %s is not an sm_86 cubin\n",
                    inputs[index].name);
            return false;
        }
    }
    return true;
}

static bool write_file(const char *path, const void *data, size_t size) {
    int descriptor = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC |
                                   O_NOFOLLOW,
                          S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
    if (descriptor < 0) {
        fprintf(stderr, "ptxjit: cannot open output %s: %s\n", path,
                strerror(errno));
        return false;
    }
    const unsigned char *bytes = data;
    size_t written = 0;
    while (written < size) {
        ssize_t amount = write(descriptor, bytes + written, size - written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            fprintf(stderr, "ptxjit: could not write cubin %s\n", path);
            close(descriptor);
            return false;
        }
        written += (size_t)amount;
    }
    if (close(descriptor) != 0) {
        fprintf(stderr, "ptxjit: could not close cubin %s: %s\n", path,
                strerror(errno));
        return false;
    }
    return true;
}

static void print_link_log(jl_handle handle, jl_size_t size_function,
                           jl_get_t get_function, FILE *destination) {
    size_t size = 0;
    if (!size_function || !get_function || size_function(handle, &size) != 0 ||
        size == 0 || size > LINK_LOG_MAX)
        return;
    char *log = calloc(size + 1u, 1);
    if (!log)
        return;
    if (get_function(handle, log) == 0) {
        size_t length = strnlen(log, size);
        if (length) {
            (void)fwrite(log, 1, length, destination);
            if (log[length - 1] != '\n')
                (void)fputc('\n', destination);
        }
    }
    free(log);
}

static int link_inputs(const char *library_path, const char *directory,
                       const char *output_path, const char *manifest_path,
                       bool verbose) {
    char load_error[512] = {0};
    elfhost_module *module = elfhost_load(library_path, NULL, NULL,
                                          load_error, sizeof(load_error));
    if (!module || elfhost_unresolved(module)) {
        fprintf(stderr, "ptxjit: cannot load nvJitLink: %s\n", load_error);
        return 2;
    }

    jl_create = (jl_create_t)required_symbol(module, "nvJitLinkCreate");
    jl_add = (jl_add_t)required_symbol(module, "nvJitLinkAddData");
    jl_complete = (jl_complete_t)required_symbol(module, "nvJitLinkComplete");
    jl_destroy = (jl_destroy_t)required_symbol(module, "nvJitLinkDestroy");
    jl_cubin_size = (jl_size_t)required_symbol(module,
                                               "nvJitLinkGetLinkedCubinSize");
    jl_cubin = (jl_get_t)required_symbol(module, "nvJitLinkGetLinkedCubin");
    jl_error_size = (jl_size_t)required_symbol(module,
                                               "nvJitLinkGetErrorLogSize");
    jl_error = (jl_get_t)required_symbol(module, "nvJitLinkGetErrorLog");
    jl_info_size = (jl_size_t)required_symbol(module,
                                              "nvJitLinkGetInfoLogSize");
    jl_info = (jl_get_t)required_symbol(module, "nvJitLinkGetInfoLog");
    if (!jl_create || !jl_add || !jl_complete || !jl_destroy ||
        !jl_cubin_size || !jl_cubin || !jl_error_size || !jl_error ||
        !jl_info_size || !jl_info)
        return 2;

    link_input inputs[JL_MAX_INPUTS] = {0};
    size_t input_count = 0;
    if (!parse_manifest(manifest_path, inputs, &input_count))
        return 3;
    if (!load_manifest_inputs(directory, inputs, input_count)) {
        for (size_t i = 0; i < input_count; ++i) {
            free(inputs[i].name);
            free(inputs[i].data);
        }
        return 1;
    }

    const char *options[2] = {"-arch=sm_86", "-verbose"};
    jl_handle handle = NULL;
    int result = jl_create(&handle, verbose ? 2u : 1u, options);
    if (result != 0) {
        fprintf(stderr, "ptxjit: nvJitLinkCreate failed with code %d\n", result);
    } else {
        for (size_t index = 0; index < input_count; ++index) {
            result = jl_add(handle, inputs[index].type, inputs[index].data,
                            inputs[index].size, inputs[index].name);
            if (result != 0) {
                fprintf(stderr,
                        "ptxjit: nvJitLinkAddData rejected input %zu (code %d)\n",
                        index, result);
                break;
            }
        }
        if (result == 0) {
            result = jl_complete(handle);
            if (result != 0)
                fprintf(stderr, "ptxjit: nvJitLinkComplete failed with code %d\n",
                        result);
        }
    }

    size_t cubin_size = 0;
    void *cubin = NULL;
    if (result == 0) {
        result = jl_cubin_size(handle, &cubin_size);
        if (result != 0 || cubin_size < 64 || cubin_size > CUBIN_MAX_SIZE) {
            fprintf(stderr,
                    "ptxjit: linked cubin size is invalid (%zu bytes, code %d)\n",
                    cubin_size, result);
            result = result ? result : -1;
        }
    }
    if (result == 0) {
        cubin = malloc(cubin_size);
        if (!cubin) {
            fprintf(stderr, "ptxjit: allocation failed for %zu-byte cubin\n",
                    cubin_size);
            result = -1;
        } else {
            result = jl_cubin(handle, cubin);
            if (result != 0)
                fprintf(stderr, "ptxjit: could not get linked cubin (code %d)\n",
                        result);
            else if (!nvk_cubin_elf_is_sm86(cubin, cubin_size)) {
                fprintf(stderr, "ptxjit: linked output is not an sm_86 cubin\n");
                result = -1;
            } else if (!write_file(output_path, cubin, cubin_size)) {
                result = -1;
            }
        }
    }
    free(cubin);

    if (handle) {
        print_link_log(handle, jl_info_size, jl_info, stdout);
        print_link_log(handle, jl_error_size, jl_error, stderr);
        (void)jl_destroy(&handle);
    }

    for (size_t i = 0; i < input_count; ++i) {
        free(inputs[i].name);
        free(inputs[i].data);
    }
    if (result != 0)
        return result < 0 ? 3 : 1;
    (void)printf("linked sm_86 cubin (%zu bytes)\n", cubin_size);
    return 0;
}

static bool parse_verbose(const char *value, bool *verbose_out) {
    if (strcmp(value, "--verbose") == 0) {
        *verbose_out = true;
        return true;
    }
    if (strcmp(value, "--quiet") == 0) {
        *verbose_out = false;
        return true;
    }
    return false;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--link") != 0) {
        /* Keep the original single-PTX CLI used by fixture rebuild scripts. */
        unsigned char *data = NULL;
        size_t size = 0;
        if (!read_regular_file(argv[2], PTX_MAX_SIZE, &data, &size))
            return 1;
        if (!looks_like_ptx(data, size, false)) {
            fprintf(stderr, "ptxjit: input is not PTX\n");
            free(data);
            return 1;
        }
        data[size] = '\0';
        char directory[] = "/tmp/nvk-ptxjit.XXXXXX";
        if (!mkdtemp(directory)) {
            fprintf(stderr, "ptxjit: cannot create private workspace: %s\n",
                    strerror(errno));
            free(data);
            return 3;
        }
        (void)chmod(directory, S_IRWXU);
        char manifest_path[4096] = {0};
        char input_path[4096] = {0};
        int count = snprintf(manifest_path, sizeof(manifest_path),
                             "%s/inputs.manifest", directory);
        if (count < 0 || (size_t)count >= sizeof(manifest_path)) {
            free(data);
            rmdir(directory);
            return 3;
        }
        count = snprintf(input_path, sizeof(input_path), "%s/input-0000.ptx",
                         directory);
        if (count < 0 || (size_t)count >= sizeof(input_path)) {
            free(data);
            rmdir(directory);
            return 3;
        }
        unsigned char manifest[8 + 4 + 4 + 4 + 9] = {
            'N', 'V', 'K', 'L', 'I', 'N', 'K', '1'
        };
        store_u32_le(manifest + 8, 1);
        store_u32_le(manifest + 12, JL_INPUT_PTX);
        store_u32_le(manifest + 16, 9);
        memcpy(manifest + 20, "input.ptx", 9);
        if (!write_file(manifest_path, manifest, sizeof(manifest)) ||
            !write_file(input_path, data, size + 1u)) {
            fprintf(stderr, "ptxjit: could not prepare single-input link\n");
            free(data);
            unlink(manifest_path);
            unlink(input_path);
            rmdir(directory);
            return 3;
        }
        free(data);
        int result = link_inputs(argv[1], directory, argv[3],
                                 manifest_path, false);
        unlink(input_path);
        unlink(manifest_path);
        rmdir(directory);
        return result;
    }

    bool verbose = false;
    if (argc != 7 || strcmp(argv[1], "--link") != 0 ||
        !parse_verbose(argv[2], &verbose)) {
        fprintf(stderr,
                "usage: ptxjit --link [--verbose|--quiet] <libnvJitLink.so.12> <private-dir> <output.cubin> <manifest>\n"
                "   or: ptxjit <libnvJitLink.so.12> <input.ptx> <output.cubin>\n");
        return 2;
    }
    return link_inputs(argv[3], argv[4], argv[5], argv[6], verbose);
}
