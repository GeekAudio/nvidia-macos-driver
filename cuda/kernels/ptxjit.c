/* Link bounded ordered PTX/cubin inputs using the pinned nvJitLink through
 * the repository's ELF loader. */
#include "elfhost.h"
#include "../cubin_elf.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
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
    JL_MAX_INPUTS = 64,
    JL_MAX_KERNELS_USED = 64
};

#define PTX_MAX_SIZE (64u * 1024u * 1024u)
#define CUBIN_MAX_SIZE (256u * 1024u * 1024u)
#define LINK_LOG_MAX (1024u * 1024u)
#define NAME_MAX_SIZE 255u
#define KERNEL_NAMES_MAX_SIZE (64u * 1024u)
#define OUTPUT_PATH_MAX_SIZE 4096u

/* One CLI invocation links for one physical architecture. */
static unsigned target_sm = 86;
static char arch_option[24] = "-arch=sm_86";

typedef struct link_input {
    int type;
    char *name;
    unsigned char *data;
    size_t size;
} link_input;

typedef struct kernel_name_list {
    unsigned char *storage;
    char *items[JL_MAX_KERNELS_USED];
    size_t count;
} kernel_name_list;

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
static elfhost_module *jl_module;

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

static bool ascii_alpha(unsigned char value) {
    return (value >= 'a' && value <= 'z') ||
           (value >= 'A' && value <= 'Z');
}

static bool ptx_identifier_start(unsigned char value) {
    return ascii_alpha(value) || value == '_' || value == '$';
}

static bool ptx_identifier_continue(unsigned char value) {
    return ptx_identifier_start(value) || (value >= '0' && value <= '9');
}

static bool valid_ptx_entry_name(const unsigned char *name, size_t size) {
    if (!name || size == 0 || size > NAME_MAX_SIZE ||
        !ptx_identifier_start(name[0]))
        return false;
    for (size_t index = 1; index < size; ++index)
        if (!ptx_identifier_continue(name[index]))
            return false;
    return true;
}

static bool skip_ptx_string(const unsigned char *data, size_t size,
                            size_t *offset) {
    if (!data || !offset || *offset >= size || data[*offset] != '"')
        return false;
    ++*offset;
    while (*offset < size) {
        if (data[*offset] == '\\') {
            ++*offset;
            if (*offset >= size)
                return false;
            ++*offset;
        } else if (data[*offset] == '"') {
            ++*offset;
            return true;
        } else {
            ++*offset;
        }
    }
    return false;
}

static bool validate_ptx_kernel_entries(const unsigned char *data,
                                        size_t size,
                                        const kernel_name_list *names) {
    bool found[JL_MAX_KERNELS_USED] = {false};
    size_t offset = 0;

    if (!data || !names || names->count == 0 ||
        names->count > JL_MAX_KERNELS_USED)
        return false;

    while (offset < size) {
        if (!skip_space_and_comments(data, size, &offset)) {
            fprintf(stderr, "ptxjit: malformed comment in PTX input\n");
            return false;
        }
        if (offset >= size)
            break;
        if (data[offset] == '"') {
            if (!skip_ptx_string(data, size, &offset)) {
                fprintf(stderr, "ptxjit: unterminated string in PTX input\n");
                return false;
            }
            continue;
        }

        if (data[offset] == '.' || ptx_identifier_start(data[offset])) {
            size_t token_start = offset;
            while (offset < size &&
                   (data[offset] == '.' ||
                    ptx_identifier_continue(data[offset])))
                ++offset;
            if (offset - token_start != sizeof(".entry") - 1u ||
                memcmp(data + token_start, ".entry", sizeof(".entry") - 1u))
                continue;

            if (!skip_space_and_comments(data, size, &offset) ||
                offset >= size || !ptx_identifier_start(data[offset])) {
                fprintf(stderr, "ptxjit: malformed .entry declaration\n");
                return false;
            }
            size_t entry_start = offset;
            while (offset < size && ptx_identifier_continue(data[offset]))
                ++offset;
            size_t entry_size = offset - entry_start;
            if (entry_size == 0 ||
                (offset < size && data[offset] != '(' &&
                 data[offset] != ' ' && data[offset] != '\t' &&
                 data[offset] != '\r' && data[offset] != '\n' &&
                 data[offset] != '\f' && data[offset] != '\v')) {
                fprintf(stderr, "ptxjit: malformed .entry symbol\n");
                return false;
            }

            for (size_t index = 0; index < names->count; ++index) {
                size_t requested_size = strlen(names->items[index]);
                if (entry_size != requested_size ||
                    memcmp(data + entry_start, names->items[index], entry_size))
                    continue;
                if (found[index]) {
                    fprintf(stderr, "ptxjit: duplicate .entry in PTX: %s\n",
                            names->items[index]);
                    return false;
                }
                found[index] = true;
            }
            continue;
        }
        ++offset;
    }

    for (size_t index = 0; index < names->count; ++index) {
        if (!found[index]) {
            fprintf(stderr, "ptxjit: requested kernel is not a PTX .entry: %s\n",
                    names->items[index]);
            return false;
        }
    }
    return true;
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

static bool initialize_nvjitlink_api(const char *library_path) {
    char load_error[512] = {0};
    jl_module = elfhost_load(library_path, NULL, NULL,
                             load_error, sizeof(load_error));
    if (!jl_module || elfhost_unresolved(jl_module)) {
        fprintf(stderr, "ptxjit: cannot load nvJitLink: %s\n", load_error);
        return false;
    }

    jl_create = (jl_create_t)required_symbol(jl_module, "nvJitLinkCreate");
    jl_add = (jl_add_t)required_symbol(jl_module, "nvJitLinkAddData");
    jl_complete = (jl_complete_t)required_symbol(jl_module, "nvJitLinkComplete");
    jl_destroy = (jl_destroy_t)required_symbol(jl_module, "nvJitLinkDestroy");
    jl_cubin_size = (jl_size_t)required_symbol(jl_module,
                                               "nvJitLinkGetLinkedCubinSize");
    jl_cubin = (jl_get_t)required_symbol(jl_module, "nvJitLinkGetLinkedCubin");
    jl_error_size = (jl_size_t)required_symbol(jl_module,
                                               "nvJitLinkGetErrorLogSize");
    jl_error = (jl_get_t)required_symbol(jl_module, "nvJitLinkGetErrorLog");
    jl_info_size = (jl_size_t)required_symbol(jl_module,
                                              "nvJitLinkGetInfoLogSize");
    jl_info = (jl_get_t)required_symbol(jl_module, "nvJitLinkGetInfoLog");
    return jl_create && jl_add && jl_complete && jl_destroy && jl_cubin_size &&
           jl_cubin && jl_error_size && jl_error && jl_info_size && jl_info;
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
    if (fstat(descriptor, &status) != 0) {
        fprintf(stderr, "ptxjit: cannot inspect input %s: %s\n", path,
                strerror(errno));
        close(descriptor);
        return false;
    }
    if (!S_ISREG(status.st_mode)) {
        fprintf(stderr, "ptxjit: input %s is not a regular file\n", path);
        close(descriptor);
        return false;
    }
    if (status.st_size <= 0) {
        fprintf(stderr, "ptxjit: input %s is empty\n", path);
        close(descriptor);
        return false;
    }
    if ((uint64_t)status.st_size > max_size) {
        fprintf(stderr, "ptxjit: input %s exceeds the %zu-byte size limit\n",
                path, max_size);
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

static bool read_kernel_name_list(const char *path, kernel_name_list *names) {
    unsigned char *storage = NULL;
    size_t size = 0;
    if (!path || !names)
        return false;
    memset(names, 0, sizeof(*names));
    if (!read_regular_file(path, KERNEL_NAMES_MAX_SIZE, &storage, &size))
        return false;

    size_t offset = 0;
    size_t line_number = 0;
    while (offset < size) {
        size_t end = offset;
        while (end < size && storage[end] != '\n')
            ++end;
        size_t name_size = end - offset;
        if (name_size > 0 && storage[offset + name_size - 1] == '\r')
            --name_size;

        ++line_number;
        if (name_size == 0 || name_size > NAME_MAX_SIZE ||
            memchr(storage + offset, '\0', end - offset) != NULL ||
            !valid_ptx_entry_name(storage + offset, name_size)) {
            fprintf(stderr,
                    "ptxjit: invalid PTX kernel name on line %zu\n",
                    line_number);
            free(storage);
            memset(names, 0, sizeof(*names));
            return false;
        }
        if (names->count >= JL_MAX_KERNELS_USED) {
            fprintf(stderr, "ptxjit: kernel name list exceeds %u entries\n",
                    JL_MAX_KERNELS_USED);
            free(storage);
            memset(names, 0, sizeof(*names));
            return false;
        }

        storage[offset + name_size] = '\0';
        char *name = (char *)storage + offset;
        for (size_t index = 0; index < names->count; ++index) {
            if (strcmp(names->items[index], name) == 0) {
                fprintf(stderr, "ptxjit: duplicate kernel name: %s\n", name);
                free(storage);
                memset(names, 0, sizeof(*names));
                return false;
            }
        }
        names->items[names->count++] = name;
        offset = end < size ? end + 1u : size;
    }

    if (names->count == 0) {
        fprintf(stderr, "ptxjit: kernel name list is empty\n");
        free(storage);
        memset(names, 0, sizeof(*names));
        return false;
    }
    names->storage = storage;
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
        } else if (nvk_cubin_elf_physical_sm(inputs[index].data,
                                             inputs[index].size) != target_sm) {
            fprintf(stderr, "ptxjit: input %s does not target sm_%u\n",
                    inputs[index].name, target_sm);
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

static bool write_file_atomic(const char *path, const void *data, size_t size) {
    static const char temporary_suffix[] = ".tmp.XXXXXX";
    if (!path || !data) {
        fprintf(stderr, "ptxjit: invalid atomic output request\n");
        return false;
    }
    size_t path_size = strlen(path);
    if (path_size == 0 || path_size >= OUTPUT_PATH_MAX_SIZE ||
        path_size > OUTPUT_PATH_MAX_SIZE - sizeof(temporary_suffix)) {
        fprintf(stderr, "ptxjit: output path is too long\n");
        return false;
    }
    char *temporary_path = malloc(path_size + sizeof(temporary_suffix));
    if (!temporary_path) {
        fprintf(stderr, "ptxjit: out of memory creating temporary output path\n");
        return false;
    }
    memcpy(temporary_path, path, path_size);
    memcpy(temporary_path + path_size, temporary_suffix,
           sizeof(temporary_suffix));

    int descriptor = mkstemp(temporary_path);
    if (descriptor < 0) {
        fprintf(stderr, "ptxjit: cannot create temporary output for %s: %s\n",
                path, strerror(errno));
        free(temporary_path);
        return false;
    }
    bool success = true;
    if (fcntl(descriptor, F_SETFD, FD_CLOEXEC) != 0 ||
        fchmod(descriptor, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH) != 0) {
        fprintf(stderr, "ptxjit: cannot set temporary output metadata: %s\n",
                strerror(errno));
        success = false;
    }

    const unsigned char *bytes = data;
    size_t written = 0;
    while (success && written < size) {
        ssize_t amount = write(descriptor, bytes + written, size - written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            fprintf(stderr, "ptxjit: could not write temporary cubin: %s\n",
                    amount < 0 ? strerror(errno) : "short write");
            success = false;
            break;
        }
        written += (size_t)amount;
    }
    if (success && fsync(descriptor) != 0) {
        fprintf(stderr, "ptxjit: could not sync temporary cubin: %s\n",
                strerror(errno));
        success = false;
    }
    if (close(descriptor) != 0) {
        fprintf(stderr, "ptxjit: could not close temporary cubin: %s\n",
                strerror(errno));
        success = false;
    }
    if (success && rename(temporary_path, path) != 0) {
        fprintf(stderr, "ptxjit: could not atomically replace cubin %s: %s\n",
                path, strerror(errno));
        success = false;
    }
    if (!success)
        unlink(temporary_path);
    free(temporary_path);
    return success;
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

static int link_loaded_inputs(const char *output_path,
                              const link_input *inputs,
                              size_t input_count,
                              const char **options,
                              size_t option_count,
                              bool atomic_output,
                              size_t *cubin_size_out) {
    if (!output_path || !inputs || input_count == 0 || !options ||
        option_count == 0 || option_count > UINT_MAX || !cubin_size_out) {
        fprintf(stderr, "ptxjit: invalid prepared nvJitLink request\n");
        return 3;
    }

    jl_handle handle = NULL;
    int result = jl_create(&handle, (unsigned)option_count, options);
    if (result != 0) {
        fprintf(stderr, "ptxjit: nvJitLinkCreate failed with code %d\n", result);
    } else if (!handle) {
        fprintf(stderr, "ptxjit: nvJitLinkCreate returned an empty handle\n");
        result = -1;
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
    unsigned char *cubin = NULL;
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
            else if (nvk_cubin_elf_physical_sm(cubin, cubin_size) != target_sm) {
                fprintf(stderr, "ptxjit: linked output does not target sm_%u\n", target_sm);
                result = -1;
            }
        }
    }

    if (handle) {
        print_link_log(handle, jl_info_size, jl_info, stdout);
        print_link_log(handle, jl_error_size, jl_error, stderr);
        int destroy_result = jl_destroy(&handle);
        if (destroy_result != 0) {
            fprintf(stderr, "ptxjit: nvJitLinkDestroy failed with code %d\n",
                    destroy_result);
            if (result == 0)
                result = destroy_result;
        }
    }

    if (result == 0) {
        bool written = atomic_output
                           ? write_file_atomic(output_path, cubin, cubin_size)
                           : write_file(output_path, cubin, cubin_size);
        if (!written)
            result = -1;
    }
    free(cubin);
    if (result != 0)
        return result < 0 ? 3 : 1;
    *cubin_size_out = cubin_size;
    return 0;
}

static int link_inputs(const char *library_path, const char *directory,
                       const char *output_path, const char *manifest_path,
                       bool verbose, bool generate_debug_info,
                       bool generate_line_info, bool has_max_registers,
                       uint32_t max_registers) {
    if (!initialize_nvjitlink_api(library_path))
        return 2;

    const char *options[5];
    char max_registers_option[48];
    size_t option_count = 0;
    options[option_count++] = arch_option;
    if (verbose)
        options[option_count++] = "-verbose";
    if (generate_debug_info)
        options[option_count++] = "-g";
    if (generate_line_info)
        options[option_count++] = "-lineinfo";
    if (has_max_registers) {
        int count = snprintf(max_registers_option, sizeof(max_registers_option),
                             "-maxrregcount=%u", max_registers);
        if (count < 0 || (size_t)count >= sizeof(max_registers_option)) {
            fprintf(stderr, "ptxjit: cannot format maximum register count\n");
            return 3;
        }
        options[option_count++] = max_registers_option;
    }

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
    size_t cubin_size = 0;
    int result = link_loaded_inputs(output_path, inputs, input_count, options,
                                    option_count, false, &cubin_size);

    for (size_t i = 0; i < input_count; ++i) {
        free(inputs[i].name);
        free(inputs[i].data);
    }
    if (result != 0)
        return result;
    (void)printf("linked sm_%u cubin (%zu bytes)\n", target_sm, cubin_size);
    return 0;
}

static int link_ptx_kernels_used(const char *library_path,
                                 const char *input_path,
                                 const char *output_path,
                                 const char *names_path) {
    unsigned char *ptx = NULL;
    size_t ptx_size = 0;
    kernel_name_list names = {0};
    const char **options = NULL;
    char **owned_options = NULL;
    size_t cubin_size = 0;
    int exit_status = 1;

    if (!read_regular_file(input_path, PTX_MAX_SIZE, &ptx, &ptx_size))
        goto cleanup;
    if (!looks_like_ptx(ptx, ptx_size, false)) {
        fprintf(stderr, "ptxjit: input is not valid PTX\n");
        goto cleanup;
    }
    ptx[ptx_size] = '\0';
    if (!read_kernel_name_list(names_path, &names) ||
        !validate_ptx_kernel_entries(ptx, ptx_size, &names))
        goto cleanup;

    if (!initialize_nvjitlink_api(library_path)) {
        exit_status = 2;
        goto cleanup;
    }

    size_t option_count = names.count + 2u;
    options = calloc(option_count, sizeof(*options));
    owned_options = calloc(names.count, sizeof(*owned_options));
    if (!options || !owned_options) {
        fprintf(stderr, "ptxjit: out of memory building nvJitLink options\n");
        exit_status = 3;
        goto cleanup;
    }
    options[0] = arch_option;
    options[1] = "-verbose";
    const size_t option_prefix_size = sizeof("-kernels-used=") - 1u;
    for (size_t index = 0; index < names.count; ++index) {
        size_t name_size = strlen(names.items[index]);
        if (name_size > SIZE_MAX - option_prefix_size - 1u) {
            fprintf(stderr, "ptxjit: kernel option length overflow\n");
            exit_status = 3;
            goto cleanup;
        }
        size_t option_size = option_prefix_size + name_size;
        owned_options[index] = malloc(option_size + 1u);
        if (!owned_options[index]) {
            fprintf(stderr, "ptxjit: out of memory building kernel option\n");
            exit_status = 3;
            goto cleanup;
        }
        memcpy(owned_options[index], "-kernels-used=", option_prefix_size);
        memcpy(owned_options[index] + option_prefix_size,
               names.items[index], name_size + 1u);
        options[index + 2u] = owned_options[index];
    }

    link_input input = {
        .type = JL_INPUT_PTX,
        .name = "kernels-used.ptx",
        .data = ptx,
        .size = ptx_size + 1u,
    };
    int result = link_loaded_inputs(output_path, &input, 1, options,
                                    option_count, true, &cubin_size);
    if (result != 0) {
        exit_status = result;
        goto cleanup;
    }
    (void)printf("linked selected sm_%u cubin (%zu bytes, %zu kernels)\n",
                 target_sm, cubin_size, names.count);
    exit_status = 0;

cleanup:
    if (owned_options) {
        for (size_t index = 0; index < names.count; ++index)
            free(owned_options[index]);
    }
    free(owned_options);
    free(options);
    free(names.storage);
    free(ptx);
    return exit_status;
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

static bool parse_compile_flag(const char *value, const char *enabled,
                              const char *disabled, bool *enabled_out) {
    if (strcmp(value, enabled) == 0) {
        *enabled_out = true;
        return true;
    }
    if (strcmp(value, disabled) == 0) {
        *enabled_out = false;
        return true;
    }
    return false;
}

static bool parse_max_registers(const char *argument, uint32_t *registers_out) {
    static const char prefix[] = "--max-registers=";
    if (strncmp(argument, prefix, sizeof(prefix) - 1u) != 0)
        return false;
    const char *value = argument + sizeof(prefix) - 1u;
    if (!value[0])
        return false;
    uint32_t registers = 0;
    for (const char *cursor = value; *cursor; ++cursor) {
        if (*cursor < '0' || *cursor > '9')
            return false;
        unsigned int digit = (unsigned int)(*cursor - '0');
        if (registers > (UINT32_MAX - digit) / 10u)
            return false;
        registers = registers * 10u + digit;
    }
    *registers_out = registers;
    return true;
}

int main(int argc, char **argv) {
    if (argc > 1 && strncmp(argv[1], "--arch=", 7) == 0) {
        if (strcmp(argv[1], "--arch=sm_89") == 0)
            target_sm = 89;
        else if (strcmp(argv[1], "--arch=sm_120") == 0)
            target_sm = 120;
        else if (strcmp(argv[1], "--arch=sm_86") != 0) {
            fprintf(stderr, "ptxjit: unsupported architecture %s\n", argv[1] + 7);
            return 2;
        }
        snprintf(arch_option, sizeof(arch_option), "-arch=sm_%u", target_sm);
        memmove(argv + 1, argv + 2, (size_t)(argc - 1) * sizeof(*argv));
        --argc;
    }

    if (argc == 6 && strcmp(argv[1], "--kernels-used") == 0)
        return link_ptx_kernels_used(argv[2], argv[3], argv[4], argv[5]);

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
                                 manifest_path, false, false, false, false, 0);
        unlink(input_path);
        unlink(manifest_path);
        rmdir(directory);
        return result;
    }

    bool verbose = false;
    bool generate_debug_info = false;
    bool generate_line_info = false;
    uint32_t max_registers = 0;
    bool has_extended_options = argc == 9 || argc == 10;
    bool has_register_option = argc == 10;
    bool valid_options = has_extended_options
        ? parse_compile_flag(argv[3], "--debug-info", "--no-debug-info",
                             &generate_debug_info) &&
          parse_compile_flag(argv[4], "--line-info", "--no-line-info",
                             &generate_line_info) &&
          (!has_register_option ||
           parse_max_registers(argv[5], &max_registers))
        : argc == 7;
    if ((argc != 7 && !has_extended_options) ||
        strcmp(argv[1], "--link") != 0 ||
        !parse_verbose(argv[2], &verbose) || !valid_options) {
        fprintf(stderr,
                "usage: ptxjit [--arch=sm_NN] --link [--verbose|--quiet] [--debug-info|--no-debug-info] [--line-info|--no-line-info] [--max-registers=<N>] <libnvJitLink.so.12> <private-dir> <output.cubin> <manifest>\n"
                "   or: ptxjit [--arch=sm_NN] --kernels-used <libnvJitLink.so.12> <input.ptx> <output.cubin> <names.txt>\n"
                "   or: ptxjit [--arch=sm_NN] <libnvJitLink.so.12> <input.ptx> <output.cubin>\n");
        return 2;
    }
    if (has_register_option)
        return link_inputs(argv[6], argv[7], argv[8], argv[9], verbose,
                           generate_debug_info, generate_line_info,
                           true, max_registers);
    if (has_extended_options)
        return link_inputs(argv[5], argv[6], argv[7], argv[8], verbose,
                           generate_debug_info, generate_line_info, false, 0);
    return link_inputs(argv[3], argv[4], argv[5], argv[6], verbose,
                       false, false, false, 0);
}
