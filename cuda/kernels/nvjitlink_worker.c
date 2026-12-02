/* Stateful helper for the isolated NVIDIA nvJitLink ELF backend.
 * The parent owns the framed socket protocol; this process owns one original
 * NVIDIA nvJitLinkHandle for its entire lifetime. */
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include <nvJitLink.h>
#include "../nvjitlink_internal.h"
#include "../nvjitlink_wire.h"
#include "nvvm_locale.h"

#include "../../dlss/elfhost.h"

#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define NVK_NVJITLINK_MAX_REQUEST_BYTES \
    ((uint64_t)NVK_NVJITLINK_MAX_INPUT_BYTES + UINT64_C(2) * 1024u * 1024u)
#define NVK_NVJITLINK_MAX_DIAGNOSTIC_BYTES 8192u

typedef nvJitLinkResult (*nvjitlink_create_fn)(nvJitLinkHandle *, uint32_t,
                                                const char **);
typedef nvJitLinkResult (*nvjitlink_destroy_fn)(nvJitLinkHandle *);
typedef nvJitLinkResult (*nvjitlink_add_data_fn)(nvJitLinkHandle,
                                                  nvJitLinkInputType,
                                                  const void *, size_t,
                                                  const char *);
typedef nvJitLinkResult (*nvjitlink_add_file_fn)(nvJitLinkHandle,
                                                  nvJitLinkInputType,
                                                  const char *);
typedef nvJitLinkResult (*nvjitlink_complete_fn)(nvJitLinkHandle);
typedef nvJitLinkResult (*nvjitlink_size_fn)(nvJitLinkHandle, size_t *);
typedef nvJitLinkResult (*nvjitlink_get_cubin_fn)(nvJitLinkHandle, void *);
typedef nvJitLinkResult (*nvjitlink_get_ptx_fn)(nvJitLinkHandle, char *);
typedef nvJitLinkResult (*nvjitlink_get_log_fn)(nvJitLinkHandle, char *);
typedef nvJitLinkResult (*nvjitlink_version_fn)(unsigned int *, unsigned int *);

struct nvjitlink_api {
    nvjitlink_create_fn create;
    nvjitlink_destroy_fn destroy;
    nvjitlink_add_data_fn add_data;
    nvjitlink_add_file_fn add_file;
    nvjitlink_complete_fn complete;
    nvjitlink_size_fn cubin_size;
    nvjitlink_get_cubin_fn cubin;
    nvjitlink_size_fn ptx_size;
    nvjitlink_get_ptx_fn ptx;
    nvjitlink_size_fn error_log_size;
    nvjitlink_get_log_fn error_log;
    nvjitlink_size_fn info_log_size;
    nvjitlink_get_log_fn info_log;
    nvjitlink_version_fn version;
};

struct nvjitlink_server {
    elfhost_module *module;
    struct nvk_nvvm_locale_context locale;
    bool locale_initialized;
    struct nvjitlink_api api;
    nvJitLinkHandle handle;
    char **options;
    uint32_t option_count;
    bool options_are_null;
    struct {
        void *data;
        char *name;
    } retained[NVK_NVJITLINK_MAX_INPUTS];
    size_t input_count;
    size_t retained_bytes;
};

struct nvjitlink_input {
    int fd;
    uint64_t remaining;
};

static int input_read(struct nvjitlink_input *input, void *buffer, size_t size)
{
    if (!input || size > input->remaining ||
        !nvk_nvjitlink_wire_read_full(input->fd, buffer, size))
        return 0;
    input->remaining -= (uint64_t)size;
    return 1;
}

static int input_u32(struct nvjitlink_input *input, uint32_t *value)
{
    unsigned char bytes[4];
    if (!input_read(input, bytes, sizeof(bytes)) || !value)
        return 0;
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    return 1;
}

static int input_i32(struct nvjitlink_input *input, int32_t *value)
{
    uint32_t raw;
    if (!value || !input_u32(input, &raw))
        return 0;
    *value = (int32_t)raw;
    return 1;
}

static int input_u64(struct nvjitlink_input *input, uint64_t *value)
{
    unsigned char bytes[8];
    if (!input_read(input, bytes, sizeof(bytes)) || !value)
        return 0;
    *value = (uint64_t)bytes[0] | ((uint64_t)bytes[1] << 8) |
             ((uint64_t)bytes[2] << 16) | ((uint64_t)bytes[3] << 24) |
             ((uint64_t)bytes[4] << 32) | ((uint64_t)bytes[5] << 40) |
             ((uint64_t)bytes[6] << 48) | ((uint64_t)bytes[7] << 56);
    return 1;
}

static char *input_string(struct nvjitlink_input *input,
                          uint32_t size,
                          size_t maximum,
                          bool allow_null,
                          bool *is_null)
{
    if (is_null)
        *is_null = false;
    if (size == UINT32_MAX) {
        if (!allow_null)
            return NULL;
        if (is_null)
            *is_null = true;
        return NULL;
    }
    if (size > maximum)
        return NULL;
    char *string = malloc((size_t)size + 1u);
    if (!string)
        return NULL;
    if (!input_read(input, string, size) || memchr(string, '\0', size)) {
        free(string);
        return NULL;
    }
    string[size] = '\0';
    return string;
}

static bool send_response(int fd,
                          uint32_t operation,
                          uint32_t transport_status,
                          int32_t vendor_result,
                          const void *payload,
                          uint64_t payload_size)
{
    return nvk_nvjitlink_wire_write_full(
               fd, NVK_NVJITLINK_WIRE_RESPONSE_MAGIC,
               NVK_NVJITLINK_WIRE_HEADER_SIZE - 16u) &&
           nvk_nvjitlink_wire_write_u32(fd, NVK_NVJITLINK_WIRE_VERSION) &&
           nvk_nvjitlink_wire_write_u32(fd, operation) &&
           nvk_nvjitlink_wire_write_u32(fd, transport_status) &&
           nvk_nvjitlink_wire_write_i32(fd, vendor_result) &&
           nvk_nvjitlink_wire_write_u64(fd, payload_size) &&
           nvk_nvjitlink_wire_write_full(fd, payload, (size_t)payload_size);
}

static bool send_error(int fd,
                       uint32_t operation,
                       uint32_t transport_status,
                       const char *message)
{
    char diagnostic[NVK_NVJITLINK_MAX_DIAGNOSTIC_BYTES];
    size_t size;
    if (!message)
        message = "nvJitLink worker error";
    size = strnlen(message, sizeof(diagnostic) - 1u);
    memcpy(diagnostic, message, size);
    diagnostic[size] = '\0';
    return send_response(fd, operation, transport_status, -1,
                         diagnostic, (uint64_t)size + 1u);
}

static bool load_symbol(elfhost_module *module,
                        const char *name,
                        void *destination,
                        size_t destination_size)
{
    void *symbol = elfhost_sym(module, name);
    if (!symbol || destination_size != sizeof(symbol))
        return false;
    memcpy(destination, &symbol, sizeof(symbol));
    return true;
}

#define LOAD_NVJITLINK(field, name)                                      \
    do {                                                                  \
        if (!load_symbol(server->module, name, &server->api.field,         \
                         sizeof(server->api.field))) {                    \
            (void)snprintf(error, error_capacity,                         \
                           "official libnvJitLink lacks export %s", name); \
            return false;                                                 \
        }                                                                 \
    } while (0)

static void unload_vendor(struct nvjitlink_server *server)
{
    if (!server)
        return;
    if (server->locale_initialized) {
        nvk_nvvm_locale_destroy(&server->locale);
        memset(&server->locale, 0, sizeof(server->locale));
        server->locale_initialized = false;
    }
}

static bool load_vendor(struct nvjitlink_server *server,
                        const char *library_path,
                        char *error,
                        size_t error_capacity)
{
    char canonical[PATH_MAX];
    struct stat info;
    if (!server || !library_path || library_path[0] != '/' ||
        strnlen(library_path, PATH_MAX) >= PATH_MAX ||
        !realpath(library_path, canonical) ||
        stat(canonical, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_size <= 0) {
        (void)snprintf(error, error_capacity,
                       "nvJitLink library path is not an accessible absolute file");
        return false;
    }
    if (setenv("ELFHOST_PATH", "", 1) != 0) {
        (void)snprintf(error, error_capacity,
                       "cannot constrain ELFHOST_PATH: %s", strerror(errno));
        return false;
    }
    memset(&server->locale, 0, sizeof(server->locale));
    errno = 0;
    if (nvk_nvvm_locale_init(&server->locale) != 0) {
        (void)snprintf(error, error_capacity,
                       "cannot initialize the C-locale bridge: %s",
                       errno ? strerror(errno) : "initialization failed");
        return false;
    }
    server->locale_initialized = true;

    char loader_error[1024] = {0};
    server->module = elfhost_load_with_overrides(
        canonical, nvk_nvvm_locale_resolve, &server->locale,
        loader_error, sizeof(loader_error));
    if (!server->module) {
        (void)snprintf(error, error_capacity,
                       "could not load NVIDIA libnvJitLink: %s",
                       loader_error[0] ? loader_error : "ELF loader failure");
        unload_vendor(server);
        return false;
    }
    int unresolved = elfhost_unresolved(server->module);
    if (unresolved != 0) {
        (void)snprintf(error, error_capacity,
                       "libnvJitLink has %d unresolved ELF imports", unresolved);
        unload_vendor(server);
        return false;
    }
    LOAD_NVJITLINK(create, "__nvJitLinkCreate_12_9");
    LOAD_NVJITLINK(destroy, "__nvJitLinkDestroy_12_9");
    LOAD_NVJITLINK(add_data, "__nvJitLinkAddData_12_9");
    LOAD_NVJITLINK(add_file, "__nvJitLinkAddFile_12_9");
    LOAD_NVJITLINK(complete, "__nvJitLinkComplete_12_9");
    LOAD_NVJITLINK(cubin_size, "__nvJitLinkGetLinkedCubinSize_12_9");
    LOAD_NVJITLINK(cubin, "__nvJitLinkGetLinkedCubin_12_9");
    LOAD_NVJITLINK(ptx_size, "__nvJitLinkGetLinkedPtxSize_12_9");
    LOAD_NVJITLINK(ptx, "__nvJitLinkGetLinkedPtx_12_9");
    LOAD_NVJITLINK(error_log_size, "__nvJitLinkGetErrorLogSize_12_9");
    LOAD_NVJITLINK(error_log, "__nvJitLinkGetErrorLog_12_9");
    LOAD_NVJITLINK(info_log_size, "__nvJitLinkGetInfoLogSize_12_9");
    LOAD_NVJITLINK(info_log, "__nvJitLinkGetInfoLog_12_9");
    LOAD_NVJITLINK(version, "nvJitLinkVersion");
    return true;
}

#undef LOAD_NVJITLINK

static bool input_done(const struct nvjitlink_input *input)
{
    return input && input->remaining == 0;
}

static bool input_path(struct nvjitlink_input *input,
                       char **path,
                       bool *is_null)
{
    uint32_t size;
    if (!path || !is_null || !input_u32(input, &size))
        return false;
    *is_null = false;
    if (size == UINT32_MAX) {
        *path = NULL;
        *is_null = true;
        return true;
    }
    if (size > NVK_NVJITLINK_MAX_FILE_NAME_BYTES)
        return false;
    *path = input_string(input, size, NVK_NVJITLINK_MAX_FILE_NAME_BYTES,
                         false, NULL);
    return *path != NULL;
}

static uint32_t size_limit_for_blob(uint32_t blob)
{
    switch (blob) {
    case NVK_NVJITLINK_BLOB_CUBIN:
        return 1;
    case NVK_NVJITLINK_BLOB_PTX:
        return 2;
    case NVK_NVJITLINK_BLOB_ERROR_LOG:
    case NVK_NVJITLINK_BLOB_INFO_LOG:
        return 3;
    default:
        return 0;
    }
}

static nvJitLinkResult get_blob_size(struct nvjitlink_server *server,
                                     uint32_t blob,
                                     size_t *size)
{
    switch (blob) {
    case NVK_NVJITLINK_BLOB_CUBIN:
        return server->api.cubin_size(server->handle, size);
    case NVK_NVJITLINK_BLOB_PTX:
        return server->api.ptx_size(server->handle, size);
    case NVK_NVJITLINK_BLOB_ERROR_LOG:
        return server->api.error_log_size(server->handle, size);
    case NVK_NVJITLINK_BLOB_INFO_LOG:
        return server->api.info_log_size(server->handle, size);
    default:
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
}

static nvJitLinkResult get_blob_data(struct nvjitlink_server *server,
                                     uint32_t blob,
                                     void *buffer)
{
    switch (blob) {
    case NVK_NVJITLINK_BLOB_CUBIN:
        return server->api.cubin(server->handle, buffer);
    case NVK_NVJITLINK_BLOB_PTX:
        return server->api.ptx(server->handle, buffer);
    case NVK_NVJITLINK_BLOB_ERROR_LOG:
        return server->api.error_log(server->handle, buffer);
    case NVK_NVJITLINK_BLOB_INFO_LOG:
        return server->api.info_log(server->handle, buffer);
    default:
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
}

static bool process_open(int fd,
                         struct nvjitlink_input *input,
                         struct nvjitlink_server *server)
{
    uint32_t path_size, option_count, options_are_null;
    if (!input_u32(input, &path_size) || path_size == UINT32_MAX ||
        path_size == 0 || path_size > PATH_MAX - 1u ||
        !input_u32(input, &option_count) ||
        option_count > NVK_NVJITLINK_MAX_OPTIONS ||
        !input_u32(input, &options_are_null) || options_are_null > 1u)
        return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink open request");
    char *path = input_string(input, path_size, PATH_MAX - 1u, false, NULL);
    if (!path || path[0] != '/') {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "nvJitLink library path must be absolute");
    }
    server->options_are_null = options_are_null != 0;
    server->option_count = option_count;
    if (!server->options_are_null) {
        server->options = calloc(option_count ? option_count : 1u,
                                 sizeof(*server->options));
        if (!server->options) {
            free(path);
            return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                              NVK_NVJITLINK_WIRE_OUT_OF_MEMORY,
                              "out of memory receiving nvJitLink options");
        }
    }
    size_t total_options = 0;
    if (server->options_are_null && input->remaining != 0) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "null nvJitLink options array has trailing bytes");
    }
    for (uint32_t index = 0; !server->options_are_null &&
                              index < option_count; ++index) {
        uint32_t size;
        if (!input_u32(input, &size)) {
            free(path);
            return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                              NVK_NVJITLINK_WIRE_ERROR,
                              "truncated nvJitLink options");
        }
        bool is_null = false;
        char *option = input_string(input, size,
                                    NVK_NVJITLINK_MAX_OPTION_BYTES,
                                    true, &is_null);
        if (!is_null && !option) {
            free(path);
            return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                              NVK_NVJITLINK_WIRE_ERROR,
                              "invalid nvJitLink option string");
        }
        size_t option_size = is_null ? 0u : (size_t)size;
        if (option_size > NVK_NVJITLINK_MAX_TOTAL_OPTION_BYTES - total_options) {
            free(option);
            free(path);
            return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                              NVK_NVJITLINK_WIRE_ERROR,
                              "nvJitLink options exceed transport limits");
        }
        total_options += option_size;
        server->options[index] = option;
    }
    if (!input_done(input)) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "nvJitLink open request has trailing bytes");
    }

    char error[2048] = {0};
    if (!load_vendor(server, path, error, sizeof(error))) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_OPEN,
                          NVK_NVJITLINK_WIRE_UNAVAILABLE,
                          error[0] ? error : "nvJitLink backend unavailable");
    }
    free(path);
    nvJitLinkResult result = server->api.create(
        &server->handle, option_count,
        server->options_are_null ? NULL : (const char **)server->options);
    uint32_t has_handle = server->handle ? 1u : 0u;
    unsigned char handle_flag[4] = {
        (unsigned char)has_handle, (unsigned char)(has_handle >> 8),
        (unsigned char)(has_handle >> 16), (unsigned char)(has_handle >> 24),
    };
    bool sent = send_response(fd, NVK_NVJITLINK_WIRE_OPEN,
                              NVK_NVJITLINK_WIRE_SUCCESS,
                              (int32_t)result, handle_flag,
                              sizeof(handle_flag));
    if (!server->handle) {
        unload_vendor(server);
    }
    return sent;
}

static bool process_version(int fd,
                            struct nvjitlink_input *input,
                            struct nvjitlink_server *server)
{
    char *path = NULL;
    bool is_null = false;
    if (!input_path(input, &path, &is_null) || is_null || !input_done(input)) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_QUERY_VERSION,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink version request");
    }
    char error[2048] = {0};
    if (!load_vendor(server, path, error, sizeof(error))) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_QUERY_VERSION,
                          NVK_NVJITLINK_WIRE_UNAVAILABLE,
                          error[0] ? error : "nvJitLink backend unavailable");
    }
    free(path);
    unsigned int major = 0, minor = 0;
    nvJitLinkResult result = server->api.version(&major, &minor);
    unsigned char version[8] = {
        (unsigned char)major, (unsigned char)(major >> 8),
        (unsigned char)(major >> 16), (unsigned char)(major >> 24),
        (unsigned char)minor, (unsigned char)(minor >> 8),
        (unsigned char)(minor >> 16), (unsigned char)(minor >> 24),
    };
    bool sent = send_response(fd, NVK_NVJITLINK_WIRE_QUERY_VERSION,
                              NVK_NVJITLINK_WIRE_SUCCESS,
                              (int32_t)result,
                              result == NVJITLINK_SUCCESS ? version : NULL,
                              result == NVJITLINK_SUCCESS ? sizeof(version) : 0);
    unload_vendor(server);
    return sent;
}

static bool process_add_data(int fd,
                             struct nvjitlink_input *input,
                             struct nvjitlink_server *server)
{
    int32_t type;
    uint64_t wire_size;
    uint32_t is_null, name_size;
    if (!input_i32(input, &type) || !input_u64(input, &wire_size) ||
        wire_size > NVK_NVJITLINK_MAX_INPUT_BYTES ||
        !input_u32(input, &is_null) || is_null > 1u ||
        !input_u32(input, &name_size))
        return send_error(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink AddData request");
    bool name_is_null = false;
    char *name = input_string(input, name_size,
                              NVK_NVJITLINK_MAX_FILE_NAME_BYTES,
                              true, &name_is_null);
    if (!name_is_null && !name)
        return send_error(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink AddData name");
    if (server->input_count >= NVK_NVJITLINK_MAX_INPUTS ||
        (size_t)wire_size > NVK_NVJITLINK_MAX_TOTAL_INPUT_BYTES -
                                server->retained_bytes) {
        free(name);
        return send_error(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "nvJitLink inputs exceed transport limits");
    }
    void *data = NULL;
    if (!is_null) {
        size_t alloc_size = wire_size ? (size_t)wire_size : 1u;
        data = malloc(alloc_size);
        if (!data) {
            free(name);
            return send_error(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                              NVK_NVJITLINK_WIRE_OUT_OF_MEMORY,
                              "out of memory receiving nvJitLink input");
        }
        if (!input_read(input, data, (size_t)wire_size)) {
            free(data);
            free(name);
            return send_error(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                              NVK_NVJITLINK_WIRE_ERROR,
                              "truncated nvJitLink AddData payload");
        }
    }
    if (!input_done(input)) {
        free(data);
        free(name);
        return send_error(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "nvJitLink AddData request has trailing bytes");
    }
    nvJitLinkResult result = server->api.add_data(
        server->handle, (nvJitLinkInputType)type, data, (size_t)wire_size,
        name_is_null ? NULL : name);
    if (result == NVJITLINK_SUCCESS) {
        server->retained[server->input_count].data = data;
        server->retained[server->input_count].name = name;
        ++server->input_count;
        name = NULL;
        server->retained_bytes += (size_t)wire_size;
    } else {
        free(data);
    }
    free(name);
    return send_response(fd, NVK_NVJITLINK_WIRE_ADD_DATA,
                         NVK_NVJITLINK_WIRE_SUCCESS,
                         (int32_t)result, NULL, 0);
}

static bool process_add_file(int fd,
                             struct nvjitlink_input *input,
                             struct nvjitlink_server *server)
{
    int32_t type;
    char *path = NULL;
    bool is_null = false;
    if (!input_i32(input, &type) || !input_path(input, &path, &is_null) ||
        !input_done(input)) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_ADD_FILE,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink AddFile request");
    }
    if (server->input_count >= NVK_NVJITLINK_MAX_INPUTS) {
        free(path);
        return send_error(fd, NVK_NVJITLINK_WIRE_ADD_FILE,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "nvJitLink input count exceeds transport limits");
    }
    nvJitLinkResult result = server->api.add_file(
        server->handle, (nvJitLinkInputType)type, is_null ? NULL : path);
    if (result == NVJITLINK_SUCCESS) {
        server->retained[server->input_count].data = NULL;
        server->retained[server->input_count].name = path;
        ++server->input_count;
        path = NULL;
    }
    free(path);
    return send_response(fd, NVK_NVJITLINK_WIRE_ADD_FILE,
                         NVK_NVJITLINK_WIRE_SUCCESS,
                         (int32_t)result, NULL, 0);
}

static bool process_get_size(int fd,
                             uint32_t op,
                             struct nvjitlink_input *input,
                             struct nvjitlink_server *server)
{
    uint32_t blob;
    if (!input_u32(input, &blob) || !input_done(input) ||
        size_limit_for_blob(blob) == 0)
        return send_error(fd, op, NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink blob kind");
    size_t size = 0;
    nvJitLinkResult result = get_blob_size(server, blob, &size);
    unsigned char bytes[8] = {
        (unsigned char)((uint64_t)size),
        (unsigned char)((uint64_t)size >> 8),
        (unsigned char)((uint64_t)size >> 16),
        (unsigned char)((uint64_t)size >> 24),
        (unsigned char)((uint64_t)size >> 32),
        (unsigned char)((uint64_t)size >> 40),
        (unsigned char)((uint64_t)size >> 48),
        (unsigned char)((uint64_t)size >> 56),
    };
    return send_response(fd, op, NVK_NVJITLINK_WIRE_SUCCESS,
                         (int32_t)result,
                         result == NVJITLINK_SUCCESS ? bytes : NULL,
                         result == NVJITLINK_SUCCESS ? sizeof(bytes) : 0);
}

static bool process_get_blob(int fd,
                             struct nvjitlink_input *input,
                             struct nvjitlink_server *server)
{
    uint32_t blob;
    if (!input_u32(input, &blob) || !input_done(input) ||
        size_limit_for_blob(blob) == 0)
        return send_error(fd, NVK_NVJITLINK_WIRE_GET_BLOB,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "invalid nvJitLink blob kind");
    size_t size = 0;
    nvJitLinkResult result = get_blob_size(server, blob, &size);
    if (result != NVJITLINK_SUCCESS)
        return send_response(fd, NVK_NVJITLINK_WIRE_GET_BLOB,
                             NVK_NVJITLINK_WIRE_SUCCESS,
                             (int32_t)result, NULL, 0);
    uint32_t limit = size_limit_for_blob(blob);
    size_t maximum = limit == 1u ? NVK_NVJITLINK_MAX_CUBIN_BYTES
                      : limit == 2u ? NVK_NVJITLINK_MAX_PTX_BYTES
                                    : NVK_NVJITLINK_MAX_LOG_BYTES;
    if (size > maximum)
        return send_error(fd, NVK_NVJITLINK_WIRE_GET_BLOB,
                          NVK_NVJITLINK_WIRE_ERROR,
                          "nvJitLink output exceeds transport limits");
    bool empty_log = size == 0 &&
                     (blob == NVK_NVJITLINK_BLOB_ERROR_LOG ||
                      blob == NVK_NVJITLINK_BLOB_INFO_LOG);
    size_t output_size = empty_log ? 1u : size;
    unsigned char *bytes = malloc(output_size ? output_size : 1u);
    if (!bytes)
        return send_error(fd, NVK_NVJITLINK_WIRE_GET_BLOB,
                          NVK_NVJITLINK_WIRE_OUT_OF_MEMORY,
                          "out of memory receiving nvJitLink output");
    result = get_blob_data(server, blob, bytes);
    bool sent = send_response(fd, NVK_NVJITLINK_WIRE_GET_BLOB,
                              NVK_NVJITLINK_WIRE_SUCCESS,
                              (int32_t)result,
                              result == NVJITLINK_SUCCESS ? bytes : NULL,
                              result == NVJITLINK_SUCCESS
                                  ? (uint64_t)output_size : 0);
    free(bytes);
    return sent;
}

static bool read_request_header(int fd,
                                uint32_t *operation,
                                struct nvjitlink_input *input)
{
    unsigned char magic[NVK_NVJITLINK_WIRE_HEADER_SIZE - 16u];
    uint32_t version;
    uint64_t size;
    if (!nvk_nvjitlink_wire_read_full(fd, magic, sizeof(magic)) ||
        memcmp(magic, NVK_NVJITLINK_WIRE_REQUEST_MAGIC, sizeof(magic)) != 0 ||
        !nvk_nvjitlink_wire_read_u32(fd, &version) ||
        version != NVK_NVJITLINK_WIRE_VERSION ||
        !nvk_nvjitlink_wire_read_u32(fd, operation) ||
        !nvk_nvjitlink_wire_read_u64(fd, &size) ||
        size > NVK_NVJITLINK_MAX_REQUEST_BYTES)
        return false;
    input->fd = fd;
    input->remaining = size;
    return true;
}

static int serve(int fd)
{
    struct nvjitlink_server server;
    bool opened = false;
    memset(&server, 0, sizeof(server));
    for (;;) {
        uint32_t operation = 0;
        struct nvjitlink_input input = {fd, 0};
        if (!read_request_header(fd, &operation, &input))
            break;
        bool sent = false;
        if (!opened && operation == NVK_NVJITLINK_WIRE_QUERY_VERSION) {
            sent = process_version(fd, &input, &server);
            break;
        }
        if (!opened && operation != NVK_NVJITLINK_WIRE_OPEN) {
            (void)send_error(fd, operation, NVK_NVJITLINK_WIRE_ERROR,
                             "nvJitLink worker expected an open or version request");
            break;
        }
        if (opened && operation == NVK_NVJITLINK_WIRE_OPEN) {
            (void)send_error(fd, operation, NVK_NVJITLINK_WIRE_ERROR,
                             "nvJitLink worker session is already open");
            break;
        }
        switch (operation) {
        case NVK_NVJITLINK_WIRE_OPEN:
            sent = process_open(fd, &input, &server);
            if (!sent || !server.handle)
                goto done;
            opened = true;
            break;
        case NVK_NVJITLINK_WIRE_ADD_DATA:
            sent = process_add_data(fd, &input, &server);
            break;
        case NVK_NVJITLINK_WIRE_ADD_FILE:
            sent = process_add_file(fd, &input, &server);
            break;
        case NVK_NVJITLINK_WIRE_COMPLETE:
            if (!input_done(&input))
                sent = send_error(fd, operation, NVK_NVJITLINK_WIRE_ERROR,
                                  "invalid nvJitLink Complete request");
            else
                sent = send_response(fd, operation, NVK_NVJITLINK_WIRE_SUCCESS,
                                     (int32_t)server.api.complete(server.handle),
                                     NULL, 0);
            break;
        case NVK_NVJITLINK_WIRE_GET_SIZE:
            sent = process_get_size(fd, operation, &input, &server);
            break;
        case NVK_NVJITLINK_WIRE_GET_BLOB:
            sent = process_get_blob(fd, &input, &server);
            break;
        case NVK_NVJITLINK_WIRE_DESTROY: {
            if (!input_done(&input)) {
                sent = send_error(fd, operation, NVK_NVJITLINK_WIRE_ERROR,
                                  "invalid nvJitLink Destroy request");
                break;
            }
            nvJitLinkResult result = server.api.destroy(&server.handle);
            sent = send_response(fd, operation, NVK_NVJITLINK_WIRE_SUCCESS,
                                 (int32_t)result, NULL, 0);
            if (result == NVJITLINK_SUCCESS) {
                server.handle = NULL;
                unload_vendor(&server);
                goto done;
            }
            /* A genuine vendor error leaves the handle live and retryable. */
            break;
        }
        case NVK_NVJITLINK_WIRE_QUIT:
            sent = send_response(fd, operation, NVK_NVJITLINK_WIRE_SUCCESS,
                                 NVJITLINK_SUCCESS, NULL, 0);
            goto done;
        default:
            sent = send_error(fd, operation, NVK_NVJITLINK_WIRE_ERROR,
                              "unknown nvJitLink worker operation");
            goto done;
        }
        if (!sent)
            break;
    }
done:
    if (server.handle) {
        /* The server process is about to exit; don't issue a second vendor
         * destroy call after a failed API Destroy. */
        server.handle = NULL;
    }
    unload_vendor(&server);
    for (size_t index = 0; index < server.input_count; ++index) {
        free(server.retained[index].data);
        free(server.retained[index].name);
    }
    if (server.options) {
        for (uint32_t index = 0; index < server.option_count; ++index)
            free(server.options[index]);
    }
    free(server.options);
    return 0;
}

int main(int argc, char **argv)
{
    (void)argv;
    if (argc != 1)
        return 2;
    return serve(STDIN_FILENO);
}
