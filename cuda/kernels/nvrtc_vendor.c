#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "nvrtc_vendor.h"

#include "../nvrtc_wire.h"
#include "nvvm_locale.h"
#include "../../dlss/elfhost.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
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

_Static_assert(sizeof(void *) == sizeof(void (*)(void)),
               "NVRTC ELF function pointer ABI requires pointer-sized addresses");

typedef nvrtcResult (*nvrtc_version_fn)(int *, int *);
typedef nvrtcResult (*nvrtc_arch_count_fn)(int *);
typedef nvrtcResult (*nvrtc_arch_list_fn)(int *);
typedef const char *(*nvrtc_error_fn)(nvrtcResult);
typedef nvrtcResult (*nvrtc_create_fn)(nvrtcProgram *, const char *,
                                       const char *, int,
                                       const char *const *,
                                       const char *const *);
typedef nvrtcResult (*nvrtc_destroy_fn)(nvrtcProgram *);
typedef nvrtcResult (*nvrtc_compile_fn)(nvrtcProgram, int,
                                        const char *const *);
typedef nvrtcResult (*nvrtc_set_flow_callback_fn)(
    nvrtcProgram, int (*)(void *, void *), void *);
typedef nvrtcResult (*nvrtc_add_name_fn)(nvrtcProgram, const char *const);
typedef nvrtcResult (*nvrtc_get_lowered_fn)(nvrtcProgram, const char *const,
                                            const char **);
typedef nvrtcResult (*nvrtc_get_size_fn)(nvrtcProgram, size_t *);
typedef nvrtcResult (*nvrtc_get_buffer_fn)(nvrtcProgram, char *);

struct nvk_nvrtc_api {
    nvrtc_version_fn version;
    nvrtc_arch_count_fn get_num_supported_archs;
    nvrtc_arch_list_fn get_supported_archs;
    nvrtc_error_fn error_string;
    nvrtc_create_fn create_program;
    nvrtc_destroy_fn destroy_program;
    nvrtc_compile_fn compile_program;
    nvrtc_set_flow_callback_fn set_flow_callback;
    nvrtc_add_name_fn add_name_expression;
    nvrtc_get_lowered_fn get_lowered_name;
    nvrtc_get_size_fn get_log_size;
    nvrtc_get_buffer_fn get_log;
    nvrtc_get_size_fn get_ptx_size;
    nvrtc_get_buffer_fn get_ptx;
    nvrtc_get_size_fn get_cubin_size;
    nvrtc_get_buffer_fn get_cubin;
    nvrtc_get_size_fn get_ltoir_size;
    nvrtc_get_buffer_fn get_ltoir;
    nvrtc_get_size_fn get_nvvm_size;
    nvrtc_get_buffer_fn get_nvvm;
    nvrtc_get_size_fn get_optixir_size;
    nvrtc_get_buffer_fn get_optixir;
    nvrtcResult (*get_pch_create_status)(nvrtcProgram);
    nvrtcResult (*get_pch_heap_size_required)(nvrtcProgram, size_t *);
    nvrtcResult (*get_pch_heap_size)(size_t *);
    nvrtcResult (*set_pch_heap_size)(size_t);
};

struct nvk_nvrtc_vendor_impl {
    struct nvk_nvvm_locale_context locale;
    bool locale_initialized;
    elfhost_module *builtins;
    elfhost_module *module;
    struct nvk_nvrtc_api api;
};

struct nvk_nvrtc_prepared_program {
    char *source;
    char *program_name;
    char **header_names;
    char **header_sources;
    char **options;
    char **expressions;
    nvrtcProgram program;
};

struct nvk_nvrtc_flow_bridge {
    int socket_fd;
    pthread_mutex_t mutex;
    bool cancelled;
    bool failed;
};

#define STATUS_NOT_CALLED NVK_NVRTC_STATUS_NOT_CALLED

static void set_error(char *destination, size_t capacity,
                      const char *format, ...)
{
    if (!destination || capacity == 0)
        return;
    va_list arguments;
    va_start(arguments, format);
    (void)vsnprintf(destination, capacity, format, arguments);
    va_end(arguments);
}

static void initialize_reply(struct nvk_nvrtc_reply *reply)
{
    memset(reply, 0, sizeof(*reply));
    reply->status = NVRTC_ERROR_INTERNAL_ERROR;
    reply->version_major = -1;
    reply->version_minor = -1;
    reply->arch_count_status = STATUS_NOT_CALLED;
    reply->arch_list_status = STATUS_NOT_CALLED;
    reply->supported_arch_count = -1;
    reply->ltoir_status = STATUS_NOT_CALLED;
    reply->ltoir_get_status = STATUS_NOT_CALLED;
    reply->nvvm_status = STATUS_NOT_CALLED;
    reply->nvvm_get_status = STATUS_NOT_CALLED;
    reply->optixir_status = STATUS_NOT_CALLED;
    reply->optixir_get_status = STATUS_NOT_CALLED;
    reply->pch_create_status = STATUS_NOT_CALLED;
    reply->pch_heap_size_required_status = STATUS_NOT_CALLED;
    reply->ptx_status = STATUS_NOT_CALLED;
    reply->ptx_get_status = STATUS_NOT_CALLED;
    reply->cubin_status = STATUS_NOT_CALLED;
    reply->cubin_get_status = STATUS_NOT_CALLED;
    reply->log_status = STATUS_NOT_CALLED;
    reply->log_get_status = STATUS_NOT_CALLED;
}

static bool canonical_library_path(const char *path, char output[PATH_MAX],
                                   char *error, size_t error_capacity)
{
    if (!path || path[0] != '/' || strnlen(path, PATH_MAX) >= PATH_MAX ||
        !realpath(path, output)) {
        set_error(error, error_capacity,
                  "libnvrtc and builtins require explicit existing absolute paths");
        return false;
    }
    struct stat info;
    if (stat(output, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        set_error(error, error_capacity,
                  "NVRTC library paths must name non-empty regular files");
        return false;
    }
    return true;
}

static bool load_symbol(elfhost_module *module, const char *name,
                        void *destination, size_t destination_size)
{
    void *symbol = elfhost_sym(module, name);
    if (!symbol || destination_size != sizeof(symbol))
        return false;
    memcpy(destination, &symbol, destination_size);
    return true;
}

static void encode_control_u32(unsigned char output[4], uint32_t value)
{
    output[0] = (unsigned char)value;
    output[1] = (unsigned char)(value >> 8);
    output[2] = (unsigned char)(value >> 16);
    output[3] = (unsigned char)(value >> 24);
}

static uint32_t decode_control_u32(const unsigned char input[4])
{
    return (uint32_t)input[0] | ((uint32_t)input[1] << 8) |
           ((uint32_t)input[2] << 16) | ((uint32_t)input[3] << 24);
}

static bool fd_read_full(int descriptor, void *buffer, size_t size)
{
    unsigned char *bytes = buffer;
    while (size) {
        ssize_t amount = read(descriptor, bytes, size);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            return false;
        bytes += (size_t)amount;
        size -= (size_t)amount;
    }
    return true;
}

static bool fd_write_full(int descriptor, const void *buffer, size_t size)
{
    const unsigned char *bytes = buffer;
    while (size) {
        ssize_t amount = write(descriptor, bytes, size);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            return false;
        bytes += (size_t)amount;
        size -= (size_t)amount;
    }
    return true;
}

static bool flow_bridge_send_event(struct nvk_nvrtc_flow_bridge *bridge)
{
    unsigned char message[NVK_NVRTC_CONTROL_MESSAGE_SIZE];
    memcpy(message, NVK_NVRTC_CONTROL_RESPONSE_MAGIC, 8u);
    encode_control_u32(message + 8u, NVK_NVRTC_CONTROL_VERSION);
    encode_control_u32(message + 12u, NVK_NVRTC_CONTROL_FLOW_CALLBACK);
    return fd_write_full(bridge->socket_fd, message, sizeof(message));
}

static int nvrtc_flow_callback_bridge(void *payload, void *reserved)
{
    (void)reserved;
    struct nvk_nvrtc_flow_bridge *bridge = payload;
    if (!bridge || pthread_mutex_lock(&bridge->mutex) != 0)
        return 1;
    if (!bridge->cancelled && !bridge->failed) {
        if (!flow_bridge_send_event(bridge)) {
            bridge->failed = true;
        } else {
            unsigned char message[NVK_NVRTC_CONTROL_MESSAGE_SIZE];
            if (!fd_read_full(bridge->socket_fd, message, sizeof(message)) ||
                memcmp(message, NVK_NVRTC_CONTROL_REQUEST_MAGIC, 8u) != 0 ||
                decode_control_u32(message + 8u) !=
                    NVK_NVRTC_CONTROL_VERSION) {
                bridge->failed = true;
            } else {
                uint32_t command = decode_control_u32(message + 12u);
                if (command == NVK_NVRTC_CONTROL_FLOW_CANCEL)
                    bridge->cancelled = true;
                else if (command != NVK_NVRTC_CONTROL_FLOW_CONTINUE)
                    bridge->failed = true;
            }
        }
    }
    bool cancelled = bridge->cancelled || bridge->failed;
    (void)pthread_mutex_unlock(&bridge->mutex);
    return cancelled ? 1 : 0;
}

#define LOAD_NVRTC_SYMBOL(field, symbol_name) \
    do { \
        if (!load_symbol(implementation->module, symbol_name, \
                         &implementation->api.field, \
                         sizeof(implementation->api.field))) { \
            set_error(error, error_capacity, \
                      "official libnvrtc is missing export %s", symbol_name); \
            goto fail; \
        } \
    } while (0)

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_open(struct nvk_nvrtc_vendor_context *context,
                      const char *libnvrtc_path,
                      const char *builtins_path,
                      char *error, size_t error_capacity)
{
    if (error && error_capacity)
        error[0] = '\0';
    if (!context || context->implementation) {
        set_error(error, error_capacity,
                  "invalid or already-open NVRTC vendor context");
        return NVK_NVRTC_TRANSPORT_ERROR;
    }

    char canonical_nvrtc[PATH_MAX];
    char canonical_builtins[PATH_MAX];
    if (!canonical_library_path(libnvrtc_path, canonical_nvrtc,
                                error, error_capacity) ||
        !canonical_library_path(builtins_path, canonical_builtins,
                                error, error_capacity))
        return NVK_NVRTC_TRANSPORT_ERROR;

    struct nvk_nvrtc_vendor_impl *implementation =
        calloc(1, sizeof(*implementation));
    if (!implementation) {
        set_error(error, error_capacity, "out of memory creating NVRTC context");
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    }
    if (nvk_nvvm_locale_init(&implementation->locale) != 0) {
        int saved_errno = errno;
        set_error(error, error_capacity,
                  "could not initialize the NVRTC C/POSIX locale bridge: %s",
                  saved_errno ? strerror(saved_errno) : "initialization failed");
        free(implementation);
        return saved_errno == ENOMEM ? NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY
                                     : NVK_NVRTC_TRANSPORT_ERROR;
    }
    implementation->locale_initialized = true;

    /* Keep the isolated worker from silently searching an unrelated SDK path. */
    if (setenv("ELFHOST_PATH", "", 1) != 0) {
        set_error(error, error_capacity,
                  "could not constrain ELFHOST_PATH for explicit NVRTC loading: %s",
                  strerror(errno));
        goto fail;
    }

    char load_error[512] = {0};
    /* The explicitly selected builtins must be present before NVRTC can dlopen them. */
    implementation->builtins = elfhost_load(canonical_builtins, NULL, NULL,
                                             load_error, sizeof(load_error));
    if (!implementation->builtins) {
        set_error(error, error_capacity,
                  "could not load explicitly supplied NVRTC builtins: %s",
                  load_error[0] ? load_error : "unknown ELF loader error");
        goto fail;
    }
    int unresolved = elfhost_unresolved(implementation->builtins);
    if (unresolved != 0) {
        set_error(error, error_capacity,
                  "NVRTC builtins have %d unresolved ELF imports", unresolved);
        goto fail;
    }

    load_error[0] = '\0';
    implementation->module = elfhost_load_with_overrides(
        canonical_nvrtc, nvk_nvvm_locale_resolve, &implementation->locale,
        load_error, sizeof(load_error));
    if (!implementation->module) {
        set_error(error, error_capacity,
                  "could not load explicitly supplied official libnvrtc: %s",
                  load_error[0] ? load_error : "unknown ELF loader error");
        goto fail;
    }
    unresolved = elfhost_unresolved(implementation->module);
    if (unresolved != 0) {
        set_error(error, error_capacity,
                  "official libnvrtc has %d unresolved ELF imports", unresolved);
        goto fail;
    }

    LOAD_NVRTC_SYMBOL(version, "nvrtcVersion");
    LOAD_NVRTC_SYMBOL(get_num_supported_archs, "nvrtcGetNumSupportedArchs");
    LOAD_NVRTC_SYMBOL(get_supported_archs, "nvrtcGetSupportedArchs");
    LOAD_NVRTC_SYMBOL(error_string, "nvrtcGetErrorString");
    LOAD_NVRTC_SYMBOL(create_program, "nvrtcCreateProgram");
    LOAD_NVRTC_SYMBOL(destroy_program, "nvrtcDestroyProgram");
    LOAD_NVRTC_SYMBOL(compile_program, "nvrtcCompileProgram");
    LOAD_NVRTC_SYMBOL(set_flow_callback, "nvrtcSetFlowCallback");
    LOAD_NVRTC_SYMBOL(add_name_expression, "nvrtcAddNameExpression");
    LOAD_NVRTC_SYMBOL(get_lowered_name, "nvrtcGetLoweredName");
    LOAD_NVRTC_SYMBOL(get_log_size, "nvrtcGetProgramLogSize");
    LOAD_NVRTC_SYMBOL(get_log, "nvrtcGetProgramLog");
    LOAD_NVRTC_SYMBOL(get_ptx_size, "nvrtcGetPTXSize");
    LOAD_NVRTC_SYMBOL(get_ptx, "nvrtcGetPTX");
    LOAD_NVRTC_SYMBOL(get_cubin_size, "nvrtcGetCUBINSize");
    LOAD_NVRTC_SYMBOL(get_cubin, "nvrtcGetCUBIN");
    LOAD_NVRTC_SYMBOL(get_ltoir_size, "nvrtcGetLTOIRSize");
    LOAD_NVRTC_SYMBOL(get_ltoir, "nvrtcGetLTOIR");
    LOAD_NVRTC_SYMBOL(get_nvvm_size, "nvrtcGetNVVMSize");
    LOAD_NVRTC_SYMBOL(get_nvvm, "nvrtcGetNVVM");
    LOAD_NVRTC_SYMBOL(get_optixir_size, "nvrtcGetOptiXIRSize");
    LOAD_NVRTC_SYMBOL(get_optixir, "nvrtcGetOptiXIR");
    LOAD_NVRTC_SYMBOL(get_pch_create_status, "nvrtcGetPCHCreateStatus");
    LOAD_NVRTC_SYMBOL(get_pch_heap_size_required,
                      "nvrtcGetPCHHeapSizeRequired");
    LOAD_NVRTC_SYMBOL(get_pch_heap_size, "nvrtcGetPCHHeapSize");
    LOAD_NVRTC_SYMBOL(set_pch_heap_size, "nvrtcSetPCHHeapSize");

    context->implementation = implementation;
    return NVK_NVRTC_TRANSPORT_SUCCESS;

fail:
    if (implementation->locale_initialized)
        nvk_nvvm_locale_destroy(&implementation->locale);
    free(implementation);
    return NVK_NVRTC_TRANSPORT_ERROR;
}

#undef LOAD_NVRTC_SYMBOL

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_query_version(struct nvk_nvrtc_vendor_context *context,
                               struct nvk_nvrtc_reply *reply)
{
    if (!context || !context->implementation || !reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    initialize_reply(reply);
    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    int major = 0;
    int minor = 0;
    reply->status = implementation->api.version(&major, &minor);
    if (reply->status == NVRTC_SUCCESS) {
        reply->version_major = major;
        reply->version_minor = minor;
    }
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_query_supported_archs(
    struct nvk_nvrtc_vendor_context *context,
    struct nvk_nvrtc_reply *reply)
{
    if (!context || !context->implementation || !reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    initialize_reply(reply);
    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    int count = 0;
    reply->arch_count_status =
        implementation->api.get_num_supported_archs(&count);
    reply->status = reply->arch_count_status;
    reply->supported_arch_count = count;
    if (reply->arch_count_status != NVRTC_SUCCESS)
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    if (count < 0 || (unsigned)count > NVK_NVRTC_MAX_SUPPORTED_ARCHS) {
        fprintf(stderr,
                "nvrtc_vendor: architecture count %d exceeds the %u-item limit\n",
                count, NVK_NVRTC_MAX_SUPPORTED_ARCHS);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }

    int *architectures = calloc(count ? (size_t)count : 1u,
                                sizeof(*architectures));
    if (!architectures)
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    reply->arch_list_status =
        implementation->api.get_supported_archs(architectures);
    if (reply->arch_list_status != NVRTC_SUCCESS) {
        free(architectures);
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    reply->supported_arches = architectures;
    reply->supported_arch_list_count = (size_t)count;
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_query_pch_heap_size(
    struct nvk_nvrtc_vendor_context *context,
    struct nvk_nvrtc_reply *reply)
{
    if (!context || !context->implementation || !reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    initialize_reply(reply);
    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    reply->status = implementation->api.get_pch_heap_size(
        &reply->pch_heap_size);
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_set_pch_heap_size(
    struct nvk_nvrtc_vendor_context *context, size_t size,
    struct nvk_nvrtc_reply *reply)
{
    if (!context || !context->implementation || !reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    initialize_reply(reply);
    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    reply->status = implementation->api.set_pch_heap_size(size);
    if (reply->status == NVRTC_SUCCESS)
        reply->status = implementation->api.get_pch_heap_size(
            &reply->pch_heap_size);
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static bool bytes_are_c_string(const char *text, size_t size, size_t maximum)
{
    return text && size <= maximum && memchr(text, '\0', size) == NULL;
}

static bool validate_request(const struct nvk_nvrtc_compile_request *request)
{
    if (!request || (request->source_size && !request->source) ||
        request->source_size > NVK_NVRTC_MAX_SOURCE_BYTES ||
        request->source_size == SIZE_MAX ||
        (request->source &&
         memchr(request->source, '\0', request->source_size) != NULL) ||
        request->header_count > NVK_NVRTC_MAX_HEADER_COUNT ||
        (request->header_count && !request->headers) ||
        request->option_count > NVK_NVRTC_MAX_OPTIONS ||
        (request->option_count && (!request->options || !request->option_sizes)) ||
        request->name_expression_count > NVK_NVRTC_MAX_NAME_EXPRESSIONS ||
        (request->name_expression_count &&
         (!request->name_expressions || !request->name_expression_sizes)))
        return false;

    if (!request->program_name_is_null &&
        !bytes_are_c_string(request->program_name, request->program_name_size,
                            NVK_NVRTC_MAX_PROGRAM_NAME_BYTES))
        return false;
    if (request->program_name_is_null &&
        (request->program_name || request->program_name_size))
        return false;

    size_t total_header_bytes = 0;
    for (size_t i = 0; i < request->header_count; ++i) {
        const struct nvk_nvrtc_header_input *header = &request->headers[i];
        if (!bytes_are_c_string(header->name, header->name_size,
                                NVK_NVRTC_MAX_HEADER_NAME_BYTES) ||
            !header->source ||
            header->source_size > NVK_NVRTC_MAX_HEADER_BYTES - total_header_bytes ||
            header->source_size == SIZE_MAX ||
            memchr(header->source, '\0', header->source_size) != NULL)
            return false;
        total_header_bytes += header->source_size;
    }

    size_t total_option_bytes = 0;
    for (size_t i = 0; i < request->option_count; ++i) {
        size_t size = request->option_sizes[i];
        if (!bytes_are_c_string(request->options[i], size,
                                NVK_NVRTC_MAX_OPTION_BYTES) ||
            size > NVK_NVRTC_MAX_TOTAL_OPTION_BYTES - total_option_bytes)
            return false;
        total_option_bytes += size;
    }
    for (size_t i = 0; i < request->name_expression_count; ++i) {
        if (!bytes_are_c_string(request->name_expressions[i],
                                request->name_expression_sizes[i],
                                NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES))
            return false;
    }
    return true;
}

static char *copy_c_string(const char *bytes, size_t size)
{
    if (size == SIZE_MAX)
        return NULL;
    char *copy = malloc(size + 1u);
    if (!copy)
        return NULL;
    memcpy(copy, bytes, size);
    copy[size] = '\0';
    return copy;
}

static void free_prepared_program(
    struct nvk_nvrtc_vendor_impl *implementation,
    struct nvk_nvrtc_prepared_program *prepared,
    size_t header_count, size_t option_count, size_t expression_count)
{
    if (prepared->program)
        (void)implementation->api.destroy_program(&prepared->program);
    if (prepared->header_names) {
        for (size_t i = 0; i < header_count; ++i)
            free(prepared->header_names[i]);
    }
    if (prepared->header_sources) {
        for (size_t i = 0; i < header_count; ++i)
            free(prepared->header_sources[i]);
    }
    if (prepared->options) {
        for (size_t i = 0; i < option_count; ++i)
            free(prepared->options[i]);
    }
    if (prepared->expressions) {
        for (size_t i = 0; i < expression_count; ++i)
            free(prepared->expressions[i]);
    }
    free(prepared->source);
    free(prepared->program_name);
    free(prepared->header_names);
    free(prepared->header_sources);
    free(prepared->options);
    free(prepared->expressions);
    memset(prepared, 0, sizeof(*prepared));
}

static enum nvk_nvrtc_transport_status prepare_program(
    struct nvk_nvrtc_vendor_impl *implementation,
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply,
    struct nvk_nvrtc_prepared_program *prepared)
{
    memset(prepared, 0, sizeof(*prepared));
    if (request->source) {
        prepared->source = copy_c_string(request->source, request->source_size);
        if (!prepared->source)
            return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    }
    if (!request->program_name_is_null) {
        prepared->program_name = copy_c_string(
            request->program_name, request->program_name_size);
        if (!prepared->program_name)
            return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    }
    if (request->header_count) {
        prepared->header_names = calloc(request->header_count,
                                        sizeof(*prepared->header_names));
        prepared->header_sources = calloc(request->header_count,
                                          sizeof(*prepared->header_sources));
        if (!prepared->header_names || !prepared->header_sources)
            return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        for (size_t i = 0; i < request->header_count; ++i) {
            const struct nvk_nvrtc_header_input *header = &request->headers[i];
            prepared->header_names[i] = copy_c_string(header->name,
                                                       header->name_size);
            prepared->header_sources[i] = copy_c_string(header->source,
                                                        header->source_size);
            if (!prepared->header_names[i] || !prepared->header_sources[i])
                return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        }
    }
    if (request->option_count) {
        prepared->options = calloc(request->option_count,
                                   sizeof(*prepared->options));
        if (!prepared->options)
            return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        for (size_t i = 0; i < request->option_count; ++i) {
            prepared->options[i] = copy_c_string(request->options[i],
                                                 request->option_sizes[i]);
            if (!prepared->options[i])
                return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        }
    }
    if (request->name_expression_count) {
        prepared->expressions = calloc(request->name_expression_count,
                                       sizeof(*prepared->expressions));
        if (!prepared->expressions)
            return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        for (size_t i = 0; i < request->name_expression_count; ++i) {
            prepared->expressions[i] = copy_c_string(
                request->name_expressions[i],
                request->name_expression_sizes[i]);
            if (!prepared->expressions[i])
                return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        }
    }

    reply->status = implementation->api.create_program(
        &prepared->program, prepared->source,
        request->program_name_is_null ? NULL : prepared->program_name,
        (int)request->header_count,
        (const char *const *)prepared->header_sources,
        (const char *const *)prepared->header_names);
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static void free_partial_reply(struct nvk_nvrtc_reply *reply)
{
    free(reply->supported_arches);
    free(reply->ptx);
    free(reply->cubin);
    free(reply->ltoir);
    free(reply->nvvm);
    free(reply->optixir);
    free(reply->log);
    if (reply->lowered_names) {
        for (size_t i = 0; i < reply->lowered_name_count; ++i)
            free(reply->lowered_names[i].value);
        free(reply->lowered_names);
    }
    initialize_reply(reply);
}

static enum nvk_nvrtc_transport_status collect_log(
    struct nvk_nvrtc_vendor_impl *implementation,
    nvrtcProgram program,
    struct nvk_nvrtc_reply *reply)
{
    size_t size = 0;
    reply->log_status = implementation->api.get_log_size(program, &size);
    reply->log_size = size;
    if (reply->log_status != NVRTC_SUCCESS || size == 0) {
        char dummy[1] = {0};
        reply->log_get_status = implementation->api.get_log(program, dummy);
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    if (size > NVK_NVRTC_MAX_LOG_BYTES) {
        fprintf(stderr,
                "nvrtc_vendor: log size %zu exceeds the %zu-byte transport limit\n",
                size, NVK_NVRTC_MAX_LOG_BYTES);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    reply->log_size = size;
    reply->log = calloc(size, 1u);
    if (!reply->log)
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    reply->log_get_status = implementation->api.get_log(program, reply->log);
    if (reply->log_get_status != NVRTC_SUCCESS) {
        free(reply->log);
        reply->log = NULL;
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    if (reply->log[size - 1u] != '\0') {
        fprintf(stderr, "nvrtc_vendor: official log omitted its trailing NUL\n");
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    reply->log_data_size = size;
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static enum nvk_nvrtc_transport_status collect_ptx(
    struct nvk_nvrtc_vendor_impl *implementation,
    nvrtcProgram program,
    struct nvk_nvrtc_reply *reply)
{
    size_t size = 0;
    reply->ptx_status = implementation->api.get_ptx_size(program, &size);
    reply->ptx_size = size;
    if (reply->ptx_status != NVRTC_SUCCESS || size == 0) {
        char dummy[1] = {0};
        reply->ptx_get_status = implementation->api.get_ptx(program, dummy);
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    if (size > NVK_NVRTC_MAX_PTX_BYTES) {
        fprintf(stderr,
                "nvrtc_vendor: PTX size %zu exceeds the %zu-byte transport limit\n",
                size, NVK_NVRTC_MAX_PTX_BYTES);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    reply->ptx_size = size;
    reply->ptx = malloc(size);
    if (!reply->ptx)
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    reply->ptx_get_status = implementation->api.get_ptx(program, reply->ptx);
    if (reply->ptx_get_status != NVRTC_SUCCESS) {
        free(reply->ptx);
        reply->ptx = NULL;
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    if (reply->ptx[size - 1u] != '\0' || memchr(reply->ptx, '\0', size - 1u)) {
        fprintf(stderr,
                "nvrtc_vendor: official PTX has invalid text length or termination\n");
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    reply->ptx_data_size = size;
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static enum nvk_nvrtc_transport_status collect_cubin(
    struct nvk_nvrtc_vendor_impl *implementation,
    nvrtcProgram program,
    struct nvk_nvrtc_reply *reply)
{
    size_t size = 0;
    reply->cubin_status = implementation->api.get_cubin_size(program, &size);
    reply->cubin_size = size;
    if (reply->cubin_status != NVRTC_SUCCESS || size == 0) {
        char dummy[1] = {0};
        reply->cubin_get_status = implementation->api.get_cubin(
            program, dummy);
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    if (size > NVK_NVRTC_MAX_CUBIN_BYTES) {
        fprintf(stderr,
                "nvrtc_vendor: CUBIN size %zu exceeds the %zu-byte transport limit\n",
                size, NVK_NVRTC_MAX_CUBIN_BYTES);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    reply->cubin_size = size;
    reply->cubin = malloc(size);
    if (!reply->cubin)
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    reply->cubin_get_status = implementation->api.get_cubin(
        program, reply->cubin);
    if (reply->cubin_get_status != NVRTC_SUCCESS) {
        free(reply->cubin);
        reply->cubin = NULL;
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    reply->cubin_data_size = size;
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static enum nvk_nvrtc_transport_status collect_opaque_blob(
    nvrtcProgram program,
    nvrtc_get_size_fn get_size,
    nvrtc_get_buffer_fn get_buffer,
    const char *label,
    size_t maximum,
    nvrtcResult *size_status,
    nvrtcResult *get_status,
    char **data,
    size_t *reported_size,
    size_t *data_size)
{
    size_t size = 0;
    *size_status = get_size(program, &size);
    *reported_size = size;
    if (*size_status != NVRTC_SUCCESS || size == 0) {
        char dummy[1] = {0};
        *get_status = get_buffer(program, dummy);
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    if (size > maximum) {
        fprintf(stderr,
                "nvrtc_vendor: %s size %zu exceeds the %zu-byte transport limit\n",
                label, size, maximum);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    *data = malloc(size);
    if (!*data)
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    *get_status = get_buffer(program, *data);
    if (*get_status != NVRTC_SUCCESS) {
        free(*data);
        *data = NULL;
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }
    *data_size = size;
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static nvrtcResult add_and_collect_names(
    struct nvk_nvrtc_vendor_impl *implementation, nvrtcProgram program,
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply, bool get_names)
{
    if (request->name_expression_count == 0)
        return NVRTC_SUCCESS;
    if (!reply->lowered_names) {
        reply->lowered_names = calloc(request->name_expression_count,
                                      sizeof(*reply->lowered_names));
        if (!reply->lowered_names)
            return NVRTC_ERROR_OUT_OF_MEMORY;
        reply->lowered_name_count = request->name_expression_count;
        for (size_t i = 0; i < request->name_expression_count; ++i) {
            reply->lowered_names[i].add_status = STATUS_NOT_CALLED;
            reply->lowered_names[i].status = STATUS_NOT_CALLED;
        }
    }
    nvrtcResult first_error = NVRTC_SUCCESS;
    for (size_t i = 0; i < request->name_expression_count; ++i) {
        struct nvk_nvrtc_lowered_name *lowered = &reply->lowered_names[i];
        if (!get_names) {
            lowered->add_status = implementation->api.add_name_expression(
                program, request->name_expressions[i]);
            if (lowered->add_status != NVRTC_SUCCESS && first_error == NVRTC_SUCCESS)
                first_error = lowered->add_status;
            continue;
        }
        if (lowered->add_status != NVRTC_SUCCESS)
            continue;
        const char *vendor_name = NULL;
        lowered->status = implementation->api.get_lowered_name(
            program, request->name_expressions[i], &vendor_name);
        if (lowered->status == NVRTC_SUCCESS && vendor_name) {
            size_t size = strnlen(vendor_name,
                                  NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES + 1u);
            if (size > NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES) {
                lowered->status = NVRTC_ERROR_INVALID_INPUT;
            } else {
                lowered->value = copy_c_string(vendor_name, size);
                if (!lowered->value)
                    return NVRTC_ERROR_OUT_OF_MEMORY;
                lowered->size = size + 1u;
            }
        } else if (lowered->status == NVRTC_SUCCESS) {
            lowered->status = NVRTC_ERROR_INTERNAL_ERROR;
        }
        if (lowered->status != NVRTC_SUCCESS && first_error == NVRTC_SUCCESS)
            first_error = lowered->status;
    }
    return first_error;
}

static enum nvk_nvrtc_transport_status run_compile(
    struct nvk_nvrtc_vendor_context *context,
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply,
    int callback_socket_fd)
{
    if (!context || !context->implementation || !request || !reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    initialize_reply(reply);
    if (!validate_request(request)) {
        reply->status = NVRTC_ERROR_INVALID_INPUT;
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    size_t current_pch_heap_size = 0;
    reply->status = implementation->api.get_pch_heap_size(
        &current_pch_heap_size);
    if (reply->status != NVRTC_SUCCESS)
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    /*
     * NVRTC PCH files retain the address of the process-global PCH heap.
     * Calling SetPCHHeapSize again, even with the same value, frees and
     * reallocates that heap and makes an existing PCH unusable. Keep the
     * official process-global heap alive across requests in the PCH worker.
     */
    if (current_pch_heap_size != request->pch_heap_size)
        reply->status = implementation->api.set_pch_heap_size(
            request->pch_heap_size);
    if (reply->status != NVRTC_SUCCESS)
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    enum nvk_nvrtc_transport_status transport = NVK_NVRTC_TRANSPORT_SUCCESS;
    struct nvk_nvrtc_prepared_program prepared = {0};
    struct nvk_nvrtc_flow_bridge flow_bridge = {
        .socket_fd = callback_socket_fd,
    };
    bool flow_mutex_initialized = false;
    transport = prepare_program(implementation, request, reply, &prepared);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS || !prepared.program)
        goto cleanup;

    struct nvk_nvrtc_compile_request name_request = *request;
    name_request.name_expressions =
        (const char *const *)prepared.expressions;
    if (request->name_expression_count) {
        nvrtcResult name_status = add_and_collect_names(
            implementation, prepared.program, &name_request, reply, false);
        if (name_status == NVRTC_ERROR_OUT_OF_MEMORY) {
            transport = NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
            goto cleanup;
        }
    }

    if (request->flow_callback_enabled) {
        if (callback_socket_fd < 0 ||
            pthread_mutex_init(&flow_bridge.mutex, NULL) != 0) {
            reply->status = NVRTC_ERROR_INTERNAL_ERROR;
            goto cleanup;
        }
        flow_mutex_initialized = true;
        reply->status = implementation->api.set_flow_callback(
            prepared.program, nvrtc_flow_callback_bridge, &flow_bridge);
        if (reply->status != NVRTC_SUCCESS)
            goto cleanup;
    }
    reply->status = implementation->api.compile_program(
        prepared.program, (int)request->option_count,
        (const char *const *)prepared.options);
    if (flow_mutex_initialized) {
        int lock_error = pthread_mutex_lock(&flow_bridge.mutex);
        if (lock_error != 0) {
            transport = NVK_NVRTC_TRANSPORT_ERROR;
            goto cleanup;
        }
        bool flow_failed = flow_bridge.failed;
        (void)pthread_mutex_unlock(&flow_bridge.mutex);
        if (flow_failed) {
            transport = NVK_NVRTC_TRANSPORT_ERROR;
            goto cleanup;
        }
    }
    transport = collect_log(implementation, prepared.program, reply);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
        goto cleanup;
    transport = collect_ptx(implementation, prepared.program, reply);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
        goto cleanup;
    transport = collect_cubin(implementation, prepared.program, reply);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
        goto cleanup;
    transport = collect_opaque_blob(
        prepared.program, implementation->api.get_ltoir_size,
        implementation->api.get_ltoir, "LTOIR",
        NVK_NVRTC_MAX_LTOIR_BYTES, &reply->ltoir_status,
        &reply->ltoir_get_status, &reply->ltoir,
        &reply->ltoir_size, &reply->ltoir_data_size);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
        goto cleanup;
    transport = collect_opaque_blob(
        prepared.program, implementation->api.get_nvvm_size,
        implementation->api.get_nvvm, "NVVM alias",
        NVK_NVRTC_MAX_NVVM_BYTES, &reply->nvvm_status,
        &reply->nvvm_get_status, &reply->nvvm,
        &reply->nvvm_size, &reply->nvvm_data_size);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
        goto cleanup;
    transport = collect_opaque_blob(
        prepared.program, implementation->api.get_optixir_size,
        implementation->api.get_optixir, "OptiX IR",
        NVK_NVRTC_MAX_OPTIXIR_BYTES, &reply->optixir_status,
        &reply->optixir_get_status, &reply->optixir,
        &reply->optixir_size, &reply->optixir_data_size);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
        goto cleanup;
    reply->pch_create_status = implementation->api.get_pch_create_status(
        prepared.program);
    reply->pch_heap_size_required_status =
        implementation->api.get_pch_heap_size_required(
            prepared.program, &reply->pch_heap_size_required);
    nvrtcResult names_result = add_and_collect_names(
        implementation, prepared.program, &name_request, reply, true);
    if (names_result == NVRTC_ERROR_OUT_OF_MEMORY) {
        transport = NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
        goto cleanup;
    }

cleanup:
    if (flow_mutex_initialized)
        (void)pthread_mutex_destroy(&flow_bridge.mutex);
    free_prepared_program(implementation, &prepared,
                          request->header_count, request->option_count,
                          request->name_expression_count);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS) {
        free_partial_reply(reply);
        return transport;
    }
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_compile(struct nvk_nvrtc_vendor_context *context,
                         const struct nvk_nvrtc_compile_request *request,
                         struct nvk_nvrtc_reply *reply,
                         int callback_socket_fd)
{
    return run_compile(context, request, reply, callback_socket_fd);
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_add_name_expression(
    struct nvk_nvrtc_vendor_context *context,
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply)
{
    if (!context || !context->implementation || !request || !reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    initialize_reply(reply);
    if (!validate_request(request)) {
        reply->status = NVRTC_ERROR_INVALID_INPUT;
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    if (!request->name_expression_count) {
        reply->status = NVRTC_ERROR_INVALID_INPUT;
        return NVK_NVRTC_TRANSPORT_SUCCESS;
    }

    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    struct nvk_nvrtc_prepared_program prepared = {0};
    enum nvk_nvrtc_transport_status transport = NVK_NVRTC_TRANSPORT_SUCCESS;
    transport = prepare_program(implementation, request, reply, &prepared);
    if (transport == NVK_NVRTC_TRANSPORT_SUCCESS && prepared.program) {
        for (size_t i = 0; i < request->name_expression_count; ++i) {
            reply->status = implementation->api.add_name_expression(
                prepared.program, prepared.expressions[i]);
            if (reply->status != NVRTC_SUCCESS)
                break;
        }
    }

    free_prepared_program(implementation, &prepared,
                          request->header_count, request->option_count,
                          request->name_expression_count);
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS) {
        free_partial_reply(reply);
        return transport;
    }
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

void nvk_nvrtc_vendor_close(struct nvk_nvrtc_vendor_context *context)
{
    if (!context || !context->implementation)
        return;
    struct nvk_nvrtc_vendor_impl *implementation = context->implementation;
    if (implementation->locale_initialized)
        nvk_nvvm_locale_destroy(&implementation->locale);
    free(implementation);
    context->implementation = NULL;
}
