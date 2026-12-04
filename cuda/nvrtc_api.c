#define _DARWIN_C_SOURCE 1

#include "nvrtc_compile_internal.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NVK_NVRTC_PROGRAM_MAGIC UINT64_C(0x4e564b4e56525443)

static pthread_mutex_t g_pch_heap_mutex = PTHREAD_MUTEX_INITIALIZER;
static bool g_pch_heap_initialized;
static size_t g_pch_heap_size;

struct nvk_nvrtc_blob {
    nvrtcResult size_status;
    nvrtcResult data_status;
    char *data;
    size_t size;
    size_t data_size;
};

struct nvk_nvrtc_expression {
    char *source;
    size_t source_size;
    char *lowered;
    size_t lowered_size;
    nvrtcResult add_status;
    nvrtcResult lowered_status;
};

struct _nvrtcProgram {
    uint64_t magic;
    pthread_mutex_t mutex;
    char *source;
    size_t source_size;
    char *name;
    size_t name_size;
    bool name_is_null;
    struct nvk_nvrtc_header_input *headers;
    size_t header_count;
    struct nvk_nvrtc_expression *expressions;
    size_t expression_count;
    char **retained_lowered_names;
    size_t retained_lowered_name_count;
    size_t retained_lowered_name_capacity;
    bool compile_attempted;
    nvrtcResult compile_status;
    struct nvk_nvrtc_blob ptx;
    struct nvk_nvrtc_blob cubin;
    struct nvk_nvrtc_blob log;
    struct nvk_nvrtc_blob nvvm;
    struct nvk_nvrtc_blob ltoir;
    struct nvk_nvrtc_blob optixir;
    nvrtcResult pch_create_status;
    nvrtcResult pch_heap_size_required_status;
    size_t pch_heap_size_required;
    int (*flow_callback)(void *, void *);
    void *flow_payload;
};

static const char *const kErrorStrings[] = {
    "NVRTC_SUCCESS",
    "NVRTC_ERROR_OUT_OF_MEMORY",
    "NVRTC_ERROR_PROGRAM_CREATION_FAILURE",
    "NVRTC_ERROR_INVALID_INPUT",
    "NVRTC_ERROR_INVALID_PROGRAM",
    "NVRTC_ERROR_INVALID_OPTION",
    "NVRTC_ERROR_COMPILATION",
    "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE",
    "NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION",
    "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION",
    "NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID",
    "NVRTC_ERROR_INTERNAL_ERROR",
    "NVRTC_ERROR_TIME_FILE_WRITE_FAILED",
    "NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED",
    "NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED",
    "NVRTC_ERROR_PCH_CREATE",
    "NVRTC_ERROR_CANCELLED",
};

static bool
valid_result(nvrtcResult result)
{
    return (int)result >= (int)NVRTC_SUCCESS &&
           (int)result <= (int)NVRTC_ERROR_CANCELLED;
}

static nvrtcResult
transport_result(enum nvk_nvrtc_transport_status transport)
{
    if (transport == NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY)
        return NVRTC_ERROR_OUT_OF_MEMORY;
    return NVRTC_ERROR_INTERNAL_ERROR;
}

static nvrtcResult
reply_result(enum nvk_nvrtc_transport_status transport,
             const struct nvk_nvrtc_reply *reply)
{
    if (transport == NVK_NVRTC_TRANSPORT_SUCCESS && reply &&
        valid_result(reply->status))
        return reply->status;
    return transport_result(transport);
}

static void initialize_reply(struct nvk_nvrtc_reply *reply);

static nvrtcResult
load_pch_heap_size_locked(void)
{
    if (g_pch_heap_initialized)
        return NVRTC_SUCCESS;

    struct nvk_nvrtc_reply reply;
    initialize_reply(&reply);
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_query_pch_heap_size(&reply);
    nvrtcResult result = reply_result(transport, &reply);
    if (result == NVRTC_SUCCESS) {
        g_pch_heap_size = reply.pch_heap_size;
        g_pch_heap_initialized = true;
    }
    nvk_nvrtc_backend_free_reply(&reply);
    return result;
}

static void
initialize_reply(struct nvk_nvrtc_reply *reply)
{
    memset(reply, 0, sizeof(*reply));
    reply->status = NVRTC_ERROR_INTERNAL_ERROR;
    reply->version_major = -1;
    reply->version_minor = -1;
    reply->ptx_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->ptx_get_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->cubin_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->cubin_get_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->arch_count_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->arch_list_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->ltoir_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->ltoir_get_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->nvvm_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->nvvm_get_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->optixir_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->optixir_get_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->pch_create_status = NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED;
    reply->pch_heap_size_required_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->log_status = NVK_NVRTC_STATUS_NOT_CALLED;
    reply->log_get_status = NVK_NVRTC_STATUS_NOT_CALLED;
}

static char *
copy_bytes_as_string(const char *source, size_t size)
{
    if (size == SIZE_MAX)
        return NULL;
    char *copy = malloc(size + 1u);
    if (!copy)
        return NULL;
    if (size)
        memcpy(copy, source, size);
    copy[size] = '\0';
    return copy;
}

static bool
bounded_string_size(const char *string, size_t maximum, size_t *size_out)
{
    if (!string || !size_out)
        return false;
    size_t size = strnlen(string, maximum + 1u);
    if (size > maximum)
        return false;
    *size_out = size;
    return true;
}

static void
free_blob(struct nvk_nvrtc_blob *blob)
{
    if (!blob)
        return;
    free(blob->data);
    memset(blob, 0, sizeof(*blob));
    blob->size_status = NVK_NVRTC_STATUS_NOT_CALLED;
    blob->data_status = NVK_NVRTC_STATUS_NOT_CALLED;
}

static bool
initialize_empty_blob(struct nvk_nvrtc_blob *blob, bool nul_terminated)
{
    memset(blob, 0, sizeof(*blob));
    blob->size_status = NVRTC_SUCCESS;
    blob->data_status = NVRTC_SUCCESS;
    if (!nul_terminated)
        return true;
    blob->data = malloc(1u);
    if (!blob->data)
        return false;
    blob->data[0] = '\0';
    blob->size = 1u;
    blob->data_size = 1u;
    return true;
}

static void
free_compilation_state(nvrtcProgram program)
{
    free_blob(&program->ptx);
    free_blob(&program->cubin);
    free_blob(&program->ltoir);
    free_blob(&program->nvvm);
    free_blob(&program->optixir);
    free_blob(&program->log);
    program->pch_create_status = NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED;
    program->pch_heap_size_required_status = NVRTC_ERROR_INVALID_INPUT;
    program->pch_heap_size_required = 0;
    for (size_t index = 0; index < program->expression_count; ++index) {
        program->expressions[index].lowered = NULL;
        program->expressions[index].lowered_size = 0;
        program->expressions[index].lowered_status =
            NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
    }
}

static bool
initialize_precompile_state(nvrtcProgram program)
{
    program->pch_create_status = NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED;
    program->pch_heap_size_required_status = NVRTC_ERROR_INVALID_INPUT;
    return initialize_empty_blob(&program->ptx, true) &&
           initialize_empty_blob(&program->cubin, false) &&
           initialize_empty_blob(&program->log, true) &&
           initialize_empty_blob(&program->nvvm, false) &&
           initialize_empty_blob(&program->ltoir, false) &&
           initialize_empty_blob(&program->optixir, false);
}

static void
destroy_program_storage(nvrtcProgram program)
{
    if (!program)
        return;
    free(program->source);
    free(program->name);
    for (size_t index = 0; index < program->header_count; ++index) {
        free((void *)program->headers[index].name);
        free((void *)program->headers[index].source);
    }
    free(program->headers);
    for (size_t index = 0; index < program->expression_count; ++index) {
        free(program->expressions[index].source);
    }
    free(program->expressions);
    for (size_t index = 0; index < program->retained_lowered_name_count; ++index)
        free(program->retained_lowered_names[index]);
    free(program->retained_lowered_names);
    free_blob(&program->ptx);
    free_blob(&program->cubin);
    free_blob(&program->log);
    free_blob(&program->nvvm);
    free_blob(&program->ltoir);
    free_blob(&program->optixir);
    program->magic = 0;
    (void)pthread_mutex_destroy(&program->mutex);
    free(program);
}

static nvrtcResult
lock_program(nvrtcProgram program)
{
    if (!program || program->magic != NVK_NVRTC_PROGRAM_MAGIC)
        return NVRTC_ERROR_INVALID_PROGRAM;
    if (pthread_mutex_lock(&program->mutex) != 0)
        return NVRTC_ERROR_INTERNAL_ERROR;
    if (program->magic != NVK_NVRTC_PROGRAM_MAGIC) {
        (void)pthread_mutex_unlock(&program->mutex);
        return NVRTC_ERROR_INVALID_PROGRAM;
    }
    return NVRTC_SUCCESS;
}

static void
unlock_program(nvrtcProgram program)
{
    (void)pthread_mutex_unlock(&program->mutex);
}

static void
fill_request(nvrtcProgram program,
             struct nvk_nvrtc_compile_request *request)
{
    memset(request, 0, sizeof(*request));
    request->program_name = program->name;
    request->program_name_size = program->name_size;
    request->program_name_is_null = program->name_is_null;
    request->source = program->source;
    request->source_size = program->source_size;
    request->headers = program->headers;
    request->header_count = program->header_count;
    request->name_expression_count = program->expression_count;
}

static void
fill_expression_request(nvrtcProgram program,
                        struct nvk_nvrtc_compile_request *request,
                        const char *const *expressions,
                        const size_t *expression_sizes,
                        size_t expression_count)
{
    fill_request(program, request);
    request->name_expressions = expressions;
    request->name_expression_sizes = expression_sizes;
    request->name_expression_count = expression_count;
}

static void
move_reply_blob(struct nvk_nvrtc_blob *destination,
                char **data,
                size_t *size,
                size_t *data_size,
                nvrtcResult size_status,
                nvrtcResult data_status,
                nvrtcResult fallback_status)
{
    free_blob(destination);
    destination->size_status = size_status == NVK_NVRTC_STATUS_NOT_CALLED
        ? fallback_status : size_status;
    destination->data_status = data_status == NVK_NVRTC_STATUS_NOT_CALLED
        ? destination->size_status : data_status;
    destination->size = *size;
    destination->data_size = *data_size;
    destination->data = *data;
    *data = NULL;
    *size = 0;
    *data_size = 0;
}

static void
set_blob_error(struct nvk_nvrtc_blob *blob, nvrtcResult error)
{
    free_blob(blob);
    blob->size_status = error;
    blob->data_status = error;
}

static bool
reserve_retained_lowered_names(nvrtcProgram program, size_t additional)
{
    if (additional > SIZE_MAX - program->retained_lowered_name_count)
        return false;
    size_t required = program->retained_lowered_name_count + additional;
    if (required <= program->retained_lowered_name_capacity)
        return true;
    size_t capacity = program->retained_lowered_name_capacity
        ? program->retained_lowered_name_capacity : 8u;
    while (capacity < required) {
        if (capacity > SIZE_MAX / 2u) {
            capacity = required;
            break;
        }
        capacity *= 2u;
    }
    if (capacity > SIZE_MAX / sizeof(*program->retained_lowered_names))
        return false;
    char **grown = realloc(program->retained_lowered_names,
                           capacity * sizeof(*program->retained_lowered_names));
    if (!grown)
        return false;
    program->retained_lowered_names = grown;
    program->retained_lowered_name_capacity = capacity;
    return true;
}

static char *
retain_or_reuse_lowered_name(nvrtcProgram program, char **candidate)
{
    if (!program || !candidate || !*candidate)
        return NULL;
    for (size_t index = 0; index < program->retained_lowered_name_count; ++index) {
        char *retained = program->retained_lowered_names[index];
        if (strcmp(retained, *candidate) == 0) {
            free(*candidate);
            *candidate = NULL;
            return retained;
        }
    }
    if (program->retained_lowered_name_count >=
        program->retained_lowered_name_capacity)
        return NULL;
    char *retained = *candidate;
    program->retained_lowered_names[
        program->retained_lowered_name_count++] = retained;
    *candidate = NULL;
    return retained;
}

static void
store_compile_reply(nvrtcProgram program,
                    struct nvk_nvrtc_reply *reply,
                    nvrtcResult compile_status,
                    bool worker_succeeded)
{
    if (!worker_succeeded) {
        set_blob_error(&program->ptx, compile_status);
        set_blob_error(&program->cubin, compile_status);
        set_blob_error(&program->ltoir, compile_status);
        set_blob_error(&program->nvvm, compile_status);
        set_blob_error(&program->optixir, compile_status);
        program->pch_create_status = compile_status;
        program->pch_heap_size_required_status = compile_status;
        program->pch_heap_size_required = 0;
        if (reply->log && reply->log_data_size) {
            move_reply_blob(&program->log, &reply->log,
                            &reply->log_size, &reply->log_data_size,
                            reply->log_status, reply->log_get_status,
                            compile_status);
        } else {
            set_blob_error(&program->log, compile_status);
        }
        for (size_t index = 0; index < program->expression_count; ++index)
            program->expressions[index].lowered_status = compile_status;
        return;
    }
    move_reply_blob(&program->ptx, &reply->ptx,
                    &reply->ptx_size, &reply->ptx_data_size,
                    reply->ptx_status, reply->ptx_get_status,
                    compile_status);
    move_reply_blob(&program->cubin, &reply->cubin,
                    &reply->cubin_size, &reply->cubin_data_size,
                    reply->cubin_status, reply->cubin_get_status,
                    compile_status);
    move_reply_blob(&program->ltoir, &reply->ltoir,
                    &reply->ltoir_size, &reply->ltoir_data_size,
                    reply->ltoir_status, reply->ltoir_get_status,
                    compile_status);
    move_reply_blob(&program->nvvm, &reply->nvvm,
                    &reply->nvvm_size, &reply->nvvm_data_size,
                    reply->nvvm_status, reply->nvvm_get_status,
                    compile_status);
    move_reply_blob(&program->optixir, &reply->optixir,
                    &reply->optixir_size, &reply->optixir_data_size,
                    reply->optixir_status, reply->optixir_get_status,
                    compile_status);
    program->pch_create_status = valid_result(reply->pch_create_status)
        ? reply->pch_create_status : compile_status;
    program->pch_heap_size_required_status =
        valid_result(reply->pch_heap_size_required_status)
        ? reply->pch_heap_size_required_status : compile_status;
    program->pch_heap_size_required = reply->pch_heap_size_required;
    move_reply_blob(&program->log, &reply->log,
                    &reply->log_size, &reply->log_data_size,
                    reply->log_status, reply->log_get_status,
                    compile_status);

    if (reply->lowered_name_count != program->expression_count ||
        (reply->lowered_name_count && !reply->lowered_names)) {
        for (size_t index = 0; index < program->expression_count; ++index)
            program->expressions[index].lowered_status = NVRTC_ERROR_INTERNAL_ERROR;
        return;
    }
    for (size_t index = 0; index < program->expression_count; ++index) {
        struct nvk_nvrtc_expression *expression = &program->expressions[index];
        struct nvk_nvrtc_lowered_name *lowered = &reply->lowered_names[index];
        expression->add_status = lowered->add_status == NVK_NVRTC_STATUS_NOT_CALLED
            ? NVRTC_ERROR_INTERNAL_ERROR : lowered->add_status;
        expression->lowered_status = lowered->status == NVK_NVRTC_STATUS_NOT_CALLED
            ? compile_status : lowered->status;
        expression->lowered = retain_or_reuse_lowered_name(
            program, &lowered->value);
        expression->lowered_size = expression->lowered ? strlen(expression->lowered) + 1u : 0;
        if (lowered->value ||
            (lowered->status == NVRTC_SUCCESS && !expression->lowered))
            expression->lowered_status = NVRTC_ERROR_OUT_OF_MEMORY;
        lowered->value = NULL;
        lowered->size = 0;
    }
}

static nvrtcResult
blob_size(const struct nvk_nvrtc_blob *blob, size_t *size_out)
{
    if (!size_out)
        return NVRTC_ERROR_INVALID_INPUT;
    if (blob->size_status != NVRTC_SUCCESS)
        return blob->size_status;
    *size_out = blob->size;
    return NVRTC_SUCCESS;
}

static nvrtcResult
blob_data(const struct nvk_nvrtc_blob *blob, char *destination)
{
    if (!destination)
        return NVRTC_ERROR_INVALID_INPUT;
    if (blob->data_status != NVRTC_SUCCESS)
        return blob->data_status;
    if (blob->data_size && !blob->data)
        return NVRTC_ERROR_INTERNAL_ERROR;
    if (blob->data_size)
        memcpy(destination, blob->data, blob->data_size);
    return NVRTC_SUCCESS;
}

const char *
nvrtcGetErrorString(nvrtcResult result)
{
    int value = (int)result;
    if (value < 0 || (size_t)value >=
        sizeof(kErrorStrings) / sizeof(kErrorStrings[0]))
        return "NVRTC_ERROR unknown";
    return kErrorStrings[value];
}

nvrtcResult
nvrtcVersion(int *major, int *minor)
{
    if (!major || !minor)
        return NVRTC_ERROR_INVALID_INPUT;
    struct nvk_nvrtc_reply reply = {0};
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_query_version(&reply);
    nvrtcResult result = reply_result(transport, &reply);
    if (transport == NVK_NVRTC_TRANSPORT_SUCCESS && result == NVRTC_SUCCESS) {
        *major = reply.version_major;
        *minor = reply.version_minor;
    }
    nvk_nvrtc_backend_free_reply(&reply);
    return result;
}

nvrtcResult
nvrtcGetPCHHeapSize(size_t *size_out)
{
    if (!size_out)
        return NVRTC_ERROR_INVALID_INPUT;
    if (pthread_mutex_lock(&g_pch_heap_mutex) != 0)
        return NVRTC_ERROR_INTERNAL_ERROR;

    nvrtcResult result = load_pch_heap_size_locked();
    if (result == NVRTC_SUCCESS)
        *size_out = g_pch_heap_size;
    (void)pthread_mutex_unlock(&g_pch_heap_mutex);
    return result;
}

nvrtcResult
nvrtcSetPCHHeapSize(size_t size)
{
    if (pthread_mutex_lock(&g_pch_heap_mutex) != 0)
        return NVRTC_ERROR_INTERNAL_ERROR;

    struct nvk_nvrtc_reply reply;
    initialize_reply(&reply);
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_set_pch_heap_size(size, &reply);
    nvrtcResult result = reply_result(transport, &reply);
    if (result == NVRTC_SUCCESS) {
        g_pch_heap_size = reply.pch_heap_size;
        g_pch_heap_initialized = true;
    }
    nvk_nvrtc_backend_free_reply(&reply);
    (void)pthread_mutex_unlock(&g_pch_heap_mutex);
    return result;
}

nvrtcResult
nvrtcGetNumSupportedArchs(int *num_archs)
{
    if (!num_archs)
        return NVRTC_ERROR_INVALID_INPUT;
    struct nvk_nvrtc_reply reply;
    initialize_reply(&reply);
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_query_supported_archs(&reply);
    nvrtcResult result;
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS) {
        result = transport_result(transport);
    } else if (!valid_result(reply.arch_count_status)) {
        result = NVRTC_ERROR_INTERNAL_ERROR;
    } else {
        result = reply.arch_count_status;
        if (result == NVRTC_SUCCESS && reply.supported_arch_count < 0)
            result = NVRTC_ERROR_INTERNAL_ERROR;
        if (result == NVRTC_SUCCESS)
            *num_archs = reply.supported_arch_count;
    }
    nvk_nvrtc_backend_free_reply(&reply);
    return result;
}

nvrtcResult
nvrtcGetSupportedArchs(int *supported_archs)
{
    if (!supported_archs)
        return NVRTC_ERROR_INVALID_INPUT;
    struct nvk_nvrtc_reply reply;
    initialize_reply(&reply);
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_query_supported_archs(&reply);
    nvrtcResult result;
    if (transport != NVK_NVRTC_TRANSPORT_SUCCESS) {
        result = transport_result(transport);
    } else if (reply.arch_list_status == NVK_NVRTC_STATUS_NOT_CALLED) {
        result = valid_result(reply.arch_count_status) &&
                 reply.arch_count_status != NVRTC_SUCCESS
            ? reply.arch_count_status : NVRTC_ERROR_INTERNAL_ERROR;
    } else if (!valid_result(reply.arch_list_status)) {
        result = NVRTC_ERROR_INTERNAL_ERROR;
    } else {
        result = reply.arch_list_status;
        if (result == NVRTC_SUCCESS) {
            if (reply.supported_arch_count < 0 ||
                reply.supported_arch_list_count !=
                    (size_t)reply.supported_arch_count ||
                (reply.supported_arch_list_count && !reply.supported_arches) ||
                reply.supported_arch_list_count > SIZE_MAX / sizeof(int)) {
                result = NVRTC_ERROR_INTERNAL_ERROR;
            } else if (reply.supported_arch_list_count) {
                memcpy(supported_archs, reply.supported_arches,
                       reply.supported_arch_list_count * sizeof(int));
            }
        }
    }
    nvk_nvrtc_backend_free_reply(&reply);
    return result;
}

nvrtcResult
nvrtcCreateProgram(nvrtcProgram *program_out,
                   const char *source,
                   const char *name,
                   int num_headers,
                   const char *const *headers,
                   const char *const *include_names)
{
    if (program_out)
        *program_out = NULL;
    if (!program_out || !source || num_headers < 0 ||
        (size_t)num_headers > NVK_NVRTC_MAX_HEADER_COUNT ||
        (num_headers > 0 && (!headers || !include_names)))
        return NVRTC_ERROR_INVALID_INPUT;

    size_t source_size = 0;
    size_t name_size = 0;
    if (!bounded_string_size(source, NVK_NVRTC_MAX_SOURCE_BYTES, &source_size) ||
        (name && !bounded_string_size(name, NVK_NVRTC_MAX_PROGRAM_NAME_BYTES,
                                      &name_size)))
        return NVRTC_ERROR_INVALID_INPUT;

    nvrtcProgram program = calloc(1, sizeof(*program));
    if (!program)
        return NVRTC_ERROR_OUT_OF_MEMORY;
    if (pthread_mutex_init(&program->mutex, NULL) != 0) {
        free(program);
        return NVRTC_ERROR_PROGRAM_CREATION_FAILURE;
    }
    program->source = copy_bytes_as_string(source, source_size);
    program->source_size = source_size;
    program->name_is_null = name == NULL;
    program->name_size = name_size;
    program->compile_status = NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
    if (name)
        program->name = copy_bytes_as_string(name, name_size);
    if (!program->source || (name && !program->name))
        goto out_of_memory;

    if (num_headers > 0) {
        program->headers = calloc((size_t)num_headers,
                                  sizeof(*program->headers));
        if (!program->headers)
            goto out_of_memory;
        size_t total_header_bytes = 0;
        for (int index = 0; index < num_headers; ++index) {
            size_t header_size = 0;
            size_t include_size = 0;
            if (!headers[index] || !include_names[index] ||
                !bounded_string_size(headers[index], NVK_NVRTC_MAX_HEADER_BYTES,
                                     &header_size) ||
                !bounded_string_size(include_names[index],
                                     NVK_NVRTC_MAX_HEADER_NAME_BYTES,
                                     &include_size) || include_size == 0) {
                destroy_program_storage(program);
                return NVRTC_ERROR_INVALID_INPUT;
            }
            if (header_size > NVK_NVRTC_MAX_HEADER_BYTES - total_header_bytes) {
                destroy_program_storage(program);
                return NVRTC_ERROR_INVALID_INPUT;
            }
            total_header_bytes += header_size;
            char *header_source = copy_bytes_as_string(headers[index], header_size);
            char *header_name = copy_bytes_as_string(include_names[index], include_size);
            if (!header_source || !header_name) {
                free(header_source);
                free(header_name);
                goto out_of_memory;
            }
            program->headers[index].source = header_source;
            program->headers[index].source_size = header_size;
            program->headers[index].name = header_name;
            program->headers[index].name_size = include_size;
            program->header_count++;
        }
    }
    if (!initialize_precompile_state(program))
        goto out_of_memory;
    program->magic = NVK_NVRTC_PROGRAM_MAGIC;
    *program_out = program;
    return NVRTC_SUCCESS;

out_of_memory:
    destroy_program_storage(program);
    return NVRTC_ERROR_OUT_OF_MEMORY;
}

nvrtcResult
nvrtcDestroyProgram(nvrtcProgram *program_pointer)
{
    if (!program_pointer)
        return NVRTC_ERROR_INVALID_INPUT;
    nvrtcProgram program = *program_pointer;
    if (!program || program->magic != NVK_NVRTC_PROGRAM_MAGIC)
        return NVRTC_ERROR_INVALID_PROGRAM;
    if (pthread_mutex_lock(&program->mutex) != 0)
        return NVRTC_ERROR_INTERNAL_ERROR;
    program->magic = 0;
    *program_pointer = NULL;
    (void)pthread_mutex_unlock(&program->mutex);
    destroy_program_storage(program);
    return NVRTC_SUCCESS;
}

nvrtcResult
nvrtcCompileProgram(nvrtcProgram program, int num_options,
                    const char *const *options)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    if (num_options < 0 || (size_t)num_options > NVK_NVRTC_MAX_OPTIONS ||
        (num_options > 0 && !options)) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }

    const char **option_copies = NULL;
    size_t *option_sizes = NULL;
    if (num_options > 0) {
        option_copies = calloc((size_t)num_options, sizeof(*option_copies));
        option_sizes = calloc((size_t)num_options, sizeof(*option_sizes));
        if (!option_copies || !option_sizes) {
            free(option_copies);
            free(option_sizes);
            unlock_program(program);
            return NVRTC_ERROR_OUT_OF_MEMORY;
        }
        for (int index = 0; index < num_options; ++index) {
            size_t option_size = 0;
            if (!bounded_string_size(options[index], NVK_NVRTC_MAX_OPTION_BYTES,
                                     &option_size)) {
                for (int prior = 0; prior < index; ++prior)
                    free((void *)option_copies[prior]);
                free(option_copies);
                free(option_sizes);
                unlock_program(program);
                return NVRTC_ERROR_INVALID_INPUT;
            }
            option_copies[index] = copy_bytes_as_string(options[index], option_size);
            if (!option_copies[index]) {
                for (int prior = 0; prior < index; ++prior)
                    free((void *)option_copies[prior]);
                free(option_copies);
                free(option_sizes);
                unlock_program(program);
                return NVRTC_ERROR_OUT_OF_MEMORY;
            }
            option_sizes[index] = option_size;
        }
        size_t total_option_bytes = 0;
        for (int index = 0; index < num_options; ++index) {
            if (option_sizes[index] >
                NVK_NVRTC_MAX_TOTAL_OPTION_BYTES - total_option_bytes) {
                for (int prior = 0; prior < num_options; ++prior)
                    free((void *)option_copies[prior]);
                free(option_copies);
                free(option_sizes);
                unlock_program(program);
                return NVRTC_ERROR_INVALID_INPUT;
            }
            total_option_bytes += option_sizes[index];
        }
    }

    const char **expressions = NULL;
    size_t *expression_sizes = NULL;
    if (program->expression_count) {
        expressions = calloc(program->expression_count, sizeof(*expressions));
        expression_sizes = calloc(program->expression_count,
                                  sizeof(*expression_sizes));
        if (!expressions || !expression_sizes) {
            free(expressions);
            free(expression_sizes);
            for (int index = 0; index < num_options; ++index)
                free((void *)option_copies[index]);
            free(option_copies);
            free(option_sizes);
            unlock_program(program);
            return NVRTC_ERROR_OUT_OF_MEMORY;
        }
        for (size_t index = 0; index < program->expression_count; ++index) {
            expressions[index] = program->expressions[index].source;
            expression_sizes[index] = program->expressions[index].source_size;
        }
    }

    if (!reserve_retained_lowered_names(program, program->expression_count)) {
        free(expressions);
        free(expression_sizes);
        for (int index = 0; index < num_options; ++index)
            free((void *)option_copies[index]);
        free(option_copies);
        free(option_sizes);
        unlock_program(program);
        return NVRTC_ERROR_OUT_OF_MEMORY;
    }

    free_compilation_state(program);
    program->compile_attempted = true;
    program->compile_status = NVRTC_ERROR_INTERNAL_ERROR;

    struct nvk_nvrtc_compile_request request;
    fill_expression_request(program, &request, expressions, expression_sizes,
                            program->expression_count);
    request.options = option_copies;
    request.option_sizes = option_sizes;
    request.option_count = (size_t)num_options;
    request.flow_callback_enabled = program->flow_callback != NULL;
    request.flow_callback = program->flow_callback;
    request.flow_payload = program->flow_payload;
    nvrtcResult heap_result = nvrtcGetPCHHeapSize(&request.pch_heap_size);
    if (heap_result != NVRTC_SUCCESS) {
        struct nvk_nvrtc_reply failure_reply;
        initialize_reply(&failure_reply);
        failure_reply.status = heap_result;
        program->compile_status = heap_result;
        store_compile_reply(program, &failure_reply, heap_result, false);
        nvk_nvrtc_backend_free_reply(&failure_reply);
        free(expressions);
        free(expression_sizes);
        for (int index = 0; index < num_options; ++index)
            free((void *)option_copies[index]);
        free(option_copies);
        free(option_sizes);
        unlock_program(program);
        return heap_result;
    }

    struct nvk_nvrtc_reply reply;
    initialize_reply(&reply);
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_compile(&request, &reply);
    nvrtcResult result = reply_result(transport, &reply);
    program->compile_status = result;
    store_compile_reply(program, &reply, result,
                        transport == NVK_NVRTC_TRANSPORT_SUCCESS);
    nvk_nvrtc_backend_free_reply(&reply);

    free(expressions);
    free(expression_sizes);
    for (int index = 0; index < num_options; ++index)
        free((void *)option_copies[index]);
    free(option_copies);
    free(option_sizes);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcSetFlowCallback(nvrtcProgram program,
                     int (*callback)(void *, void *), void *payload)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    if (!callback) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }
    program->flow_callback = callback;
    program->flow_payload = payload;
    unlock_program(program);
    return NVRTC_SUCCESS;
}

nvrtcResult
nvrtcAddNameExpression(nvrtcProgram program, const char *name_expression)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    if (!name_expression) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }
    if (program->compile_attempted) {
        unlock_program(program);
        return NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION;
    }
    if (program->expression_count >= NVK_NVRTC_MAX_NAME_EXPRESSIONS) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }
    size_t expression_size = 0;
    if (!bounded_string_size(name_expression,
                             NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES,
                             &expression_size)) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }
    char *expression_copy = copy_bytes_as_string(name_expression,
                                                 expression_size);
    if (!expression_copy) {
        unlock_program(program);
        return NVRTC_ERROR_OUT_OF_MEMORY;
    }
    size_t new_count = program->expression_count + 1u;
    const char **expressions = calloc(new_count, sizeof(*expressions));
    size_t *expression_sizes = calloc(new_count, sizeof(*expression_sizes));
    if (!expressions || !expression_sizes) {
        free(expressions);
        free(expression_sizes);
        free(expression_copy);
        unlock_program(program);
        return NVRTC_ERROR_OUT_OF_MEMORY;
    }
    for (size_t index = 0; index < program->expression_count; ++index) {
        expressions[index] = program->expressions[index].source;
        expression_sizes[index] = program->expressions[index].source_size;
    }
    expressions[new_count - 1u] = expression_copy;
    expression_sizes[new_count - 1u] = expression_size;

    struct nvk_nvrtc_compile_request request;
    fill_expression_request(program, &request, expressions, expression_sizes,
                            new_count);
    struct nvk_nvrtc_reply reply;
    initialize_reply(&reply);
    enum nvk_nvrtc_transport_status transport =
        nvk_nvrtc_backend_add_name_expression(&request, &reply);
    nvrtcResult result = reply_result(transport, &reply);
    if (result == NVRTC_SUCCESS) {
        struct nvk_nvrtc_expression *grown = realloc(
            program->expressions, new_count * sizeof(*program->expressions));
        if (!grown) {
            result = NVRTC_ERROR_OUT_OF_MEMORY;
        } else {
            program->expressions = grown;
            program->expressions[new_count - 1u] =
                (struct nvk_nvrtc_expression){
                    .source = expression_copy,
                    .source_size = expression_size,
                    .lowered_status =
                        NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION,
                    .add_status = NVRTC_SUCCESS,
                };
            program->expression_count = new_count;
            expression_copy = NULL;
        }
    }
    nvk_nvrtc_backend_free_reply(&reply);
    free(expressions);
    free(expression_sizes);
    free(expression_copy);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetLoweredName(nvrtcProgram program, const char *name_expression,
                    const char **lowered_name)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    if (lowered_name)
        *lowered_name = NULL;
    if (!name_expression || !lowered_name) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }
    if (!program->compile_attempted) {
        unlock_program(program);
        return NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
    }
    size_t expression_size = 0;
    if (!bounded_string_size(name_expression,
                             NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES,
                             &expression_size)) {
        unlock_program(program);
        return NVRTC_ERROR_INVALID_INPUT;
    }
    for (size_t index = 0; index < program->expression_count; ++index) {
        struct nvk_nvrtc_expression *expression = &program->expressions[index];
        if (expression->source_size == expression_size &&
            memcmp(expression->source, name_expression, expression_size) == 0) {
            if (expression->lowered_status == NVRTC_SUCCESS &&
                expression->lowered)
                *lowered_name = expression->lowered;
            nvrtcResult result = expression->lowered_status;
            unlock_program(program);
            return result;
        }
    }
    unlock_program(program);
    return NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
}

nvrtcResult
nvrtcGetProgramLogSize(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_size(&program->log, size_out);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetProgramLog(nvrtcProgram program, char *log)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_data(&program->log, log);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetPTXSize(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_size(&program->ptx, size_out);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetPTX(nvrtcProgram program, char *ptx)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_data(&program->ptx, ptx);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetCUBINSize(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_size(&program->cubin, size_out);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetCUBIN(nvrtcProgram program, char *cubin)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_data(&program->cubin, cubin);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetNVVMSize(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_size(&program->nvvm, size_out);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetNVVM(nvrtcProgram program, char *nvvm)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_data(&program->nvvm, nvvm);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetLTOIRSize(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_size(&program->ltoir, size_out);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetLTOIR(nvrtcProgram program, char *ltoir)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_data(&program->ltoir, ltoir);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetOptiXIRSize(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_size(&program->optixir, size_out);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetOptiXIR(nvrtcProgram program, char *optixir)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = blob_data(&program->optixir, optixir);
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetPCHCreateStatus(nvrtcProgram program)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result = program->pch_create_status;
    unlock_program(program);
    return result;
}

nvrtcResult
nvrtcGetPCHHeapSizeRequired(nvrtcProgram program, size_t *size_out)
{
    nvrtcResult locked = lock_program(program);
    if (locked != NVRTC_SUCCESS)
        return locked;
    nvrtcResult result;
    if (!size_out) {
        result = NVRTC_ERROR_INVALID_INPUT;
    } else if (!valid_result(program->pch_heap_size_required_status)) {
        result = NVRTC_ERROR_INTERNAL_ERROR;
    } else {
        result = program->pch_heap_size_required_status;
        if (result == NVRTC_SUCCESS)
            *size_out = program->pch_heap_size_required;
    }
    unlock_program(program);
    return result;
}
