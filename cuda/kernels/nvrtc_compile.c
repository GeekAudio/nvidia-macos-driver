/* Isolated official-NVRTC workers; PCH-enabled sessions keep one ELF loader alive. */
#define _DARWIN_C_SOURCE 1

#include "nvrtc_vendor.h"
#include "../nvrtc_wire.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define NVK_NVRTC_MAX_WIRE_FILE_BYTES ((uint64_t)768u * 1024u * 1024u)

static bool valid_result(int32_t value)
{
    return value >= (int32_t)NVRTC_SUCCESS &&
           value <= (int32_t)NVRTC_ERROR_CANCELLED;
}

struct worker_request {
    uint32_t operation;
    struct nvk_nvrtc_compile_request compile;
    struct nvk_nvrtc_header_input *headers;
    char **header_names;
    char **header_sources;
    char **options;
    size_t *option_sizes;
    char **expressions;
    size_t *expression_sizes;
    char *source;
    char *program_name;
};

static void set_error(char *error, size_t capacity, const char *message)
{
    if (!error || capacity == 0)
        return;
    size_t length = strlen(message);
    if (length >= capacity)
        length = capacity - 1;
    memcpy(error, message, length);
    error[length] = '\0';
}

static void free_worker_request(struct worker_request *request)
{
    if (!request)
        return;
    free(request->source);
    free(request->program_name);
    for (size_t index = 0; index < request->compile.header_count; ++index) {
        free(request->header_names ? request->header_names[index] : NULL);
        free(request->header_sources ? request->header_sources[index] : NULL);
    }
    for (size_t index = 0; index < request->compile.option_count; ++index)
        free(request->options ? request->options[index] : NULL);
    for (size_t index = 0; index < request->compile.name_expression_count;
         ++index)
        free(request->expressions ? request->expressions[index] : NULL);
    free(request->headers);
    free(request->header_names);
    free(request->header_sources);
    free(request->options);
    free(request->option_sizes);
    free(request->expressions);
    free(request->expression_sizes);
    memset(request, 0, sizeof(*request));
}

static bool read_blob(FILE *input, uint64_t encoded_size, size_t maximum,
                      bool text, char **bytes_out, size_t *size_out,
                      char *error, size_t error_capacity)
{
    if (!input || !bytes_out || !size_out || encoded_size > maximum ||
        encoded_size > SIZE_MAX - 1u) {
        set_error(error, error_capacity, "request field exceeds its size limit");
        return false;
    }
    size_t size = (size_t)encoded_size;
    char *bytes = malloc(size + 1u);
    if (!bytes) {
        set_error(error, error_capacity, "out of memory reading request");
        return false;
    }
    if (size && fread(bytes, 1, size, input) != size) {
        free(bytes);
        set_error(error, error_capacity, "truncated request payload");
        return false;
    }
    if (text && size && memchr(bytes, '\0', size)) {
        free(bytes);
        set_error(error, error_capacity, "request text contains an embedded NUL");
        return false;
    }
    bytes[size] = '\0';
    *bytes_out = bytes;
    *size_out = size;
    return true;
}

static bool read_wire_text(FILE *input, uint32_t encoded_size, size_t maximum,
                           char **text_out, size_t *size_out,
                           char *error, size_t error_capacity)
{
    char *text = NULL;
    size_t size = 0;
    if (encoded_size == UINT32_MAX || encoded_size > maximum ||
        !read_blob(input, encoded_size, maximum, true, &text, &size,
                   error, error_capacity)) {
        if (encoded_size == UINT32_MAX)
            set_error(error, error_capacity, "unexpected null string in request");
        return false;
    }
    *text_out = text;
    *size_out = size;
    return true;
}

static bool allocate_request_arrays(struct worker_request *request,
                                    uint32_t header_count,
                                    uint32_t option_count,
                                    uint32_t expression_count,
                                    char *error, size_t error_capacity)
{
    if (header_count > NVK_NVRTC_MAX_HEADER_COUNT ||
        option_count > NVK_NVRTC_MAX_OPTIONS ||
        expression_count > NVK_NVRTC_MAX_NAME_EXPRESSIONS) {
        set_error(error, error_capacity, "request exceeds NVRTC count limits");
        return false;
    }
    request->compile.header_count = header_count;
    request->compile.option_count = option_count;
    request->compile.name_expression_count = expression_count;

    if (header_count) {
        request->headers = calloc(header_count, sizeof(*request->headers));
        request->header_names = calloc(header_count,
                                       sizeof(*request->header_names));
        request->header_sources = calloc(header_count,
                                         sizeof(*request->header_sources));
        if (!request->headers || !request->header_names ||
            !request->header_sources)
            goto out_of_memory;
    }
    if (option_count) {
        request->options = calloc(option_count, sizeof(*request->options));
        request->option_sizes = calloc(option_count,
                                       sizeof(*request->option_sizes));
        if (!request->options || !request->option_sizes)
            goto out_of_memory;
    }
    if (expression_count) {
        request->expressions = calloc(expression_count,
                                      sizeof(*request->expressions));
        request->expression_sizes = calloc(expression_count,
                                           sizeof(*request->expression_sizes));
        if (!request->expressions || !request->expression_sizes)
            goto out_of_memory;
    }
    return true;

out_of_memory:
    set_error(error, error_capacity, "out of memory allocating request arrays");
    return false;
}

static bool read_request_payload(FILE *input, struct worker_request *request,
                                 char *error, size_t error_capacity)
{
    uint32_t header_count = 0;
    uint32_t option_count = 0;
    uint32_t expression_count = 0;
    uint32_t program_name_is_null = 0;
    uint64_t source_size = 0;
    uint32_t program_name_size = 0;
    uint32_t flow_callback_enabled = 0;
    uint64_t pch_heap_size = 0;
    if (!nvk_nvrtc_wire_read_u32(input, &header_count) ||
        !nvk_nvrtc_wire_read_u32(input, &option_count) ||
        !nvk_nvrtc_wire_read_u32(input, &expression_count) ||
        !nvk_nvrtc_wire_read_u32(input, &program_name_is_null) ||
        !nvk_nvrtc_wire_read_u64(input, &source_size) ||
        !nvk_nvrtc_wire_read_u32(input, &program_name_size) ||
        !nvk_nvrtc_wire_read_u32(input, &flow_callback_enabled) ||
        flow_callback_enabled > 1 ||
        !nvk_nvrtc_wire_read_u64(input, &pch_heap_size) ||
        pch_heap_size > SIZE_MAX ||
        program_name_is_null > 1 ||
        (program_name_is_null && program_name_size != 0)) {
        set_error(error, error_capacity, "invalid NVRTC compile request header");
        return false;
    }
    request->compile.program_name_is_null = program_name_is_null != 0;
    request->compile.pch_heap_size = (size_t)pch_heap_size;
    request->compile.flow_callback_enabled = flow_callback_enabled != 0;
    if (!allocate_request_arrays(request, header_count, option_count,
                                 expression_count, error, error_capacity))
        return false;

    size_t source_length = 0;
    if (!read_blob(input, source_size, NVK_NVRTC_MAX_SOURCE_BYTES, true,
                   &request->source, &source_length, error, error_capacity))
        return false;
    request->compile.source = request->source;
    request->compile.source_size = source_length;

    if (!program_name_is_null) {
        size_t name_length = 0;
        if (!read_wire_text(input, program_name_size,
                            NVK_NVRTC_MAX_PROGRAM_NAME_BYTES,
                            &request->program_name, &name_length,
                            error, error_capacity))
            return false;
        request->compile.program_name = request->program_name;
        request->compile.program_name_size = name_length;
    } else {
        request->compile.program_name_is_null = true;
    }

    size_t aggregate_header_bytes = 0;
    for (size_t index = 0; index < header_count; ++index) {
        uint32_t name_size = 0;
        uint64_t header_source_size = 0;
        size_t name_length = 0;
        size_t header_source_length = 0;
        if (!nvk_nvrtc_wire_read_u32(input, &name_size) ||
            !nvk_nvrtc_wire_read_u64(input, &header_source_size) ||
            !read_wire_text(input, name_size,
                            NVK_NVRTC_MAX_HEADER_NAME_BYTES,
                            &request->header_names[index], &name_length,
                            error, error_capacity) ||
            header_source_size > NVK_NVRTC_MAX_HEADER_BYTES - aggregate_header_bytes ||
            !read_blob(input, header_source_size,
                       NVK_NVRTC_MAX_HEADER_BYTES - aggregate_header_bytes,
                       true, &request->header_sources[index],
                       &header_source_length, error, error_capacity)) {
            if (error && error[0] == '\0')
                set_error(error, error_capacity,
                          "invalid or oversized NVRTC header record");
            return false;
        }
        aggregate_header_bytes += header_source_length;
        request->headers[index] = (struct nvk_nvrtc_header_input){
            .name = request->header_names[index],
            .name_size = name_length,
            .source = request->header_sources[index],
            .source_size = header_source_length,
        };
    }

    size_t aggregate_option_bytes = 0;
    for (size_t index = 0; index < option_count; ++index) {
        uint32_t option_size = 0;
        size_t option_length = 0;
        if (!nvk_nvrtc_wire_read_u32(input, &option_size) ||
            option_size > NVK_NVRTC_MAX_OPTION_BYTES ||
            option_size > NVK_NVRTC_MAX_TOTAL_OPTION_BYTES - aggregate_option_bytes ||
            !read_wire_text(input, option_size, NVK_NVRTC_MAX_OPTION_BYTES,
                            &request->options[index], &option_length,
                            error, error_capacity)) {
            set_error(error, error_capacity, "invalid or oversized NVRTC option");
            return false;
        }
        aggregate_option_bytes += option_length;
        request->option_sizes[index] = option_length;
    }

    for (size_t index = 0; index < expression_count; ++index) {
        uint32_t expression_size = 0;
        size_t expression_length = 0;
        if (!nvk_nvrtc_wire_read_u32(input, &expression_size) ||
            !read_wire_text(input, expression_size,
                            NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES,
                            &request->expressions[index], &expression_length,
                            error, error_capacity)) {
            set_error(error, error_capacity,
                      "invalid or oversized NVRTC name expression");
            return false;
        }
        request->expression_sizes[index] = expression_length;
    }

    request->compile.headers = request->headers;
    request->compile.options = (const char *const *)request->options;
    request->compile.option_sizes = request->option_sizes;
    request->compile.name_expressions =
        (const char *const *)request->expressions;
    request->compile.name_expression_sizes = request->expression_sizes;
    return true;
}

static bool read_request_file(const char *path, struct worker_request *request,
                              struct stat *file_info_out,
                              char *error, size_t error_capacity)
{
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0) {
        snprintf(error, error_capacity, "cannot open request: %s",
                 strerror(errno));
        return false;
    }
    struct stat info;
    if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_size < NVK_NVRTC_WIRE_REQUEST_HEADER_SIZE ||
        (uint64_t)info.st_size > NVK_NVRTC_MAX_WIRE_FILE_BYTES) {
        set_error(error, error_capacity, "request is not a bounded regular file");
        close(descriptor);
        return false;
    }
    if (file_info_out)
        *file_info_out = info;
    FILE *input = fdopen(descriptor, "rb");
    if (!input) {
        snprintf(error, error_capacity, "cannot read request: %s",
                 strerror(errno));
        close(descriptor);
        return false;
    }

    char magic[NVK_NVRTC_WIRE_MAGIC_SIZE];
    uint32_t version = 0;
    uint32_t operation = 0;
    uint64_t total_size = 0;
    bool valid = nvk_nvrtc_wire_read_bytes(input, magic, sizeof(magic)) &&
                 memcmp(magic, NVK_NVRTC_WIRE_REQUEST_MAGIC, sizeof(magic)) == 0 &&
                 nvk_nvrtc_wire_read_u32(input, &version) &&
                 version == NVK_NVRTC_WIRE_VERSION &&
                 nvk_nvrtc_wire_read_u32(input, &operation) &&
                 (operation == NVK_NVRTC_WIRE_QUERY_VERSION ||
                  operation == NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS ||
                  operation == NVK_NVRTC_WIRE_QUERY_PCH_HEAP_SIZE ||
                  operation == NVK_NVRTC_WIRE_COMPILE ||
                  operation == NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION ||
                  operation == NVK_NVRTC_WIRE_SET_PCH_HEAP_SIZE) &&
                 nvk_nvrtc_wire_read_u64(input, &total_size) &&
                 total_size == (uint64_t)info.st_size;
    if (!valid) {
        set_error(error, error_capacity, "invalid NVRTC worker request header");
        fclose(input);
        return false;
    }

    request->operation = operation;
    request->compile.program_name_is_null = true;
    if ((operation == NVK_NVRTC_WIRE_QUERY_VERSION ||
         operation == NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS ||
         operation == NVK_NVRTC_WIRE_QUERY_PCH_HEAP_SIZE) &&
        total_size != NVK_NVRTC_WIRE_REQUEST_HEADER_SIZE) {
        set_error(error, error_capacity,
                  "NVRTC query has unexpected request payload");
        fclose(input);
        return false;
    }
    if ((operation == NVK_NVRTC_WIRE_COMPILE ||
         operation == NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION) &&
        !read_request_payload(input, request, error, error_capacity)) {
        fclose(input);
        return false;
    }
    if (operation == NVK_NVRTC_WIRE_SET_PCH_HEAP_SIZE) {
        uint64_t pch_heap_size = 0;
        if (total_size != NVK_NVRTC_WIRE_REQUEST_HEADER_SIZE + 8u ||
            !nvk_nvrtc_wire_read_u64(input, &pch_heap_size) ||
            pch_heap_size > SIZE_MAX) {
            set_error(error, error_capacity,
                      "invalid PCH heap size setter request");
            fclose(input);
            return false;
        }
        request->compile.pch_heap_size = (size_t)pch_heap_size;
    }
    if (operation == NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION &&
        (request->compile.option_count != 0 ||
         request->compile.name_expression_count == 0)) {
        set_error(error, error_capacity,
                  "add-name-expression request requires expressions and no options");
        fclose(input);
        return false;
    }
    if (fgetc(input) != EOF || ferror(input)) {
        set_error(error, error_capacity, "trailing or unreadable request bytes");
        fclose(input);
        return false;
    }
    if (fclose(input) != 0) {
        set_error(error, error_capacity, "could not close request file");
        return false;
    }
    return true;
}

static bool add_response_size(uint64_t *total, uint64_t amount)
{
    if (!total || amount > UINT64_MAX - *total ||
        *total + amount > NVK_NVRTC_MAX_WIRE_FILE_BYTES)
        return false;
    *total += amount;
    return true;
}

static bool valid_output(const char *data, size_t reported_size,
                         size_t data_size, size_t maximum, bool text)
{
    if (reported_size > maximum || data_size > maximum)
        return false;
    if (data_size == 0)
        return true;
    if (!data || data_size > reported_size)
        return false;
    if (text && (data[data_size - 1] != '\0' ||
                 memchr(data, '\0', data_size - 1) != NULL))
        return false;
    return true;
}

static bool response_size(const struct worker_request *request,
                          const struct nvk_nvrtc_reply *reply,
                          uint64_t *size_out)
{
    uint64_t total = NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE;
    if (request->operation == NVK_NVRTC_WIRE_QUERY_VERSION) {
        if (!add_response_size(&total, 8u))
            return false;
        *size_out = total;
        return true;
    }
    if (request->operation == NVK_NVRTC_WIRE_QUERY_PCH_HEAP_SIZE ||
        request->operation == NVK_NVRTC_WIRE_SET_PCH_HEAP_SIZE) {
        if (reply && reply->status == NVRTC_SUCCESS &&
            !add_response_size(&total, 8u))
            return false;
        *size_out = total;
        return true;
    }
    if (request->operation == NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS) {
        if (!reply || !size_out ||
            reply->supported_arch_list_count > NVK_NVRTC_MAX_SUPPORTED_ARCHS ||
            (reply->supported_arch_list_count && !reply->supported_arches) ||
            (reply->arch_count_status == NVRTC_SUCCESS &&
             (reply->supported_arch_count < 0 ||
              (unsigned)reply->supported_arch_count >
                  NVK_NVRTC_MAX_SUPPORTED_ARCHS)) ||
            (reply->arch_list_status == NVRTC_SUCCESS &&
             (reply->arch_count_status != NVRTC_SUCCESS ||
              reply->supported_arch_list_count !=
                  (size_t)reply->supported_arch_count)) ||
            (reply->arch_list_status != NVRTC_SUCCESS &&
             reply->supported_arch_list_count != 0) ||
            !add_response_size(
                &total, NVK_NVRTC_WIRE_QUERY_ARCHS_RESPONSE_FIXED_SIZE) ||
            !add_response_size(&total,
                               reply->supported_arch_list_count * sizeof(int32_t)))
            return false;
        *size_out = total;
        return true;
    }
    if (request->operation == NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION) {
        *size_out = total;
        return true;
    }

    if (!reply || !size_out ||
        (reply->lowered_name_count != request->compile.name_expression_count &&
         !(reply->lowered_name_count == 0 &&
           reply->status != NVRTC_SUCCESS)) ||
        (reply->lowered_name_count && !reply->lowered_names) ||
        (reply->ptx_get_status == NVRTC_SUCCESS &&
         reply->ptx_data_size != reply->ptx_size) ||
        (reply->ptx_get_status != NVRTC_SUCCESS && reply->ptx_data_size != 0) ||
        (reply->cubin_get_status == NVRTC_SUCCESS &&
         reply->cubin_data_size != reply->cubin_size) ||
        (reply->cubin_get_status != NVRTC_SUCCESS &&
         reply->cubin_data_size != 0) ||
        (reply->ltoir_get_status == NVRTC_SUCCESS &&
         reply->ltoir_data_size != reply->ltoir_size) ||
        (reply->ltoir_get_status != NVRTC_SUCCESS &&
         reply->ltoir_data_size != 0) ||
        (reply->nvvm_get_status == NVRTC_SUCCESS &&
         reply->nvvm_data_size != reply->nvvm_size) ||
        (reply->nvvm_get_status != NVRTC_SUCCESS &&
         reply->nvvm_data_size != 0) ||
        (reply->optixir_get_status == NVRTC_SUCCESS &&
         reply->optixir_data_size != reply->optixir_size) ||
        (reply->optixir_get_status != NVRTC_SUCCESS &&
         reply->optixir_data_size != 0) ||
        (reply->pch_create_status != NVK_NVRTC_STATUS_NOT_CALLED &&
         !valid_result((int32_t)reply->pch_create_status)) ||
        (reply->pch_heap_size_required_status !=
             NVK_NVRTC_STATUS_NOT_CALLED &&
         !valid_result((int32_t)reply->pch_heap_size_required_status)) ||
        (reply->pch_heap_size_required_status != NVRTC_SUCCESS &&
         reply->pch_heap_size_required != 0) ||
        (reply->log_get_status == NVRTC_SUCCESS &&
         reply->log_data_size != reply->log_size) ||
        (reply->log_get_status != NVRTC_SUCCESS && reply->log_data_size != 0) ||
        !valid_output(reply->ptx, reply->ptx_size, reply->ptx_data_size,
                      NVK_NVRTC_MAX_PTX_BYTES, true) ||
        !valid_output(reply->cubin, reply->cubin_size, reply->cubin_data_size,
                      NVK_NVRTC_MAX_CUBIN_BYTES, false) ||
        !valid_output(reply->ltoir, reply->ltoir_size,
                      reply->ltoir_data_size, NVK_NVRTC_MAX_LTOIR_BYTES,
                      false) ||
        !valid_output(reply->nvvm, reply->nvvm_size,
                      reply->nvvm_data_size, NVK_NVRTC_MAX_NVVM_BYTES, false) ||
        !valid_output(reply->optixir, reply->optixir_size,
                      reply->optixir_data_size,
                      NVK_NVRTC_MAX_OPTIXIR_BYTES, false) ||
        !valid_output(reply->log, reply->log_size, reply->log_data_size,
                      NVK_NVRTC_MAX_LOG_BYTES, true) ||
        !add_response_size(&total,
                           NVK_NVRTC_WIRE_COMPILE_RESPONSE_FIXED_SIZE) ||
        !add_response_size(&total, reply->ptx_data_size) ||
        !add_response_size(&total, reply->cubin_data_size) ||
        !add_response_size(&total, reply->log_data_size) ||
        !add_response_size(&total, reply->ltoir_data_size) ||
        !add_response_size(&total, reply->nvvm_data_size) ||
        !add_response_size(&total, reply->optixir_data_size))
        return false;

    for (size_t index = 0; index < reply->lowered_name_count; ++index) {
        const struct nvk_nvrtc_lowered_name *name = &reply->lowered_names[index];
        if (name->size > NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES + 1u ||
            (name->status == NVRTC_SUCCESS && name->size == 0) ||
            (name->status != NVRTC_SUCCESS && name->size != 0) ||
            (name->size && (!name->value || name->value[name->size - 1] != '\0' ||
                            memchr(name->value, '\0', name->size - 1) != NULL)) ||
            !add_response_size(&total, 12u) ||
            !add_response_size(&total, name->size))
            return false;
    }
    *size_out = total;
    return true;
}

static bool write_response(FILE *output, const struct worker_request *request,
                           const struct nvk_nvrtc_reply *reply)
{
    uint64_t total_size = 0;
    uint32_t operation = request->operation;
    nvrtcResult status = reply ? reply->status : NVRTC_ERROR_INTERNAL_ERROR;
    if (reply && operation == NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS)
        status = reply->arch_count_status;
    if (!response_size(request, reply, &total_size))
        return false;
    if (!nvk_nvrtc_wire_write_bytes(output, NVK_NVRTC_WIRE_RESPONSE_MAGIC,
                                    NVK_NVRTC_WIRE_MAGIC_SIZE) ||
        !nvk_nvrtc_wire_write_u32(output, NVK_NVRTC_WIRE_VERSION) ||
        !nvk_nvrtc_wire_write_u32(output, operation) ||
        !nvk_nvrtc_wire_write_i32(output, (int32_t)status) ||
        !nvk_nvrtc_wire_write_u64(output, total_size))
        return false;

    if (operation == NVK_NVRTC_WIRE_QUERY_VERSION) {
        if (!nvk_nvrtc_wire_write_i32(output, reply->version_major) ||
            !nvk_nvrtc_wire_write_i32(output, reply->version_minor))
            return false;
    } else if (operation == NVK_NVRTC_WIRE_QUERY_PCH_HEAP_SIZE ||
               operation == NVK_NVRTC_WIRE_SET_PCH_HEAP_SIZE) {
        if (status == NVRTC_SUCCESS &&
            !nvk_nvrtc_wire_write_u64(output, reply->pch_heap_size))
            return false;
    } else if (operation == NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS) {
        if (!nvk_nvrtc_wire_write_i32(output,
                                     (int32_t)reply->arch_count_status) ||
            !nvk_nvrtc_wire_write_i32(output,
                                     (int32_t)reply->arch_list_status) ||
            !nvk_nvrtc_wire_write_i32(output,
                                     reply->supported_arch_count) ||
            reply->supported_arch_list_count > UINT32_MAX ||
            !nvk_nvrtc_wire_write_u32(
                output, (uint32_t)reply->supported_arch_list_count))
            return false;
        for (size_t index = 0; index < reply->supported_arch_list_count; ++index) {
            if (!nvk_nvrtc_wire_write_i32(
                    output, (int32_t)reply->supported_arches[index]))
                return false;
        }
    } else if (operation == NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION) {
        /* The header carries nvrtcAddNameExpression's exact return value. */
    } else {
        const uint32_t lowered_count = (uint32_t)reply->lowered_name_count;
        if (!nvk_nvrtc_wire_write_i32(output, (int32_t)reply->ptx_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->ptx_get_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->cubin_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->cubin_get_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->log_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->log_get_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->ltoir_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->ltoir_get_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->nvvm_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->nvvm_get_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->optixir_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->optixir_get_status) ||
            !nvk_nvrtc_wire_write_i32(output, (int32_t)reply->pch_create_status) ||
            !nvk_nvrtc_wire_write_i32(
                output, (int32_t)reply->pch_heap_size_required_status) ||
            !nvk_nvrtc_wire_write_u32(output, lowered_count) ||
            !nvk_nvrtc_wire_write_u32(output, 0) ||
            !nvk_nvrtc_wire_write_u64(output, reply->ptx_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->ptx_data_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->cubin_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->cubin_data_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->log_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->log_data_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->ltoir_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->ltoir_data_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->nvvm_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->nvvm_data_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->optixir_size) ||
            !nvk_nvrtc_wire_write_u64(output, reply->optixir_data_size) ||
            !nvk_nvrtc_wire_write_u64(output,
                                      reply->pch_heap_size_required) ||
            !nvk_nvrtc_wire_write_bytes(output, reply->ptx,
                                        reply->ptx_data_size) ||
            !nvk_nvrtc_wire_write_bytes(output, reply->cubin,
                                        reply->cubin_data_size) ||
            !nvk_nvrtc_wire_write_bytes(output, reply->log,
                                        reply->log_data_size) ||
            !nvk_nvrtc_wire_write_bytes(output, reply->ltoir,
                                        reply->ltoir_data_size) ||
            !nvk_nvrtc_wire_write_bytes(output, reply->nvvm,
                                        reply->nvvm_data_size) ||
            !nvk_nvrtc_wire_write_bytes(output, reply->optixir,
                                        reply->optixir_data_size))
            return false;
        for (size_t index = 0; index < reply->lowered_name_count; ++index) {
            const struct nvk_nvrtc_lowered_name *name =
                &reply->lowered_names[index];
            if (!nvk_nvrtc_wire_write_i32(output, (int32_t)name->add_status) ||
                !nvk_nvrtc_wire_write_i32(output, (int32_t)name->status) ||
                name->size > UINT32_MAX ||
                !nvk_nvrtc_wire_write_u32(output, (uint32_t)name->size) ||
                !nvk_nvrtc_wire_write_bytes(output, name->value, name->size))
                return false;
        }
    }
    return fflush(output) == 0 && !ferror(output);
}

static void free_reply(struct nvk_nvrtc_reply *reply)
{
    if (!reply)
        return;
    free(reply->ptx);
    free(reply->cubin);
    free(reply->ltoir);
    free(reply->nvvm);
    free(reply->optixir);
    free(reply->log);
    free(reply->supported_arches);
    for (size_t index = 0; index < reply->lowered_name_count; ++index)
        free(reply->lowered_names[index].value);
    free(reply->lowered_names);
    memset(reply, 0, sizeof(*reply));
}

static bool resolve_library_path(const char *override, const char *basename,
                                 char output[PATH_MAX], char *error,
                                 size_t error_capacity)
{
    char candidate[PATH_MAX];
    if (override) {
        if (!override[0] || override[0] != '/') {
            set_error(error, error_capacity,
                      "NVRTC library overrides must be absolute paths");
            return false;
        }
        if (strlen(override) >= sizeof(candidate)) {
            set_error(error, error_capacity, "NVRTC library path is too long");
            return false;
        }
        strcpy(candidate, override);
    } else {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') {
            set_error(error, error_capacity,
                      "HOME is unavailable for the NVRTC compiler cache path");
            return false;
        }
        int length = snprintf(candidate, sizeof(candidate),
                              "%s/Library/Caches/GeekAudio/NVK-CUDA/nvrtc-12.9.86/%s",
                              home, basename);
        if (length < 0 || (size_t)length >= sizeof(candidate)) {
            set_error(error, error_capacity, "NVRTC compiler cache path is too long");
            return false;
        }
    }

    if (!realpath(candidate, output)) {
        if (error && error_capacity)
            snprintf(error, error_capacity, "cannot resolve %s: %s",
                     candidate, strerror(errno));
        return false;
    }
    struct stat info;
    if (stat(output, &info) != 0 || !S_ISREG(info.st_mode) ||
        access(output, R_OK) != 0) {
        if (error && error_capacity)
            snprintf(error, error_capacity, "NVRTC dependency is not a readable regular file: %s",
                     output);
        return false;
    }
    return true;
}

static bool resolve_nvrtc_library_pair(char nvrtc_path[PATH_MAX],
                                       char builtins_path[PATH_MAX],
                                       char *error, size_t error_capacity)
{
    const char *nvrtc_override = getenv("NVK_CUDA_LIBNVRTC");
    const char *builtins_override = getenv("NVK_CUDA_NVRTC_BUILTINS");
    if ((nvrtc_override == NULL) != (builtins_override == NULL)) {
        set_error(error, error_capacity,
                  "set both NVK_CUDA_LIBNVRTC and NVK_CUDA_NVRTC_BUILTINS for a custom NVRTC cache pair");
        return false;
    }
    return resolve_library_path(nvrtc_override, "libnvrtc.so.12",
                                nvrtc_path, error, error_capacity) &&
           resolve_library_path(builtins_override,
                                "libnvrtc-builtins.so.12.9",
                                builtins_path, error, error_capacity);
}

static int open_output_file(const char *path, const struct stat *input_info)
{
    int descriptor = open(path, O_WRONLY | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0)
        return -1;
    struct stat output_info;
    if (fstat(descriptor, &output_info) != 0 || !S_ISREG(output_info.st_mode) ||
        (input_info && input_info->st_dev == output_info.st_dev &&
         input_info->st_ino == output_info.st_ino) ||
        ftruncate(descriptor, 0) != 0) {
        int saved_errno = errno ? errno : EINVAL;
        close(descriptor);
        errno = saved_errno;
        return -1;
    }
    return descriptor;
}

static bool read_full(int descriptor, void *buffer, size_t size)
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

static bool write_full(int descriptor, const void *buffer, size_t size)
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

static void encode_u32(unsigned char output[4], uint32_t value)
{
    output[0] = (unsigned char)value;
    output[1] = (unsigned char)(value >> 8);
    output[2] = (unsigned char)(value >> 16);
    output[3] = (unsigned char)(value >> 24);
}

static uint32_t decode_u32(const unsigned char input[4])
{
    return (uint32_t)input[0] | ((uint32_t)input[1] << 8) |
           ((uint32_t)input[2] << 16) | ((uint32_t)input[3] << 24);
}

static bool read_control_request(uint32_t *command)
{
    unsigned char message[NVK_NVRTC_CONTROL_MESSAGE_SIZE];
    if (!command ||
        !read_full(STDIN_FILENO, message, sizeof(message)) ||
        memcmp(message, NVK_NVRTC_CONTROL_REQUEST_MAGIC, 8u) != 0 ||
        decode_u32(message + 8u) != NVK_NVRTC_CONTROL_VERSION)
        return false;
    *command = decode_u32(message + 12u);
    return true;
}

static bool write_control_response(uint32_t status)
{
    unsigned char message[NVK_NVRTC_CONTROL_MESSAGE_SIZE];
    memcpy(message, NVK_NVRTC_CONTROL_RESPONSE_MAGIC, 8u);
    encode_u32(message + 8u, NVK_NVRTC_CONTROL_VERSION);
    encode_u32(message + 12u, status);
    return write_full(3, message, sizeof(message));
}

static bool worker_paths(char request_path[PATH_MAX],
                         char response_path[PATH_MAX],
                         char diagnostic_path[PATH_MAX])
{
    const char *temporary_directory = getenv("TMPDIR");
    char canonical[PATH_MAX];
    struct stat info;
    if (!temporary_directory || temporary_directory[0] != '/' ||
        !realpath(temporary_directory, canonical) ||
        lstat(temporary_directory, &info) != 0 || !S_ISDIR(info.st_mode) ||
        info.st_uid != geteuid() || (info.st_mode & 077u) != 0)
        return false;
    int request_length = snprintf(request_path, PATH_MAX, "%s/request.bin",
                                  canonical);
    int response_length = snprintf(response_path, PATH_MAX,
                                   "%s/response.bin", canonical);
    int diagnostic_length = snprintf(diagnostic_path, PATH_MAX,
                                     "%s/worker.stderr", canonical);
    return request_length >= 0 && request_length < PATH_MAX &&
           response_length >= 0 && response_length < PATH_MAX &&
           diagnostic_length >= 0 && diagnostic_length < PATH_MAX;
}

static bool redirect_diagnostics(const char *path)
{
    int descriptor = open(path, O_WRONLY | O_TRUNC | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0)
        return false;
    struct stat info;
    bool valid = fstat(descriptor, &info) == 0 && S_ISREG(info.st_mode) &&
                 info.st_uid == geteuid() && info.st_nlink == 1;
    bool redirected = valid && dup2(descriptor, STDERR_FILENO) >= 0;
    close(descriptor);
    return redirected;
}

static enum nvk_nvrtc_transport_status process_file_request(
    struct nvk_nvrtc_vendor_context *vendor,
    const char *request_path,
    const char *response_path,
    int callback_socket_fd)
{
    struct worker_request request = {0};
    char error[1024] = {0};
    struct stat input_info;
    if (!read_request_file(request_path, &request, &input_info,
                           error, sizeof(error))) {
        fprintf(stderr, "nvrtc_compile: %s\n", error[0] ? error : "invalid request");
        free_worker_request(&request);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }

    struct nvk_nvrtc_reply reply = {0};
    if (request.operation == NVK_NVRTC_WIRE_QUERY_VERSION) {
        enum nvk_nvrtc_transport_status transport =
            nvk_nvrtc_vendor_query_version(vendor, &reply);
        if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto vendor_error;
    } else if (request.operation == NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS) {
        enum nvk_nvrtc_transport_status transport =
            nvk_nvrtc_vendor_query_supported_archs(vendor, &reply);
        if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto vendor_error;
    } else if (request.operation == NVK_NVRTC_WIRE_QUERY_PCH_HEAP_SIZE) {
        enum nvk_nvrtc_transport_status transport =
            nvk_nvrtc_vendor_query_pch_heap_size(vendor, &reply);
        if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto vendor_error;
    } else if (request.operation == NVK_NVRTC_WIRE_SET_PCH_HEAP_SIZE) {
        enum nvk_nvrtc_transport_status transport =
            nvk_nvrtc_vendor_set_pch_heap_size(
                vendor, request.compile.pch_heap_size, &reply);
        if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto vendor_error;
    } else if (request.operation == NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION) {
        enum nvk_nvrtc_transport_status transport =
            nvk_nvrtc_vendor_add_name_expression(
                vendor, &request.compile, &reply);
        if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto vendor_error;
    } else {
        enum nvk_nvrtc_transport_status transport =
            nvk_nvrtc_vendor_compile(
                vendor, &request.compile, &reply, callback_socket_fd);
        if (transport != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto vendor_error;
    }

    int output_descriptor = open_output_file(response_path, &input_info);
    if (output_descriptor < 0) {
        fprintf(stderr, "nvrtc_compile: cannot prepare response file: %s\n",
                strerror(errno));
        free_reply(&reply);
        free_worker_request(&request);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    FILE *output = fdopen(output_descriptor, "wb");
    if (!output) {
        int saved_errno = errno;
        close(output_descriptor);
        fprintf(stderr, "nvrtc_compile: cannot write response file: %s\n",
                strerror(saved_errno));
        free_reply(&reply);
        free_worker_request(&request);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    bool wrote = write_response(output, &request, &reply);
    if (fclose(output) != 0)
        wrote = false;
    free_reply(&reply);
    free_worker_request(&request);
    if (!wrote) {
        fprintf(stderr, "nvrtc_compile: could not write complete response file\n");
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    return NVK_NVRTC_TRANSPORT_SUCCESS;

vendor_error:
    fprintf(stderr, "nvrtc_compile: official NVRTC worker call failed\n");
    free_reply(&reply);
    free_worker_request(&request);
    return NVK_NVRTC_TRANSPORT_ERROR;
}

static int run_one_shot(const char *request_path, const char *response_path)
{
    char nvrtc_path[PATH_MAX];
    char builtins_path[PATH_MAX];
    char error[1024] = {0};
    if (!resolve_nvrtc_library_pair(nvrtc_path, builtins_path,
                                    error, sizeof(error))) {
        fprintf(stderr, "nvrtc_compile: %s\n", error);
        return 3;
    }

    struct nvk_nvrtc_vendor_context vendor = {0};
    enum nvk_nvrtc_transport_status status = nvk_nvrtc_vendor_open(
        &vendor, nvrtc_path, builtins_path, error, sizeof(error));
    if (status != NVK_NVRTC_TRANSPORT_SUCCESS) {
        fprintf(stderr, "nvrtc_compile: cannot open official NVRTC: %s\n",
                error[0] ? error : "vendor loader failed");
        nvk_nvrtc_vendor_close(&vendor);
        return 3;
    }
    status = process_file_request(&vendor, request_path, response_path, -1);
    nvk_nvrtc_vendor_close(&vendor);
    return status == NVK_NVRTC_TRANSPORT_SUCCESS ? 0 : 4;
}

static int run_server(void)
{
    char nvrtc_path[PATH_MAX];
    char builtins_path[PATH_MAX];
    char request_path[PATH_MAX];
    char response_path[PATH_MAX];
    char diagnostic_path[PATH_MAX];
    char error[1024] = {0};
    int no_sigpipe = 1;
    (void)signal(SIGPIPE, SIG_IGN);
    (void)setsockopt(STDIN_FILENO, SOL_SOCKET, SO_NOSIGPIPE,
                     &no_sigpipe, sizeof(no_sigpipe));
    (void)setsockopt(3, SOL_SOCKET, SO_NOSIGPIPE,
                     &no_sigpipe, sizeof(no_sigpipe));

    if (!worker_paths(request_path, response_path, diagnostic_path) ||
        !resolve_nvrtc_library_pair(nvrtc_path, builtins_path,
                                    error, sizeof(error))) {
        fprintf(stderr, "nvrtc_compile: %s\n",
                error[0] ? error : "invalid private worker directory");
        (void)write_control_response(NVK_NVRTC_TRANSPORT_ERROR);
        return 3;
    }

    struct nvk_nvrtc_vendor_context vendor = {0};
    enum nvk_nvrtc_transport_status status = nvk_nvrtc_vendor_open(
        &vendor, nvrtc_path, builtins_path, error, sizeof(error));
    if (status != NVK_NVRTC_TRANSPORT_SUCCESS) {
        fprintf(stderr, "nvrtc_compile: cannot open official NVRTC: %s\n",
                error[0] ? error : "vendor loader failed");
        (void)write_control_response(status);
        nvk_nvrtc_vendor_close(&vendor);
        return 3;
    }
    if (!write_control_response(NVK_NVRTC_TRANSPORT_SUCCESS)) {
        nvk_nvrtc_vendor_close(&vendor);
        return 4;
    }

    for (;;) {
        uint32_t command = 0;
        if (!read_control_request(&command))
            break;
        if (command == NVK_NVRTC_CONTROL_STOP) {
            (void)write_control_response(NVK_NVRTC_TRANSPORT_SUCCESS);
            break;
        }
        if (command != NVK_NVRTC_CONTROL_REQUEST)
            break;

        if (!redirect_diagnostics(diagnostic_path)) {
            (void)write_control_response(NVK_NVRTC_TRANSPORT_ERROR);
            break;
        }
        status = process_file_request(&vendor, request_path, response_path, 3);
        (void)fflush(stderr);
        if (!write_control_response(status) ||
            status != NVK_NVRTC_TRANSPORT_SUCCESS)
            break;
    }

    nvk_nvrtc_vendor_close(&vendor);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--server") == 0)
        return run_server();
    if (argc != 3) {
        fprintf(stderr,
                "usage: nvrtc_compile request-file response-file | --server\n");
        return 64;
    }
    return run_one_shot(argv[1], argv[2]);
}
