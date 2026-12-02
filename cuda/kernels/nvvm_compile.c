/* One isolated compiler invocation, with the wire format in nvvm_wire.h. */
#include "../nvvm_compile_internal.h"
#include "../nvvm_wire.h"

#include <fcntl.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "nvvm_engine.h"

static bool read_string(FILE *file, uint32_t length, size_t limit, char **out)
{
    *out = NULL;
    if (length == UINT32_MAX)
        return true;
    if (length > limit)
        return false;
    char *text = malloc((size_t)length + 1);
    if (!text)
        return false;
    if (fread(text, 1, length, file) != length || memchr(text, 0, length)) {
        free(text);
        return false;
    }
    text[length] = 0;
    *out = text;
    return true;
}

static bool read_program(FILE *file, struct nvk_nvvm_backend_request *request)
{
    uint32_t count, options;
    if (!nvk_nvvm_wire_read_u32(file, &count) || count > NVK_NVVM_MAX_MODULES ||
        !nvk_nvvm_wire_read_u32(file, &options) || options > NVK_NVVM_MAX_OPTIONS)
        return false;
    struct nvk_nvvm_backend_module *modules = calloc(count, sizeof(*modules));
    const char **arguments = calloc(options, sizeof(*arguments));
    if ((count && !modules) || (options && !arguments))
        return false;
    request->modules = modules;
    request->module_count = count;
    request->options = arguments;
    request->option_count = options;

    size_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t length;
        uint32_t name_size, lazy;
        char *name;
        if (!nvk_nvvm_wire_read_u64(file, &length) || !length ||
            length > NVK_NVVM_MAX_IR_BYTES - total ||
            !nvk_nvvm_wire_read_u32(file, &name_size) ||
            !nvk_nvvm_wire_read_u32(file, &lazy) || lazy > 1 ||
            !read_string(file, name_size, NVK_NVVM_MAX_NAME_BYTES, &name))
            return false;
        total += (size_t)length;
        char *bytes = malloc((size_t)length + 1);
        if (!bytes || fread(bytes, 1, (size_t)length, file) != length)
            return false;
        bytes[length] = 0;
        modules[i] = (struct nvk_nvvm_backend_module){
            .data = bytes, .size = (size_t)length, .name = name, .lazy = (int)lazy
        };
    }
    for (uint32_t i = 0; i < options; ++i) {
        uint32_t length;
        char *value;
        if (!nvk_nvvm_wire_read_u32(file, &length) || length == UINT32_MAX ||
            !read_string(file, length, NVK_NVVM_MAX_OPTION_BYTES, &value))
            return false;
        arguments[i] = value;
    }
    return true;
}

static bool write_reply(FILE *file, uint32_t op, const int versions[6],
                        const struct nvk_nvvm_backend_reply *reply)
{
    const bool version_query = op == NVK_NVVM_WIRE_QUERY_VERSIONS;
    const char *log = reply->log ? reply->log : "";
    const size_t log_size = reply->log ? reply->log_size : 1;
    if (log_size == 0 || log_size > NVK_NVVM_MAX_LOG_BYTES ||
        reply->result_size > NVK_NVVM_MAX_RESULT_BYTES ||
        (reply->result_size && !reply->result))
        return false;
    uint64_t length = NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE +
                      (version_query ? 24 : 16 + reply->result_size + log_size);
    if (fwrite(NVK_NVVM_WIRE_RESPONSE_MAGIC, 1, NVK_NVVM_WIRE_MAGIC_SIZE, file) != NVK_NVVM_WIRE_MAGIC_SIZE ||
        !nvk_nvvm_wire_write_u32(file, NVK_NVVM_WIRE_VERSION) ||
        !nvk_nvvm_wire_write_u32(file, op) ||
        !nvk_nvvm_wire_write_u32(file, (uint32_t)reply->status) ||
        !nvk_nvvm_wire_write_u64(file, length))
        return false;
    if (version_query) {
        for (int i = 0; i < 6; ++i)
            if (!nvk_nvvm_wire_write_u32(file, (uint32_t)versions[i]))
                return false;
        return true;
    }
    return nvk_nvvm_wire_write_u64(file, reply->result_size) &&
           nvk_nvvm_wire_write_u64(file, log_size) &&
           (!reply->result_size || fwrite(reply->result, 1, reply->result_size, file) == reply->result_size) &&
           fwrite(log, 1, log_size, file) == log_size;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: nvvm_compile request-file response-file\n");
        return 2;
    }
    FILE *input = fopen(argv[1], "rb");
    struct stat info;
    char magic[NVK_NVVM_WIRE_MAGIC_SIZE];
    uint32_t version, op;
    uint64_t size;
    if (!input || fstat(fileno(input), &info) || !S_ISREG(info.st_mode) ||
        fread(magic, 1, sizeof(magic), input) != sizeof(magic) ||
        memcmp(magic, NVK_NVVM_WIRE_REQUEST_MAGIC, sizeof(magic)) ||
        !nvk_nvvm_wire_read_u32(input, &version) || version != NVK_NVVM_WIRE_VERSION ||
        !nvk_nvvm_wire_read_u32(input, &op) || op > NVK_NVVM_WIRE_COMPILE ||
        !nvk_nvvm_wire_read_u64(input, &size) || size != (uint64_t)info.st_size)
        return 2;

    /* The process handles exactly one request; all inputs live until exit. */
    struct nvk_nvvm_backend_request request = {0};
    struct nvk_nvvm_backend_reply reply = {0};
    int versions[6] = {0};
    if (op != NVK_NVVM_WIRE_QUERY_VERSIONS) {
        request.action = op == NVK_NVVM_WIRE_COMPILE ? NVK_NVVM_BACKEND_COMPILE : NVK_NVVM_BACKEND_VERIFY;
        if (!read_program(input, &request))
            return 2;
    }
    if (fgetc(input) != EOF || ferror(input) || fclose(input))
        return 2;
    const char *vendor_library = getenv("NVK_CUDA_LIBNVVM");
    bool use_vendor = vendor_library && *vendor_library;
    if (op == NVK_NVVM_WIRE_QUERY_VERSIONS) {
        reply.status = use_vendor ? nvk_vendor_nvvm_versions(versions)
                                  : nvk_llvm_nvvm_versions(versions);
    } else if (use_vendor) {
        nvk_vendor_nvvm_run(&request, &reply);
    } else {
        nvk_llvm_nvvm_run(&request, &reply);
    }
    int fd = open(argv[2], O_WRONLY | O_NOFOLLOW | O_CLOEXEC);
    struct stat output_info;
    if (fd < 0 || fstat(fd, &output_info) || !S_ISREG(output_info.st_mode) ||
        (info.st_dev == output_info.st_dev && info.st_ino == output_info.st_ino) ||
        ftruncate(fd, 0))
        return 2;
    FILE *output = fdopen(fd, "wb");
    if (!output || !write_reply(output, op, versions, &reply) || fclose(output))
        return 2;
    return 0;
}
