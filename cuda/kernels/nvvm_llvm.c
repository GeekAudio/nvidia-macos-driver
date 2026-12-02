#define _DARWIN_C_SOURCE 1

#include "../nvvm_compile_internal.h"
#include "nvvm_engine.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <CommonCrypto/CommonDigest.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

extern char **environ;

#define NVK_LLVM_MAJOR 21
#define NVK_NVVM_IR_MAJOR 2
#define NVK_NVVM_IR_MINOR 0
#define NVK_NVVM_DEBUG_MAJOR 3
#define NVK_NVVM_DEBUG_MINOR 2

struct nvk_llvm_tools {
    char llvm_link[PATH_MAX];
    char opt[PATH_MAX];
    char llc[PATH_MAX];
    char llvm_link_name[64];
    char opt_name[64];
    char llc_name[64];
};

struct nvk_llvm_options {
    int optimization;
    int ftz;
    int precise_division;
    int precise_sqrt;
    int fma;
};

struct nvk_text_buffer {
    char *data;
    size_t size;
    size_t capacity;
    bool truncated;
};

static bool
is_pinned_cuda_12_9_86_libdevice(const struct nvk_nvvm_backend_module *module)
{
    static const unsigned char expected_digest[CC_SHA256_DIGEST_LENGTH] = {
        0x9e, 0x84, 0xb5, 0x04, 0xf2, 0x5d, 0x26, 0xec,
        0x77, 0x5e, 0xf9, 0x1f, 0x71, 0x22, 0xe6, 0x8d,
        0xac, 0x77, 0xfa, 0x1f, 0x77, 0x6f, 0x10, 0x44,
        0x12, 0x8f, 0x50, 0x28, 0x35, 0x62, 0x65, 0xd8
    };
    if (!module || !module->data || module->size == 0 ||
        module->size > UINT32_MAX)
        return false;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    if (!CC_SHA256(module->data, (CC_LONG)module->size, digest))
        return false;
    return memcmp(digest, expected_digest, sizeof(expected_digest)) == 0;
}

static void
text_append_bytes(struct nvk_text_buffer *buffer, const char *bytes, size_t size)
{
    if (buffer->truncated || size == 0)
        return;
    if (size > NVK_NVVM_MAX_LOG_BYTES - 1 - buffer->size) {
        size = NVK_NVVM_MAX_LOG_BYTES - 1 - buffer->size;
        buffer->truncated = true;
    }
    if (size == 0)
        return;
    size_t needed = buffer->size + size + 1;
    if (needed > buffer->capacity) {
        size_t capacity = buffer->capacity ? buffer->capacity : 512;
        while (capacity < needed && capacity < NVK_NVVM_MAX_LOG_BYTES)
            capacity = capacity > NVK_NVVM_MAX_LOG_BYTES / 2
                           ? NVK_NVVM_MAX_LOG_BYTES
                           : capacity * 2;
        if (capacity < needed)
            return;
        char *grown = realloc(buffer->data, capacity);
        if (!grown)
            return;
        buffer->data = grown;
        buffer->capacity = capacity;
    }
    memcpy(buffer->data + buffer->size, bytes, size);
    buffer->size += size;
    buffer->data[buffer->size] = '\0';
}

static void
text_append(struct nvk_text_buffer *buffer, const char *text)
{
    if (text)
        text_append_bytes(buffer, text, strlen(text));
}

static void
text_appendf(struct nvk_text_buffer *buffer, const char *format, ...)
{
    char stack[1024];
    va_list args;
    va_start(args, format);
    int length = vsnprintf(stack, sizeof(stack), format, args);
    va_end(args);
    if (length < 0)
        return;
    if ((size_t)length < sizeof(stack)) {
        text_append_bytes(buffer, stack, (size_t)length);
        return;
    }
    size_t allocation = (size_t)length + 1;
    if (allocation > NVK_NVVM_MAX_LOG_BYTES)
        allocation = NVK_NVVM_MAX_LOG_BYTES;
    char *text = malloc(allocation);
    if (!text)
        return;
    va_start(args, format);
    int written = vsnprintf(text, allocation, format, args);
    va_end(args);
    if (written > 0)
        text_append_bytes(buffer, text,
                          (size_t)written < allocation ? (size_t)written
                                                       : allocation - 1);
    free(text);
}

static void
reply_log(struct nvk_nvvm_backend_reply *reply,
          struct nvk_text_buffer *buffer,
          const char *fallback)
{
    if (buffer->truncated)
        text_append(buffer, "\n[diagnostic log truncated]\n");
    if (!buffer->data && fallback)
        text_append(buffer, fallback);
    if (!buffer->data) {
        reply->log = malloc(1);
        if (!reply->log)
            return;
        reply->log[0] = '\0';
        reply->log_size = 1;
        return;
    }
    reply->log = buffer->data;
    reply->log_size = buffer->size + 1;
    buffer->data = NULL;
    buffer->size = 0;
    buffer->capacity = 0;
}

static bool
parse_boolean_option(const char *option, const char *name, int *value)
{
    size_t prefix_size = strlen(name);
    if (strncmp(option, name, prefix_size) != 0 || option[prefix_size] != '=')
        return false;
    const char *digits = option + prefix_size + 1;
    if ((digits[0] != '0' && digits[0] != '1') || digits[1] != '\0')
        return false;
    *value = digits[0] - '0';
    return true;
}

static nvvmResult
parse_options(const struct nvk_nvvm_backend_request *request,
              struct nvk_llvm_options *options,
              struct nvk_text_buffer *log)
{
    options->optimization = 3;
    options->ftz = 0;
    options->precise_division = 1;
    options->precise_sqrt = 1;
    options->fma = 1;

    if (request->option_count > NVK_NVVM_MAX_OPTIONS ||
        (request->option_count && !request->options)) {
        text_append(log, "invalid LLVM NVPTX request: malformed option array\n");
        return NVVM_ERROR_INVALID_OPTION;
    }

    for (size_t index = 0; index < request->option_count; ++index) {
        const char *option = request->options[index];
        if (!option) {
            text_appendf(log, "NVVM option %zu is null\n", index);
            return NVVM_ERROR_INVALID_OPTION;
        }
        size_t length = strnlen(option, NVK_NVVM_MAX_OPTION_BYTES + 1);
        if (length > NVK_NVVM_MAX_OPTION_BYTES) {
            text_appendf(log, "NVVM option %zu exceeds the supported length\n",
                         index);
            return NVVM_ERROR_INVALID_OPTION;
        }
        if (strcmp(option, "-arch=compute_86") == 0)
            continue;
        if (strncmp(option, "-arch=", 6) == 0) {
            text_appendf(log,
                         "unsupported NVPTX architecture option '%s'; this backend currently targets compute_86 only\n",
                         option);
            return NVVM_ERROR_INVALID_OPTION;
        }
        if (strncmp(option, "-opt=", 5) == 0) {
            if (option[5] < '0' || option[5] > '3' || option[6] != '\0') {
                text_appendf(log, "invalid optimization option '%s'\n", option);
                return NVVM_ERROR_INVALID_OPTION;
            }
            options->optimization = option[5] - '0';
            continue;
        }
        if (parse_boolean_option(option, "-ftz", &options->ftz) ||
            parse_boolean_option(option, "-prec-div",
                                 &options->precise_division) ||
            parse_boolean_option(option, "-prec-sqrt",
                                 &options->precise_sqrt) ||
            parse_boolean_option(option, "-fma", &options->fma))
            continue;
        text_appendf(log,
                     "unsupported NVVM option '%s'; the LLVM backend rejects options it cannot honor\n",
                     option);
        return NVVM_ERROR_INVALID_OPTION;
    }
    return NVVM_SUCCESS;
}

static bool
join_path(char output[PATH_MAX], const char *directory, const char *name)
{
    int length = snprintf(output, PATH_MAX, "%s/%s", directory, name);
    return length > 0 && length < PATH_MAX;
}

static bool
select_tool(const char *directory,
            const char *base_name,
            char path[PATH_MAX],
            char selected_name[64])
{
    char candidate[PATH_MAX];
    const char *suffixes[] = {"-21", ""};
    for (size_t index = 0; index < sizeof(suffixes) / sizeof(suffixes[0]);
         ++index) {
        char name[64];
        int name_length = snprintf(name, sizeof(name), "%s%s", base_name,
                                   suffixes[index]);
        if (name_length <= 0 || (size_t)name_length >= sizeof(name) ||
            !join_path(candidate, directory, name))
            continue;
        struct stat info;
        if (stat(candidate, &info) == 0 && S_ISREG(info.st_mode) &&
            access(candidate, X_OK) == 0) {
            if (!realpath(candidate, path))
                continue;
            memcpy(selected_name, name, (size_t)name_length + 1);
            return true;
        }
    }
    return false;
}

static bool
resolve_tools(struct nvk_llvm_tools *tools,
              struct nvk_text_buffer *log)
{
    const char *configured_directory = getenv("NVK_CUDA_LLVM_BIN");
    char directory[PATH_MAX];
    if (!configured_directory || configured_directory[0] != '/') {
        text_append(log,
                    "native LLVM NVPTX backend requires NVK_CUDA_LLVM_BIN to name an absolute LLVM 21 bin directory\n");
        return false;
    }
    struct stat info;
    if (!realpath(configured_directory, directory) ||
        stat(directory, &info) != 0 || !S_ISDIR(info.st_mode)) {
        text_append(log,
                    "NVK_CUDA_LLVM_BIN does not resolve to a toolchain directory\n");
        return false;
    }
    if (!select_tool(directory, "llvm-link", tools->llvm_link,
                     tools->llvm_link_name) ||
        !select_tool(directory, "opt", tools->opt, tools->opt_name) ||
        !select_tool(directory, "llc", tools->llc, tools->llc_name)) {
        text_append(log,
                    "LLVM 21 llvm-link, opt, and llc executables were not all found in NVK_CUDA_LLVM_BIN\n");
        return false;
    }
    return true;
}

static bool
run_tool(const char *path,
         const char *const argv[],
         const char *log_path,
         int *exit_status)
{
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0)
        return false;
    int setup_error = posix_spawn_file_actions_addopen(
        &actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (setup_error == 0)
        setup_error = posix_spawn_file_actions_addopen(
            &actions, STDOUT_FILENO, log_path,
            O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (setup_error == 0)
        setup_error = posix_spawn_file_actions_adddup2(
            &actions, STDOUT_FILENO, STDERR_FILENO);
    if (setup_error != 0) {
        posix_spawn_file_actions_destroy(&actions);
        return false;
    }

    pid_t child = -1;
    int spawn_error = posix_spawn(&child, path, &actions, NULL,
                                  (char *const *)argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (spawn_error != 0)
        return false;

    int wait_status;
    while (waitpid(child, &wait_status, 0) < 0) {
        if (errno == EINTR)
            continue;
        return false;
    }
    if (WIFEXITED(wait_status)) {
        *exit_status = WEXITSTATUS(wait_status);
        return true;
    }
    *exit_status = -1;
    return true;
}

static bool
read_log_file(const char *path,
              struct nvk_text_buffer *log,
              size_t maximum)
{
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0)
        return false;
    struct stat info;
    if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_size < 0) {
        close(descriptor);
        return false;
    }
    size_t size = (uint64_t)info.st_size > maximum ? maximum
                                                   : (size_t)info.st_size;
    char *bytes = size ? malloc(size) : NULL;
    if (size && !bytes) {
        close(descriptor);
        return false;
    }
    size_t offset = 0;
    while (offset < size) {
        ssize_t count = read(descriptor, bytes + offset, size - offset);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0) {
            free(bytes);
            close(descriptor);
            return false;
        }
        offset += (size_t)count;
    }
    close(descriptor);
    text_append_bytes(log, bytes, size);
    free(bytes);
    if ((uint64_t)info.st_size > maximum)
        text_append(log, "\n[LLVM tool output truncated]\n");
    return true;
}

static bool
check_tool_version(const char *path,
                   const char *name,
                   const char *log_path,
                   struct nvk_text_buffer *log)
{
    const char *argv[] = {path, "--version", NULL};
    int exit_status;
    if (!run_tool(path, argv, log_path, &exit_status) || exit_status != 0) {
        text_appendf(log, "could not query %s version\n", name);
        return false;
    }
    struct nvk_text_buffer version = {0};
    if (!read_log_file(log_path, &version, 4096)) {
        free(version.data);
        text_appendf(log, "could not read %s version output\n", name);
        return false;
    }
    const char expected[] = "LLVM version 21.";
    const char *version_line = version.data ? strstr(version.data, expected) : NULL;
    if (!version_line) {
        text_appendf(log,
                     "%s must be LLVM 21.x; observed version output: ", name);
        if (version.data)
            text_append_bytes(log, version.data, version.size);
        else
            text_append(log, "<empty>\n");
        free(version.data);
        return false;
    }
    const char *line_end = strchr(version_line, '\n');
    size_t line_size = line_end ? (size_t)(line_end - version_line)
                                : strlen(version_line);
    text_appendf(log, "%s: ", name);
    text_append_bytes(log, version_line, line_size);
    text_append(log, "\n");
    free(version.data);
    return true;
}

static bool
write_all(int descriptor, const char *bytes, size_t size)
{
    size_t offset = 0;
    while (offset < size) {
        ssize_t count = write(descriptor, bytes + offset, size - offset);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        offset += (size_t)count;
    }
    return true;
}

static bool
write_module_file(const char *path,
                  const struct nvk_nvvm_backend_module *module)
{
    if (!module->data || module->size == 0)
        return false;
    int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW |
                                    O_CLOEXEC,
                          0600);
    if (descriptor < 0)
        return false;
    bool success = write_all(descriptor, module->data, module->size);
    if (close(descriptor) != 0)
        success = false;
    return success;
}

static bool
read_result_file(const char *path,
                 struct nvk_nvvm_backend_reply *reply,
                 struct nvk_text_buffer *log)
{
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0) {
        text_append(log, "LLVM completed without producing a PTX output file\n");
        return false;
    }
    struct stat info;
    if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_size <= 0 ||
        (uint64_t)info.st_size >= NVK_NVVM_MAX_RESULT_BYTES) {
        close(descriptor);
        text_append(log, "LLVM PTX output is empty, invalid, or too large\n");
        return false;
    }
    size_t size = (size_t)info.st_size;
    char *result = malloc(size + 1);
    if (!result) {
        close(descriptor);
        reply->status = NVVM_ERROR_OUT_OF_MEMORY;
        return false;
    }
    size_t offset = 0;
    while (offset < size) {
        ssize_t count = read(descriptor, result + offset, size - offset);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0) {
            free(result);
            close(descriptor);
            text_append(log, "could not read LLVM PTX output\n");
            return false;
        }
        offset += (size_t)count;
    }
    close(descriptor);
    if (memchr(result, '\0', size) != NULL) {
        free(result);
        text_append(log, "LLVM output is not textual PTX\n");
        return false;
    }
    result[size] = '\0';
    reply->result = result;
    reply->result_size = size + 1;
    return true;
}

static void
remove_work_files(const char *directory, size_t module_count)
{
    char path[PATH_MAX];
    for (size_t index = 0; index < module_count; ++index) {
        int length = snprintf(path, sizeof(path), "%s/module_%04zu.%s",
                              directory, index,
                              "ll");
        if (length > 0 && (size_t)length < sizeof(path))
            unlink(path);
        length = snprintf(path, sizeof(path), "%s/lazy_%04zu.%s",
                          directory, index, "bc");
        if (length > 0 && (size_t)length < sizeof(path))
            unlink(path);
        length = snprintf(path, sizeof(path), "%s/lazy_optimized_%04zu.ll",
                          directory, index);
        if (length > 0 && (size_t)length < sizeof(path))
            unlink(path);
    }
    static const char *const names[] = {
        "eager.ll", "linked.ll", "optimized.ll", "tool.log", "output.ptx"
    };
    for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); ++index) {
        if (join_path(path, directory, names[index]))
            unlink(path);
    }
    rmdir(directory);
}

static bool
create_work_directory(char path[PATH_MAX])
{
    const char *temporary_directory = getenv("TMPDIR");
    if (!temporary_directory || !temporary_directory[0])
        temporary_directory = "/tmp";
    if (temporary_directory[0] != '/')
        temporary_directory = "/tmp";
    int length = snprintf(path, PATH_MAX, "%s/nvk-cuda-llvm.XXXXXX",
                          temporary_directory);
    if (length <= 0 || length >= PATH_MAX)
        return false;
    return mkdtemp(path) != NULL;
}

static bool
run_checked_tool(const char *path,
                 const char *name,
                 const char *log_path,
                 const char *const argv[],
                 struct nvk_text_buffer *log)
{
    int exit_status;
    if (!run_tool(path, argv, log_path, &exit_status)) {
        text_appendf(log, "failed to launch %s\n", name);
        return false;
    }
    if (!read_log_file(log_path, log, NVK_NVVM_MAX_LOG_BYTES / 2)) {
        text_appendf(log, "could not read %s diagnostics\n", name);
        return false;
    }
    if (exit_status != 0) {
        if (exit_status < 0)
            text_appendf(log, "%s terminated by a signal\n", name);
        else
            text_appendf(log, "%s exited with status %d\n", name,
                         exit_status);
        return false;
    }
    return true;
}

nvvmResult
nvk_llvm_nvvm_versions(int versions[6])
{
    if (!versions)
        return NVVM_ERROR_INVALID_INPUT;
    /* API/IR compatibility versions; implementation identity is LLVM, not NVVM. */
    versions[0] = 2;
    versions[1] = 0;
    versions[2] = NVK_NVVM_IR_MAJOR;
    versions[3] = NVK_NVVM_IR_MINOR;
    versions[4] = NVK_NVVM_DEBUG_MAJOR;
    versions[5] = NVK_NVVM_DEBUG_MINOR;
    return NVVM_SUCCESS;
}

void
nvk_llvm_nvvm_run(const struct nvk_nvvm_backend_request *request,
                  struct nvk_nvvm_backend_reply *reply)
{
    struct nvk_text_buffer log = {0};
    struct nvk_llvm_tools tools = {0};
    struct nvk_llvm_options options;
    char work_directory[PATH_MAX] = {0};
    char path[PATH_MAX];
    char eager_path[PATH_MAX];
    char linked_path[PATH_MAX];
    char optimized_path[PATH_MAX];
    char output_path[PATH_MAX];
    char tool_log_path[PATH_MAX];
    char **eager_modules = NULL;
    char **lazy_modules = NULL;
    size_t eager_count = 0;
    size_t lazy_count = 0;
    size_t module_bytes = 0;
    nvvmResult status = NVVM_ERROR_COMPILATION;
    bool work_directory_created = false;

    if (!reply)
        return;
    memset(reply, 0, sizeof(*reply));
    reply->status = NVVM_ERROR_COMPILATION;
    if (!request || (request->action != NVK_NVVM_BACKEND_VERIFY &&
                     request->action != NVK_NVVM_BACKEND_COMPILE) ||
        !request->modules || request->module_count == 0 ||
        request->module_count > NVK_NVVM_MAX_MODULES) {
        text_append(&log, "invalid or empty native NVPTX compilation request\n");
        status = NVVM_ERROR_INVALID_INPUT;
        goto done;
    }

    status = parse_options(request, &options, &log);
    if (status != NVVM_SUCCESS)
        goto done;

    if (!resolve_tools(&tools, &log)) {
        status = NVVM_ERROR_COMPILATION;
        goto done;
    }
    if (!create_work_directory(work_directory)) {
        text_appendf(&log, "could not create a private LLVM work directory: %s\n",
                     strerror(errno));
        status = errno == ENOMEM ? NVVM_ERROR_OUT_OF_MEMORY
                                 : NVVM_ERROR_COMPILATION;
        goto done;
    }
    work_directory_created = true;
    if (!join_path(tool_log_path, work_directory, "tool.log") ||
        !join_path(eager_path, work_directory, "eager.ll") ||
        !join_path(linked_path, work_directory, "linked.ll") ||
        !join_path(optimized_path, work_directory, "optimized.ll") ||
        !join_path(output_path, work_directory, "output.ptx")) {
        text_append(&log, "LLVM temporary path is too long\n");
        status = NVVM_ERROR_COMPILATION;
        goto done;
    }

    if (!check_tool_version(tools.llvm_link, tools.llvm_link_name,
                            tool_log_path, &log) ||
        !check_tool_version(tools.opt, tools.opt_name, tool_log_path, &log) ||
        !check_tool_version(tools.llc, tools.llc_name, tool_log_path, &log)) {
        status = NVVM_ERROR_COMPILATION;
        goto done;
    }
    text_append(&log,
                "Backend: LLVM 21 native NVPTX (NVVM API/IR compatibility layer; not NVIDIA libNVVM). Target: sm_86.\n");

    eager_modules = calloc(request->module_count, sizeof(*eager_modules));
    lazy_modules = calloc(request->module_count, sizeof(*lazy_modules));
    if (!eager_modules || !lazy_modules) {
        text_append(&log, "out of memory allocating LLVM module paths\n");
        status = NVVM_ERROR_OUT_OF_MEMORY;
        goto done;
    }
    for (size_t index = 0; index < request->module_count; ++index) {
        const struct nvk_nvvm_backend_module *module = &request->modules[index];
        if (!module->data || module->size == 0 ||
            module->size > NVK_NVVM_MAX_IR_BYTES - module_bytes ||
            (module->lazy != 0 && module->lazy != 1)) {
            text_appendf(&log, "invalid NVVM module %zu\n", index);
            status = NVVM_ERROR_INVALID_INPUT;
            goto done;
        }
        module_bytes += module->size;
        const char *prefix = module->lazy ? "lazy" : "module";
        const char *extension = module->lazy ? "bc" : "ll";
        int length = snprintf(path, sizeof(path), "%s/%s_%04zu.%s",
                              work_directory, prefix, index, extension);
        if (length <= 0 || (size_t)length >= sizeof(path)) {
            text_append(&log, "LLVM module path is too long\n");
            status = NVVM_ERROR_INVALID_INPUT;
            goto done;
        }
        if (!write_module_file(path, module)) {
            text_appendf(&log, "could not stage NVVM module %zu: %s\n", index,
                         strerror(errno));
            status = errno == ENOMEM ? NVVM_ERROR_OUT_OF_MEMORY
                                     : NVVM_ERROR_INVALID_INPUT;
            goto done;
        }
        if (module->lazy) {
            const char *lazy_path = path;
            char optimized_lazy_path[PATH_MAX];
            if (request->action == NVK_NVVM_BACKEND_COMPILE &&
                is_pinned_cuda_12_9_86_libdevice(module)) {
                int optimized_length = snprintf(
                    optimized_lazy_path, sizeof(optimized_lazy_path),
                    "%s/lazy_optimized_%04zu.ll", work_directory, index);
                if (optimized_length <= 0 ||
                    (size_t)optimized_length >= sizeof(optimized_lazy_path)) {
                    text_append(&log, "optimized libdevice path is too long\n");
                    status = NVVM_ERROR_INVALID_INPUT;
                    goto done;
                }
                /*
                 * NVVM 12.9's private double trig reducer is marked noinline.
                 * Make only this lazy-library helper inlineable, then let
                 * LLVM's inliner preserve the complete range-reduction code
                 * inside consumers. The input is hash-pinned NVIDIA
                 * CUDA 12.9.86 libdevice; user-supplied lazy and eager IR are
                 * not rewritten by this compatibility adjustment.
                 */
                const char *optimize_lazy_args[] = {
                    tools.opt,
                    "-passes=forceattrs,always-inline",
                    "--force-remove-attribute=__internal_trig_reduction_slowpathd:noinline",
                    "--force-attribute=__internal_trig_reduction_slowpathd:alwaysinline",
                    "-S",
                    path,
                    "-o",
                    optimized_lazy_path,
                    NULL
                };
                if (!run_checked_tool(tools.opt, tools.opt_name, tool_log_path,
                                      optimize_lazy_args, &log)) {
                    status = NVVM_ERROR_COMPILATION;
                    goto done;
                }
                lazy_path = optimized_lazy_path;
            }
            lazy_modules[lazy_count++] = strdup(lazy_path);
        } else {
            eager_modules[eager_count++] = strdup(path);
        }
        if ((module->lazy && !lazy_modules[lazy_count - 1]) ||
            (!module->lazy && !eager_modules[eager_count - 1])) {
            text_append(&log, "out of memory storing LLVM module paths\n");
            status = NVVM_ERROR_OUT_OF_MEMORY;
            goto done;
        }
    }
    if (eager_count == 0) {
        text_append(&log,
                    "the native LLVM backend requires at least one eager IR module; lazy modules are treated as libraries\n");
        status = NVVM_ERROR_NO_MODULE_IN_PROGRAM;
        goto done;
    }

    const char *link_eager_args[NVK_NVVM_MAX_MODULES + 5];
    size_t argument_count = 0;
    link_eager_args[argument_count++] = tools.llvm_link;
    link_eager_args[argument_count++] = "-S";
    for (size_t index = 0; index < eager_count; ++index)
        link_eager_args[argument_count++] = eager_modules[index];
    link_eager_args[argument_count++] = "-o";
    link_eager_args[argument_count++] = eager_path;
    link_eager_args[argument_count] = NULL;
    if (!run_checked_tool(tools.llvm_link, tools.llvm_link_name, tool_log_path,
                          link_eager_args, &log)) {
        status = request->action == NVK_NVVM_BACKEND_VERIFY
                     ? NVVM_ERROR_INVALID_IR
                     : NVVM_ERROR_COMPILATION;
        goto done;
    }

    const char *linked_input = eager_path;
    if (lazy_count) {
        const char *link_lazy_args[NVK_NVVM_MAX_MODULES + 7];
        argument_count = 0;
        link_lazy_args[argument_count++] = tools.llvm_link;
        link_lazy_args[argument_count++] = "-S";
        link_lazy_args[argument_count++] = "--internalize";
        link_lazy_args[argument_count++] = "--only-needed";
        link_lazy_args[argument_count++] = eager_path;
        for (size_t index = 0; index < lazy_count; ++index)
            link_lazy_args[argument_count++] = lazy_modules[index];
        link_lazy_args[argument_count++] = "-o";
        link_lazy_args[argument_count++] = linked_path;
        link_lazy_args[argument_count] = NULL;
        if (!run_checked_tool(tools.llvm_link, tools.llvm_link_name,
                              tool_log_path, link_lazy_args, &log)) {
            status = request->action == NVK_NVVM_BACKEND_VERIFY
                         ? NVVM_ERROR_INVALID_IR
                         : NVVM_ERROR_COMPILATION;
            goto done;
        }
        linked_input = linked_path;
    }

    const char *verify_args[] = {tools.opt, "-passes=verify", "-disable-output",
                                 linked_input, NULL};
    if (!run_checked_tool(tools.opt, tools.opt_name, tool_log_path,
                          verify_args, &log)) {
        status = request->action == NVK_NVVM_BACKEND_VERIFY
                     ? NVVM_ERROR_INVALID_IR
                     : NVVM_ERROR_COMPILATION;
        goto done;
    }
    if (request->action == NVK_NVVM_BACKEND_VERIFY) {
        status = NVVM_SUCCESS;
        goto done;
    }

    char optimization_pipeline[32];
    snprintf(optimization_pipeline, sizeof(optimization_pipeline),
             "-passes=default<O%d>", options.optimization);
    const char *optimize_args[] = {tools.opt, optimization_pipeline, "-S",
                                   linked_input, "-o", optimized_path, NULL};
    if (!run_checked_tool(tools.opt, tools.opt_name, tool_log_path,
                          optimize_args, &log)) {
        status = NVVM_ERROR_COMPILATION;
        goto done;
    }

    char optimization_level[16];
    char fma_option[48];
    char division_option[48];
    char square_root_option[48];
    char ftz_reflect[64];
    char sqrt_reflect[80];
    snprintf(optimization_level, sizeof(optimization_level), "-O=%d",
             options.optimization);
    snprintf(fma_option, sizeof(fma_option), "--nvptx-fma-level=%d",
             options.fma ? 1 : 0);
    snprintf(division_option, sizeof(division_option),
             "--nvptx-prec-divf32=%d",
             options.precise_division ? (options.ftz ? 2 : 3) : 0);
    snprintf(square_root_option, sizeof(square_root_option),
             "--nvptx-prec-sqrtf32=%d", options.precise_sqrt ? 1 : 0);
    snprintf(ftz_reflect, sizeof(ftz_reflect),
             "--nvvm-reflect-add=__CUDA_FTZ=%d", options.ftz);
    snprintf(sqrt_reflect, sizeof(sqrt_reflect),
             "--nvvm-reflect-add=__CUDA_PREC_SQRT=%d",
             options.precise_sqrt);
    const char *compile_args[] = {
        tools.llc,
        "-march=nvptx64",
        "-mcpu=sm_86",
        "-mattr=+ptx70",
        optimization_level,
        "-filetype=asm",
        "--nvvm-reflect-enable",
        "--nvvm-reflect-add=__CUDA_ARCH=860",
        ftz_reflect,
        sqrt_reflect,
        fma_option,
        division_option,
        square_root_option,
        "-o",
        output_path,
        optimized_path,
        NULL
    };
    if (!run_checked_tool(tools.llc, tools.llc_name, tool_log_path,
                          compile_args, &log)) {
        status = NVVM_ERROR_COMPILATION;
        goto done;
    }
    if (!read_result_file(output_path, reply, &log)) {
        if (reply->status == NVVM_ERROR_OUT_OF_MEMORY)
            status = NVVM_ERROR_OUT_OF_MEMORY;
        else
            status = NVVM_ERROR_COMPILATION;
        goto done;
    }
    status = NVVM_SUCCESS;

done:
    if (work_directory_created)
        remove_work_files(work_directory, request ? request->module_count : 0);
    if (eager_modules) {
        for (size_t index = 0; index < eager_count; ++index)
            free(eager_modules[index]);
    }
    if (lazy_modules) {
        for (size_t index = 0; index < lazy_count; ++index)
            free(lazy_modules[index]);
    }
    free(eager_modules);
    free(lazy_modules);
    reply->status = status;
    if (status == NVVM_SUCCESS) {
        free(log.data);
        log.data = NULL;
        log.size = 0;
        log.capacity = 0;
    } else if (log.size == 0 && !log.data) {
        text_append(&log,
                    "LLVM native NVPTX backend returned without additional diagnostics.\n");
    }
    reply_log(reply, &log, NULL);
    free(log.data);
}
