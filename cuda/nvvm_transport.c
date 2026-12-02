#define _DARWIN_C_SOURCE 1

#include "nvvm_compile_internal.h"
#include "nvvm_wire.h"

#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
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
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define NVK_NVVM_WORKER_NAME "nvvm_compile"
#ifndef NVK_NVVM_WORKER_TIMEOUT_SECONDS
#define NVK_NVVM_WORKER_TIMEOUT_SECONDS 60
#endif
#define NVK_NVVM_WAIT_INTERVAL_NS 10000000L

extern char **environ;

static int g_nvvm_transport_anchor;

static enum nvk_nvvm_transport_status transport_error(
    struct nvk_nvvm_backend_reply *reply,
    const char *format,
    ...)
{
    if (reply) {
        free(reply->result);
        reply->result = NULL;
        reply->result_size = 0;
        free(reply->log);
        reply->log = NULL;
        reply->log_size = 0;

        char message[1024];
        va_list arguments;
        va_start(arguments, format);
        int length = vsnprintf(message, sizeof(message), format, arguments);
        va_end(arguments);
        if (length >= 0) {
            size_t size = (size_t)length;
            if (size >= sizeof(message))
                size = sizeof(message) - 1;
            reply->log = malloc(size + 1);
            if (reply->log) {
                memcpy(reply->log, message, size);
                reply->log[size] = '\0';
                reply->log_size = size + 1;
            }
        }
    }
    return NVK_NVVM_TRANSPORT_ERROR;
}

static enum nvk_nvvm_transport_status transport_oom(
    struct nvk_nvvm_backend_reply *reply)
{
    (void)transport_error(reply, "out of memory in NVVM transport");
    return NVK_NVVM_TRANSPORT_OUT_OF_MEMORY;
}

static bool add_size_u64(uint64_t *total, uint64_t amount)
{
    if (amount > UINT64_MAX - *total)
        return false;
    *total += amount;
    return true;
}

static bool bounded_string_length(const char *string,
                                  size_t maximum,
                                  uint32_t *length)
{
    if (!string) {
        *length = UINT32_MAX;
        return true;
    }
    size_t size = strnlen(string, maximum + 1);
    if (size > maximum || size >= UINT32_MAX)
        return false;
    *length = (uint32_t)size;
    return true;
}

static enum nvk_nvvm_transport_status validate_request(
    const struct nvk_nvvm_backend_request *request,
    uint32_t *operation,
    uint64_t *request_size,
    struct nvk_nvvm_backend_reply *reply)
{
    if (!request || !operation || !request_size)
        return transport_error(reply, "invalid NVVM transport request");
    if (request->action == NVK_NVVM_BACKEND_VERIFY)
        *operation = NVK_NVVM_WIRE_VERIFY;
    else if (request->action == NVK_NVVM_BACKEND_COMPILE)
        *operation = NVK_NVVM_WIRE_COMPILE;
    else
        return transport_error(reply, "unsupported NVVM backend operation");

    if (request->module_count > NVK_NVVM_MAX_MODULES ||
        request->option_count > NVK_NVVM_MAX_OPTIONS ||
        (request->module_count && !request->modules) ||
        (request->option_count && !request->options))
        return transport_error(reply, "NVVM request exceeds count limits");

    uint64_t total = NVK_NVVM_WIRE_REQUEST_HEADER_SIZE;
    uint64_t ir_bytes = 0;
    if (!add_size_u64(&total, 8))
        return transport_error(reply, "NVVM request size overflow");

    for (size_t index = 0; index < request->module_count; ++index) {
        const struct nvk_nvvm_backend_module *module = &request->modules[index];
        uint32_t name_size;
        if ((!module->data && module->size) || module->size == 0 ||
            (module->lazy != 0 && module->lazy != 1) ||
            !bounded_string_length(module->name, NVK_NVVM_MAX_NAME_BYTES,
                                   &name_size))
            return transport_error(reply,
                                   "invalid NVVM module %zu or module name too long",
                                   index);
        if (module->size > NVK_NVVM_MAX_IR_BYTES - ir_bytes)
            return transport_error(reply, "NVVM IR payload exceeds size limit");
        ir_bytes += module->size;
        uint64_t encoded_name_size = name_size == UINT32_MAX ? 0 : name_size;
        if (!add_size_u64(&total, 16) ||
            !add_size_u64(&total, encoded_name_size) ||
            !add_size_u64(&total, module->size))
            return transport_error(reply, "NVVM request size overflow");
    }

    for (size_t index = 0; index < request->option_count; ++index) {
        uint32_t option_size;
        if (!request->options[index] ||
            !bounded_string_length(request->options[index],
                                   NVK_NVVM_MAX_OPTION_BYTES, &option_size))
            return transport_error(reply,
                                   "NVVM option %zu exceeds size limit", index);
        if (!add_size_u64(&total, 4) ||
            (option_size != UINT32_MAX &&
             !add_size_u64(&total, option_size)))
            return transport_error(reply, "NVVM request size overflow");
    }

    if (total > (uint64_t)INT64_MAX)
        return transport_error(reply, "NVVM request file is too large");
    *request_size = total;
    return NVK_NVVM_TRANSPORT_SUCCESS;
}

static bool write_request_file(FILE *file,
                               uint32_t operation,
                               uint64_t request_size,
                               const struct nvk_nvvm_backend_request *request)
{
    if (!nvk_nvvm_wire_write_bytes(file, NVK_NVVM_WIRE_REQUEST_MAGIC,
                                   NVK_NVVM_WIRE_MAGIC_SIZE) ||
        !nvk_nvvm_wire_write_u32(file, NVK_NVVM_WIRE_VERSION) ||
        !nvk_nvvm_wire_write_u32(file, operation) ||
        !nvk_nvvm_wire_write_u64(file, request_size))
        return false;
    if (operation == NVK_NVVM_WIRE_QUERY_VERSIONS)
        return fflush(file) == 0;

    if (!nvk_nvvm_wire_write_u32(file, (uint32_t)request->module_count) ||
        !nvk_nvvm_wire_write_u32(file, (uint32_t)request->option_count))
        return false;

    for (size_t index = 0; index < request->module_count; ++index) {
        const struct nvk_nvvm_backend_module *module = &request->modules[index];
        uint32_t name_size;
        if (!bounded_string_length(module->name, NVK_NVVM_MAX_NAME_BYTES,
                                   &name_size) ||
            !nvk_nvvm_wire_write_u64(file, (uint64_t)module->size) ||
            !nvk_nvvm_wire_write_u32(file, name_size) ||
            !nvk_nvvm_wire_write_u32(file, (uint32_t)module->lazy))
            return false;
        if (name_size != UINT32_MAX &&
            !nvk_nvvm_wire_write_bytes(file, module->name, name_size))
            return false;
        if (!nvk_nvvm_wire_write_bytes(file, module->data, module->size))
            return false;
    }

    for (size_t index = 0; index < request->option_count; ++index) {
        uint32_t option_size;
        const char *option = request->options[index];
        if (!option ||
            !bounded_string_length(option, NVK_NVVM_MAX_OPTION_BYTES,
                                   &option_size) ||
            !nvk_nvvm_wire_write_u32(file, option_size))
            return false;
        if (option_size != UINT32_MAX &&
            !nvk_nvvm_wire_write_bytes(file, option, option_size))
            return false;
    }
    return fflush(file) == 0;
}

static enum nvk_nvvm_transport_status create_private_work_directory(
    char path[PATH_MAX],
    int *directory_fd,
    struct nvk_nvvm_backend_reply *reply)
{
    const char *directory = getenv("TMPDIR");
    if (!directory || !directory[0] || directory[0] != '/')
        directory = "/tmp";
    int length = snprintf(path, PATH_MAX, "%s/nvk-nvvm-work.XXXXXX",
                          directory);
    if (length < 0 || length >= PATH_MAX)
        return transport_error(reply, "NVVM work directory path is too long");

    if (!mkdtemp(path))
        return transport_error(reply, "cannot create NVVM private work directory: %s",
                               strerror(errno));
    int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0 || fchmod(fd, S_IRWXU) != 0) {
        int saved_errno = errno;
        if (fd >= 0)
            close(fd);
        (void)rmdir(path);
        path[0] = '\0';
        return transport_error(reply, "cannot secure NVVM private work directory: %s",
                               strerror(saved_errno));
    }
    *directory_fd = fd;
    return NVK_NVVM_TRANSPORT_SUCCESS;
}

static enum nvk_nvvm_transport_status create_temp_file(
    char path[PATH_MAX],
    const char *directory,
    const char *prefix,
    int *descriptor,
    struct nvk_nvvm_backend_reply *reply)
{
    int length = snprintf(path, PATH_MAX, "%s/%s.XXXXXX", directory, prefix);
    if (length < 0 || length >= PATH_MAX)
        return transport_error(reply, "NVVM temporary path is too long");

    int fd = mkstemp(path);
    if (fd < 0)
        return transport_error(reply, "cannot create NVVM temporary file: %s",
                               strerror(errno));
    if (fchmod(fd, S_IRUSR | S_IWUSR) != 0 ||
        fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        int saved_errno = errno;
        close(fd);
        unlink(path);
        path[0] = '\0';
        return transport_error(reply, "cannot secure NVVM temporary file: %s",
                               strerror(saved_errno));
    }
    *descriptor = fd;
    return NVK_NVVM_TRANSPORT_SUCCESS;
}

static int remove_directory_contents(int directory_fd)
{
    int scan_fd = fcntl(directory_fd, F_DUPFD_CLOEXEC, 0);
    if (scan_fd < 0)
        return errno;
    DIR *stream = fdopendir(scan_fd);
    if (!stream) {
        int saved_errno = errno;
        close(scan_fd);
        return saved_errno;
    }

    int parent_fd = dirfd(stream);
    int result = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 ||
            strcmp(entry->d_name, "..") == 0)
            continue;

        struct stat metadata;
        if (fstatat(parent_fd, entry->d_name, &metadata,
                    AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno == ENOENT)
                continue;
            result = errno;
            break;
        }

        if (S_ISDIR(metadata.st_mode)) {
            int child_fd = openat(parent_fd, entry->d_name,
                                  O_RDONLY | O_DIRECTORY | O_NOFOLLOW |
                                      O_CLOEXEC);
            if (child_fd < 0) {
                if (errno == ENOENT)
                    continue;
                result = errno;
                break;
            }
            result = remove_directory_contents(child_fd);
            if (close(child_fd) != 0 && result == 0)
                result = errno;
            if (result != 0)
                break;
            if (unlinkat(parent_fd, entry->d_name, AT_REMOVEDIR) != 0 &&
                errno != ENOENT) {
                result = errno;
                break;
            }
        } else if (unlinkat(parent_fd, entry->d_name, 0) != 0 &&
                   errno != ENOENT) {
            result = errno;
            break;
        }
    }

    if (closedir(stream) != 0 && result == 0)
        result = errno;
    return result;
}

static enum nvk_nvvm_transport_status make_worker_environment(
    const char *work_directory,
    char ***environment_out,
    char **tmpdir_entry_out,
    struct nvk_nvvm_backend_reply *reply)
{
    size_t inherited_count = 0;
    while (environ[inherited_count]) {
        if (inherited_count >= SIZE_MAX / sizeof(char *) - 2)
            return transport_error(reply,
                                   "NVVM worker environment is too large");
        ++inherited_count;
    }

    size_t directory_size = strlen(work_directory);
    if (directory_size > SIZE_MAX - sizeof("TMPDIR="))
        return transport_error(reply,
                               "NVVM worker temporary path is too long");
    size_t entry_size = sizeof("TMPDIR=") + directory_size;
    char *tmpdir_entry = malloc(entry_size);
    char **environment = calloc(inherited_count + 2, sizeof(*environment));
    if (!tmpdir_entry || !environment) {
        free(tmpdir_entry);
        free(environment);
        (void)transport_oom(reply);
        return NVK_NVVM_TRANSPORT_OUT_OF_MEMORY;
    }
    int length = snprintf(tmpdir_entry, entry_size, "TMPDIR=%s",
                          work_directory);
    if (length < 0 || (size_t)length >= entry_size) {
        free(tmpdir_entry);
        free(environment);
        return transport_error(reply,
                               "cannot format NVVM worker temporary path");
    }

    size_t output_count = 0;
    for (size_t index = 0; index < inherited_count; ++index) {
        if (strncmp(environ[index], "TMPDIR=", sizeof("TMPDIR=") - 1) == 0)
            continue;
        environment[output_count++] = environ[index];
    }
    environment[output_count++] = tmpdir_entry;
    environment[output_count] = NULL;
    *environment_out = environment;
    *tmpdir_entry_out = tmpdir_entry;
    return NVK_NVVM_TRANSPORT_SUCCESS;
}

static enum nvk_nvvm_transport_status find_worker_path(char path[PATH_MAX],
                                                       struct nvk_nvvm_backend_reply *reply)
{
    Dl_info image_info;
    if (dladdr(&g_nvvm_transport_anchor, &image_info) == 0 ||
        !image_info.dli_fname || !image_info.dli_fname[0])
        return transport_error(reply,
                               "cannot locate the NVVM frontend image for sibling worker");

    char resolved_image_path[PATH_MAX];
    if (!realpath(image_info.dli_fname, resolved_image_path))
        return transport_error(reply,
                               "cannot resolve NVVM frontend image path: %s",
                               strerror(errno));

    const char *image_path = resolved_image_path;
    const char *separator = strrchr(image_path, '/');
    if (!separator)
        return transport_error(reply,
                               "NVVM frontend image path has no parent directory");
    size_t directory_size = (size_t)(separator - image_path);
    int length;
    if (directory_size == 0)
        length = snprintf(path, PATH_MAX, "/%s", NVK_NVVM_WORKER_NAME);
    else
        length = snprintf(path, PATH_MAX, "%.*s/%s", (int)directory_size,
                          image_path, NVK_NVVM_WORKER_NAME);
    if (length < 0 || length >= PATH_MAX)
        return transport_error(reply, "sibling NVVM worker path is too long");
    return NVK_NVVM_TRANSPORT_SUCCESS;
}

static bool deadline_reached(const struct timespec *deadline,
                             const struct timespec *now)
{
    return now->tv_sec > deadline->tv_sec ||
           (now->tv_sec == deadline->tv_sec &&
            now->tv_nsec >= deadline->tv_nsec);
}

static void terminate_worker_group(pid_t process)
{
    if (process <= 0)
        return;
    if (kill(-process, SIGKILL) != 0 && errno != ESRCH)
        (void)kill(process, SIGKILL);
}

static enum nvk_nvvm_transport_status wait_for_worker(
    pid_t process,
    struct nvk_nvvm_backend_reply *reply)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        int saved_errno = errno;
        terminate_worker_group(process);
        while (waitpid(process, NULL, 0) < 0 && errno == EINTR) {}
        return transport_error(reply, "cannot start NVVM worker timeout: %s",
                               strerror(saved_errno));
    }
    struct timespec deadline = now;
    deadline.tv_sec += NVK_NVVM_WORKER_TIMEOUT_SECONDS;

    for (;;) {
        int status = 0;
        pid_t waited = waitpid(process, &status, WNOHANG);
        if (waited == process) {
            if (WIFEXITED(status)) {
                if (WEXITSTATUS(status) == 0)
                    return NVK_NVVM_TRANSPORT_SUCCESS;
                terminate_worker_group(process);
                return transport_error(reply,
                                       "nvvm_compile exited with status %d",
                                       WEXITSTATUS(status));
            }
            if (WIFSIGNALED(status)) {
                int signal_number = WTERMSIG(status);
                const char *signal_name = strsignal(signal_number);
                terminate_worker_group(process);
                if (signal_name)
                    return transport_error(reply,
                                           "nvvm_compile terminated by signal %d (%s)",
                                           signal_number, signal_name);
                return transport_error(reply,
                                       "nvvm_compile terminated by signal %d",
                                       signal_number);
            }
            return transport_error(reply,
                                   "nvvm_compile ended without a normal exit");
        }
        if (waited < 0 && errno != EINTR) {
            int saved_errno = errno;
            terminate_worker_group(process);
            while (waitpid(process, NULL, 0) < 0 && errno == EINTR) {}
            return transport_error(reply, "waitpid(nvvm_compile) failed: %s",
                                   strerror(saved_errno));
        }

        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
            int saved_errno = errno;
            terminate_worker_group(process);
            while (waitpid(process, NULL, 0) < 0 && errno == EINTR) {}
            return transport_error(reply,
                                   "cannot read NVVM worker timeout clock: %s",
                                   strerror(saved_errno));
        }
        if (deadline_reached(&deadline, &now)) {
            terminate_worker_group(process);
            while (waitpid(process, NULL, 0) < 0 && errno == EINTR) {}
            (void)transport_error(reply,
                                  "nvvm_compile exceeded the %d second timeout",
                                  NVK_NVVM_WORKER_TIMEOUT_SECONDS);
            return NVK_NVVM_TRANSPORT_TIMEOUT;
        }

        struct timespec interval = {0, NVK_NVVM_WAIT_INTERVAL_NS};
        while (nanosleep(&interval, &interval) != 0 && errno == EINTR) {}
    }
}

static bool known_nvvm_result(int32_t value)
{
    return value >= (int32_t)NVVM_SUCCESS &&
           value <= (int32_t)NVVM_ERROR_CANCELLED;
}

static enum nvk_nvvm_transport_status read_response_file(
    const char *path,
    uint32_t expected_operation,
    struct nvk_nvvm_backend_reply *reply,
    int out_versions[6])
{
    uint64_t maximum_size = NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE;
    if (expected_operation == NVK_NVVM_WIRE_QUERY_VERSIONS) {
        if (!add_size_u64(&maximum_size, 24))
            return transport_error(reply, "NVVM response size overflow");
    } else if (!add_size_u64(&maximum_size,
                             16u + (uint64_t)NVK_NVVM_MAX_RESULT_BYTES +
                                 (uint64_t)NVK_NVVM_MAX_LOG_BYTES)) {
        return transport_error(reply, "NVVM response size overflow");
    }

    struct stat metadata;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0)
        return transport_error(reply, "cannot open NVVM worker response: %s",
                               strerror(errno));
    if (fstat(fd, &metadata) != 0) {
        int saved_errno = errno;
        close(fd);
        return transport_error(reply,
                               "cannot fstat NVVM worker response: %s",
                               strerror(saved_errno));
    }
    if (!S_ISREG(metadata.st_mode) || metadata.st_size < 0) {
        close(fd);
        return transport_error(reply,
                               "NVVM worker response is not a regular file");
    }
    if ((uint64_t)metadata.st_size > maximum_size) {
        close(fd);
        return transport_error(reply, "NVVM worker response exceeds size limits");
    }

    FILE *file = fdopen(fd, "rb");
    if (!file) {
        int saved_errno = errno;
        close(fd);
        return transport_error(reply,
                               "cannot open NVVM worker response stream: %s",
                               strerror(saved_errno));
    }

    char magic[NVK_NVVM_WIRE_MAGIC_SIZE];
    uint32_t version;
    uint32_t operation;
    uint32_t raw_status;
    uint64_t total_size;
    bool header_ok =
        nvk_nvvm_wire_read_bytes(file, magic, sizeof(magic)) &&
        nvk_nvvm_wire_read_u32(file, &version) &&
        nvk_nvvm_wire_read_u32(file, &operation) &&
        nvk_nvvm_wire_read_u32(file, &raw_status) &&
        nvk_nvvm_wire_read_u64(file, &total_size);
    if (!header_ok ||
        memcmp(magic, NVK_NVVM_WIRE_RESPONSE_MAGIC, sizeof(magic)) != 0 ||
        version != NVK_NVVM_WIRE_VERSION ||
        operation != expected_operation ||
        total_size != (uint64_t)metadata.st_size ||
        total_size < NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE) {
        fclose(file);
        return transport_error(reply, "invalid or truncated NVVM worker response header");
    }

    int32_t signed_status = (int32_t)raw_status;
    if (!known_nvvm_result(signed_status)) {
        fclose(file);
        return transport_error(reply, "NVVM worker returned unknown result code %d",
                               signed_status);
    }

    if (expected_operation == NVK_NVVM_WIRE_QUERY_VERSIONS) {
        if (total_size != NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE + 24 ||
            signed_status != (int32_t)NVVM_SUCCESS || !out_versions) {
            fclose(file);
            return transport_error(reply,
                                   "NVVM worker version query failed or had invalid size");
        }
        for (size_t index = 0; index < 6; ++index) {
            uint32_t value;
            if (!nvk_nvvm_wire_read_u32(file, &value)) {
                fclose(file);
                return transport_error(reply,
                                       "truncated NVVM version query response");
            }
            out_versions[index] = (int32_t)value;
        }
    } else {
        if (total_size < NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE + 16) {
            fclose(file);
            return transport_error(reply, "truncated NVVM result response");
        }
        uint64_t result_size;
        uint64_t log_size;
        if (!nvk_nvvm_wire_read_u64(file, &result_size) ||
            !nvk_nvvm_wire_read_u64(file, &log_size)) {
            fclose(file);
            return transport_error(reply, "truncated NVVM result lengths");
        }
        uint64_t payload_size = total_size -
                                NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE - 16;
        if (result_size > NVK_NVVM_MAX_RESULT_BYTES ||
            log_size == 0 || log_size > NVK_NVVM_MAX_LOG_BYTES ||
            result_size > payload_size ||
            log_size != payload_size - result_size ||
            (expected_operation == NVK_NVVM_WIRE_VERIFY && result_size != 0) ||
            (expected_operation == NVK_NVVM_WIRE_COMPILE &&
             signed_status == (int32_t)NVVM_SUCCESS && result_size == 0) ||
            result_size > SIZE_MAX || log_size > SIZE_MAX) {
            fclose(file);
            return transport_error(reply, "invalid NVVM result or log size");
        }

        if (result_size) {
            reply->result = malloc((size_t)result_size);
            if (!reply->result) {
                fclose(file);
                return transport_oom(reply);
            }
            reply->result_size = (size_t)result_size;
            if (!nvk_nvvm_wire_read_bytes(file, reply->result,
                                         reply->result_size) ||
                reply->result[reply->result_size - 1] != '\0') {
                fclose(file);
                return transport_error(reply,
                                       "truncated or unterminated NVVM result");
            }
        }

        reply->log = malloc((size_t)log_size);
        if (!reply->log) {
            fclose(file);
            return transport_oom(reply);
        }
        reply->log_size = (size_t)log_size;
        if (!nvk_nvvm_wire_read_bytes(file, reply->log, reply->log_size) ||
            reply->log[reply->log_size - 1] != '\0') {
            fclose(file);
            return transport_error(reply, "truncated or unterminated NVVM log");
        }
        reply->status = (nvvmResult)signed_status;
    }

    int trailing = fgetc(file);
    bool complete = trailing == EOF && feof(file) && !ferror(file);
    fclose(file);
    if (!complete)
        return transport_error(reply, "NVVM worker response has trailing data");
    return NVK_NVVM_TRANSPORT_SUCCESS;
}

static enum nvk_nvvm_transport_status invoke_worker(
    uint32_t operation,
    uint64_t request_size,
    const struct nvk_nvvm_backend_request *request,
    struct nvk_nvvm_backend_reply *reply,
    int out_versions[6])
{
    char work_directory[PATH_MAX] = {0};
    char request_path[PATH_MAX] = {0};
    char response_path[PATH_MAX] = {0};
    char worker_path[PATH_MAX] = {0};
    char **worker_environment = NULL;
    char *tmpdir_entry = NULL;
    int work_directory_fd = -1;
    int request_fd = -1;
    int response_fd = -1;
    enum nvk_nvvm_transport_status result = NVK_NVVM_TRANSPORT_ERROR;

    result = create_private_work_directory(work_directory,
                                           &work_directory_fd, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        goto cleanup;
    result = create_temp_file(request_path, work_directory, "request",
                              &request_fd, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        goto cleanup;
    result = create_temp_file(response_path, work_directory, "response",
                              &response_fd, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        goto cleanup;
    if (close(response_fd) != 0) {
        response_fd = -1;
        result = transport_error(reply,
                                 "cannot close NVVM response placeholder: %s",
                                 strerror(errno));
        goto cleanup;
    }
    response_fd = -1;

    FILE *input = fdopen(request_fd, "wb");
    if (!input) {
        int saved_errno = errno;
        close(request_fd);
        request_fd = -1;
        result = transport_error(reply, "cannot open NVVM request stream: %s",
                                 strerror(saved_errno));
        goto cleanup;
    }
    request_fd = -1;
    bool wrote_request = write_request_file(input, operation, request_size,
                                            request);
    int close_result = fclose(input);
    if (!wrote_request || close_result != 0) {
        result = transport_error(reply, "cannot write complete NVVM request file");
        goto cleanup;
    }

    result = find_worker_path(worker_path, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        goto cleanup;
    result = make_worker_environment(work_directory, &worker_environment,
                                     &tmpdir_entry, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        goto cleanup;

    char *const arguments[] = {
        worker_path,
        request_path,
        response_path,
        NULL,
    };
    pid_t process;
    posix_spawnattr_t attributes;
    int attr_result = posix_spawnattr_init(&attributes);
    if (attr_result != 0) {
        result = transport_error(reply,
                                 "cannot initialize NVVM worker process attributes: %s",
                                 strerror(attr_result));
        goto cleanup;
    }
    attr_result = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (attr_result == 0)
        attr_result = posix_spawnattr_setpgroup(&attributes, 0);
    if (attr_result != 0) {
        (void)posix_spawnattr_destroy(&attributes);
        result = transport_error(reply,
                                 "cannot isolate NVVM worker process group: %s",
                                 strerror(attr_result));
        goto cleanup;
    }
    int spawn_result = posix_spawn(&process, worker_path, NULL, &attributes,
                                   arguments, worker_environment);
    (void)posix_spawnattr_destroy(&attributes);
    if (spawn_result != 0) {
        result = transport_error(reply, "cannot start nvvm_compile: %s",
                                 strerror(spawn_result));
        goto cleanup;
    }

    result = wait_for_worker(process, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        goto cleanup;

    result = read_response_file(response_path, operation, reply, out_versions);

cleanup:
    if (request_fd >= 0)
        close(request_fd);
    if (response_fd >= 0)
        close(response_fd);
    if (request_path[0])
        unlink(request_path);
    if (response_path[0])
        unlink(response_path);
    free(worker_environment);
    free(tmpdir_entry);
    if (work_directory_fd >= 0) {
        int cleanup_error = remove_directory_contents(work_directory_fd);
        if (close(work_directory_fd) != 0 && cleanup_error == 0)
            cleanup_error = errno;
        if (rmdir(work_directory) != 0 && errno != ENOENT &&
            cleanup_error == 0)
            cleanup_error = errno;
        if (cleanup_error != 0)
            result = transport_error(
                reply, "cannot clean NVVM private work directory: %s",
                strerror(cleanup_error));
    }
    return result;
}

enum nvk_nvvm_transport_status
nvk_nvvm_backend_run(const struct nvk_nvvm_backend_request *request,
                     struct nvk_nvvm_backend_reply *reply)
{
    if (!reply)
        return NVK_NVVM_TRANSPORT_ERROR;
    memset(reply, 0, sizeof(*reply));

    uint32_t operation;
    uint64_t request_size;
    enum nvk_nvvm_transport_status result = validate_request(
        request, &operation, &request_size, reply);
    if (result != NVK_NVVM_TRANSPORT_SUCCESS)
        return result;
    return invoke_worker(operation, request_size, request, reply, NULL);
}

void nvk_nvvm_backend_free_reply(struct nvk_nvvm_backend_reply *reply)
{
    if (!reply)
        return;
    free(reply->result);
    free(reply->log);
    memset(reply, 0, sizeof(*reply));
}

enum nvk_nvvm_transport_status
nvk_nvvm_backend_query_versions(int out_versions[6])
{
    if (!out_versions)
        return NVK_NVVM_TRANSPORT_ERROR;
    int versions[6] = {0};
    uint64_t request_size = NVK_NVVM_WIRE_REQUEST_HEADER_SIZE;
    enum nvk_nvvm_transport_status result = invoke_worker(
        NVK_NVVM_WIRE_QUERY_VERSIONS, request_size, NULL, NULL, versions);
    if (result == NVK_NVVM_TRANSPORT_SUCCESS)
        memcpy(out_versions, versions, sizeof(versions));
    return result;
}
