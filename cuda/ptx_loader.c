#include "ptx_loader.h"
#include "cubin_elf.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <stdbool.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

#define NVK_PTX_MAX_SIZE (64u * 1024u * 1024u)
#define NVK_CUBIN_MAX_SIZE (256u * 1024u * 1024u)
#define NVK_PTX_LINK_NAME_MAX 255u
#define NVK_PTX_HELPER_LOG_MAX (64u * 1024u)
#define NVK_PTX_COMPILE_TIMEOUT_SECONDS 60

static int
set_error(char *error, size_t capacity, const char *format, ...)
{
    if (error && capacity) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, capacity, format, args);
        va_end(args);
    }
    return NVK_PTX_ERROR;
}

static int
set_compiler_missing(char *error, size_t capacity, const char *format, ...)
{
    if (error && capacity) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, capacity, format, args);
        va_end(args);
    }
    return NVK_PTX_COMPILER_NOT_FOUND;
}

static int
set_invalid_source(char *error, size_t capacity, const char *format, ...)
{
    if (error && capacity) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, capacity, format, args);
        va_end(args);
    }
    return NVK_PTX_INVALID_SOURCE;
}

static bool
skip_space_and_comments(const char *source, size_t size, size_t *offset)
{
    for (;;) {
        while (*offset < size &&
               (source[*offset] == ' ' || source[*offset] == '\t' ||
                source[*offset] == '\r' || source[*offset] == '\n' ||
                source[*offset] == '\f' || source[*offset] == '\v'))
            ++*offset;

        if (*offset + 1 < size && source[*offset] == '/' && source[*offset + 1] == '/') {
            *offset += 2;
            while (*offset < size && source[*offset] != '\n')
                ++*offset;
            continue;
        }
        if (*offset + 1 < size && source[*offset] == '/' && source[*offset + 1] == '*') {
            *offset += 2;
            while (*offset + 1 < size &&
                   !(source[*offset] == '*' && source[*offset + 1] == '/'))
                ++*offset;
            if (*offset + 1 >= size)
                return false;
            *offset += 2;
            continue;
        }
        return true;
    }
}

static bool
looks_like_ptx(const char *source, size_t size)
{
    size_t offset = 0;
    if (!source || !size || memchr(source, '\0', size) != NULL ||
        !skip_space_and_comments(source, size, &offset) || size - offset < 8)
        return false;
    if (memcmp(source + offset, ".version", 8) != 0)
        return false;
    return size - offset == 8 || source[offset + 8] == ' ' || source[offset + 8] == '\t' ||
           source[offset + 8] == '\r' || source[offset + 8] == '\n';
}

static int
read_regular_file(const char *path,
                  size_t maximum_size,
                  uint8_t **data_out,
                  size_t *size_out,
                  char *error,
                  size_t error_capacity)
{
    struct stat status;
    uint8_t *data = NULL;
    size_t bytes_read = 0;
    int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0)
        return set_error(error, error_capacity, "cannot open PTX source: %s", strerror(errno));
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0 ||
        (uint64_t)status.st_size > maximum_size) {
        close(descriptor);
        return set_error(error, error_capacity, "PTX source must be a regular file of 1 to %zu bytes",
                         maximum_size);
    }

    size_t size = (size_t)status.st_size;
    data = malloc(size + 1);
    if (!data) {
        close(descriptor);
        return set_error(error, error_capacity, "out of memory reading PTX source");
    }
    while (bytes_read < size) {
        ssize_t amount = read(descriptor, data + bytes_read, size - bytes_read);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            free(data);
            close(descriptor);
            return set_error(error, error_capacity, "could not read complete PTX source");
        }
        bytes_read += (size_t)amount;
    }
    close(descriptor);
    data[size] = '\0';
    *data_out = data;
    *size_out = size;
    return 0;
}

static int
write_private_file(const char *path, const uint8_t *data, size_t size,
                   char *error, size_t error_capacity)
{
    size_t bytes_written = 0;
    int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (descriptor < 0)
        return set_error(error, error_capacity, "cannot create private PTX input: %s", strerror(errno));
    while (bytes_written < size) {
        ssize_t amount = write(descriptor, data + bytes_written, size - bytes_written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            int saved_errno = errno;
            close(descriptor);
            return set_error(error, error_capacity, "cannot write private PTX input: %s",
                             strerror(saved_errno));
        }
        bytes_written += (size_t)amount;
    }
    if (close(descriptor) != 0)
        return set_error(error, error_capacity, "cannot close private PTX input: %s", strerror(errno));
    return 0;
}

static int
read_cubin(const char *path, unsigned target_sm,
           uint8_t **image_out, size_t *size_out,
           char *error, size_t error_capacity)
{
    struct stat status;
    uint8_t *image = NULL;
    size_t bytes_read = 0;
    int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0)
        return set_error(error, error_capacity, "nvJitLink did not produce a cubin: %s", strerror(errno));
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size < 64 ||
        (uint64_t)status.st_size > NVK_CUBIN_MAX_SIZE) {
        close(descriptor);
        return set_error(error, error_capacity, "nvJitLink cubin size is invalid");
    }

    size_t size = (size_t)status.st_size;
    image = malloc(size);
    if (!image) {
        close(descriptor);
        return set_error(error, error_capacity, "out of memory reading nvJitLink cubin");
    }
    while (bytes_read < size) {
        ssize_t amount = read(descriptor, image + bytes_read, size - bytes_read);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            free(image);
            close(descriptor);
            return set_error(error, error_capacity, "could not read complete nvJitLink cubin");
        }
        bytes_read += (size_t)amount;
    }
    close(descriptor);

    if (nvk_cubin_elf_physical_sm(image, size) != target_sm) {
        free(image);
        return set_error(error, error_capacity, "nvJitLink output does not target sm_%u", target_sm);
    }
    *image_out = image;
    *size_out = size;
    return 0;
}

static int
resolve_helper_paths(char *helper, size_t helper_capacity,
                     const char **nvjitlink,
                     char *error, size_t error_capacity)
{
    const char *helper_override = getenv("NVK_CUDA_PTXJIT");
    const char *library = getenv("NVK_CUDA_NVJITLINK");
    Dl_info info;
    char library_path[PATH_MAX];
    char *directory_end;
    int count;

    if (!library || !*library)
        return set_compiler_missing(error, error_capacity,
                                    "PTX JIT is optional; set NVK_CUDA_NVJITLINK to a compatible nvJitLink library");
    *nvjitlink = library;
    if (helper_override && *helper_override) {
        if (strlen(helper_override) >= helper_capacity)
            return set_error(error, error_capacity, "NVK_CUDA_PTXJIT path is too long");
        strcpy(helper, helper_override);
    } else {
        if (dladdr((void *)&nvk_ptx_compile_file, &info) == 0 || !info.dli_fname ||
            !realpath(info.dli_fname, library_path))
            return set_error(error, error_capacity, "cannot locate libcuda_nvk for PTX helper lookup");
        directory_end = strrchr(library_path, '/');
        if (!directory_end)
            return set_error(error, error_capacity, "libcuda_nvk path has no containing directory");
        directory_end[1] = '\0';
        count = snprintf(helper, helper_capacity, "%sptxjit", library_path);
        if (count < 0 || (size_t)count >= helper_capacity)
            return set_error(error, error_capacity, "PTX helper path is too long");
    }
    if (access(helper, X_OK) != 0)
        return set_compiler_missing(error, error_capacity,
                                    "PTX JIT helper is missing or not executable: %s", helper);
    if (access(library, R_OK) != 0)
        return set_compiler_missing(error, error_capacity,
                                    "configured nvJitLink library is unavailable: %s", library);
    return NVK_PTX_SUCCESS;
}

static int
make_private_directory(char *directory, size_t capacity,
                       char *error, size_t error_capacity)
{
    const char *temporary_directory = getenv("TMPDIR");
    if (!temporary_directory || temporary_directory[0] != '/')
        temporary_directory = "/tmp";
    int count = snprintf(directory, capacity, "%s/nvk-cuda-link.XXXXXX",
                         temporary_directory);
    if (count < 0 || (size_t)count >= capacity)
        return set_error(error, error_capacity,
                         "temporary directory path is too long");
    if (!mkdtemp(directory))
        return set_error(error, error_capacity,
                         "cannot create private linker directory: %s",
                         strerror(errno));
    if (chmod(directory, S_IRWXU) != 0) {
        int saved_errno = errno;
        (void)rmdir(directory);
        return set_error(error, error_capacity,
                         "cannot secure private linker directory: %s",
                         strerror(saved_errno));
    }
    return NVK_PTX_SUCCESS;
}

static int
make_child_path(char *output, size_t capacity, const char *directory,
                const char *basename, char *error, size_t error_capacity)
{
    int count = snprintf(output, capacity, "%s/%s", directory, basename);
    if (count < 0 || (size_t)count >= capacity)
        return set_error(error, error_capacity,
                         "private linker path is too long");
    return NVK_PTX_SUCCESS;
}

static int
write_all(int descriptor, const void *bytes, size_t size)
{
    const uint8_t *data = bytes;
    size_t written = 0;
    while (written < size) {
        ssize_t amount = write(descriptor, data + written, size - written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            return -1;
        written += (size_t)amount;
    }
    return 0;
}

static void
store_u32_le(uint8_t bytes[4], uint32_t value)
{
    bytes[0] = (uint8_t)value;
    bytes[1] = (uint8_t)(value >> 8);
    bytes[2] = (uint8_t)(value >> 16);
    bytes[3] = (uint8_t)(value >> 24);
}

static int
write_manifest(const char *path, const nvk_ptx_link_input *inputs,
               size_t input_count, char *error, size_t error_capacity)
{
    static const uint8_t magic[8] = {'N', 'V', 'K', 'L', 'I', 'N', 'K', '1'};
    uint8_t number[4];
    int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                          S_IRUSR | S_IWUSR);
    if (descriptor < 0)
        return set_error(error, error_capacity,
                         "cannot create private linker manifest: %s",
                         strerror(errno));

    int result = NVK_PTX_SUCCESS;
    store_u32_le(number, (uint32_t)input_count);
    if (write_all(descriptor, magic, sizeof(magic)) != 0 ||
        write_all(descriptor, number, sizeof(number)) != 0) {
        result = set_error(error, error_capacity,
                           "cannot write private linker manifest: %s",
                           strerror(errno));
        goto done;
    }

    for (size_t index = 0; index < input_count; ++index) {
        char fallback[32];
        const char *name = inputs[index].name;
        size_t name_size;
        if (!name || !*name) {
            (void)snprintf(fallback, sizeof(fallback), "input-%04zu", index);
            name = fallback;
        }
        name_size = strlen(name);
        store_u32_le(number, (uint32_t)inputs[index].type);
        if (write_all(descriptor, number, sizeof(number)) != 0) {
            result = set_error(error, error_capacity,
                               "cannot write private linker manifest: %s",
                               strerror(errno));
            goto done;
        }
        store_u32_le(number, (uint32_t)name_size);
        if (write_all(descriptor, number, sizeof(number)) != 0 ||
            write_all(descriptor, name, name_size) != 0) {
            result = set_error(error, error_capacity,
                               "cannot write private linker manifest: %s",
                               strerror(errno));
            goto done;
        }
    }

done:
    if (close(descriptor) != 0 && result == NVK_PTX_SUCCESS)
        result = set_error(error, error_capacity,
                           "cannot close private linker manifest: %s",
                           strerror(errno));
    return result;
}

static int
read_log_file(const char *path, char *output, size_t capacity)
{
    if (!output || !capacity)
        return 0;
    output[0] = '\0';
    int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0)
        return errno == ENOENT ? 0 : -1;
    struct stat status;
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size < 0) {
        close(descriptor);
        return -1;
    }
    size_t remaining = (size_t)status.st_size;
    bool truncated = remaining > NVK_PTX_HELPER_LOG_MAX;
    if (truncated)
        remaining = NVK_PTX_HELPER_LOG_MAX;
    size_t copied = 0;
    while (remaining && copied + 1 < capacity) {
        size_t request = remaining;
        if (request > capacity - copied - 1)
            request = capacity - copied - 1;
        ssize_t amount = read(descriptor, output + copied, request);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            close(descriptor);
            output[copied] = '\0';
            return -1;
        }
        copied += (size_t)amount;
        remaining -= (size_t)amount;
    }
    close(descriptor);
    output[copied] = '\0';
    if ((remaining || truncated) && capacity > sizeof("\n[truncated]") - 1) {
        size_t marker_size = sizeof("\n[truncated]") - 1;
        size_t marker_offset = capacity - marker_size - 1;
        memcpy(output + marker_offset, "\n[truncated]", marker_size + 1);
    }
    return 0;
}

static int
run_helper(const char *helper, const char *nvjitlink, unsigned target_sm,
           const char *directory, const char *output_path,
           const char *manifest_path, bool verbose,
           const nvk_ptx_compile_options *compile_options,
           const char *info_path,
           const char *error_path, char *info_log, size_t info_capacity,
           char *error_log, size_t error_capacity)
{
    const bool limit_registers = compile_options &&
                                 compile_options->has_max_registers;
    char max_registers_option[48];
    if (limit_registers) {
        int length = snprintf(max_registers_option, sizeof(max_registers_option),
                              "--max-registers=%u", compile_options->max_registers);
        if (length < 0 || (size_t)length >= sizeof(max_registers_option))
            return set_error(error_log, error_capacity,
                             "cannot format linker register limit");
    }

    char arch_option[24];
    snprintf(arch_option, sizeof(arch_option), "--arch=sm_%u", target_sm);
    char *arguments[12];
    size_t argument_count = 0;
    arguments[argument_count++] = (char *)helper;
    /* Keep the legacy helper invocation for sm_86. */
    if (target_sm != 86)
        arguments[argument_count++] = arch_option;
    arguments[argument_count++] = (char *)"--link";
    arguments[argument_count++] = (char *)(verbose ? "--verbose" : "--quiet");
    if (compile_options && (compile_options->generate_debug_info ||
                            compile_options->generate_line_info || limit_registers)) {
        arguments[argument_count++] = (char *)(compile_options->generate_debug_info
                                              ? "--debug-info" : "--no-debug-info");
        arguments[argument_count++] = (char *)(compile_options->generate_line_info
                                              ? "--line-info" : "--no-line-info");
        if (limit_registers)
            arguments[argument_count++] = max_registers_option;
    }
    arguments[argument_count++] = (char *)nvjitlink;
    arguments[argument_count++] = (char *)directory;
    arguments[argument_count++] = (char *)output_path;
    arguments[argument_count++] = (char *)manifest_path;
    arguments[argument_count] = NULL;

    posix_spawnattr_t attributes;
    posix_spawn_file_actions_t actions;
    pid_t child = -1;
    int spawn_result = posix_spawnattr_init(&attributes);
    if (spawn_result != 0)
        return set_error(error_log, error_capacity,
                         "cannot prepare linker helper: %s",
                         strerror(spawn_result));
    short flags = POSIX_SPAWN_SETPGROUP;
    spawn_result = posix_spawnattr_setflags(&attributes, flags);
    if (spawn_result == 0)
        spawn_result = posix_spawnattr_setpgroup(&attributes, 0);
    if (spawn_result != 0) {
        posix_spawnattr_destroy(&attributes);
        return set_error(error_log, error_capacity,
                         "cannot configure linker helper: %s",
                         strerror(spawn_result));
    }

    spawn_result = posix_spawn_file_actions_init(&actions);
    bool actions_initialized = spawn_result == 0;
    if (spawn_result == 0)
        spawn_result = posix_spawn_file_actions_addopen(
            &actions, STDOUT_FILENO, info_path,
            O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
    if (spawn_result == 0)
        spawn_result = posix_spawn_file_actions_addopen(
            &actions, STDERR_FILENO, error_path,
            O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
    if (spawn_result != 0) {
        if (actions_initialized)
            posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attributes);
        return set_error(error_log, error_capacity,
                         "cannot configure linker logs: %s",
                         strerror(spawn_result));
    }

    spawn_result = posix_spawn(&child, helper, &actions, &attributes,
                               arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    if (spawn_result != 0) {
        if (spawn_result == ENOENT || spawn_result == ENOTDIR)
            return set_compiler_missing(error_log, error_capacity,
                                        "PTX linker helper is unavailable: %s",
                                        helper);
        return set_error(error_log, error_capacity,
                         "cannot start linker helper: %s",
                         strerror(spawn_result));
    }

    struct timespec start = {0}, now = {0};
    int child_status = 0;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        (void)kill(-child, SIGKILL);
        while (waitpid(child, &child_status, 0) < 0 && errno == EINTR) {}
        return set_error(error_log, error_capacity,
                         "monotonic clock is unavailable for linker timeout");
    }
    const struct timespec delay = {.tv_sec = 0, .tv_nsec = 10000000};
    for (;;) {
        pid_t wait_result = waitpid(child, &child_status, WNOHANG);
        if (wait_result == child)
            break;
        if (wait_result < 0 && errno != EINTR) {
            int saved_errno = errno;
            (void)kill(-child, SIGKILL);
            while (waitpid(child, &child_status, 0) < 0 && errno == EINTR) {}
            (void)read_log_file(info_path, info_log, info_capacity);
            (void)read_log_file(error_path, error_log, error_capacity);
            return set_error(error_log, error_capacity,
                             "cannot wait for linker helper: %s",
                             strerror(saved_errno));
        }
        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
            (void)kill(-child, SIGKILL);
            while (waitpid(child, &child_status, 0) < 0 && errno == EINTR) {}
            (void)read_log_file(info_path, info_log, info_capacity);
            (void)read_log_file(error_path, error_log, error_capacity);
            return set_error(error_log, error_capacity,
                             "could not check linker timeout");
        }
        time_t elapsed_seconds = now.tv_sec - start.tv_sec;
        long elapsed_nanoseconds = now.tv_nsec - start.tv_nsec;
        if (elapsed_nanoseconds < 0) {
            --elapsed_seconds;
            elapsed_nanoseconds += 1000000000L;
        }
        if (elapsed_seconds > NVK_PTX_COMPILE_TIMEOUT_SECONDS ||
            (elapsed_seconds == NVK_PTX_COMPILE_TIMEOUT_SECONDS &&
             elapsed_nanoseconds >= 0)) {
            (void)kill(-child, SIGKILL);
            while (waitpid(child, &child_status, 0) < 0 && errno == EINTR) {}
            (void)read_log_file(info_path, info_log, info_capacity);
            (void)read_log_file(error_path, error_log, error_capacity);
            return set_error(error_log, error_capacity,
                             "nvJitLink exceeded the %d-second time limit",
                             NVK_PTX_COMPILE_TIMEOUT_SECONDS);
        }
        (void)nanosleep(&delay, NULL);
    }

    if (read_log_file(info_path, info_log, info_capacity) != 0 ||
        read_log_file(error_path, error_log, error_capacity) != 0)
        return set_error(error_log, error_capacity,
                         "could not read bounded linker diagnostics");
    if (!WIFEXITED(child_status) || WEXITSTATUS(child_status) != 0) {
        if (WIFEXITED(child_status) && WEXITSTATUS(child_status) == 2)
            return set_compiler_missing(
                error_log, error_capacity,
                "PTX linker helper could not load the configured nvJitLink compiler");
        if (WIFEXITED(child_status) && WEXITSTATUS(child_status) == 1) {
            if (!error_log || !error_capacity || !error_log[0])
                return set_invalid_source(error_log, error_capacity,
                                          "nvJitLink rejected the inputs");
            return NVK_PTX_INVALID_SOURCE;
        }
        if (!error_log || !error_capacity || !error_log[0])
            return set_error(error_log, error_capacity,
                             "linker helper exited unsuccessfully");
        return NVK_PTX_ERROR;
    }
    return NVK_PTX_SUCCESS;
}

int
nvk_ptx_link_memory_with_options(const nvk_ptx_link_input *inputs,
                                 size_t input_count, unsigned target_sm,
                                 bool verbose,
                                 const nvk_ptx_compile_options *compile_options,
                                 uint8_t **image_out,
                                 size_t *image_size_out,
                                 float *wall_time_ms_out,
                                 char *info_log,
                                 size_t info_log_capacity,
                                 char *error_log,
                                 size_t error_log_capacity)
{
    if (!nvk_cuda_supports_native_sm(target_sm))
        return set_invalid_source(error_log, error_log_capacity,
                                  "unsupported link target sm_%u", target_sm);

    char helper[PATH_MAX];
    char directory[PATH_MAX] = {0};
    char output_path[PATH_MAX] = {0};
    char manifest_path[PATH_MAX] = {0};
    char info_path[PATH_MAX] = {0};
    char error_path[PATH_MAX] = {0};
    char (*input_paths)[PATH_MAX] = NULL;
    const char *nvjitlink = NULL;
    int result = NVK_PTX_ERROR;
    bool directory_created = false;
    struct timespec operation_start = {0};
    size_t total_input_size = 0;
    size_t total_ptx_size = 0;

    if (image_out)
        *image_out = NULL;
    if (image_size_out)
        *image_size_out = 0;
    if (wall_time_ms_out)
        *wall_time_ms_out = 0.0f;
    if (info_log && info_log_capacity)
        info_log[0] = '\0';
    if (error_log && error_log_capacity)
        error_log[0] = '\0';
    if (!inputs || input_count == 0 ||
        input_count > NVK_PTX_LINK_MAX_INPUTS || !image_out ||
        !image_size_out || (info_log_capacity && !info_log) ||
        (error_log_capacity && !error_log))
        return set_error(error_log, error_log_capacity,
                         "invalid linker input arguments");

    for (size_t index = 0; index < input_count; ++index) {
        const nvk_ptx_link_input *input = &inputs[index];
        if (!input->data || input->size == 0)
            return set_invalid_source(error_log, error_log_capacity,
                                      "link input %zu is empty", index);
        if (input->name && strnlen(input->name, NVK_PTX_LINK_NAME_MAX + 1u) >
                               NVK_PTX_LINK_NAME_MAX)
            return set_invalid_source(error_log, error_log_capacity,
                                      "link input name %zu exceeds %u bytes",
                                      index, NVK_PTX_LINK_NAME_MAX);
        if (input->size > NVK_CUBIN_MAX_SIZE - total_input_size)
            return set_invalid_source(error_log, error_log_capacity,
                                      "aggregate linker input exceeds %u bytes",
                                      NVK_CUBIN_MAX_SIZE);
        total_input_size += input->size;

        if (input->type == NVK_PTX_LINK_INPUT_PTX) {
            const char *source = input->data;
            if (input->size < 2 || input->size > NVK_PTX_MAX_SIZE + 1u ||
                source[input->size - 1] != '\0' ||
                memchr(source, '\0', input->size - 1u) != NULL ||
                !looks_like_ptx(source, input->size - 1u))
                return set_invalid_source(
                    error_log, error_log_capacity,
                    "link input %zu is not a valid NUL-terminated PTX module",
                    index);
            size_t payload_size = input->size - 1u;
            if (payload_size > NVK_PTX_MAX_SIZE - total_ptx_size)
                return set_invalid_source(error_log, error_log_capacity,
                                          "aggregate PTX payload exceeds %u bytes",
                                          NVK_PTX_MAX_SIZE);
            total_ptx_size += payload_size;
        } else if (input->type == NVK_PTX_LINK_INPUT_CUBIN) {
            if (input->size > NVK_CUBIN_MAX_SIZE ||
                nvk_cubin_elf_physical_sm(input->data, input->size) != target_sm)
                return set_invalid_source(error_log, error_log_capacity,
                                          "link input %zu does not target sm_%u",
                                          index, target_sm);
        } else {
            return set_invalid_source(error_log, error_log_capacity,
                                      "link input type %d is unsupported",
                                      input->type);
        }
    }

    if (clock_gettime(CLOCK_MONOTONIC, &operation_start) != 0)
        return set_error(error_log, error_log_capacity,
                         "monotonic clock is unavailable");
    input_paths = calloc(input_count, sizeof(*input_paths));
    if (!input_paths)
        return set_error(error_log, error_log_capacity,
                         "out of memory preparing linker inputs");
    result = resolve_helper_paths(helper, sizeof(helper), &nvjitlink,
                                  error_log, error_log_capacity);
    if (result != NVK_PTX_SUCCESS)
        goto done;

    result = make_private_directory(directory, sizeof(directory),
                                    error_log, error_log_capacity);
    if (result != NVK_PTX_SUCCESS)
        goto done;
    directory_created = true;
    if ((result = make_child_path(output_path, sizeof(output_path), directory,
                                  "output.cubin", error_log,
                                  error_log_capacity)) != NVK_PTX_SUCCESS ||
        (result = make_child_path(manifest_path, sizeof(manifest_path), directory,
                                  "inputs.manifest", error_log,
                                  error_log_capacity)) != NVK_PTX_SUCCESS ||
        (result = make_child_path(info_path, sizeof(info_path), directory,
                                  "info.log", error_log,
                                  error_log_capacity)) != NVK_PTX_SUCCESS ||
        (result = make_child_path(error_path, sizeof(error_path), directory,
                                  "error.log", error_log,
                                  error_log_capacity)) != NVK_PTX_SUCCESS)
        goto done;

    for (size_t index = 0; index < input_count; ++index) {
        char basename[48];
        const char *extension = inputs[index].type == NVK_PTX_LINK_INPUT_PTX
                                    ? "ptx" : "cubin";
        int count = snprintf(basename, sizeof(basename), "input-%04zu.%s",
                             index, extension);
        if (count < 0 || (size_t)count >= sizeof(basename)) {
            result = set_error(error_log, error_log_capacity,
                               "could not name private linker input");
            goto done;
        }
        result = make_child_path(input_paths[index], PATH_MAX, directory,
                                 basename, error_log, error_log_capacity);
        if (result != NVK_PTX_SUCCESS)
            goto done;
        result = write_private_file(input_paths[index], inputs[index].data,
                                    inputs[index].size, error_log,
                                    error_log_capacity);
        if (result != NVK_PTX_SUCCESS)
            goto done;
    }

    result = write_manifest(manifest_path, inputs, input_count, error_log,
                            error_log_capacity);
    if (result != NVK_PTX_SUCCESS)
        goto done;

    result = run_helper(helper, nvjitlink, target_sm, directory, output_path,
                        manifest_path, verbose, compile_options,
                        info_path, error_path,
                        info_log, info_log_capacity, error_log,
                        error_log_capacity);
    if (result != NVK_PTX_SUCCESS)
        goto done;

    if (read_cubin(output_path, target_sm, image_out, image_size_out, error_log,
                   error_log_capacity) != 0)
        result = NVK_PTX_INVALID_SOURCE;

done:
    if (directory_created) {
        if (input_paths) {
            for (size_t index = 0; index < input_count; ++index) {
                if (input_paths[index][0])
                    (void)unlink(input_paths[index]);
            }
        }
        if (manifest_path[0])
            (void)unlink(manifest_path);
        if (output_path[0])
            (void)unlink(output_path);
        if (info_path[0])
            (void)unlink(info_path);
        if (error_path[0])
            (void)unlink(error_path);
        (void)rmdir(directory);
    }
    free(input_paths);
    if (wall_time_ms_out) {
        struct timespec operation_end = {0};
        if (clock_gettime(CLOCK_MONOTONIC, &operation_end) == 0) {
            time_t elapsed_seconds = operation_end.tv_sec - operation_start.tv_sec;
            long elapsed_nanoseconds = operation_end.tv_nsec -
                                       operation_start.tv_nsec;
            if (elapsed_nanoseconds < 0) {
                --elapsed_seconds;
                elapsed_nanoseconds += 1000000000L;
            }
            double seconds = (double)elapsed_seconds;
            double nanoseconds = (double)elapsed_nanoseconds;
            *wall_time_ms_out = (float)(seconds * 1000.0 + nanoseconds / 1.0e6);
        }
    }
    return result;
}

int
nvk_ptx_compile_memory_with_options(
    const char *source, size_t source_size, uint32_t embedded_version,
    unsigned target_sm,
    const nvk_ptx_compile_options *options,
    uint8_t **image, size_t *image_size, char *error, size_t error_capacity)
{
    if (!source || !image || !image_size)
        return set_error(error, error_capacity, "invalid PTX module arguments");
    *image = NULL;
    *image_size = 0;
    if (source_size == 0 || source_size > NVK_PTX_MAX_SIZE)
        return set_invalid_source(error, error_capacity,
                                  "module is neither a supported cubin nor PTX source");

    char version_line[32];
    size_t version_size = 0;
    if (!looks_like_ptx(source, source_size)) {
        /* nvFatbin can store the .version directive in the object header. */
        unsigned int major = embedded_version >> 16;
        unsigned int minor = embedded_version & 0xffffu;
        if (!major || memchr(source, '\0', source_size))
            return set_invalid_source(error, error_capacity,
                                      "module is neither a supported cubin nor PTX source");
        int length = snprintf(version_line, sizeof(version_line), ".version %u.%u\n", major, minor);
        if (length < 0 || (size_t)length >= sizeof(version_line) ||
            (size_t)length > NVK_PTX_MAX_SIZE - source_size)
            return set_invalid_source(error, error_capacity,
                                      "PTX source with restored version exceeds the linker limit");
        version_size = (size_t)length;
    }
    size_t terminated_size = version_size + source_size + 1u;
    char *terminated_source = malloc(terminated_size);
    if (!terminated_source)
        return set_error(error, error_capacity,
                         "out of memory preparing PTX input");
    memcpy(terminated_source, version_line, version_size);
    memcpy(terminated_source + version_size, source, source_size);
    terminated_source[terminated_size - 1u] = '\0';
    const nvk_ptx_link_input input = {
        .type = NVK_PTX_LINK_INPUT_PTX,
        .data = terminated_source,
        .size = terminated_size,
        .name = "module.ptx",
    };
    bool verbose = options && options->verbose;
    char *info_log = verbose ? options->info_log : NULL;
    size_t info_log_capacity = verbose ? options->info_log_capacity : 0;
    int result = nvk_ptx_link_memory_with_options(
        &input, 1, target_sm, verbose, options, image, image_size,
        NULL, info_log, info_log_capacity, error, error_capacity);
    free(terminated_source);
    return result;
}

int
nvk_ptx_compile_file(const char *path, unsigned target_sm,
                     uint8_t **image,
                     size_t *image_size,
                     char *error,
                     size_t error_capacity)
{
    uint8_t *source = NULL;
    size_t source_size = 0;
    if (!path || !*path || !image || !image_size)
        return set_error(error, error_capacity, "invalid PTX module arguments");
    *image = NULL;
    *image_size = 0;
    int result = read_regular_file(path, NVK_PTX_MAX_SIZE, &source, &source_size,
                                   error, error_capacity);
    if (result != NVK_PTX_SUCCESS)
        return result;
    result = nvk_ptx_compile_memory_with_options((const char *)source, source_size,
        0, target_sm, NULL, image, image_size, error, error_capacity);
    free(source);
    return result;
}
