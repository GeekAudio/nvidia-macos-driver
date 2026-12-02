#include "ptx_loader.h"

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

#define NVK_PTX_MAX_SIZE (16u * 1024u * 1024u)
#define NVK_CUBIN_MAX_SIZE (256u * 1024u * 1024u)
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

static uint16_t
read_u16_le(const uint8_t *data)
{
    return (uint16_t)data[0] | ((uint16_t)data[1] << 8);
}

static uint32_t
read_u32_le(const uint8_t *data)
{
    return (uint32_t)data[0] | ((uint32_t)data[1] << 8) |
           ((uint32_t)data[2] << 16) | ((uint32_t)data[3] << 24);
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
read_cubin(const char *path, uint8_t **image_out, size_t *size_out,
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

    if (memcmp(image, "\x7f" "ELF", 4) != 0 || image[4] != 2 || image[5] != 1 ||
        image[6] != 1 || read_u16_le(image + 0x10) != 2 || read_u16_le(image + 0x12) != 190 ||
        ((read_u32_le(image + 0x30) >> 16) & 0xff) != 86) {
        free(image);
        return set_error(error, error_capacity, "nvJitLink output is not an sm_86 CUDA cubin");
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
make_private_paths(char *directory, size_t directory_capacity,
                   char *input_path, size_t input_capacity,
                   char *output_path, size_t output_capacity,
                   char *error, size_t error_capacity)
{
    const char *temporary_directory = getenv("TMPDIR");
    if (!temporary_directory || temporary_directory[0] != '/')
        temporary_directory = "/tmp";
    int count = snprintf(directory, directory_capacity, "%s/nvk-cuda-ptx.XXXXXX", temporary_directory);
    if (count < 0 || (size_t)count >= directory_capacity)
        return set_error(error, error_capacity, "temporary directory path is too long");
    if (!mkdtemp(directory))
        return set_error(error, error_capacity, "cannot create private PTX directory: %s", strerror(errno));
    (void)chmod(directory, S_IRWXU);

    count = snprintf(input_path, input_capacity, "%s/input.ptx", directory);
    if (count < 0 || (size_t)count >= input_capacity)
        return set_error(error, error_capacity, "private PTX input path is too long");
    count = snprintf(output_path, output_capacity, "%s/output.cubin", directory);
    if (count < 0 || (size_t)count >= output_capacity)
        return set_error(error, error_capacity, "private cubin output path is too long");
    return 0;
}

static int
run_helper(const char *helper, const char *nvjitlink,
           const char *input_path, const char *output_path,
           char *error, size_t error_capacity)
{
    posix_spawnattr_t attributes;
    pid_t child = -1;
    int spawn_result = posix_spawnattr_init(&attributes);
    if (spawn_result != 0)
        return set_error(error, error_capacity, "cannot prepare PTX helper: %s", strerror(spawn_result));
    short flags = POSIX_SPAWN_SETPGROUP;
    spawn_result = posix_spawnattr_setflags(&attributes, flags);
    if (spawn_result == 0)
        spawn_result = posix_spawnattr_setpgroup(&attributes, 0);
    if (spawn_result != 0) {
        posix_spawnattr_destroy(&attributes);
        return set_error(error, error_capacity, "cannot configure PTX helper: %s", strerror(spawn_result));
    }

    char *const arguments[] = {(char *)helper, (char *)nvjitlink,
                               (char *)input_path, (char *)output_path, NULL};
    spawn_result = posix_spawn(&child, helper, NULL, &attributes, arguments, environ);
    posix_spawnattr_destroy(&attributes);
    if (spawn_result != 0) {
        if (spawn_result == ENOENT || spawn_result == ENOTDIR)
            return set_compiler_missing(error, error_capacity,
                                        "PTX compiler helper is unavailable: %s", helper);
        return set_error(error, error_capacity, "cannot start PTX helper: %s", strerror(spawn_result));
    }

    const struct timespec delay = {.tv_sec = 0, .tv_nsec = 10000000};
    const time_t deadline = time(NULL) + NVK_PTX_COMPILE_TIMEOUT_SECONDS;
    int child_status = 0;
    for (;;) {
        pid_t wait_result = waitpid(child, &child_status, WNOHANG);
        if (wait_result == child)
            break;
        if (wait_result < 0 && errno != EINTR)
            return set_error(error, error_capacity, "cannot wait for PTX helper: %s", strerror(errno));
        if (time(NULL) >= deadline) {
            (void)kill(-child, SIGKILL);
            while (waitpid(child, &child_status, 0) < 0 && errno == EINTR) {}
            return set_error(error, error_capacity, "PTX compilation exceeded %d seconds",
                             NVK_PTX_COMPILE_TIMEOUT_SECONDS);
        }
        (void)nanosleep(&delay, NULL);
    }
    if (!WIFEXITED(child_status) || WEXITSTATUS(child_status) != 0) {
        if (WIFEXITED(child_status) && WEXITSTATUS(child_status) == 2)
            return set_compiler_missing(error, error_capacity,
                                        "PTX helper could not load the configured nvJitLink compiler");
        if (WIFEXITED(child_status) && WEXITSTATUS(child_status) == 1)
            return set_invalid_source(error, error_capacity, "nvJitLink rejected the PTX module");
        return set_error(error, error_capacity, "PTX helper exited unsuccessfully");
    }
    return NVK_PTX_SUCCESS;
}

int
nvk_ptx_compile_memory(const char *source,
                       size_t source_size,
                       uint8_t **image,
                       size_t *image_size,
                       char *error,
                       size_t error_capacity)
{
    char helper[PATH_MAX];
    char directory[PATH_MAX];
    char input_path[PATH_MAX];
    char output_path[PATH_MAX];
    const char *nvjitlink = NULL;
    int result = NVK_PTX_ERROR;
    bool directory_created = false;

    if (!source || !image || !image_size)
        return set_error(error, error_capacity, "invalid PTX module arguments");
    *image = NULL;
    *image_size = 0;
    if (source_size == 0 || source_size > NVK_PTX_MAX_SIZE ||
        !looks_like_ptx(source, source_size)) {
        return set_invalid_source(error, error_capacity,
                                  "module is neither a supported cubin nor PTX source");
    }
    result = resolve_helper_paths(helper, sizeof(helper), &nvjitlink, error, error_capacity);
    if (result != NVK_PTX_SUCCESS)
        goto done;
    if (make_private_paths(directory, sizeof(directory), input_path, sizeof(input_path),
                           output_path, sizeof(output_path), error, error_capacity) != 0) {
        result = NVK_PTX_ERROR;
        goto done;
    }
    directory_created = true;
    if (write_private_file(input_path, (const uint8_t *)source, source_size,
                           error, error_capacity) != 0) {
        result = NVK_PTX_ERROR;
        goto done;
    }
    result = run_helper(helper, nvjitlink, input_path, output_path, error, error_capacity);
    if (result != NVK_PTX_SUCCESS)
        goto done;
    if (read_cubin(output_path, image, image_size, error, error_capacity) != 0) {
        result = NVK_PTX_INVALID_SOURCE;
        goto done;
    }
    result = NVK_PTX_SUCCESS;

done:
    if (directory_created) {
        (void)unlink(input_path);
        (void)unlink(output_path);
        (void)rmdir(directory);
    }
    return result;
}

int
nvk_ptx_compile_file(const char *path,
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
    result = nvk_ptx_compile_memory((const char *)source, source_size,
                                    image, image_size, error, error_capacity);
    free(source);
    return result;
}
