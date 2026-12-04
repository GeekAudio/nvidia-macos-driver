#define _DARWIN_C_SOURCE 1

#include "nvrtc_compile_internal.h"
#include "nvrtc_wire.h"

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

#define NVK_NVRTC_WORKER_NAME "nvrtc_compile"
#define NVK_NVRTC_MAX_REQUEST_BYTES ((uint64_t)256u * 1024u * 1024u)
#define NVK_NVRTC_MAX_RESPONSE_BYTES ((uint64_t)768u * 1024u * 1024u)
#define NVK_NVRTC_SESSION_START_TIMEOUT_MS 30000
#define NVK_NVRTC_SESSION_STOP_TIMEOUT_MS 2000

struct nvk_nvrtc_pch_worker {
    pid_t pid;
    int socket_fd;
    bool active;
    char directory[PATH_MAX];
};

static struct nvk_nvrtc_pch_worker g_pch_worker = {
    .pid = -1,
    .socket_fd = -1,
};
static pthread_mutex_t g_pch_worker_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_pch_worker_once = PTHREAD_ONCE_INIT;
static int g_pch_worker_atfork_result;

static int g_nvrtc_transport_anchor;

static enum nvk_nvrtc_transport_status
transport_error(struct nvk_nvrtc_reply *reply, const char *format, ...)
{
    va_list args;
    va_list copy;
    char *message;
    int length;

    if (!reply || !format)
        return NVK_NVRTC_TRANSPORT_ERROR;
    reply->status = NVRTC_ERROR_INTERNAL_ERROR;
    va_start(args, format);
    va_copy(copy, args);
    length = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (length < 0 || (size_t)length >= NVK_NVRTC_MAX_LOG_BYTES) {
        va_end(args);
        return NVK_NVRTC_TRANSPORT_ERROR;
    }
    message = malloc((size_t)length + 1);
    if (!message) {
        va_end(args);
        return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
    }
    (void)vsnprintf(message, (size_t)length + 1, format, args);
    va_end(args);

    free(reply->log);
    reply->log = message;
    reply->log_size = (size_t)length + 1;
    reply->log_data_size = (size_t)length + 1;
    reply->log_status = NVRTC_SUCCESS;
    reply->log_get_status = NVRTC_SUCCESS;
    return NVK_NVRTC_TRANSPORT_ERROR;
}

static enum nvk_nvrtc_transport_status
transport_oom(struct nvk_nvrtc_reply *reply)
{
    if (reply) {
        (void)transport_error(reply, "out of memory in NVRTC transport");
        reply->status = NVRTC_ERROR_OUT_OF_MEMORY;
    }
    return NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY;
}

static bool
add_u64(uint64_t *value, uint64_t addition)
{
    if (!value || addition > UINT64_MAX - *value)
        return false;
    *value += addition;
    return true;
}

static bool
valid_result(int32_t value)
{
    return value >= (int32_t)NVRTC_SUCCESS &&
           value <= (int32_t)NVRTC_ERROR_CANCELLED;
}

static enum nvk_nvrtc_transport_status
validate_request(const struct nvk_nvrtc_compile_request *request,
                 uint64_t *request_size,
                 struct nvk_nvrtc_reply *reply)
{
    uint64_t total = NVK_NVRTC_WIRE_REQUEST_HEADER_SIZE +
                     NVK_NVRTC_WIRE_COMPILE_REQUEST_FIXED_SIZE;
    uint64_t header_bytes = 0;
    uint64_t option_bytes = 0;

    if (!request || !request_size ||
        request->source_size > NVK_NVRTC_MAX_SOURCE_BYTES ||
        (request->source_size && !request->source) ||
        request->header_count > NVK_NVRTC_MAX_HEADER_COUNT ||
        (request->header_count && !request->headers) ||
        request->option_count > NVK_NVRTC_MAX_OPTIONS ||
        (request->option_count && (!request->options || !request->option_sizes)) ||
        request->name_expression_count > NVK_NVRTC_MAX_NAME_EXPRESSIONS ||
        (request->name_expression_count &&
         (!request->name_expressions || !request->name_expression_sizes)) ||
        (request->program_name_is_null &&
         (request->program_name || request->program_name_size != 0)) ||
        (!request->program_name_is_null && request->program_name_size &&
         !request->program_name) ||
        request->program_name_size > NVK_NVRTC_MAX_PROGRAM_NAME_BYTES)
        return transport_error(reply, "invalid NVRTC request");
    if ((size_t)(uint64_t)request->pch_heap_size != request->pch_heap_size)
        return transport_error(reply, "NVRTC PCH heap size exceeds wire range");

    if (!add_u64(&total, (uint64_t)request->source_size) ||
        !add_u64(&total, (uint64_t)request->program_name_size))
        return transport_error(reply, "NVRTC request size overflow");

    for (size_t i = 0; i < request->header_count; i++) {
        const struct nvk_nvrtc_header_input *header = &request->headers[i];
        if (!header->name ||
            header->name_size > NVK_NVRTC_MAX_HEADER_NAME_BYTES ||
            (header->source_size && !header->source) ||
            header->source_size > NVK_NVRTC_MAX_HEADER_BYTES ||
            header->source_size > NVK_NVRTC_MAX_HEADER_BYTES - header_bytes)
            return transport_error(reply, "invalid NVRTC header %zu", i);
        header_bytes += (uint64_t)header->source_size;
        if (!add_u64(&total, 12u) ||
            !add_u64(&total, (uint64_t)header->name_size) ||
            !add_u64(&total, (uint64_t)header->source_size))
            return transport_error(reply, "NVRTC request size overflow");
    }

    for (size_t i = 0; i < request->option_count; i++) {
        size_t size = request->option_sizes[i];
        if (!request->options[i] || size > NVK_NVRTC_MAX_OPTION_BYTES ||
            size > NVK_NVRTC_MAX_TOTAL_OPTION_BYTES - option_bytes)
            return transport_error(reply, "invalid NVRTC option %zu", i);
        option_bytes += (uint64_t)size;
        if (!add_u64(&total, 4u) || !add_u64(&total, (uint64_t)size))
            return transport_error(reply, "NVRTC request size overflow");
    }

    for (size_t i = 0; i < request->name_expression_count; i++) {
        size_t size = request->name_expression_sizes[i];
        if (!request->name_expressions[i] ||
            size > NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES)
            return transport_error(reply, "invalid NVRTC name expression %zu", i);
        if (!add_u64(&total, 4u) || !add_u64(&total, (uint64_t)size))
            return transport_error(reply, "NVRTC request size overflow");
    }

    if (total > NVK_NVRTC_MAX_REQUEST_BYTES || total > (uint64_t)INT64_MAX)
        return transport_error(reply, "NVRTC request exceeds size limit");
    *request_size = total;
    return NVK_NVRTC_TRANSPORT_SUCCESS;
}

static bool
write_request_file(FILE *file,
                   enum nvk_nvrtc_operation operation,
                   uint64_t request_size,
                   const struct nvk_nvrtc_compile_request *request)
{
    if (!nvk_nvrtc_wire_write_bytes(file, NVK_NVRTC_WIRE_REQUEST_MAGIC,
                                    NVK_NVRTC_WIRE_MAGIC_SIZE) ||
        !nvk_nvrtc_wire_write_u32(file, NVK_NVRTC_WIRE_VERSION) ||
        !nvk_nvrtc_wire_write_u32(file, (uint32_t)operation) ||
        !nvk_nvrtc_wire_write_u64(file, request_size))
        return false;
    if (operation == NVK_NVRTC_OPERATION_QUERY_VERSION ||
        operation == NVK_NVRTC_OPERATION_QUERY_SUPPORTED_ARCHS ||
        operation == NVK_NVRTC_OPERATION_QUERY_PCH_HEAP_SIZE)
        return fflush(file) == 0;
    if (operation == NVK_NVRTC_OPERATION_SET_PCH_HEAP_SIZE)
        return request &&
               nvk_nvrtc_wire_write_u64(file,
                                        (uint64_t)request->pch_heap_size) &&
               fflush(file) == 0;
    if (!request ||
        !nvk_nvrtc_wire_write_u32(file, (uint32_t)request->header_count) ||
        !nvk_nvrtc_wire_write_u32(file, (uint32_t)request->option_count) ||
        !nvk_nvrtc_wire_write_u32(file,
                                  (uint32_t)request->name_expression_count) ||
        !nvk_nvrtc_wire_write_u32(file,
                                  request->program_name_is_null ? 1u : 0u) ||
        !nvk_nvrtc_wire_write_u64(file, (uint64_t)request->source_size) ||
        !nvk_nvrtc_wire_write_u32(file,
                                  (uint32_t)request->program_name_size) ||
        !nvk_nvrtc_wire_write_u32(
            file, request->flow_callback_enabled ? 1u : 0u) ||
        !nvk_nvrtc_wire_write_u64(file, (uint64_t)request->pch_heap_size) ||
        !nvk_nvrtc_wire_write_bytes(file, request->source,
                                    request->source_size) ||
        !nvk_nvrtc_wire_write_bytes(file, request->program_name,
                                    request->program_name_size))
        return false;

    for (size_t i = 0; i < request->header_count; i++) {
        const struct nvk_nvrtc_header_input *header = &request->headers[i];
        if (!nvk_nvrtc_wire_write_u32(file, (uint32_t)header->name_size) ||
            !nvk_nvrtc_wire_write_u64(file, (uint64_t)header->source_size) ||
            !nvk_nvrtc_wire_write_bytes(file, header->name, header->name_size) ||
            !nvk_nvrtc_wire_write_bytes(file, header->source,
                                        header->source_size))
            return false;
    }
    for (size_t i = 0; i < request->option_count; i++) {
        if (!nvk_nvrtc_wire_write_u32(file,
                                      (uint32_t)request->option_sizes[i]) ||
            !nvk_nvrtc_wire_write_bytes(file, request->options[i],
                                        request->option_sizes[i]))
            return false;
    }
    for (size_t i = 0; i < request->name_expression_count; i++) {
        if (!nvk_nvrtc_wire_write_u32(
                file, (uint32_t)request->name_expression_sizes[i]) ||
            !nvk_nvrtc_wire_write_bytes(
                file, request->name_expressions[i],
                request->name_expression_sizes[i]))
            return false;
    }
    return fflush(file) == 0;
}

static void
free_child_environment(char **child_environment, size_t count)
{
    if (!child_environment)
        return;
    for (size_t i = 0; i < count; i++)
        free(child_environment[i]);
    free(child_environment);
}

static char **
make_child_environment(const char *private_tmp, size_t *out_count)
{
    size_t count = 0;
    size_t output_count = 0;
    bool replaced_tmpdir = false;
    char **environment;
    char **copy;
    size_t tmpdir_size = strlen(private_tmp) + sizeof("TMPDIR=");

    if (!out_count)
        return NULL;
    while (environ[count]) {
        if (strncmp(environ[count], "TMPDIR=", 7) == 0)
            replaced_tmpdir = true;
        count++;
    }
    output_count = count + (replaced_tmpdir ? 0u : 1u);
    if (output_count > SIZE_MAX / sizeof(*copy) - 1u)
        return NULL;
    copy = calloc(output_count + 1u, sizeof(*copy));
    if (!copy)
        return NULL;
    for (size_t i = 0; i < count; i++) {
        const char *value = environ[i];
        if (strncmp(value, "TMPDIR=", 7) == 0) {
            copy[i] = malloc(tmpdir_size);
            if (!copy[i]) {
                free_child_environment(copy, output_count + 1u);
                return NULL;
            }
            (void)snprintf(copy[i], tmpdir_size, "TMPDIR=%s", private_tmp);
        } else {
            copy[i] = strdup(value);
            if (!copy[i]) {
                free_child_environment(copy, output_count + 1u);
                return NULL;
            }
        }
    }
    if (!replaced_tmpdir) {
        copy[count] = malloc(tmpdir_size);
        if (!copy[count]) {
            free_child_environment(copy, output_count + 1u);
            return NULL;
        }
        (void)snprintf(copy[count], tmpdir_size, "TMPDIR=%s", private_tmp);
    }
    environment = copy;
    *out_count = output_count;
    return environment;
}

static bool
worker_path(char *path, size_t path_capacity)
{
    Dl_info info;
    char resolved[PATH_MAX];
    char *slash;
    size_t directory_size;

    if (!path || path_capacity == 0 || !dladdr(&g_nvrtc_transport_anchor, &info) ||
        !info.dli_fname || !realpath(info.dli_fname, resolved))
        return false;
    slash = strrchr(resolved, '/');
    if (!slash)
        return false;
    directory_size = (size_t)(slash - resolved);
    if (directory_size + 1u + sizeof(NVK_NVRTC_WORKER_NAME) > path_capacity)
        return false;
    memcpy(path, resolved, directory_size);
    path[directory_size] = '/';
    memcpy(path + directory_size + 1u, NVK_NVRTC_WORKER_NAME,
           sizeof(NVK_NVRTC_WORKER_NAME));
    return access(path, X_OK) == 0;
}

static bool
make_private_directory(char *path, size_t path_capacity)
{
    const char *base = getenv("TMPDIR");
    char resolved_base[PATH_MAX];
    struct stat st;
    int length;

    if (!base || base[0] != '/' || stat(base, &st) != 0 || !S_ISDIR(st.st_mode))
        base = "/tmp";
    if (!realpath(base, resolved_base)) {
        base = "/tmp";
        if (!realpath(base, resolved_base))
            return false;
    }
    length = snprintf(path, path_capacity, "%s/nvk-nvrtc-XXXXXX",
                      resolved_base);
    if (length < 0 || (size_t)length >= path_capacity)
        return false;
    return mkdtemp(path) != NULL;
}

static size_t
read_worker_diagnostic(const char *path, char *buffer, size_t capacity)
{
    int descriptor;
    struct stat info;
    ssize_t count;

    if (!path || !buffer || capacity < 2)
        return 0;
    buffer[0] = '\0';
    descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0)
        return 0;
    if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid()) {
        close(descriptor);
        return 0;
    }
    do {
        count = read(descriptor, buffer, capacity - 1u);
    } while (count < 0 && errno == EINTR);
    close(descriptor);
    if (count <= 0)
        return 0;
    for (ssize_t i = 0; i < count; i++) {
        unsigned char character = (unsigned char)buffer[i];
        if (character == '\0')
            buffer[i] = ' ';
        else if (character < 0x20 && character != '\n' && character != '\t')
            buffer[i] = ' ';
    }
    buffer[count] = '\0';
    while (count > 0 && (buffer[count - 1] == '\n' ||
                          buffer[count - 1] == '\r'))
        buffer[--count] = '\0';
    return (size_t)count;
}

static void
remove_tree_at(int parent_fd, const char *name)
{
    int directory_fd;
    DIR *directory;
    struct dirent *entry;

    directory_fd = openat(parent_fd, name,
                          O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (directory_fd < 0) {
        (void)unlinkat(parent_fd, name, 0);
        return;
    }
    directory = fdopendir(directory_fd);
    if (!directory) {
        close(directory_fd);
        (void)unlinkat(parent_fd, name, AT_REMOVEDIR);
        return;
    }
    while ((entry = readdir(directory)) != NULL) {
        struct stat st;
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
            continue;
        if (fstatat(dirfd(directory), entry->d_name, &st,
                    AT_SYMLINK_NOFOLLOW) != 0)
            continue;
        if (S_ISDIR(st.st_mode))
            remove_tree_at(dirfd(directory), entry->d_name);
        else
            (void)unlinkat(dirfd(directory), entry->d_name, 0);
    }
    closedir(directory);
    (void)unlinkat(parent_fd, name, AT_REMOVEDIR);
}

static void
remove_private_directory(const char *path)
{
    char parent_path[PATH_MAX];
    char *slash;
    const char *base;
    int parent_fd;

    if (!path || strlen(path) >= sizeof(parent_path))
        return;
    memcpy(parent_path, path, strlen(path) + 1u);
    slash = strrchr(parent_path, '/');
    if (!slash || slash == parent_path)
        return;
    base = slash + 1;
    *slash = '\0';
    parent_fd = open(parent_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (parent_fd < 0)
        return;
    remove_tree_at(parent_fd, base);
    close(parent_fd);
}

static bool
fd_read_full(int descriptor, void *buffer, size_t size)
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

static bool
fd_write_full(int descriptor, const void *buffer, size_t size)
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

static void
control_encode_u32(unsigned char output[4], uint32_t value)
{
    output[0] = (unsigned char)value;
    output[1] = (unsigned char)(value >> 8);
    output[2] = (unsigned char)(value >> 16);
    output[3] = (unsigned char)(value >> 24);
}

static uint32_t
control_decode_u32(const unsigned char input[4])
{
    return (uint32_t)input[0] | ((uint32_t)input[1] << 8) |
           ((uint32_t)input[2] << 16) | ((uint32_t)input[3] << 24);
}

static bool
send_control_request(int descriptor, uint32_t command)
{
    unsigned char message[NVK_NVRTC_CONTROL_MESSAGE_SIZE];
    memcpy(message, NVK_NVRTC_CONTROL_REQUEST_MAGIC, 8u);
    control_encode_u32(message + 8u, NVK_NVRTC_CONTROL_VERSION);
    control_encode_u32(message + 12u, command);
    return fd_write_full(descriptor, message, sizeof(message));
}

static bool
receive_control_response(int descriptor, int timeout_ms, uint32_t *status)
{
    struct pollfd poll_descriptor = {
        .fd = descriptor,
        .events = POLLIN,
        .revents = 0,
    };
    int poll_status;
    do {
        poll_status = poll(&poll_descriptor, 1, timeout_ms);
    } while (poll_status < 0 && errno == EINTR);
    if (poll_status <= 0 || !(poll_descriptor.revents & POLLIN))
        return false;

    unsigned char message[NVK_NVRTC_CONTROL_MESSAGE_SIZE];
    if (!fd_read_full(descriptor, message, sizeof(message)) ||
        memcmp(message, NVK_NVRTC_CONTROL_RESPONSE_MAGIC, 8u) != 0 ||
        control_decode_u32(message + 8u) != NVK_NVRTC_CONTROL_VERSION)
        return false;
    *status = control_decode_u32(message + 12u);
    return true;
}

static void
reap_pch_worker(pid_t child, int timeout_ms)
{
    if (child <= 0)
        return;
    int wait_status = 0;
    int elapsed = 0;
    const struct timespec pause = {.tv_sec = 0, .tv_nsec = 10000000};
    while (elapsed < timeout_ms) {
        pid_t waited = waitpid(child, &wait_status, WNOHANG);
        if (waited == child || (waited < 0 && errno == ECHILD))
            return;
        if (waited < 0 && errno != EINTR)
            break;
        (void)nanosleep(&pause, NULL);
        elapsed += 10;
    }
    (void)kill(-child, SIGKILL);
    while (waitpid(child, &wait_status, 0) < 0 && errno == EINTR) {
    }
}

static void
terminate_pch_worker(bool graceful)
{
    if (g_pch_worker.socket_fd >= 0 && graceful) {
        uint32_t status = UINT32_MAX;
        if (send_control_request(g_pch_worker.socket_fd,
                                 NVK_NVRTC_CONTROL_STOP))
            (void)receive_control_response(
                g_pch_worker.socket_fd, NVK_NVRTC_SESSION_STOP_TIMEOUT_MS,
                &status);
    }
    if (g_pch_worker.socket_fd >= 0) {
        close(g_pch_worker.socket_fd);
        g_pch_worker.socket_fd = -1;
    }
    reap_pch_worker(g_pch_worker.pid,
                    graceful ? NVK_NVRTC_SESSION_STOP_TIMEOUT_MS : 100);
    g_pch_worker.pid = -1;
    g_pch_worker.active = false;
    remove_private_directory(g_pch_worker.directory);
    g_pch_worker.directory[0] = '\0';
}

static void
pch_worker_atfork_prepare(void)
{
    (void)pthread_mutex_lock(&g_pch_worker_mutex);
}

static void
pch_worker_atfork_parent(void)
{
    (void)pthread_mutex_unlock(&g_pch_worker_mutex);
}

static void
pch_worker_atfork_child(void)
{
    if (g_pch_worker.socket_fd >= 0)
        close(g_pch_worker.socket_fd);
    g_pch_worker.pid = -1;
    g_pch_worker.socket_fd = -1;
    g_pch_worker.active = false;
    g_pch_worker.directory[0] = '\0';
    (void)pthread_mutex_unlock(&g_pch_worker_mutex);
}

static void
pch_worker_exit_cleanup(void)
{
    (void)pthread_mutex_lock(&g_pch_worker_mutex);
    terminate_pch_worker(true);
    (void)pthread_mutex_unlock(&g_pch_worker_mutex);
}

static void
register_pch_worker_handlers(void)
{
    g_pch_worker_atfork_result = pthread_atfork(
        pch_worker_atfork_prepare, pch_worker_atfork_parent,
        pch_worker_atfork_child);
    if (g_pch_worker_atfork_result == 0 &&
        atexit(pch_worker_exit_cleanup) != 0)
        g_pch_worker_atfork_result = ENOMEM;
}

static bool
ensure_pch_worker_handlers(struct nvk_nvrtc_reply *reply)
{
    int error = pthread_once(&g_pch_worker_once,
                             register_pch_worker_handlers);
    if (error != 0 || g_pch_worker_atfork_result != 0) {
        (void)transport_error(reply,
                              "cannot register NVRTC worker lifecycle handlers");
        return false;
    }
    return true;
}

static bool
start_pch_worker(const char *worker, struct nvk_nvrtc_reply *reply)
{
    char request_path[PATH_MAX] = {0};
    char response_path[PATH_MAX] = {0};
    char diagnostic_path[PATH_MAX] = {0};
    int sockets[2] = {-1, -1};
    int parent_socket = -1;
    int child_socket = -1;
    int error = 0;
    int descriptor_flag = 1;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    bool actions_initialized = false;
    bool attributes_initialized = false;
    bool spawned = false;
    char **child_environment = NULL;
    size_t environment_count = 0;
    pid_t child = -1;

    if (!make_private_directory(g_pch_worker.directory,
                                sizeof(g_pch_worker.directory))) {
        (void)transport_error(reply,
                              "unable to create private NVRTC worker directory");
        return false;
    }
    int request_length = snprintf(request_path, sizeof(request_path),
                                  "%s/request.bin", g_pch_worker.directory);
    int response_length = snprintf(response_path, sizeof(response_path),
                                   "%s/response.bin", g_pch_worker.directory);
    int diagnostic_length = snprintf(diagnostic_path, sizeof(diagnostic_path),
                                    "%s/worker.stderr", g_pch_worker.directory);
    if (request_length < 0 || (size_t)request_length >= sizeof(request_path) ||
        response_length < 0 || (size_t)response_length >= sizeof(response_path) ||
        diagnostic_length < 0 ||
        (size_t)diagnostic_length >= sizeof(diagnostic_path)) {
        (void)transport_error(reply, "NVRTC worker path is too long");
        goto failed;
    }
    int diagnostic_fd = open(diagnostic_path,
                             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW |
                                 O_CLOEXEC,
                             S_IRUSR | S_IWUSR);
    if (diagnostic_fd < 0) {
        (void)transport_error(reply,
                              "unable to create NVRTC worker diagnostics: %s",
                              strerror(errno));
        goto failed;
    }
    close(diagnostic_fd);

    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
        (void)transport_error(reply, "cannot create NVRTC worker socket: %s",
                              strerror(errno));
        goto failed;
    }
    parent_socket = fcntl(sockets[0], F_DUPFD_CLOEXEC, 10);
    child_socket = fcntl(sockets[1], F_DUPFD_CLOEXEC, 10);
    if (parent_socket < 0 || child_socket < 0) {
        (void)transport_error(reply,
                              "cannot reserve NVRTC worker socket descriptors: %s",
                              strerror(errno));
        goto failed;
    }
    close(sockets[0]);
    close(sockets[1]);
    sockets[0] = sockets[1] = -1;
    if (setsockopt(parent_socket, SOL_SOCKET, SO_NOSIGPIPE,
                   &descriptor_flag, sizeof(descriptor_flag)) != 0) {
        (void)transport_error(reply,
                              "cannot protect NVRTC worker socket: %s",
                              strerror(errno));
        goto failed;
    }

    child_environment = make_child_environment(g_pch_worker.directory,
                                                &environment_count);
    if (!child_environment) {
        (void)transport_oom(reply);
        goto failed;
    }
    error = posix_spawn_file_actions_init(&actions);
    if (error != 0)
        goto spawn_failed;
    actions_initialized = true;
    error = posix_spawn_file_actions_adddup2(&actions, child_socket,
                                              STDIN_FILENO);
    if (error == 0)
        error = posix_spawn_file_actions_adddup2(&actions, child_socket, 3);
    if (error == 0)
        error = posix_spawn_file_actions_addclose(&actions, parent_socket);
    if (error == 0)
        error = posix_spawn_file_actions_addclose(&actions, child_socket);
    if (error == 0)
        error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
                                                 "/dev/null", O_WRONLY, 0);
    if (error == 0)
        error = posix_spawn_file_actions_addopen(
            &actions, STDERR_FILENO, diagnostic_path,
            O_WRONLY | O_TRUNC | O_NOFOLLOW, S_IRUSR | S_IWUSR);
    if (error != 0)
        goto spawn_failed;
    error = posix_spawnattr_init(&attributes);
    if (error != 0)
        goto spawn_failed;
    attributes_initialized = true;
    error = posix_spawnattr_setpgroup(&attributes, 0);
    if (error == 0)
        error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (error != 0)
        goto spawn_failed;
    char *const arguments[] = {(char *)worker, "--server", NULL};
    error = posix_spawn(&child, worker, &actions, &attributes,
                        arguments, child_environment);
    if (error != 0)
        goto spawn_failed;
    spawned = true;
    g_pch_worker.pid = child;
    g_pch_worker.socket_fd = parent_socket;
    g_pch_worker.active = true;
    parent_socket = -1;
    close(child_socket);
    child_socket = -1;
    if (actions_initialized)
        (void)posix_spawn_file_actions_destroy(&actions);
    actions_initialized = false;
    if (attributes_initialized)
        (void)posix_spawnattr_destroy(&attributes);
    attributes_initialized = false;
    free_child_environment(child_environment, environment_count);
    child_environment = NULL;

    uint32_t status = UINT32_MAX;
    if (!receive_control_response(g_pch_worker.socket_fd,
                                  NVK_NVRTC_SESSION_START_TIMEOUT_MS,
                                  &status) ||
        status != NVK_NVRTC_TRANSPORT_SUCCESS) {
        char diagnostic[2048];
        size_t diagnostic_size = read_worker_diagnostic(
            diagnostic_path, diagnostic, sizeof(diagnostic));
        if (diagnostic_size)
            (void)transport_error(reply,
                                  "NVRTC worker failed to initialize: %.*s",
                                  (int)diagnostic_size, diagnostic);
        else
            (void)transport_error(reply,
                                  "NVRTC worker failed to initialize");
        terminate_pch_worker(false);
        return false;
    }
    (void)unlink(diagnostic_path);
    return true;

spawn_failed:
    (void)transport_error(reply, "unable to start NVRTC worker: %s",
                          strerror(error));
failed:
    if (attributes_initialized)
        (void)posix_spawnattr_destroy(&attributes);
    if (actions_initialized)
        (void)posix_spawn_file_actions_destroy(&actions);
    if (child_environment)
        free_child_environment(child_environment, environment_count);
    if (parent_socket >= 0)
        close(parent_socket);
    if (child_socket >= 0)
        close(child_socket);
    if (sockets[0] >= 0)
        close(sockets[0]);
    if (sockets[1] >= 0)
        close(sockets[1]);
    if (spawned) {
        g_pch_worker.pid = child;
        g_pch_worker.socket_fd = -1;
        terminate_pch_worker(false);
    } else {
        remove_private_directory(g_pch_worker.directory);
        g_pch_worker.directory[0] = '\0';
    }
    return false;
}

static enum nvk_nvrtc_transport_status
spawn_worker(const char *worker,
             const char *private_directory,
             const char *request_path,
             const char *response_path,
             const char *diagnostic_path,
             struct nvk_nvrtc_reply *reply)
{
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    char **child_environment = NULL;
    size_t environment_count = 0;
    char *const arguments[] = {
        (char *)worker,
        (char *)request_path,
        (char *)response_path,
        NULL
    };
    char diagnostic[2048];
    size_t diagnostic_size;
    pid_t child = -1;
    int error;
    bool actions_initialized = false;
    bool attributes_initialized = false;
    enum nvk_nvrtc_transport_status result = NVK_NVRTC_TRANSPORT_ERROR;

    child_environment = make_child_environment(private_directory,
                                                &environment_count);
    if (!child_environment)
        return transport_oom(reply);
    error = posix_spawn_file_actions_init(&actions);
    if (error != 0)
        goto done;
    actions_initialized = true;
    error = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null",
                                             O_RDONLY, 0);
    if (error == 0)
        error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
                                                 "/dev/null", O_WRONLY, 0);
    if (error == 0)
        error = posix_spawn_file_actions_addopen(
            &actions, STDERR_FILENO, diagnostic_path,
            O_WRONLY | O_TRUNC | O_NOFOLLOW, S_IRUSR | S_IWUSR);
    if (error != 0)
        goto done;
    error = posix_spawnattr_init(&attributes);
    if (error != 0)
        goto done;
    attributes_initialized = true;
    error = posix_spawnattr_setpgroup(&attributes, 0);
    if (error == 0)
        error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (error != 0)
        goto done;
    error = posix_spawn(&child, worker, &actions, &attributes, arguments,
                        child_environment);
    if (error != 0) {
        (void)transport_error(reply, "unable to start NVRTC worker: %s",
                              strerror(error));
        goto done;
    }

    {
        struct timespec start;
        struct timespec now;
        int wait_status = 0;
        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
            (void)kill(-child, SIGKILL);
            (void)waitpid(child, NULL, 0);
            (void)transport_error(reply, "unable to read monotonic clock");
            goto done;
        }
        for (;;) {
            pid_t waited = waitpid(child, &wait_status, WNOHANG);
            if (waited == child) {
                diagnostic_size = read_worker_diagnostic(
                    diagnostic_path, diagnostic, sizeof(diagnostic));
                if (WIFSIGNALED(wait_status)) {
                    if (diagnostic_size)
                        (void)transport_error(
                            reply, "NVRTC worker terminated by signal %d: %.*s",
                            WTERMSIG(wait_status), (int)diagnostic_size,
                            diagnostic);
                    else
                        (void)transport_error(
                            reply, "NVRTC worker terminated by signal %d",
                            WTERMSIG(wait_status));
                    goto done;
                }
                if (!WIFEXITED(wait_status)) {
                    (void)transport_error(reply,
                                          "NVRTC worker ended without an exit status");
                    goto done;
                }
                if (WEXITSTATUS(wait_status) == 2) {
                    if (diagnostic_size)
                        (void)transport_error(
                            reply, "NVRTC worker rejected the wire request (exit 2): %.*s",
                            (int)diagnostic_size, diagnostic);
                    else
                        (void)transport_error(
                            reply, "NVRTC worker rejected the wire request (exit 2)");
                    goto done;
                }
                if (WEXITSTATUS(wait_status) == 3) {
                    if (diagnostic_size)
                        (void)transport_error(
                            reply,
                            "NVRTC runtime dependency error (worker exit 3): %.*s; "
                            "verify the CUDA NVRTC cache with cache-nvrtc --verify",
                            (int)diagnostic_size, diagnostic);
                    else
                        (void)transport_error(
                            reply,
                            "NVRTC runtime dependencies are unavailable (worker exit 3); "
                            "verify the CUDA NVRTC cache with cache-nvrtc --verify");
                    goto done;
                }
                if (WEXITSTATUS(wait_status) != 0) {
                    if (diagnostic_size)
                        (void)transport_error(reply,
                                              "NVRTC worker failed (exit %d): %.*s",
                                              WEXITSTATUS(wait_status),
                                              (int)diagnostic_size, diagnostic);
                    else
                        (void)transport_error(reply,
                                              "NVRTC worker failed (exit %d)",
                                              WEXITSTATUS(wait_status));
                    goto done;
                }
                result = NVK_NVRTC_TRANSPORT_SUCCESS;
                break;
            }
            if (waited < 0 && errno != EINTR) {
                (void)transport_error(reply, "unable to wait for NVRTC worker: %s",
                                      strerror(errno));
                goto done;
            }
            if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
                (void)kill(-child, SIGKILL);
                (void)waitpid(child, NULL, 0);
                (void)transport_error(reply, "unable to read monotonic clock");
                goto done;
            }
            if (now.tv_sec - start.tv_sec >= NVK_NVRTC_WORKER_TIMEOUT_SECONDS) {
                (void)kill(-child, SIGKILL);
                (void)waitpid(child, NULL, 0);
                (void)transport_error(reply, "NVRTC worker timed out");
                result = NVK_NVRTC_TRANSPORT_TIMEOUT;
                goto done;
            }
            {
                const struct timespec pause = {0, 50000000L};
                (void)nanosleep(&pause, NULL);
            }
        }
    }

done:
    if (attributes_initialized)
        (void)posix_spawnattr_destroy(&attributes);
    if (actions_initialized)
        (void)posix_spawn_file_actions_destroy(&actions);
    free_child_environment(child_environment, environment_count);
    return result;
}

static bool
option_requests_pch(const char *option, size_t size)
{
    static const char *const switches[] = {
        "--pch", "-pch", "--create-pch", "-create-pch",
        "--use-pch", "-use-pch",
    };
    for (size_t index = 0; index < sizeof(switches) / sizeof(switches[0]);
         ++index) {
        size_t switch_size = strlen(switches[index]);
        if (size == switch_size &&
            memcmp(option, switches[index], switch_size) == 0)
            return true;
        if (size > switch_size && option[switch_size] == '=' &&
            memcmp(option, switches[index], switch_size) == 0)
            return true;
    }
    return false;
}

static bool
compile_requests_pch_session(const struct nvk_nvrtc_compile_request *request)
{
    if (!request)
        return false;
    if (request->flow_callback_enabled)
        return true;
    for (size_t index = 0; index < request->option_count; ++index) {
        if (option_requests_pch(request->options[index],
                                request->option_sizes[index]))
            return true;
    }
    return false;
}

static bool
run_pch_worker_request(struct nvk_nvrtc_reply *reply,
                       int (*flow_callback)(void *, void *),
                       void *flow_payload)
{
    uint32_t status = UINT32_MAX;
    bool received_final_status = false;
    bool cancelled = false;
    if (send_control_request(g_pch_worker.socket_fd,
                             NVK_NVRTC_CONTROL_REQUEST)) {
        for (;;) {
            if (!receive_control_response(
                    g_pch_worker.socket_fd,
                    NVK_NVRTC_WORKER_TIMEOUT_SECONDS * 1000, &status))
                break;
            if (status != NVK_NVRTC_CONTROL_FLOW_CALLBACK) {
                received_final_status = true;
                break;
            }
            if (!flow_callback)
                break;
            if (!cancelled && flow_callback(flow_payload, NULL) == 1)
                cancelled = true;
            uint32_t decision = cancelled
                ? NVK_NVRTC_CONTROL_FLOW_CANCEL
                : NVK_NVRTC_CONTROL_FLOW_CONTINUE;
            if (!send_control_request(g_pch_worker.socket_fd, decision))
                break;
        }
    }
    if (!received_final_status) {
        status = UINT32_MAX;
        char diagnostic_path[PATH_MAX];
        char diagnostic[2048];
        int length = snprintf(diagnostic_path, sizeof(diagnostic_path),
                              "%s/worker.stderr", g_pch_worker.directory);
        size_t diagnostic_size = length >= 0 &&
                                 (size_t)length < sizeof(diagnostic_path)
            ? read_worker_diagnostic(diagnostic_path, diagnostic,
                                     sizeof(diagnostic))
            : 0;
        if (diagnostic_size)
            (void)transport_error(reply, "NVRTC worker session failed: %.*s",
                                  (int)diagnostic_size, diagnostic);
        else
            (void)transport_error(reply, "NVRTC worker session failed");
        terminate_pch_worker(false);
        return false;
    }
    if (status != NVK_NVRTC_TRANSPORT_SUCCESS) {
        char diagnostic_path[PATH_MAX];
        char diagnostic[2048];
        int length = snprintf(diagnostic_path, sizeof(diagnostic_path),
                              "%s/worker.stderr", g_pch_worker.directory);
        size_t diagnostic_size = length >= 0 &&
                                 (size_t)length < sizeof(diagnostic_path)
            ? read_worker_diagnostic(diagnostic_path, diagnostic,
                                     sizeof(diagnostic))
            : 0;
        if (diagnostic_size)
            (void)transport_error(reply,
                                  "NVRTC worker rejected the request: %.*s",
                                  (int)diagnostic_size, diagnostic);
        else
            (void)transport_error(reply,
                                  "NVRTC worker rejected the request (%u)",
                                  status);
        terminate_pch_worker(false);
        return false;
    }
    return true;
}

static bool
read_buffer(FILE *file, uint64_t wire_size, size_t limit, char **output)
{
    char *buffer;
    if (!file || !output || wire_size > (uint64_t)limit ||
        wire_size > (uint64_t)SIZE_MAX)
        return false;
    *output = NULL;
    if (wire_size == 0)
        return true;
    buffer = malloc((size_t)wire_size);
    if (!buffer)
        return false;
    if (!nvk_nvrtc_wire_read_bytes(file, buffer, (size_t)wire_size)) {
        free(buffer);
        return false;
    }
    *output = buffer;
    return true;
}

static bool
read_artifact_status(FILE *file, nvrtcResult *size_status,
                     nvrtcResult *get_status)
{
    int32_t size_value;
    int32_t get_value;
    if (!nvk_nvrtc_wire_read_i32(file, &size_value) ||
        !nvk_nvrtc_wire_read_i32(file, &get_value) ||
        (size_value != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
         !valid_result(size_value)) ||
        (get_value != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
         !valid_result(get_value)))
        return false;
    *size_status = (nvrtcResult)size_value;
    *get_status = (nvrtcResult)get_value;
    return true;
}

static bool
parse_response(FILE *file,
               uint64_t actual_size,
               enum nvk_nvrtc_operation operation,
               size_t expected_expression_count,
               struct nvk_nvrtc_reply *reply)
{
    char magic[NVK_NVRTC_WIRE_MAGIC_SIZE];
    uint32_t version;
    uint32_t wire_operation;
    int32_t top_status;
    uint64_t declared_size;
    off_t position;

    if (!file || !reply ||
        !nvk_nvrtc_wire_read_bytes(file, magic, sizeof(magic)) ||
        memcmp(magic, NVK_NVRTC_WIRE_RESPONSE_MAGIC, sizeof(magic)) != 0 ||
        !nvk_nvrtc_wire_read_u32(file, &version) ||
        version != NVK_NVRTC_WIRE_VERSION ||
        !nvk_nvrtc_wire_read_u32(file, &wire_operation) ||
        wire_operation != (uint32_t)operation ||
        !nvk_nvrtc_wire_read_i32(file, &top_status) ||
        !valid_result(top_status) ||
        !nvk_nvrtc_wire_read_u64(file, &declared_size) ||
        declared_size != actual_size ||
        actual_size < NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE)
        return false;
    reply->status = (nvrtcResult)top_status;

    if (operation == NVK_NVRTC_OPERATION_QUERY_VERSION) {
        int32_t major;
        int32_t minor;
        if (actual_size != NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE + 8u ||
            !nvk_nvrtc_wire_read_i32(file, &major) ||
            !nvk_nvrtc_wire_read_i32(file, &minor))
            return false;
        if (reply->status == NVRTC_SUCCESS) {
            if (major < 0 || minor < 0)
                return false;
            reply->version_major = major;
            reply->version_minor = minor;
        }
    } else if (operation == NVK_NVRTC_OPERATION_QUERY_PCH_HEAP_SIZE ||
               operation == NVK_NVRTC_OPERATION_SET_PCH_HEAP_SIZE) {
        if (reply->status == NVRTC_SUCCESS) {
            uint64_t heap_size = 0;
            if (actual_size != NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE + 8u ||
                !nvk_nvrtc_wire_read_u64(file, &heap_size) ||
                heap_size > SIZE_MAX)
                return false;
            reply->pch_heap_size = (size_t)heap_size;
        } else if (actual_size != NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE) {
            return false;
        }
    } else if (operation == NVK_NVRTC_OPERATION_QUERY_SUPPORTED_ARCHS) {
        int32_t count_status;
        int32_t list_status;
        int32_t reported_count;
        uint32_t stored_count;
        uint64_t payload_total = NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE +
                                 NVK_NVRTC_WIRE_QUERY_ARCHS_RESPONSE_FIXED_SIZE;
        if (actual_size < payload_total ||
            !nvk_nvrtc_wire_read_i32(file, &count_status) ||
            (count_status != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
             !valid_result(count_status)) ||
            top_status != count_status ||
            !nvk_nvrtc_wire_read_i32(file, &list_status) ||
            (list_status != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
             !valid_result(list_status)) ||
            !nvk_nvrtc_wire_read_i32(file, &reported_count) ||
            !nvk_nvrtc_wire_read_u32(file, &stored_count) ||
            stored_count > NVK_NVRTC_MAX_SUPPORTED_ARCHS ||
            (count_status == NVRTC_SUCCESS && reported_count < 0) ||
            (count_status != NVRTC_SUCCESS &&
             (list_status != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED ||
              stored_count != 0)) ||
            (list_status == NVRTC_SUCCESS &&
             (count_status != NVRTC_SUCCESS ||
              (uint32_t)reported_count != stored_count)) ||
            (list_status != NVRTC_SUCCESS && stored_count != 0))
            return false;
        reply->arch_count_status = (nvrtcResult)count_status;
        reply->arch_list_status = (nvrtcResult)list_status;
        reply->supported_arch_count = reported_count;
        reply->supported_arch_list_count = stored_count;
        if (stored_count) {
            reply->supported_arches =
                malloc((size_t)stored_count * sizeof(*reply->supported_arches));
            if (!reply->supported_arches)
                return false;
            for (size_t i = 0; i < stored_count; i++) {
                int32_t architecture;
                if (!nvk_nvrtc_wire_read_i32(file, &architecture))
                    return false;
                reply->supported_arches[i] = architecture;
            }
            if (!add_u64(&payload_total, (uint64_t)stored_count * 4u))
                return false;
        }
        if (payload_total != actual_size)
            return false;
    } else if (operation == NVK_NVRTC_OPERATION_ADD_NAME_EXPRESSION) {
        if (actual_size != NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE)
            return false;
    } else if (operation == NVK_NVRTC_OPERATION_COMPILE) {
        uint32_t lowered_count;
        uint32_t reserved;
        uint64_t ptx_size;
        uint64_t ptx_data_size;
        uint64_t cubin_size;
        uint64_t cubin_data_size;
        uint64_t log_size;
        uint64_t log_data_size;
        uint64_t ltoir_size;
        uint64_t ltoir_data_size;
        uint64_t nvvm_size;
        uint64_t nvvm_data_size;
        uint64_t optixir_size;
        uint64_t optixir_data_size;
        uint64_t pch_heap_size_required;
        int32_t pch_create_status;
        int32_t pch_heap_size_required_status;
        uint64_t payload_total = NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE +
                                 NVK_NVRTC_WIRE_COMPILE_RESPONSE_FIXED_SIZE;

        if (actual_size < payload_total ||
            !read_artifact_status(file, &reply->ptx_status,
                                  &reply->ptx_get_status) ||
            !read_artifact_status(file, &reply->cubin_status,
                                  &reply->cubin_get_status) ||
            !read_artifact_status(file, &reply->log_status,
                                  &reply->log_get_status) ||
            !read_artifact_status(file, &reply->ltoir_status,
                                  &reply->ltoir_get_status) ||
            !read_artifact_status(file, &reply->nvvm_status,
                                  &reply->nvvm_get_status) ||
            !read_artifact_status(file, &reply->optixir_status,
                                  &reply->optixir_get_status) ||
            !nvk_nvrtc_wire_read_i32(file, &pch_create_status) ||
            (pch_create_status != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
             !valid_result(pch_create_status)) ||
            !nvk_nvrtc_wire_read_i32(file,
                                     &pch_heap_size_required_status) ||
            (pch_heap_size_required_status !=
                 (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
             !valid_result(pch_heap_size_required_status)) ||
            !nvk_nvrtc_wire_read_u32(file, &lowered_count) ||
            !nvk_nvrtc_wire_read_u32(file, &reserved) || reserved != 0 ||
            !nvk_nvrtc_wire_read_u64(file, &ptx_size) ||
            !nvk_nvrtc_wire_read_u64(file, &ptx_data_size) ||
            !nvk_nvrtc_wire_read_u64(file, &cubin_size) ||
            !nvk_nvrtc_wire_read_u64(file, &cubin_data_size) ||
            !nvk_nvrtc_wire_read_u64(file, &log_size) ||
            !nvk_nvrtc_wire_read_u64(file, &log_data_size) ||
            !nvk_nvrtc_wire_read_u64(file, &ltoir_size) ||
            !nvk_nvrtc_wire_read_u64(file, &ltoir_data_size) ||
            !nvk_nvrtc_wire_read_u64(file, &nvvm_size) ||
            !nvk_nvrtc_wire_read_u64(file, &nvvm_data_size) ||
            !nvk_nvrtc_wire_read_u64(file, &optixir_size) ||
            !nvk_nvrtc_wire_read_u64(file, &optixir_data_size) ||
            !nvk_nvrtc_wire_read_u64(file, &pch_heap_size_required) ||
            (lowered_count != expected_expression_count &&
             !(lowered_count == 0 && reply->status != NVRTC_SUCCESS)) ||
            ptx_size > NVK_NVRTC_MAX_PTX_BYTES ||
            ptx_data_size > NVK_NVRTC_MAX_PTX_BYTES ||
            cubin_size > NVK_NVRTC_MAX_CUBIN_BYTES ||
            cubin_data_size > NVK_NVRTC_MAX_CUBIN_BYTES ||
            log_size > NVK_NVRTC_MAX_LOG_BYTES ||
            log_data_size > NVK_NVRTC_MAX_LOG_BYTES ||
            ltoir_size > NVK_NVRTC_MAX_LTOIR_BYTES ||
            ltoir_data_size > NVK_NVRTC_MAX_LTOIR_BYTES ||
            nvvm_size > NVK_NVRTC_MAX_NVVM_BYTES ||
            nvvm_data_size > NVK_NVRTC_MAX_NVVM_BYTES ||
            optixir_size > NVK_NVRTC_MAX_OPTIXIR_BYTES ||
            optixir_data_size > NVK_NVRTC_MAX_OPTIXIR_BYTES ||
            (reply->ptx_get_status == NVRTC_SUCCESS &&
             ptx_data_size != ptx_size) ||
            (reply->cubin_get_status == NVRTC_SUCCESS &&
             cubin_data_size != cubin_size) ||
            (reply->log_get_status == NVRTC_SUCCESS &&
             log_data_size != log_size) ||
            (reply->ltoir_get_status == NVRTC_SUCCESS &&
             ltoir_data_size != ltoir_size) ||
            (reply->nvvm_get_status == NVRTC_SUCCESS &&
             nvvm_data_size != nvvm_size) ||
            (reply->optixir_get_status == NVRTC_SUCCESS &&
             optixir_data_size != optixir_size) ||
            (reply->ptx_get_status != NVRTC_SUCCESS && ptx_data_size != 0) ||
            (reply->cubin_get_status != NVRTC_SUCCESS &&
             cubin_data_size != 0) ||
            (reply->log_get_status != NVRTC_SUCCESS && log_data_size != 0))
            return false;
        if ((reply->ltoir_get_status != NVRTC_SUCCESS &&
             ltoir_data_size != 0) ||
            (reply->nvvm_get_status != NVRTC_SUCCESS && nvvm_data_size != 0))
            return false;
        if ((reply->optixir_get_status != NVRTC_SUCCESS &&
             optixir_data_size != 0) ||
            (pch_heap_size_required_status != NVRTC_SUCCESS &&
             pch_heap_size_required != 0) ||
            pch_heap_size_required > SIZE_MAX)
            return false;

        if (!add_u64(&payload_total, ptx_data_size) ||
            !add_u64(&payload_total, cubin_data_size) ||
            !add_u64(&payload_total, log_data_size) ||
            !add_u64(&payload_total, ltoir_data_size) ||
            !add_u64(&payload_total, nvvm_data_size) ||
            !add_u64(&payload_total, optixir_data_size))
            return false;
        if (!read_buffer(file, ptx_data_size, NVK_NVRTC_MAX_PTX_BYTES,
                         &reply->ptx) ||
            !read_buffer(file, cubin_data_size, NVK_NVRTC_MAX_CUBIN_BYTES,
                         &reply->cubin) ||
            !read_buffer(file, log_data_size, NVK_NVRTC_MAX_LOG_BYTES,
                         &reply->log) ||
            !read_buffer(file, ltoir_data_size, NVK_NVRTC_MAX_LTOIR_BYTES,
                         &reply->ltoir) ||
            !read_buffer(file, nvvm_data_size, NVK_NVRTC_MAX_NVVM_BYTES,
                         &reply->nvvm) ||
            !read_buffer(file, optixir_data_size, NVK_NVRTC_MAX_OPTIXIR_BYTES,
                         &reply->optixir))
            return false;
        if ((reply->ptx_get_status == NVRTC_SUCCESS && ptx_data_size &&
             (reply->ptx[ptx_data_size - 1u] != '\0' ||
              memchr(reply->ptx, '\0', (size_t)ptx_data_size - 1u))) ||
            (reply->log_get_status == NVRTC_SUCCESS && log_data_size &&
             (reply->log[log_data_size - 1u] != '\0' ||
              memchr(reply->log, '\0', (size_t)log_data_size - 1u))) )
            return false;
        reply->ptx_size = (size_t)ptx_size;
        reply->ptx_data_size = (size_t)ptx_data_size;
        reply->cubin_size = (size_t)cubin_size;
        reply->cubin_data_size = (size_t)cubin_data_size;
        reply->log_size = (size_t)log_size;
        reply->log_data_size = (size_t)log_data_size;
        reply->ltoir_size = (size_t)ltoir_size;
        reply->ltoir_data_size = (size_t)ltoir_data_size;
        reply->nvvm_size = (size_t)nvvm_size;
        reply->nvvm_data_size = (size_t)nvvm_data_size;
        reply->optixir_size = (size_t)optixir_size;
        reply->optixir_data_size = (size_t)optixir_data_size;
        reply->pch_create_status = (nvrtcResult)pch_create_status;
        reply->pch_heap_size_required_status =
            (nvrtcResult)pch_heap_size_required_status;
        reply->pch_heap_size_required = (size_t)pch_heap_size_required;

        if (lowered_count) {
            if (lowered_count > NVK_NVRTC_MAX_NAME_EXPRESSIONS)
                return false;
            reply->lowered_names = calloc((size_t)lowered_count,
                                          sizeof(*reply->lowered_names));
            if (!reply->lowered_names)
                return false;
        }
        reply->lowered_name_count = lowered_count;
        for (size_t i = 0; i < lowered_count; i++) {
            int32_t add_status;
            int32_t get_status;
            uint32_t name_size;
            struct nvk_nvrtc_lowered_name *name = &reply->lowered_names[i];
            if (!nvk_nvrtc_wire_read_i32(file, &add_status) ||
                !valid_result(add_status) ||
                !nvk_nvrtc_wire_read_i32(file, &get_status) ||
                (get_status != (int32_t)NVK_NVRTC_STATUS_NOT_CALLED &&
                 !valid_result(get_status)) ||
                !nvk_nvrtc_wire_read_u32(file, &name_size) ||
                name_size > NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES ||
                (get_status == NVRTC_SUCCESS && name_size == 0) ||
                (get_status != NVRTC_SUCCESS && name_size != 0))
                return false;
            name->add_status = (nvrtcResult)add_status;
            name->status = (nvrtcResult)get_status;
            name->size = name_size;
            if (!read_buffer(file, name_size,
                             NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES,
                             &name->value))
                return false;
            if (name->status == NVRTC_SUCCESS &&
                name->value[name_size - 1u] != '\0')
                return false;
            if (!add_u64(&payload_total, 12u + (uint64_t)name_size))
                return false;
        }
        if (payload_total != actual_size)
            return false;
    } else {
        return false;
    }

    position = ftello(file);
    if (position < 0 || (uint64_t)position != actual_size ||
        fgetc(file) != EOF || ferror(file))
        return false;
    return true;
}

static enum nvk_nvrtc_transport_status
invoke_worker(enum nvk_nvrtc_operation operation,
              const struct nvk_nvrtc_compile_request *request,
              struct nvk_nvrtc_reply *reply)
{
    char worker[PATH_MAX];
    char private_directory[PATH_MAX];
    char request_path[PATH_MAX] = {0};
    char response_path[PATH_MAX] = {0};
    char diagnostic_path[PATH_MAX] = {0};
    uint64_t request_size = NVK_NVRTC_WIRE_REQUEST_HEADER_SIZE;
    int request_fd = -1;
    int response_fd = -1;
    FILE *request_file = NULL;
    FILE *response_file = NULL;
    enum nvk_nvrtc_transport_status result = NVK_NVRTC_TRANSPORT_ERROR;
    struct stat response_stat;
    size_t expected_expression_count = 0;
    bool use_pch_session = false;
    bool pch_session_lock_held = false;
    bool private_directory_created = false;

    if (!reply)
        return NVK_NVRTC_TRANSPORT_ERROR;
    memset(reply, 0, sizeof(*reply));
    if (operation == NVK_NVRTC_OPERATION_COMPILE ||
        operation == NVK_NVRTC_OPERATION_ADD_NAME_EXPRESSION) {
        result = validate_request(request, &request_size, reply);
        if (result != NVK_NVRTC_TRANSPORT_SUCCESS)
            return result;
        if (operation == NVK_NVRTC_OPERATION_COMPILE) {
            expected_expression_count = request->name_expression_count;
        } else if (operation == NVK_NVRTC_OPERATION_ADD_NAME_EXPRESSION) {
            if (request->name_expression_count == 0 || request->option_count != 0)
                return transport_error(reply,
                                       "invalid NVRTC name-expression request");
        } else {
            return transport_error(reply, "unknown NVRTC operation");
        }
    } else if (operation == NVK_NVRTC_OPERATION_SET_PCH_HEAP_SIZE) {
        if (!request ||
            (size_t)(uint64_t)request->pch_heap_size !=
                request->pch_heap_size)
            return transport_error(reply, "invalid PCH heap size setter request");
        request_size += 8u;
    } else if (operation != NVK_NVRTC_OPERATION_QUERY_VERSION &&
               operation != NVK_NVRTC_OPERATION_QUERY_SUPPORTED_ARCHS &&
               operation != NVK_NVRTC_OPERATION_QUERY_PCH_HEAP_SIZE) {
        return transport_error(reply, "unknown NVRTC operation");
    }
    if (!worker_path(worker, sizeof(worker)))
        return transport_error(reply,
                               "NVRTC worker is missing beside libnvrtc_nvk");

    bool compile_pch = operation == NVK_NVRTC_OPERATION_COMPILE &&
                       compile_requests_pch_session(request);
    bool pch_heap_operation =
        operation == NVK_NVRTC_OPERATION_QUERY_PCH_HEAP_SIZE ||
        operation == NVK_NVRTC_OPERATION_SET_PCH_HEAP_SIZE;
    if (compile_pch || pch_heap_operation) {
        if (!ensure_pch_worker_handlers(reply))
            return NVK_NVRTC_TRANSPORT_ERROR;
        int lock_error = pthread_mutex_lock(&g_pch_worker_mutex);
        if (lock_error != 0)
            return transport_error(reply,
                                   "cannot lock NVRTC worker session: %s",
                                   strerror(lock_error));
        pch_session_lock_held = true;
        if (compile_pch) {
            if (!g_pch_worker.active && !start_pch_worker(worker, reply)) {
                pthread_mutex_unlock(&g_pch_worker_mutex);
                return NVK_NVRTC_TRANSPORT_ERROR;
            }
            use_pch_session = true;
        } else if (g_pch_worker.active) {
            use_pch_session = true;
        } else {
            pthread_mutex_unlock(&g_pch_worker_mutex);
            pch_session_lock_held = false;
        }
    }

    if (use_pch_session) {
        size_t directory_size = strlen(g_pch_worker.directory);
        if (directory_size >= sizeof(private_directory)) {
            result = transport_error(reply, "NVRTC worker directory is too long");
            goto cleanup;
        }
        memcpy(private_directory, g_pch_worker.directory, directory_size + 1u);
    } else {
        if (!make_private_directory(private_directory,
                                    sizeof(private_directory))) {
            result = transport_error(reply,
                                     "unable to create private NVRTC directory");
            goto cleanup;
        }
        private_directory_created = true;
    }

    {
        int request_path_length = snprintf(request_path, sizeof(request_path),
                                           "%s/request.bin", private_directory);
        int response_path_length = snprintf(response_path, sizeof(response_path),
                                            "%s/response.bin", private_directory);
        int diagnostic_path_length = snprintf(
            diagnostic_path, sizeof(diagnostic_path), "%s/worker.stderr",
            private_directory);
        if (request_path_length < 0 ||
            (size_t)request_path_length >= sizeof(request_path) ||
            response_path_length < 0 ||
            (size_t)response_path_length >= sizeof(response_path) ||
            diagnostic_path_length < 0 ||
            (size_t)diagnostic_path_length >= sizeof(diagnostic_path)) {
        result = transport_error(reply, "NVRTC temporary path is too long");
        goto cleanup;
        }
    }
    request_fd = open(request_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW |
                                   O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (request_fd < 0) {
        result = transport_error(reply, "unable to create NVRTC request: %s",
                                 strerror(errno));
        goto cleanup;
    }
    request_file = fdopen(request_fd, "wb");
    if (!request_file) {
        result = transport_error(reply, "unable to open NVRTC request stream: %s",
                                 strerror(errno));
        goto cleanup;
    }
    request_fd = -1;
    if (!write_request_file(request_file, operation, request_size, request)) {
        (void)fclose(request_file);
        request_file = NULL;
        result = transport_error(reply, "unable to write NVRTC request");
        goto cleanup;
    }
    if (fclose(request_file) != 0) {
        request_file = NULL;
        result = transport_error(reply, "unable to close NVRTC request file");
        goto cleanup;
    }
    request_file = NULL;

    response_fd = open(response_path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW |
                                     O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (response_fd < 0) {
        result = transport_error(reply, "unable to create NVRTC response: %s",
                                 strerror(errno));
        goto cleanup;
    }
    close(response_fd);
    response_fd = -1;
    {
        int diagnostic_fd = open(diagnostic_path,
                                 O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW |
                                     O_CLOEXEC,
                                 S_IRUSR | S_IWUSR);
        if (diagnostic_fd < 0) {
            result = transport_error(reply,
                                     "unable to create NVRTC diagnostics file: %s",
                                     strerror(errno));
            goto cleanup;
        }
        close(diagnostic_fd);
    }
    if (use_pch_session) {
        if (!run_pch_worker_request(
                reply,
                operation == NVK_NVRTC_OPERATION_COMPILE && request
                    ? request->flow_callback : NULL,
                operation == NVK_NVRTC_OPERATION_COMPILE && request
                    ? request->flow_payload : NULL)) {
            result = NVK_NVRTC_TRANSPORT_ERROR;
            goto cleanup;
        }
        result = NVK_NVRTC_TRANSPORT_SUCCESS;
    } else {
        result = spawn_worker(worker, private_directory, request_path,
                              response_path, diagnostic_path, reply);
        if (result != NVK_NVRTC_TRANSPORT_SUCCESS)
            goto cleanup;
    }

    response_fd = open(response_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (response_fd < 0 || fstat(response_fd, &response_stat) != 0 ||
        !S_ISREG(response_stat.st_mode) || response_stat.st_uid != geteuid() ||
        response_stat.st_size < (off_t)NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE ||
        (uint64_t)response_stat.st_size > NVK_NVRTC_MAX_RESPONSE_BYTES) {
        if (response_fd >= 0) {
            close(response_fd);
            response_fd = -1;
        }
        result = transport_error(reply, "invalid NVRTC worker response file");
        goto cleanup;
    }
    response_file = fdopen(response_fd, "rb");
    if (!response_file) {
        close(response_fd);
        response_fd = -1;
        result = transport_error(reply, "unable to read NVRTC response: %s",
                                 strerror(errno));
        goto cleanup;
    }
    response_fd = -1;
    if (!parse_response(response_file, (uint64_t)response_stat.st_size,
                        operation, expected_expression_count, reply)) {
        nvk_nvrtc_backend_free_reply(reply);
        result = transport_error(reply, "malformed NVRTC worker response");
        goto cleanup;
    }
    result = NVK_NVRTC_TRANSPORT_SUCCESS;

cleanup:
    if (request_file)
        fclose(request_file);
    else if (request_fd >= 0)
        close(request_fd);
    if (response_file)
        fclose(response_file);
    else if (response_fd >= 0)
        close(response_fd);
    if (use_pch_session) {
        if (request_path[0])
            (void)unlink(request_path);
        if (response_path[0])
            (void)unlink(response_path);
        if (diagnostic_path[0])
            (void)unlink(diagnostic_path);
        if (result != NVK_NVRTC_TRANSPORT_SUCCESS)
            terminate_pch_worker(false);
    } else if (private_directory_created) {
        remove_private_directory(private_directory);
    }
    if (pch_session_lock_held)
        (void)pthread_mutex_unlock(&g_pch_worker_mutex);
    return result;
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_query_version(struct nvk_nvrtc_reply *reply)
{
    return invoke_worker(NVK_NVRTC_OPERATION_QUERY_VERSION, NULL, reply);
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_query_supported_archs(struct nvk_nvrtc_reply *reply)
{
    return invoke_worker(NVK_NVRTC_OPERATION_QUERY_SUPPORTED_ARCHS, NULL, reply);
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_query_pch_heap_size(struct nvk_nvrtc_reply *reply)
{
    return invoke_worker(NVK_NVRTC_OPERATION_QUERY_PCH_HEAP_SIZE, NULL, reply);
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_set_pch_heap_size(size_t size,
                                    struct nvk_nvrtc_reply *reply)
{
    struct nvk_nvrtc_compile_request request = {0};
    request.pch_heap_size = size;
    return invoke_worker(NVK_NVRTC_OPERATION_SET_PCH_HEAP_SIZE, &request,
                         reply);
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_compile(const struct nvk_nvrtc_compile_request *request,
                          struct nvk_nvrtc_reply *reply)
{
    return invoke_worker(NVK_NVRTC_OPERATION_COMPILE, request, reply);
}

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_add_name_expression(
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply)
{
    return invoke_worker(NVK_NVRTC_OPERATION_ADD_NAME_EXPRESSION, request,
                         reply);
}

void
nvk_nvrtc_backend_free_reply(struct nvk_nvrtc_reply *reply)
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
    for (size_t i = 0; i < reply->lowered_name_count; i++)
        free(reply->lowered_names[i].value);
    free(reply->lowered_names);
    memset(reply, 0, sizeof(*reply));
}
