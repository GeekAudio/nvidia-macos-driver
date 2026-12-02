#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "nvjitlink_internal.h"
#include "nvjitlink_wire.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define NVK_NVJITLINK_WORKER_NAME "nvjitlink_worker"
#define NVK_NVJITLINK_MAX_REQUEST_BYTES \
    ((uint64_t)NVK_NVJITLINK_MAX_INPUT_BYTES + UINT64_C(2) * 1024u * 1024u)
#define NVK_NVJITLINK_MAX_DIAGNOSTIC_BYTES 8192u
#define NVK_NVJITLINK_REAP_TIMEOUT_MS 2000

extern char **environ;

struct nvk_nvjitlink_session {
    pid_t worker;
    int socket_fd;
    pthread_mutex_t lock;
    bool lock_initialized;
    bool dead;
};

static int g_nvjitlink_transport_anchor;

typedef int (*nvjitlink_payload_writer)(int fd, void *context);

struct open_payload {
    const char *path;
    const char *const *options;
    size_t option_count;
    bool options_are_null;
};

struct data_payload {
    int32_t type;
    const void *data;
    size_t size;
    bool data_is_null;
    const char *name;
    bool name_is_null;
};

struct file_payload {
    int32_t type;
    const char *path;
    bool path_is_null;
};

static void response_init(struct nvk_nvjitlink_response *response)
{
    if (!response)
        return;
    nvk_nvjitlink_response_clear(response);
    response->vendor_result = -1;
}

void nvk_nvjitlink_response_clear(struct nvk_nvjitlink_response *response)
{
    if (!response)
        return;
    free(response->bytes);
    free(response->diagnostic);
    memset(response, 0, sizeof(*response));
    response->vendor_result = -1;
}

static enum nvk_nvjitlink_transport_status set_error(
    struct nvk_nvjitlink_response *response,
    enum nvk_nvjitlink_transport_status status,
    const char *format,
    ...)
{
    if (response) {
        va_list arguments;
        va_list copy;
        int needed;
        response_init(response);
        va_start(arguments, format);
        va_copy(copy, arguments);
        needed = vsnprintf(NULL, 0, format, copy);
        va_end(copy);
        if (needed >= 0 && (size_t)needed < NVK_NVJITLINK_MAX_DIAGNOSTIC_BYTES) {
            response->diagnostic = malloc((size_t)needed + 1u);
            if (response->diagnostic) {
                (void)vsnprintf(response->diagnostic,
                                (size_t)needed + 1u, format, arguments);
                response->diagnostic_size = (size_t)needed + 1u;
            } else {
                status = NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY;
            }
        }
        va_end(arguments);
    }
    return status;
}

static bool add_u64(uint64_t *value, uint64_t addition)
{
    if (!value || addition > UINT64_MAX - *value)
        return false;
    *value += addition;
    return true;
}

static bool bounded_c_string(const char *text, size_t maximum, uint32_t *size)
{
    if (!text || !size)
        return false;
    size_t length = strnlen(text, maximum + 1u);
    if (length > maximum || length >= UINT32_MAX)
        return false;
    *size = (uint32_t)length;
    return true;
}

static bool resolve_library_path(const char *requested,
                                 char path[PATH_MAX],
                                 struct nvk_nvjitlink_response *response)
{
    const char *candidate = requested;
    char default_path[PATH_MAX];
    char canonical[PATH_MAX];
    struct stat info;
    if (!candidate || !candidate[0])
        candidate = getenv("NVK_CUDA_NVJITLINK");
    if (!candidate || !candidate[0]) {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') {
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                            "HOME is unavailable for the pinned nvJitLink cache path");
            return false;
        }
        int length = snprintf(default_path, sizeof(default_path),
                              "%s/Library/Caches/GeekAudio/NVK-CUDA/"
                              "nvJitLink-12.9.86/libnvJitLink.so.12", home);
        if (length < 0 || (size_t)length >= sizeof(default_path)) {
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                            "default nvJitLink library path is too long");
            return false;
        }
        candidate = default_path;
    }
    if (candidate[0] != '/' || strnlen(candidate, PATH_MAX) >= PATH_MAX) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "NVK_CUDA_NVJITLINK must name an absolute library path");
        return false;
    }
    if (!realpath(candidate, canonical) || stat(canonical, &info) != 0 ||
        !S_ISREG(info.st_mode) || info.st_size <= 0) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "cannot resolve a regular nvJitLink library at the configured path");
        return false;
    }
    (void)snprintf(path, PATH_MAX, "%s", canonical);
    return true;
}

static bool find_worker_path(char path[PATH_MAX])
{
    Dl_info image_info;
    char resolved[PATH_MAX];
    if (!dladdr(&g_nvjitlink_transport_anchor, &image_info) ||
        !image_info.dli_fname || !realpath(image_info.dli_fname, resolved))
        return false;
    const char *separator = strrchr(resolved, '/');
    if (!separator)
        return false;
    size_t directory_length = (size_t)(separator - resolved);
    int length;
    if (directory_length == 0)
        length = snprintf(path, PATH_MAX, "/%s", NVK_NVJITLINK_WORKER_NAME);
    else
        length = snprintf(path, PATH_MAX, "%.*s/%s", (int)directory_length,
                          resolved, NVK_NVJITLINK_WORKER_NAME);
    return length >= 0 && length < PATH_MAX && access(path, X_OK) == 0;
}

static void configure_socket(int fd, bool set_io_timeouts)
{
    int enabled = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled));
    if (set_io_timeouts) {
        struct timeval timeout = {
            .tv_sec = NVK_NVJITLINK_WORKER_TIMEOUT_SECONDS,
            .tv_usec = 0,
        };
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    }
    int flags = fcntl(fd, F_GETFD);
    if (flags >= 0)
        (void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

static void terminate_and_reap(struct nvk_nvjitlink_session *session,
                               bool terminate)
{
    if (!session)
        return;
    if (session->socket_fd >= 0) {
        close(session->socket_fd);
        session->socket_fd = -1;
    }
    if (session->worker <= 0)
        return;
    if (terminate)
        (void)kill(-session->worker, SIGKILL);
    const struct timespec pause = {0, 10000000L};
    int status = 0;
    for (int elapsed = 0; elapsed <= NVK_NVJITLINK_REAP_TIMEOUT_MS;
         elapsed += 10) {
        pid_t waited = waitpid(session->worker, &status, WNOHANG);
        if (waited == session->worker || (waited < 0 && errno == ECHILD)) {
            session->worker = -1;
            return;
        }
        if (waited < 0 && errno != EINTR)
            break;
        if (terminate && elapsed == 0)
            continue;
        (void)nanosleep(&pause, NULL);
    }
    if (session->worker > 0) {
        (void)kill(-session->worker, SIGKILL);
        while (waitpid(session->worker, &status, 0) < 0 && errno == EINTR) {
        }
        session->worker = -1;
    }
}

void nvk_nvjitlink_abort(struct nvk_nvjitlink_session *session)
{
    if (!session)
        return;
    if (session->lock_initialized)
        (void)pthread_mutex_lock(&session->lock);
    terminate_and_reap(session, true);
    session->dead = true;
    if (session->lock_initialized) {
        (void)pthread_mutex_unlock(&session->lock);
        (void)pthread_mutex_destroy(&session->lock);
    }
    free(session);
}

static enum nvk_nvjitlink_transport_status start_worker(
    struct nvk_nvjitlink_session **out_session,
    struct nvk_nvjitlink_response *response)
{
    char worker_path[PATH_MAX];
    int sockets[2] = {-1, -1};
    int parent_socket = -1;
    int worker_socket = -1;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    bool actions_initialized = false;
    bool attributes_initialized = false;
    int error = 0;
    pid_t child = -1;
    struct nvk_nvjitlink_session *session = NULL;
    char *const arguments[] = {NVK_NVJITLINK_WORKER_NAME, NULL};

    if (out_session)
        *out_session = NULL;
    if (!out_session || !find_worker_path(worker_path))
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "nvJitLink worker is missing beside the frontend library");
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "cannot create nvJitLink worker socket: %s",
                         strerror(errno));
    parent_socket = fcntl(sockets[0], F_DUPFD, 3);
    worker_socket = fcntl(sockets[1], F_DUPFD, 3);
    if (parent_socket < 0 || worker_socket < 0) {
        int saved_errno = errno;
        close(sockets[0]);
        close(sockets[1]);
        if (parent_socket >= 0)
            close(parent_socket);
        if (worker_socket >= 0)
            close(worker_socket);
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "cannot reserve nvJitLink worker descriptors: %s",
                         strerror(saved_errno));
    }
    close(sockets[0]);
    close(sockets[1]);
    sockets[0] = parent_socket;
    sockets[1] = worker_socket;
    configure_socket(sockets[0], true);
    configure_socket(sockets[1], false);
    session = calloc(1, sizeof(*session));
    if (!session) {
        close(sockets[0]);
        close(sockets[1]);
        return set_error(response, NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY,
                         "out of memory creating nvJitLink transport session");
    }
    session->worker = -1;
    session->socket_fd = sockets[0];
    error = pthread_mutex_init(&session->lock, NULL);
    if (error != 0) {
        close(sockets[0]);
        close(sockets[1]);
        free(session);
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "cannot initialize nvJitLink session lock: %s",
                         strerror(error));
    }
    session->lock_initialized = true;
    error = posix_spawn_file_actions_init(&actions);
    if (error != 0)
        goto spawn_failed;
    actions_initialized = true;
    error = posix_spawn_file_actions_adddup2(&actions, sockets[1], STDIN_FILENO);
    if (error == 0)
        error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
                                                 "/dev/null", O_WRONLY, 0);
    if (error == 0)
        error = posix_spawn_file_actions_addclose(&actions, sockets[0]);
    if (error == 0)
        error = posix_spawn_file_actions_addclose(&actions, sockets[1]);
    if (error == 0)
        error = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO,
                                                 "/dev/null", O_WRONLY, 0);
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
    error = posix_spawn(&child, worker_path, &actions, &attributes,
                        arguments, environ);
    if (error != 0)
        goto spawn_failed;
    session->worker = child;
    close(sockets[1]);
    sockets[1] = -1;
    if (actions_initialized)
        (void)posix_spawn_file_actions_destroy(&actions);
    if (attributes_initialized)
        (void)posix_spawnattr_destroy(&attributes);
    *out_session = session;
    return NVK_NVJITLINK_TRANSPORT_SUCCESS;

spawn_failed:
    if (attributes_initialized)
        (void)posix_spawnattr_destroy(&attributes);
    if (actions_initialized)
        (void)posix_spawn_file_actions_destroy(&actions);
    if (sockets[1] >= 0)
        close(sockets[1]);
    if (session->socket_fd >= 0)
        close(session->socket_fd);
    session->socket_fd = -1;
    if (child > 0) {
        session->worker = child;
        terminate_and_reap(session, true);
    }
    (void)pthread_mutex_destroy(&session->lock);
    free(session);
    return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                     "unable to start nvJitLink worker: %s",
                     strerror(error));
}

static enum nvk_nvjitlink_transport_status send_request_header(
    int fd, uint32_t operation, uint64_t payload_size)
{
    if (!nvk_nvjitlink_wire_write_full(fd, NVK_NVJITLINK_WIRE_REQUEST_MAGIC, 8u) ||
        !nvk_nvjitlink_wire_write_u32(fd, NVK_NVJITLINK_WIRE_VERSION) ||
        !nvk_nvjitlink_wire_write_u32(fd, operation) ||
        !nvk_nvjitlink_wire_write_u64(fd, payload_size))
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    return NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

static enum nvk_nvjitlink_transport_status write_request_string(
    int fd, const char *value, bool is_null, size_t maximum)
{
    if (is_null)
        return nvk_nvjitlink_wire_write_u32(fd, UINT32_MAX)
                   ? NVK_NVJITLINK_TRANSPORT_SUCCESS
                   : NVK_NVJITLINK_TRANSPORT_ERROR;
    uint32_t length;
    if (!bounded_c_string(value, maximum, &length) ||
        !nvk_nvjitlink_wire_write_u32(fd, length) ||
        !nvk_nvjitlink_wire_write_full(fd, value, length))
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    return NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

static void fail_session(struct nvk_nvjitlink_session *session)
{
    if (!session || session->dead)
        return;
    session->dead = true;
    terminate_and_reap(session, true);
}

static enum nvk_nvjitlink_transport_status receive_response(
    struct nvk_nvjitlink_session *session,
    uint32_t operation,
    size_t maximum_payload,
    struct nvk_nvjitlink_response *response)
{
    unsigned char magic[8];
    uint32_t version, response_operation, wire_status;
    int32_t vendor_result;
    uint64_t payload_size;
    if (!nvk_nvjitlink_wire_read_full(session->socket_fd, magic, sizeof(magic)) ||
        memcmp(magic, NVK_NVJITLINK_WIRE_RESPONSE_MAGIC, sizeof(magic)) != 0 ||
        !nvk_nvjitlink_wire_read_u32(session->socket_fd, &version) ||
        !nvk_nvjitlink_wire_read_u32(session->socket_fd, &response_operation) ||
        !nvk_nvjitlink_wire_read_u32(session->socket_fd, &wire_status) ||
        !nvk_nvjitlink_wire_read_i32(session->socket_fd, &vendor_result) ||
        !nvk_nvjitlink_wire_read_u64(session->socket_fd, &payload_size) ||
        version != NVK_NVJITLINK_WIRE_VERSION ||
        response_operation != operation ||
        wire_status > NVK_NVJITLINK_WIRE_UNAVAILABLE ||
        payload_size > (wire_status == NVK_NVJITLINK_WIRE_SUCCESS
                            ? maximum_payload
                            : NVK_NVJITLINK_MAX_DIAGNOSTIC_BYTES) ||
        payload_size > SIZE_MAX) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "malformed nvJitLink worker response");
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
    response->vendor_result = vendor_result;
    if (payload_size) {
        unsigned char *bytes = malloc((size_t)payload_size);
        if (!bytes) {
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY,
                            "out of memory reading nvJitLink response");
            return NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY;
        }
        if (!nvk_nvjitlink_wire_read_full(session->socket_fd, bytes,
                                           (size_t)payload_size)) {
            free(bytes);
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                            "truncated nvJitLink worker response payload");
            return NVK_NVJITLINK_TRANSPORT_ERROR;
        }
        if (wire_status != NVK_NVJITLINK_WIRE_SUCCESS) {
            if (payload_size > NVK_NVJITLINK_MAX_DIAGNOSTIC_BYTES ||
                bytes[payload_size - 1u] != '\0') {
                free(bytes);
                (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                                "invalid nvJitLink worker diagnostic");
                return NVK_NVJITLINK_TRANSPORT_ERROR;
            }
            response->diagnostic = (char *)bytes;
            response->diagnostic_size = (size_t)payload_size;
        } else {
            response->bytes = bytes;
            response->byte_count = (size_t)payload_size;
        }
    } else if (wire_status != NVK_NVJITLINK_WIRE_SUCCESS) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "nvJitLink worker failed without a diagnostic");
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
    switch (wire_status) {
    case NVK_NVJITLINK_WIRE_SUCCESS:
        return NVK_NVJITLINK_TRANSPORT_SUCCESS;
    case NVK_NVJITLINK_WIRE_OUT_OF_MEMORY:
        return NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY;
    default:
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
}

static enum nvk_nvjitlink_transport_status rpc_start(
    struct nvk_nvjitlink_session *session,
    uint32_t operation,
    uint64_t payload_size,
    nvjitlink_payload_writer writer,
    void *writer_context,
    size_t maximum_response,
    struct nvk_nvjitlink_response *response)
{
    enum nvk_nvjitlink_transport_status result;
    if (!response)
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    response_init(response);
    if (!session)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "invalid nvJitLink transport session");
    (void)pthread_mutex_lock(&session->lock);
    if (session->dead || session->socket_fd < 0) {
        result = set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                           "nvJitLink worker session is no longer usable");
        goto done;
    }
    if (payload_size > NVK_NVJITLINK_MAX_REQUEST_BYTES ||
        send_request_header(session->socket_fd, operation, payload_size) !=
            NVK_NVJITLINK_TRANSPORT_SUCCESS ||
        (writer && !writer(session->socket_fd, writer_context))) {
        result = set_error(response, errno == EAGAIN || errno == EWOULDBLOCK
                                         ? NVK_NVJITLINK_TRANSPORT_TIMEOUT
                                         : NVK_NVJITLINK_TRANSPORT_ERROR,
                           "failed writing nvJitLink worker request: %s",
                           strerror(errno));
        fail_session(session);
        goto done;
    }
    result = receive_response(session, operation, maximum_response, response);
    if (result != NVK_NVJITLINK_TRANSPORT_SUCCESS)
        fail_session(session);

done:
    (void)pthread_mutex_unlock(&session->lock);
    return result;
}

static int write_open_payload(int fd, void *opaque)
{
    const struct open_payload *payload = opaque;
    uint32_t path_size;
    if (!payload || !bounded_c_string(payload->path, PATH_MAX - 1u, &path_size) ||
        !nvk_nvjitlink_wire_write_u32(fd, path_size) ||
        !nvk_nvjitlink_wire_write_u32(fd, (uint32_t)payload->option_count) ||
        !nvk_nvjitlink_wire_write_u32(fd, payload->options_are_null ? 1u : 0u) ||
        !nvk_nvjitlink_wire_write_full(fd, payload->path, path_size))
        return 0;
    if (payload->options_are_null)
        return 1;
    for (size_t index = 0; index < payload->option_count; ++index) {
        if (!payload->options[index]) {
            if (!nvk_nvjitlink_wire_write_u32(fd, UINT32_MAX))
                return 0;
        } else if (write_request_string(fd, payload->options[index], false,
                                       NVK_NVJITLINK_MAX_OPTION_BYTES) !=
                   NVK_NVJITLINK_TRANSPORT_SUCCESS) {
            return 0;
        }
    }
    return 1;
}

static int write_data_payload(int fd, void *opaque)
{
    const struct data_payload *payload = opaque;
    uint32_t name_size = UINT32_MAX;
    if (!payload || (!payload->name_is_null &&
                     !bounded_c_string(payload->name,
                                       NVK_NVJITLINK_MAX_FILE_NAME_BYTES,
                                       &name_size)) ||
        !nvk_nvjitlink_wire_write_i32(fd, payload->type) ||
        !nvk_nvjitlink_wire_write_u64(fd, (uint64_t)payload->size) ||
        !nvk_nvjitlink_wire_write_u32(fd, payload->data_is_null ? 1u : 0u) ||
        !nvk_nvjitlink_wire_write_u32(fd, name_size))
        return 0;
    if (name_size != UINT32_MAX &&
        !nvk_nvjitlink_wire_write_full(fd, payload->name, name_size))
        return 0;
    if (!payload->data_is_null &&
        !nvk_nvjitlink_wire_write_full(fd, payload->data, payload->size))
        return 0;
    return 1;
}

static int write_file_payload(int fd, void *opaque)
{
    const struct file_payload *payload = opaque;
    return payload && nvk_nvjitlink_wire_write_i32(fd, payload->type) &&
           write_request_string(fd, payload->path, payload->path_is_null,
                                NVK_NVJITLINK_MAX_FILE_NAME_BYTES) ==
               NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

static int write_blob_payload(int fd, void *opaque)
{
    const uint32_t *blob = opaque;
    return blob && nvk_nvjitlink_wire_write_u32(fd, *blob);
}

static enum nvk_nvjitlink_transport_status rpc_simple(
    struct nvk_nvjitlink_session *session,
    uint32_t operation,
    struct nvk_nvjitlink_response *response)
{
    return rpc_start(session, operation, 0, NULL, NULL, 0, response);
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_open(const char *library_path,
                   const char *const *options,
                   size_t option_count,
                   struct nvk_nvjitlink_session **out_session,
                   struct nvk_nvjitlink_response *response)
{
    char canonical[PATH_MAX];
    struct nvk_nvjitlink_session *session = NULL;
    struct open_payload payload;
    uint64_t payload_size = 12;
    size_t option_bytes = 0;
    if (out_session)
        *out_session = NULL;
    if (!response || !out_session)
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    response_init(response);
    if (option_count > NVK_NVJITLINK_MAX_OPTIONS) {
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "nvJitLink option array exceeds transport limits");
    }
    if (!resolve_library_path(library_path, canonical, response))
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    uint32_t path_size;
    if (!bounded_c_string(canonical, PATH_MAX - 1u, &path_size) ||
        !add_u64(&payload_size, path_size))
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "nvJitLink path exceeds transport limits");
    for (size_t index = 0; index < option_count; ++index) {
        if (!options[index]) {
            if (!add_u64(&payload_size, 4u))
                return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                                 "nvJitLink options size overflow");
            continue;
        }
        uint32_t option_size;
        if (!bounded_c_string(options[index], NVK_NVJITLINK_MAX_OPTION_BYTES,
                              &option_size) ||
            option_size > NVK_NVJITLINK_MAX_TOTAL_OPTION_BYTES - option_bytes ||
            !add_u64(&payload_size, 4u + option_size))
            return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                             "nvJitLink options exceed transport limits");
        option_bytes += option_size;
    }
    if (payload_size > NVK_NVJITLINK_MAX_REQUEST_BYTES)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "nvJitLink open request exceeds transport limits");
    enum nvk_nvjitlink_transport_status status = start_worker(&session, response);
    if (status != NVK_NVJITLINK_TRANSPORT_SUCCESS)
        return status;
    payload = (struct open_payload){
        .path = canonical,
        .options = options,
        .option_count = option_count,
        .options_are_null = options == NULL,
    };
    status = rpc_start(session, NVK_NVJITLINK_WIRE_OPEN, payload_size,
                       write_open_payload, &payload, 4u, response);
    if (status != NVK_NVJITLINK_TRANSPORT_SUCCESS) {
        nvk_nvjitlink_abort(session);
        return status;
    }
    if (response->byte_count != 4u) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "nvJitLink Create response has an invalid handle marker");
        nvk_nvjitlink_abort(session);
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
    uint32_t has_handle = (uint32_t)((unsigned char *)response->bytes)[0] |
                          ((uint32_t)((unsigned char *)response->bytes)[1] << 8) |
                          ((uint32_t)((unsigned char *)response->bytes)[2] << 16) |
                          ((uint32_t)((unsigned char *)response->bytes)[3] << 24);
    free(response->bytes);
    response->bytes = NULL;
    response->byte_count = 0;
    if (has_handle > 1u) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "nvJitLink Create response has an invalid handle marker");
        nvk_nvjitlink_abort(session);
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
    if (!has_handle) {
        terminate_and_reap(session, false);
        if (session->lock_initialized)
            (void)pthread_mutex_destroy(&session->lock);
        free(session);
        return NVK_NVJITLINK_TRANSPORT_SUCCESS;
    }
    *out_session = session;
    return NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_add_data(struct nvk_nvjitlink_session *session,
                       int32_t input_type,
                       const void *data,
                       size_t size,
                       const char *name,
                       struct nvk_nvjitlink_response *response)
{
    struct data_payload payload = {
        .type = input_type,
        .data = data,
        .size = size,
        .data_is_null = data == NULL,
        .name = name,
        .name_is_null = name == NULL,
    };
    uint32_t name_size = UINT32_MAX;
    uint64_t payload_size = 20;
    if (size > NVK_NVJITLINK_MAX_INPUT_BYTES ||
        (name && !bounded_c_string(name,
                                   NVK_NVJITLINK_MAX_FILE_NAME_BYTES,
                                   &name_size)) ||
        !add_u64(&payload_size, name_size == UINT32_MAX ? 0u : name_size) ||
        (data && !add_u64(&payload_size, (uint64_t)size)))
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "nvJitLink AddData request exceeds transport limits");
    return rpc_start(session, NVK_NVJITLINK_WIRE_ADD_DATA, payload_size,
                     write_data_payload, &payload, 0, response);
}

static bool absolute_add_file_path(const char *path,
                                   char **out,
                                   uint32_t *size,
                                   struct nvk_nvjitlink_response *response)
{
    if (!out || !size)
        return false;
    *out = NULL;
    *size = UINT32_MAX;
    if (!path)
        return true;
    uint32_t input_size;
    if (!bounded_c_string(path, NVK_NVJITLINK_MAX_FILE_NAME_BYTES, &input_size)) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "nvJitLink AddFile path exceeds transport limits");
        return false;
    }
    if (path[0] == '/' || input_size == 0) {
        *out = strdup(path);
    } else {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof(cwd))) {
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                            "cannot resolve current directory for AddFile: %s",
                            strerror(errno));
            return false;
        }
        size_t cwd_size = strlen(cwd);
        size_t needed = cwd_size + 1u + input_size;
        if (needed > NVK_NVJITLINK_MAX_FILE_NAME_BYTES) {
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                            "absolute nvJitLink AddFile path exceeds transport limits");
            return false;
        }
        *out = malloc(needed + 1u);
        if (*out) {
            memcpy(*out, cwd, cwd_size);
            (*out)[cwd_size] = '/';
            memcpy(*out + cwd_size + 1u, path, input_size + 1u);
        }
    }
    if (!*out) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY,
                        "out of memory resolving AddFile path");
        return false;
    }
    if (!bounded_c_string(*out, NVK_NVJITLINK_MAX_FILE_NAME_BYTES, size)) {
        free(*out);
        *out = NULL;
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "absolute nvJitLink AddFile path exceeds transport limits");
        return false;
    }
    return true;
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_add_file(struct nvk_nvjitlink_session *session,
                       int32_t input_type,
                       const char *path,
                       struct nvk_nvjitlink_response *response)
{
    char *absolute_path = NULL;
    uint32_t path_size;
    if (!response)
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    response_init(response);
    if (!absolute_add_file_path(path, &absolute_path, &path_size, response))
        return response->diagnostic ? NVK_NVJITLINK_TRANSPORT_ERROR
                                    : NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY;
    uint64_t payload_size = 8u + (path_size == UINT32_MAX ? 0u : path_size);
    struct file_payload payload = {
        .type = input_type,
        .path = absolute_path,
        .path_is_null = path == NULL,
    };
    enum nvk_nvjitlink_transport_status status = rpc_start(
        session, NVK_NVJITLINK_WIRE_ADD_FILE, payload_size,
        write_file_payload, &payload, 0, response);
    free(absolute_path);
    return status;
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_complete(struct nvk_nvjitlink_session *session,
                       struct nvk_nvjitlink_response *response)
{
    return rpc_simple(session, NVK_NVJITLINK_WIRE_COMPLETE, response);
}

static size_t maximum_for_blob(enum nvk_nvjitlink_blob blob)
{
    switch (blob) {
    case NVK_NVJITLINK_BLOB_CUBIN:
        return NVK_NVJITLINK_MAX_CUBIN_BYTES;
    case NVK_NVJITLINK_BLOB_PTX:
        return NVK_NVJITLINK_MAX_PTX_BYTES;
    case NVK_NVJITLINK_BLOB_ERROR_LOG:
    case NVK_NVJITLINK_BLOB_INFO_LOG:
        return NVK_NVJITLINK_MAX_LOG_BYTES;
    default:
        return 0;
    }
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_get_size(struct nvk_nvjitlink_session *session,
                       enum nvk_nvjitlink_blob blob,
                       size_t *size,
                       struct nvk_nvjitlink_response *response)
{
    if (!response || !size || maximum_for_blob(blob) == 0)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "invalid nvJitLink size query");
    uint32_t wire_blob = (uint32_t)blob;
    enum nvk_nvjitlink_transport_status status = rpc_start(
        session, NVK_NVJITLINK_WIRE_GET_SIZE, 4u,
        write_blob_payload, &wire_blob, 8u, response);
    if (status != NVK_NVJITLINK_TRANSPORT_SUCCESS ||
        response->vendor_result != 0)
        return status;
    if (response->byte_count != 8u) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "nvJitLink size response has an invalid length");
        if (session)
            fail_session(session);
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
    uint64_t value = 0;
    for (size_t index = 0; index < 8; ++index)
        value |= (uint64_t)((unsigned char *)response->bytes)[index] <<
                 (index * 8u);
    if (value > SIZE_MAX) {
        (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                        "nvJitLink output size does not fit size_t");
        if (session)
            fail_session(session);
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    }
    *size = (size_t)value;
    free(response->bytes);
    response->bytes = NULL;
    response->byte_count = 0;
    return NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_get_blob(struct nvk_nvjitlink_session *session,
                       enum nvk_nvjitlink_blob blob,
                       struct nvk_nvjitlink_response *response)
{
    if (!response || maximum_for_blob(blob) == 0)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "invalid nvJitLink blob query");
    uint32_t wire_blob = (uint32_t)blob;
    return rpc_start(session, NVK_NVJITLINK_WIRE_GET_BLOB, 4u,
                     write_blob_payload, &wire_blob,
                     maximum_for_blob(blob), response);
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_destroy(struct nvk_nvjitlink_session *session,
                      struct nvk_nvjitlink_response *response)
{
    if (!session || !response)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "invalid nvJitLink destroy request");
    enum nvk_nvjitlink_transport_status status = rpc_simple(
        session, NVK_NVJITLINK_WIRE_DESTROY, response);
    if (status != NVK_NVJITLINK_TRANSPORT_SUCCESS)
        return status;
    if (response->vendor_result == 0) {
        terminate_and_reap(session, false);
        if (session->lock_initialized)
            (void)pthread_mutex_destroy(&session->lock);
        free(session);
    } else {
        /* Vendor error leaves the session alive and retryable. */
    }
    return NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

static int write_version_payload(int fd, void *opaque)
{
    const char *path = opaque;
    return write_request_string(fd, path, false, PATH_MAX - 1u) ==
           NVK_NVJITLINK_TRANSPORT_SUCCESS;
}

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_version(const char *library_path,
                      unsigned int *major,
                      unsigned int *minor,
                      struct nvk_nvjitlink_response *response)
{
    char canonical[PATH_MAX];
    struct nvk_nvjitlink_session *session = NULL;
    if (!response || !major || !minor)
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "invalid nvJitLink version request");
    response_init(response);
    if (!resolve_library_path(library_path, canonical, response))
        return NVK_NVJITLINK_TRANSPORT_ERROR;
    enum nvk_nvjitlink_transport_status status = start_worker(&session, response);
    if (status != NVK_NVJITLINK_TRANSPORT_SUCCESS)
        return status;
    uint32_t path_size;
    if (!bounded_c_string(canonical, PATH_MAX - 1u, &path_size)) {
        nvk_nvjitlink_abort(session);
        return set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                         "nvJitLink path exceeds transport limits");
    }
    status = rpc_start(session, NVK_NVJITLINK_WIRE_QUERY_VERSION,
                       4u + path_size, write_version_payload, canonical,
                       8u, response);
    if (status == NVK_NVJITLINK_TRANSPORT_SUCCESS &&
        response->vendor_result == 0) {
        if (response->byte_count != 8u) {
            (void)set_error(response, NVK_NVJITLINK_TRANSPORT_ERROR,
                            "nvJitLink version response has an invalid length");
            status = NVK_NVJITLINK_TRANSPORT_ERROR;
        } else {
            const unsigned char *bytes = response->bytes;
            *major = (unsigned int)bytes[0] | ((unsigned int)bytes[1] << 8) |
                     ((unsigned int)bytes[2] << 16) |
                     ((unsigned int)bytes[3] << 24);
            *minor = (unsigned int)bytes[4] | ((unsigned int)bytes[5] << 8) |
                     ((unsigned int)bytes[6] << 16) |
                     ((unsigned int)bytes[7] << 24);
            free(response->bytes);
            response->bytes = NULL;
            response->byte_count = 0;
        }
    }
    if (status != NVK_NVJITLINK_TRANSPORT_SUCCESS)
        nvk_nvjitlink_abort(session);
    else {
        terminate_and_reap(session, false);
        if (session->lock_initialized)
            (void)pthread_mutex_destroy(&session->lock);
        free(session);
    }
    return status;
}
