#define _DARWIN_C_SOURCE 1
#define NVJITLINK_NO_INLINE 1

#include <nvJitLink.h>
#include "nvjitlink_internal.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The official public API has no distinct out-of-memory or transport status. */
#define NVK_NVJITLINK_VENDOR_RESULT_MAX NVJITLINK_ERROR_FINALIZE
#define NVK_NVJITLINK_DIAGNOSTIC_BYTES 8192u
#define NVK_NVJITLINK_DIAGNOSTIC_FALLBACK \
    "nvJitLink worker transport failed without a diagnostic"

struct nvJitLink {
    pthread_mutex_t call_mutex;
    struct nvk_nvjitlink_session *session;
    struct nvJitLink *next;
    size_t active_calls;
    bool closing;
    bool has_transport_diagnostic;
    char transport_diagnostic[NVK_NVJITLINK_DIAGNOSTIC_BYTES];
    size_t transport_diagnostic_size;
};

static pthread_mutex_t g_handle_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_handle_idle = PTHREAD_COND_INITIALIZER;
static struct nvJitLink *g_handles;

static size_t
bounded_string_length(const char *string, size_t maximum)
{
    size_t length = 0;

    if (!string)
        return SIZE_MAX;
    while (length <= maximum && string[length] != '\0')
        length++;
    return length <= maximum ? length : SIZE_MAX;
}

static void
clear_transport_diagnostic(struct nvJitLink *handle)
{
    handle->has_transport_diagnostic = false;
    handle->transport_diagnostic[0] = '\0';
    handle->transport_diagnostic_size = 0;
}

static void
set_transport_diagnostic(struct nvJitLink *handle,
                         const char *message,
                         size_t message_size)
{
    size_t copy_size;

    clear_transport_diagnostic(handle);
    if (!message || message_size == 0 ||
        message_size > NVK_NVJITLINK_MAX_LOG_BYTES ||
        message[message_size - 1] != '\0') {
        message = NVK_NVJITLINK_DIAGNOSTIC_FALLBACK;
        message_size = sizeof(NVK_NVJITLINK_DIAGNOSTIC_FALLBACK);
    }
    copy_size = message_size;
    if (copy_size > sizeof(handle->transport_diagnostic))
        copy_size = sizeof(handle->transport_diagnostic);
    memcpy(handle->transport_diagnostic, message, copy_size);
    handle->transport_diagnostic[copy_size - 1u] = '\0';
    handle->has_transport_diagnostic = true;
    handle->transport_diagnostic_size = copy_size;
}

static void
set_local_diagnostic(struct nvJitLink *handle, const char *message)
{
    size_t length = bounded_string_length(message,
                                           NVK_NVJITLINK_MAX_LOG_BYTES - 1u);

    if (length == SIZE_MAX) {
        set_transport_diagnostic(handle,
                                 NVK_NVJITLINK_DIAGNOSTIC_FALLBACK,
                                 sizeof(NVK_NVJITLINK_DIAGNOSTIC_FALLBACK));
        return;
    }
    set_transport_diagnostic(handle, message, length + 1u);
}

static struct nvJitLink *
find_handle_locked(nvJitLinkHandle candidate)
{
    for (struct nvJitLink *handle = g_handles; handle;
         handle = handle->next) {
        if (handle == candidate)
            return handle;
    }
    return NULL;
}

static void
release_active_call(struct nvJitLink *handle)
{
    if (pthread_mutex_lock(&g_handle_mutex) != 0)
        return;
    if (handle->active_calls > 0)
        handle->active_calls--;
    if (handle->closing && handle->active_calls == 0)
        (void)pthread_cond_broadcast(&g_handle_idle);
    (void)pthread_mutex_unlock(&g_handle_mutex);
}

static nvJitLinkResult
lock_handle(nvJitLinkHandle candidate, struct nvJitLink **handle_out)
{
    struct nvJitLink *handle;

    if (!candidate || !handle_out)
        return NVJITLINK_ERROR_INVALID_INPUT;
    if (pthread_mutex_lock(&g_handle_mutex) != 0)
        return NVJITLINK_ERROR_INTERNAL;
    handle = find_handle_locked(candidate);
    if (!handle || handle->closing) {
        (void)pthread_mutex_unlock(&g_handle_mutex);
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
    handle->active_calls++;
    (void)pthread_mutex_unlock(&g_handle_mutex);

    if (pthread_mutex_lock(&handle->call_mutex) != 0) {
        release_active_call(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    *handle_out = handle;
    return NVJITLINK_SUCCESS;
}

static void
unlock_handle(struct nvJitLink *handle)
{
    (void)pthread_mutex_unlock(&handle->call_mutex);
    release_active_call(handle);
}

static bool
valid_vendor_result(int32_t value)
{
    return value >= NVJITLINK_SUCCESS &&
           value <= NVK_NVJITLINK_VENDOR_RESULT_MAX;
}

static nvJitLinkResult
map_transport_result(struct nvJitLink *handle,
                     enum nvk_nvjitlink_transport_status transport,
                     const struct nvk_nvjitlink_response *response,
                     bool clear_diagnostic_on_success)
{
    if (transport != NVK_NVJITLINK_TRANSPORT_SUCCESS) {
        set_transport_diagnostic(handle,
                                 response ? response->diagnostic : NULL,
                                 response ? response->diagnostic_size : 0);
        if (handle->session) {
            nvk_nvjitlink_abort(handle->session);
            handle->session = NULL;
        }
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (!response || !valid_vendor_result(response->vendor_result)) {
        set_local_diagnostic(handle,
                             "nvJitLink worker returned an invalid result code");
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (clear_diagnostic_on_success)
        clear_transport_diagnostic(handle);
    return (nvJitLinkResult)response->vendor_result;
}

static bool
unlink_handle(struct nvJitLink *handle)
{
    struct nvJitLink **link;
    bool found = false;

    if (pthread_mutex_lock(&g_handle_mutex) != 0)
        return false;
    link = &g_handles;
    while (*link && *link != handle)
        link = &(*link)->next;
    if (*link == handle) {
        *link = handle->next;
        found = true;
    }
    (void)pthread_mutex_unlock(&g_handle_mutex);
    return found;
}

static void
free_handle(struct nvJitLink *handle)
{
    clear_transport_diagnostic(handle);
    (void)pthread_mutex_destroy(&handle->call_mutex);
    free(handle);
}

static bool
validate_options(uint32_t count, const char **options)
{
    size_t total = 0;

    if (count > NVK_NVJITLINK_MAX_OPTIONS || (count != 0 && !options))
        return false;
    for (uint32_t index = 0; index < count; index++) {
        if (!options[index])
            continue;
        size_t length = bounded_string_length(options[index],
                                              NVK_NVJITLINK_MAX_OPTION_BYTES);
        if (length == SIZE_MAX ||
            total > NVK_NVJITLINK_MAX_TOTAL_OPTION_BYTES - (length + 1u))
            return false;
        total += length + 1u;
    }
    return true;
}

nvJitLinkResult
__nvJitLinkCreate_12_9(nvJitLinkHandle *handle_out,
                       uint32_t num_options,
                       const char **options)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvk_nvjitlink_session *session = NULL;
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    nvJitLinkResult result;

    if (!handle_out)
        return NVJITLINK_ERROR_INVALID_INPUT;
    *handle_out = NULL;
    if (!validate_options(num_options, options))
        return NVJITLINK_ERROR_INVALID_INPUT;

    transport = nvk_nvjitlink_open(NULL, (const char *const *)options,
                                   num_options, &session, &response);
    if (transport != NVK_NVJITLINK_TRANSPORT_SUCCESS) {
        if (session)
            nvk_nvjitlink_abort(session);
        nvk_nvjitlink_response_clear(&response);
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (!valid_vendor_result(response.vendor_result)) {
        if (session)
            nvk_nvjitlink_abort(session);
        nvk_nvjitlink_response_clear(&response);
        return NVJITLINK_ERROR_INTERNAL;
    }
    result = (nvJitLinkResult)response.vendor_result;
    nvk_nvjitlink_response_clear(&response);
    if (!session)
        return result == NVJITLINK_SUCCESS ? NVJITLINK_ERROR_INTERNAL : result;

    handle = calloc(1, sizeof(*handle));
    if (!handle) {
        nvk_nvjitlink_abort(session);
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (pthread_mutex_init(&handle->call_mutex, NULL) != 0) {
        nvk_nvjitlink_abort(session);
        free(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    handle->session = session;

    if (pthread_mutex_lock(&g_handle_mutex) != 0) {
        nvk_nvjitlink_abort(session);
        (void)pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    handle->next = g_handles;
    g_handles = handle;
    (void)pthread_mutex_unlock(&g_handle_mutex);
    *handle_out = handle;
    return result;
}

nvJitLinkResult
__nvJitLinkAddData_12_9(nvJitLinkHandle candidate,
                        nvJitLinkInputType input_type,
                        const void *data,
                        size_t size,
                        const char *name)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    nvJitLinkResult result = lock_handle(candidate, &handle);

    if (result != NVJITLINK_SUCCESS)
        return result;
    if (!handle->session) {
        unlock_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (!data || size == 0 || size > NVK_NVJITLINK_MAX_INPUT_BYTES) {
        set_local_diagnostic(handle, "nvJitLinkAddData received invalid input data");
        unlock_handle(handle);
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
    if (name && bounded_string_length(name,
                                      NVK_NVJITLINK_MAX_FILE_NAME_BYTES) == SIZE_MAX) {
        set_local_diagnostic(handle, "nvJitLinkAddData received an invalid input name");
        unlock_handle(handle);
        return NVJITLINK_ERROR_INVALID_INPUT;
    }

    transport = nvk_nvjitlink_add_data(handle->session, (int32_t)input_type,
                                       data, size, name, &response);
    result = map_transport_result(handle, transport, &response, true);
    nvk_nvjitlink_response_clear(&response);
    unlock_handle(handle);
    return result;
}

nvJitLinkResult
__nvJitLinkAddFile_12_9(nvJitLinkHandle candidate,
                        nvJitLinkInputType input_type,
                        const char *file_name)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    nvJitLinkResult result = lock_handle(candidate, &handle);

    if (result != NVJITLINK_SUCCESS)
        return result;
    if (!handle->session) {
        unlock_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (bounded_string_length(file_name,
                              NVK_NVJITLINK_MAX_FILE_NAME_BYTES) == SIZE_MAX) {
        set_local_diagnostic(handle, "nvJitLinkAddFile received an invalid file name");
        unlock_handle(handle);
        return NVJITLINK_ERROR_INVALID_INPUT;
    }

    transport = nvk_nvjitlink_add_file(handle->session, (int32_t)input_type,
                                       file_name, &response);
    result = map_transport_result(handle, transport, &response, true);
    nvk_nvjitlink_response_clear(&response);
    unlock_handle(handle);
    return result;
}

nvJitLinkResult
__nvJitLinkComplete_12_9(nvJitLinkHandle candidate)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    nvJitLinkResult result = lock_handle(candidate, &handle);

    if (result != NVJITLINK_SUCCESS)
        return result;
    if (!handle->session) {
        unlock_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    transport = nvk_nvjitlink_complete(handle->session, &response);
    result = map_transport_result(handle, transport, &response, true);
    nvk_nvjitlink_response_clear(&response);
    unlock_handle(handle);
    return result;
}

static nvJitLinkResult
get_size(nvJitLinkHandle candidate,
         enum nvk_nvjitlink_blob blob,
         size_t *size_out)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    size_t size = 0;
    nvJitLinkResult result;

    if (!size_out)
        return NVJITLINK_ERROR_INVALID_INPUT;
    result = lock_handle(candidate, &handle);
    if (result != NVJITLINK_SUCCESS)
        return result;
    if (blob == NVK_NVJITLINK_BLOB_ERROR_LOG &&
        handle->has_transport_diagnostic) {
        *size_out = handle->transport_diagnostic_size;
        unlock_handle(handle);
        return NVJITLINK_SUCCESS;
    }
    if (!handle->session) {
        unlock_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    transport = nvk_nvjitlink_get_size(handle->session, blob, &size, &response);
    result = map_transport_result(handle, transport, &response, false);
    if (result == NVJITLINK_SUCCESS) {
        size_t limit = (blob == NVK_NVJITLINK_BLOB_ERROR_LOG ||
                        blob == NVK_NVJITLINK_BLOB_INFO_LOG)
                           ? NVK_NVJITLINK_MAX_LOG_BYTES
                           : (blob == NVK_NVJITLINK_BLOB_PTX
                                  ? NVK_NVJITLINK_MAX_PTX_BYTES
                                  : NVK_NVJITLINK_MAX_CUBIN_BYTES);
        if (size > limit) {
            set_local_diagnostic(handle, "nvJitLink worker returned an oversized output");
            result = NVJITLINK_ERROR_INTERNAL;
        } else {
            *size_out = size;
        }
    }
    nvk_nvjitlink_response_clear(&response);
    unlock_handle(handle);
    return result;
}

static nvJitLinkResult
get_blob(nvJitLinkHandle candidate,
         enum nvk_nvjitlink_blob blob,
         void *destination)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    nvJitLinkResult result;

    if (!destination)
        return NVJITLINK_ERROR_INVALID_INPUT;
    result = lock_handle(candidate, &handle);
    if (result != NVJITLINK_SUCCESS)
        return result;
    if (blob == NVK_NVJITLINK_BLOB_ERROR_LOG &&
        handle->has_transport_diagnostic) {
        memcpy(destination, handle->transport_diagnostic,
               handle->transport_diagnostic_size);
        unlock_handle(handle);
        return NVJITLINK_SUCCESS;
    }
    if (!handle->session) {
        unlock_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }

    transport = nvk_nvjitlink_get_blob(handle->session, blob, &response);
    result = map_transport_result(handle, transport, &response, false);
    if (result == NVJITLINK_SUCCESS) {
        size_t limit = (blob == NVK_NVJITLINK_BLOB_ERROR_LOG ||
                        blob == NVK_NVJITLINK_BLOB_INFO_LOG)
                           ? NVK_NVJITLINK_MAX_LOG_BYTES
                           : (blob == NVK_NVJITLINK_BLOB_PTX
                                  ? NVK_NVJITLINK_MAX_PTX_BYTES
                                  : NVK_NVJITLINK_MAX_CUBIN_BYTES);
        if (response.byte_count > limit ||
            (response.byte_count != 0 && !response.bytes)) {
            set_local_diagnostic(handle, "nvJitLink worker returned an invalid output buffer");
            result = NVJITLINK_ERROR_INTERNAL;
        } else if (blob != NVK_NVJITLINK_BLOB_CUBIN &&
                   response.byte_count != 0 &&
                   ((const char *)response.bytes)[response.byte_count - 1u] != '\0') {
            set_local_diagnostic(handle, "nvJitLink worker returned an unterminated text result");
            result = NVJITLINK_ERROR_INTERNAL;
        } else if (response.byte_count != 0) {
            memcpy(destination, response.bytes, response.byte_count);
        } else if (blob == NVK_NVJITLINK_BLOB_ERROR_LOG ||
                   blob == NVK_NVJITLINK_BLOB_INFO_LOG) {
            /* NVIDIA's 12.9 getter writes an empty C string even when the
             * corresponding size query reports zero. */
            ((char *)destination)[0] = '\0';
        }
    }
    nvk_nvjitlink_response_clear(&response);
    unlock_handle(handle);
    return result;
}

nvJitLinkResult
__nvJitLinkGetLinkedCubinSize_12_9(nvJitLinkHandle handle, size_t *size)
{
    return get_size(handle, NVK_NVJITLINK_BLOB_CUBIN, size);
}

nvJitLinkResult
__nvJitLinkGetLinkedCubin_12_9(nvJitLinkHandle handle, void *cubin)
{
    return get_blob(handle, NVK_NVJITLINK_BLOB_CUBIN, cubin);
}

nvJitLinkResult
__nvJitLinkGetLinkedPtxSize_12_9(nvJitLinkHandle handle, size_t *size)
{
    return get_size(handle, NVK_NVJITLINK_BLOB_PTX, size);
}

nvJitLinkResult
__nvJitLinkGetLinkedPtx_12_9(nvJitLinkHandle handle, char *ptx)
{
    return get_blob(handle, NVK_NVJITLINK_BLOB_PTX, ptx);
}

nvJitLinkResult
__nvJitLinkGetErrorLogSize_12_9(nvJitLinkHandle handle, size_t *size)
{
    return get_size(handle, NVK_NVJITLINK_BLOB_ERROR_LOG, size);
}

nvJitLinkResult
__nvJitLinkGetErrorLog_12_9(nvJitLinkHandle handle, char *log)
{
    return get_blob(handle, NVK_NVJITLINK_BLOB_ERROR_LOG, log);
}

nvJitLinkResult
__nvJitLinkGetInfoLogSize_12_9(nvJitLinkHandle handle, size_t *size)
{
    return get_size(handle, NVK_NVJITLINK_BLOB_INFO_LOG, size);
}

nvJitLinkResult
__nvJitLinkGetInfoLog_12_9(nvJitLinkHandle handle, char *log)
{
    return get_blob(handle, NVK_NVJITLINK_BLOB_INFO_LOG, log);
}

nvJitLinkResult
__nvJitLinkDestroy_12_9(nvJitLinkHandle *handle_pointer)
{
    struct nvk_nvjitlink_response response = {0};
    struct nvJitLink *handle;
    enum nvk_nvjitlink_transport_status transport;
    nvJitLinkResult result;

    if (!handle_pointer || !*handle_pointer)
        return NVJITLINK_ERROR_INVALID_INPUT;
    if (pthread_mutex_lock(&g_handle_mutex) != 0)
        return NVJITLINK_ERROR_INTERNAL;
    handle = find_handle_locked(*handle_pointer);
    if (!handle || handle->closing) {
        (void)pthread_mutex_unlock(&g_handle_mutex);
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
    handle->closing = true;
    while (handle->active_calls != 0) {
        if (pthread_cond_wait(&g_handle_idle, &g_handle_mutex) != 0) {
            handle->closing = false;
            (void)pthread_mutex_unlock(&g_handle_mutex);
            return NVJITLINK_ERROR_INTERNAL;
        }
    }
    (void)pthread_mutex_unlock(&g_handle_mutex);

    if (!handle->session) {
        if (!unlink_handle(handle))
            return NVJITLINK_ERROR_INTERNAL;
        *handle_pointer = NULL;
        free_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }

    transport = nvk_nvjitlink_destroy(handle->session, &response);
    result = map_transport_result(handle, transport, &response, false);
    nvk_nvjitlink_response_clear(&response);
    if (!handle->session) {
        if (!unlink_handle(handle))
            return NVJITLINK_ERROR_INTERNAL;
        *handle_pointer = NULL;
        free_handle(handle);
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (result != NVJITLINK_SUCCESS) {
        if (pthread_mutex_lock(&g_handle_mutex) == 0) {
            handle->closing = false;
            (void)pthread_cond_broadcast(&g_handle_idle);
            (void)pthread_mutex_unlock(&g_handle_mutex);
        }
        return result;
    }

    if (!unlink_handle(handle)) {
        handle->closing = false;
        return NVJITLINK_ERROR_INTERNAL;
    }
    handle->session = NULL;
    *handle_pointer = NULL;
    free_handle(handle);
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult
nvJitLinkVersion(unsigned int *major, unsigned int *minor)
{
    struct nvk_nvjitlink_response response = {0};
    enum nvk_nvjitlink_transport_status transport;
    unsigned int queried_major = 0;
    unsigned int queried_minor = 0;
    nvJitLinkResult result;

    if (!major || !minor)
        return NVJITLINK_ERROR_INVALID_INPUT;
    transport = nvk_nvjitlink_version(NULL, &queried_major, &queried_minor,
                                      &response);
    if (transport != NVK_NVJITLINK_TRANSPORT_SUCCESS) {
        nvk_nvjitlink_response_clear(&response);
        return NVJITLINK_ERROR_INTERNAL;
    }
    if (!valid_vendor_result(response.vendor_result)) {
        nvk_nvjitlink_response_clear(&response);
        return NVJITLINK_ERROR_INTERNAL;
    }
    result = (nvJitLinkResult)response.vendor_result;
    if (result == NVJITLINK_SUCCESS) {
        *major = queried_major;
        *minor = queried_minor;
    }
    nvk_nvjitlink_response_clear(&response);
    return result;
}

/* NVIDIA's ELF library also exposes these unversioned entry points. The
 * official header's ordinary spellings are inline, but exporting aliases
 * keeps dlsym/ctypes callers compatible with that library surface. */
nvJitLinkResult
nvJitLinkCreate(nvJitLinkHandle *handle, uint32_t num_options,
                const char **options)
{
    return __nvJitLinkCreate_12_9(handle, num_options, options);
}

nvJitLinkResult
nvJitLinkDestroy(nvJitLinkHandle *handle)
{
    return __nvJitLinkDestroy_12_9(handle);
}

nvJitLinkResult
nvJitLinkAddData(nvJitLinkHandle handle, nvJitLinkInputType input_type,
                 const void *data, size_t size, const char *name)
{
    return __nvJitLinkAddData_12_9(handle, input_type, data, size, name);
}

nvJitLinkResult
nvJitLinkAddFile(nvJitLinkHandle handle, nvJitLinkInputType input_type,
                 const char *file_name)
{
    return __nvJitLinkAddFile_12_9(handle, input_type, file_name);
}

nvJitLinkResult
nvJitLinkComplete(nvJitLinkHandle handle)
{
    return __nvJitLinkComplete_12_9(handle);
}

nvJitLinkResult
nvJitLinkGetLinkedCubinSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetLinkedCubinSize_12_9(handle, size);
}

nvJitLinkResult
nvJitLinkGetLinkedCubin(nvJitLinkHandle handle, void *cubin)
{
    return __nvJitLinkGetLinkedCubin_12_9(handle, cubin);
}

nvJitLinkResult
nvJitLinkGetLinkedPtxSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetLinkedPtxSize_12_9(handle, size);
}

nvJitLinkResult
nvJitLinkGetLinkedPtx(nvJitLinkHandle handle, char *ptx)
{
    return __nvJitLinkGetLinkedPtx_12_9(handle, ptx);
}

nvJitLinkResult
nvJitLinkGetErrorLogSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetErrorLogSize_12_9(handle, size);
}

nvJitLinkResult
nvJitLinkGetErrorLog(nvJitLinkHandle handle, char *log)
{
    return __nvJitLinkGetErrorLog_12_9(handle, log);
}

nvJitLinkResult
nvJitLinkGetInfoLogSize(nvJitLinkHandle handle, size_t *size)
{
    return __nvJitLinkGetInfoLogSize_12_9(handle, size);
}

nvJitLinkResult
nvJitLinkGetInfoLog(nvJitLinkHandle handle, char *log)
{
    return __nvJitLinkGetInfoLog_12_9(handle, log);
}
