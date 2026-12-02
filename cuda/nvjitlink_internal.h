#ifndef NVK_NVJITLINK_INTERNAL_H
#define NVK_NVJITLINK_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nvk_nvjitlink_session;

enum nvk_nvjitlink_transport_status {
    NVK_NVJITLINK_TRANSPORT_SUCCESS = 0,
    NVK_NVJITLINK_TRANSPORT_ERROR = 1,
    NVK_NVJITLINK_TRANSPORT_OUT_OF_MEMORY = 2,
    NVK_NVJITLINK_TRANSPORT_TIMEOUT = 3
};

enum nvk_nvjitlink_blob {
    NVK_NVJITLINK_BLOB_CUBIN = 0,
    NVK_NVJITLINK_BLOB_PTX = 1,
    NVK_NVJITLINK_BLOB_ERROR_LOG = 2,
    NVK_NVJITLINK_BLOB_INFO_LOG = 3
};

/* Bounds shared with the worker wire parser and the public API shim. */
#define NVK_NVJITLINK_MAX_OPTIONS 1024u
#define NVK_NVJITLINK_MAX_OPTION_BYTES 65536u
#define NVK_NVJITLINK_MAX_TOTAL_OPTION_BYTES ((size_t)1024u * 1024u)
#define NVK_NVJITLINK_MAX_INPUTS 1024u
#define NVK_NVJITLINK_MAX_INPUT_BYTES ((size_t)512u * 1024u * 1024u)
#define NVK_NVJITLINK_MAX_TOTAL_INPUT_BYTES ((size_t)1024u * 1024u * 1024u)
#define NVK_NVJITLINK_MAX_FILE_NAME_BYTES 16384u
#define NVK_NVJITLINK_MAX_CUBIN_BYTES ((size_t)1024u * 1024u * 1024u)
#define NVK_NVJITLINK_MAX_PTX_BYTES ((size_t)1024u * 1024u * 1024u)
#define NVK_NVJITLINK_MAX_LOG_BYTES ((size_t)16u * 1024u * 1024u)
#define NVK_NVJITLINK_WORKER_TIMEOUT_SECONDS 300

/*
 * `vendor_result` is valid when a transport operation returns SUCCESS and is
 * exactly the value returned by the NVIDIA nvJitLink call. Transport errors
 * set it to -1 and may provide a NUL-terminated diagnostic. `bytes` is owned
 * by this response and is released by nvk_nvjitlink_response_clear(). Caller
 * must pass a zero-initialized response object and clear it after use.
 */
struct nvk_nvjitlink_response {
    int32_t vendor_result;
    void *bytes;
    size_t byte_count;
    char *diagnostic;
    size_t diagnostic_size;
};

/*
 * A session owns a persistent isolated worker and one genuine NVIDIA
 * nvJitLinkHandle. Options and input bytes are copied before the call returns;
 * input data remains alive in the worker until destroy. The library path must
 * be an absolute path to a compatible x86_64 Linux libnvJitLink.so.12. A NULL
 * path selects NVK_CUDA_NVJITLINK, or the pinned per-user 12.9.86 cache path.
 */
enum nvk_nvjitlink_transport_status
nvk_nvjitlink_open(const char *library_path,
                   const char *const *options,
                   size_t option_count,
                   struct nvk_nvjitlink_session **out_session,
                   struct nvk_nvjitlink_response *response);

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_add_data(struct nvk_nvjitlink_session *session,
                       int32_t input_type,
                       const void *data,
                       size_t size,
                       const char *name,
                       struct nvk_nvjitlink_response *response);

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_add_file(struct nvk_nvjitlink_session *session,
                       int32_t input_type,
                       const char *path,
                       struct nvk_nvjitlink_response *response);

enum nvk_nvjitlink_transport_status
nvk_nvjitlink_complete(struct nvk_nvjitlink_session *session,
                       struct nvk_nvjitlink_response *response);

/* Queries call the matching NVIDIA size API and return its exact status. */
enum nvk_nvjitlink_transport_status
nvk_nvjitlink_get_size(struct nvk_nvjitlink_session *session,
                       enum nvk_nvjitlink_blob blob,
                       size_t *size,
                       struct nvk_nvjitlink_response *response);

/*
 * Fetches a complete vendor blob using the matching size/get APIs. The
 * returned bytes are owned by `response`; the API shim copies them into the
 * caller's destination buffer.
 */
enum nvk_nvjitlink_transport_status
nvk_nvjitlink_get_blob(struct nvk_nvjitlink_session *session,
                       enum nvk_nvjitlink_blob blob,
                       struct nvk_nvjitlink_response *response);

/* A successful vendor destroy shuts down and frees the session. A genuine
 * vendor error leaves the session alive so the caller can retry. */
enum nvk_nvjitlink_transport_status
nvk_nvjitlink_destroy(struct nvk_nvjitlink_session *session,
                      struct nvk_nvjitlink_response *response);

/* A terminal transport failure makes the session unusable; abort always
 * kills/reaps the worker without another vendor call and frees the session.
 * Callers must not issue any session operation after ERROR, OUT_OF_MEMORY, or
 * TIMEOUT; only abort is valid after those transport statuses. */
void nvk_nvjitlink_abort(struct nvk_nvjitlink_session *session);

/* Runs nvJitLinkVersion in an isolated short-lived worker. */
enum nvk_nvjitlink_transport_status
nvk_nvjitlink_version(const char *library_path,
                      unsigned int *major,
                      unsigned int *minor,
                      struct nvk_nvjitlink_response *response);

void nvk_nvjitlink_response_clear(struct nvk_nvjitlink_response *response);

#ifdef __cplusplus
}
#endif

#endif
