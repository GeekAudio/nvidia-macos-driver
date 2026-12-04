#ifndef NVK_NVRTC_VENDOR_H
#define NVK_NVRTC_VENDOR_H

#include "../nvrtc_compile_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Isolated worker state; zero-initialize before calling open. */
struct nvk_nvrtc_vendor_context {
    void *implementation;
};

/* Both library paths are mandatory absolute paths to one matched SDK build. */
enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_open(struct nvk_nvrtc_vendor_context *context,
                      const char *libnvrtc_path,
                      const char *builtins_path,
                      char *error, size_t error_capacity);

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_query_version(struct nvk_nvrtc_vendor_context *context,
                               struct nvk_nvrtc_reply *reply);

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_query_supported_archs(
    struct nvk_nvrtc_vendor_context *context,
    struct nvk_nvrtc_reply *reply);
enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_query_pch_heap_size(
    struct nvk_nvrtc_vendor_context *context,
    struct nvk_nvrtc_reply *reply);
enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_set_pch_heap_size(
    struct nvk_nvrtc_vendor_context *context, size_t size,
    struct nvk_nvrtc_reply *reply);

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_compile(struct nvk_nvrtc_vendor_context *context,
                         const struct nvk_nvrtc_compile_request *request,
                         struct nvk_nvrtc_reply *reply,
                         int callback_socket_fd);

enum nvk_nvrtc_transport_status
nvk_nvrtc_vendor_add_name_expression(
    struct nvk_nvrtc_vendor_context *context,
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply);

void nvk_nvrtc_vendor_close(struct nvk_nvrtc_vendor_context *context);

#ifdef __cplusplus
}
#endif

#endif
