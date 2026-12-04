#ifndef NVK_NVRTC_COMPILE_INTERNAL_H
#define NVK_NVRTC_COMPILE_INTERNAL_H

#include <nvrtc.h>

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVK_NVRTC_MAX_SOURCE_BYTES ((size_t)64u * 1024u * 1024u)
#define NVK_NVRTC_MAX_HEADER_COUNT 256u
#define NVK_NVRTC_MAX_HEADER_BYTES ((size_t)64u * 1024u * 1024u)
#define NVK_NVRTC_MAX_HEADER_NAME_BYTES 4096u
#define NVK_NVRTC_MAX_PROGRAM_NAME_BYTES 4096u
#define NVK_NVRTC_MAX_OPTIONS 256u
#define NVK_NVRTC_MAX_OPTION_BYTES 16384u
#define NVK_NVRTC_MAX_TOTAL_OPTION_BYTES ((size_t)2u * 1024u * 1024u)
#define NVK_NVRTC_MAX_NAME_EXPRESSIONS 256u
#define NVK_NVRTC_MAX_NAME_EXPRESSION_BYTES 16384u
#define NVK_NVRTC_MAX_SUPPORTED_ARCHS 256u
#define NVK_NVRTC_MAX_PTX_BYTES ((size_t)128u * 1024u * 1024u)
#define NVK_NVRTC_MAX_CUBIN_BYTES ((size_t)128u * 1024u * 1024u)
#define NVK_NVRTC_MAX_LTOIR_BYTES ((size_t)128u * 1024u * 1024u)
#define NVK_NVRTC_MAX_NVVM_BYTES ((size_t)128u * 1024u * 1024u)
#define NVK_NVRTC_MAX_OPTIXIR_BYTES ((size_t)128u * 1024u * 1024u)
#define NVK_NVRTC_MAX_LOG_BYTES ((size_t)8u * 1024u * 1024u)
#define NVK_NVRTC_WORKER_TIMEOUT_SECONDS 180
#define NVK_NVRTC_STATUS_NOT_CALLED ((nvrtcResult)-1)

struct nvk_nvrtc_header_input {
    const char *name;
    size_t name_size;
    const char *source;
    size_t source_size;
};

struct nvk_nvrtc_compile_request {
    const char *program_name;
    size_t program_name_size;
    bool program_name_is_null;
    const char *source;
    size_t source_size;
    /* Host-cached NVRTC process-global policy, reapplied by each worker. */
    size_t pch_heap_size;
    const struct nvk_nvrtc_header_input *headers;
    size_t header_count;
    const char *const *options;
    const size_t *option_sizes;
    size_t option_count;
    const char *const *name_expressions;
    const size_t *name_expression_sizes;
    size_t name_expression_count;
    /* Local-only callback state; only the enabled bit crosses the worker wire. */
    bool flow_callback_enabled;
    int (*flow_callback)(void *, void *);
    void *flow_payload;
};

enum nvk_nvrtc_operation {
    NVK_NVRTC_OPERATION_QUERY_VERSION = 0,
    NVK_NVRTC_OPERATION_COMPILE = 1,
    NVK_NVRTC_OPERATION_ADD_NAME_EXPRESSION = 2,
    NVK_NVRTC_OPERATION_QUERY_SUPPORTED_ARCHS = 3,
    NVK_NVRTC_OPERATION_QUERY_PCH_HEAP_SIZE = 4,
    NVK_NVRTC_OPERATION_SET_PCH_HEAP_SIZE = 5
};

enum nvk_nvrtc_transport_status {
    NVK_NVRTC_TRANSPORT_SUCCESS = 0,
    NVK_NVRTC_TRANSPORT_ERROR = 1,
    NVK_NVRTC_TRANSPORT_OUT_OF_MEMORY = 2,
    NVK_NVRTC_TRANSPORT_TIMEOUT = 3
};

struct nvk_nvrtc_lowered_name {
    nvrtcResult add_status;
    nvrtcResult status;
    char *value;
    size_t size;
};

struct nvk_nvrtc_reply {
    nvrtcResult status;
    int version_major;
    int version_minor;
    nvrtcResult arch_count_status;
    nvrtcResult arch_list_status;
    int supported_arch_count;
    int *supported_arches;
    size_t supported_arch_list_count;
    nvrtcResult ptx_status;
    nvrtcResult ptx_get_status;
    char *ptx;
    size_t ptx_size;
    size_t ptx_data_size;
    nvrtcResult cubin_status;
    nvrtcResult cubin_get_status;
    char *cubin;
    size_t cubin_size;
    size_t cubin_data_size;
    nvrtcResult ltoir_status;
    nvrtcResult ltoir_get_status;
    char *ltoir;
    size_t ltoir_size;
    size_t ltoir_data_size;
    nvrtcResult nvvm_status;
    nvrtcResult nvvm_get_status;
    char *nvvm;
    size_t nvvm_size;
    size_t nvvm_data_size;
    nvrtcResult optixir_status;
    nvrtcResult optixir_get_status;
    char *optixir;
    size_t optixir_size;
    size_t optixir_data_size;
    nvrtcResult pch_create_status;
    nvrtcResult pch_heap_size_required_status;
    size_t pch_heap_size_required;
    size_t pch_heap_size;
    nvrtcResult log_status;
    nvrtcResult log_get_status;
    char *log;
    size_t log_size;
    size_t log_data_size;
    struct nvk_nvrtc_lowered_name *lowered_names;
    size_t lowered_name_count;
};

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_query_version(struct nvk_nvrtc_reply *reply);

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_query_supported_archs(struct nvk_nvrtc_reply *reply);
enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_query_pch_heap_size(struct nvk_nvrtc_reply *reply);
enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_set_pch_heap_size(size_t size,
                                    struct nvk_nvrtc_reply *reply);

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_compile(const struct nvk_nvrtc_compile_request *request,
                          struct nvk_nvrtc_reply *reply);

enum nvk_nvrtc_transport_status
nvk_nvrtc_backend_add_name_expression(
    const struct nvk_nvrtc_compile_request *request,
    struct nvk_nvrtc_reply *reply);

void nvk_nvrtc_backend_free_reply(struct nvk_nvrtc_reply *reply);

#ifdef __cplusplus
}
#endif

#endif
