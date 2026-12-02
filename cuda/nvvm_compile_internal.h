#ifndef NVK_NVVM_COMPILE_INTERNAL_H
#define NVK_NVVM_COMPILE_INTERNAL_H

#include "include/nvvm.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVK_NVVM_MAX_MODULES 1024u
#define NVK_NVVM_MAX_IR_BYTES ((size_t)128u * 1024u * 1024u)
#define NVK_NVVM_MAX_OPTIONS 128u
#define NVK_NVVM_MAX_OPTION_BYTES 4096u
#define NVK_NVVM_MAX_NAME_BYTES 4096u
#define NVK_NVVM_MAX_RESULT_BYTES ((size_t)256u * 1024u * 1024u)
#define NVK_NVVM_MAX_LOG_BYTES ((size_t)4u * 1024u * 1024u)

enum nvk_nvvm_backend_action {
    NVK_NVVM_BACKEND_VERIFY = 0,
    NVK_NVVM_BACKEND_COMPILE = 1
};

enum nvk_nvvm_transport_status {
    NVK_NVVM_TRANSPORT_SUCCESS = 0,
    NVK_NVVM_TRANSPORT_ERROR = 1,
    NVK_NVVM_TRANSPORT_OUT_OF_MEMORY = 2,
    NVK_NVVM_TRANSPORT_TIMEOUT = 3
};

struct nvk_nvvm_backend_module {
    const char *data;
    size_t size;
    const char *name;
    int lazy;
};

struct nvk_nvvm_backend_request {
    enum nvk_nvvm_backend_action action;
    const struct nvk_nvvm_backend_module *modules;
    size_t module_count;
    const char *const *options;
    size_t option_count;
};

struct nvk_nvvm_backend_reply {
    /* Worker NVVM status, valid only when transport returns SUCCESS. */
    nvvmResult status;
    /* COMPILE result bytes (PTX by default), including the final NUL. */
    char *result;
    size_t result_size;
    /* Compiler/verifier log bytes including the final NUL. */
    char *log;
    size_t log_size;
};

/*
 * Inputs are borrowed for the duration of the call. On return, result/log
 * ownership belongs to the caller and must be released with free_reply.
 * Return transport/protocol status; reply->status is the selected compiler's
 * NVVM status only when the transport return is SUCCESS. On transport errors,
 * the reply may carry a diagnostic log but has no result.
 */
enum nvk_nvvm_transport_status
nvk_nvvm_backend_run(const struct nvk_nvvm_backend_request *request,
                     struct nvk_nvvm_backend_reply *reply);
void nvk_nvvm_backend_free_reply(struct nvk_nvvm_backend_reply *reply);

/* out_versions order: NVVM major/minor, IR major/minor, debug major/minor. */
enum nvk_nvvm_transport_status
nvk_nvvm_backend_query_versions(int out_versions[6]);

#ifdef __cplusplus
}
#endif

#endif
