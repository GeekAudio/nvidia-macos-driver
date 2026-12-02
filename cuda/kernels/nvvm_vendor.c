#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "nvvm_engine.h"
#include "nvvm_locale.h"

#include "../../dlss/elfhost.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

typedef const char *(*nvvm_get_error_string_fn)(nvvmResult);
typedef nvvmResult (*nvvm_version_fn)(int *, int *);
typedef nvvmResult (*nvvm_ir_version_fn)(int *, int *, int *, int *);
typedef nvvmResult (*nvvm_create_program_fn)(nvvmProgram *);
typedef nvvmResult (*nvvm_destroy_program_fn)(nvvmProgram *);
typedef nvvmResult (*nvvm_add_module_fn)(nvvmProgram, const char *, size_t,
                                         const char *);
typedef nvvmResult (*nvvm_run_program_fn)(nvvmProgram, int, const char **);
typedef nvvmResult (*nvvm_get_size_fn)(nvvmProgram, size_t *);
typedef nvvmResult (*nvvm_get_buffer_fn)(nvvmProgram, char *);

struct nvvm_vendor_api {
    nvvm_get_error_string_fn get_error_string;
    nvvm_version_fn version;
    nvvm_ir_version_fn ir_version;
    nvvm_create_program_fn create_program;
    nvvm_destroy_program_fn destroy_program;
    nvvm_add_module_fn add_module;
    nvvm_add_module_fn lazy_add_module;
    nvvm_run_program_fn compile_program;
    nvvm_run_program_fn verify_program;
    nvvm_get_size_fn get_result_size;
    nvvm_get_buffer_fn get_result;
    nvvm_get_size_fn get_log_size;
    nvvm_get_buffer_fn get_log;
};

static pthread_mutex_t g_nvvm_lock = PTHREAD_MUTEX_INITIALIZER;
static elfhost_module *g_nvvm_module;
static struct nvvm_vendor_api g_nvvm_api;
static char g_nvvm_path[PATH_MAX];
static bool g_nvvm_load_failed;
static char g_nvvm_load_error[512];
static struct nvk_nvvm_locale_context g_nvvm_locale;
static bool g_nvvm_locale_initialized;

static void destroy_nvvm_locale_locked(void)
{
    if (!g_nvvm_locale_initialized)
        return;
    nvk_nvvm_locale_destroy(&g_nvvm_locale);
    memset(&g_nvvm_locale, 0, sizeof(g_nvvm_locale));
    g_nvvm_locale_initialized = false;
}

static nvvmResult initialize_nvvm_locale_locked(void)
{
    if (g_nvvm_locale_initialized)
        return NVVM_SUCCESS;
    memset(&g_nvvm_locale, 0, sizeof(g_nvvm_locale));
    errno = 0;
    if (nvk_nvvm_locale_init(&g_nvvm_locale) != 0) {
        int error = errno;
        (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                       "could not initialize the NVIDIA NVVM C-locale bridge: %s",
                       error ? strerror(error) : "initialization failed");
        destroy_nvvm_locale_locked();
        return error == ENOMEM ? NVVM_ERROR_OUT_OF_MEMORY
                               : NVVM_ERROR_COMPILATION;
    }
    g_nvvm_locale_initialized = true;
    return NVVM_SUCCESS;
}

static void set_reply_log(struct nvk_nvvm_backend_reply *reply,
                          const char *format, ...)
{
    if (!reply || reply->log)
        return;
    va_list args;
    va_start(args, format);
    va_list copy;
    va_copy(copy, args);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(args);
        return;
    }
    size_t length = (size_t)needed;
    if (length >= NVK_NVVM_MAX_LOG_BYTES)
        length = NVK_NVVM_MAX_LOG_BYTES - 1u;
    char *log = malloc(length + 1u);
    if (!log) {
        va_end(args);
        return;
    }
    (void)vsnprintf(log, length + 1u, format, args);
    va_end(args);
    reply->log = log;
    reply->log_size = length + 1u;
}

static bool load_symbol(elfhost_module *module, const char *name, void *out,
                        size_t out_size)
{
    void *symbol = elfhost_sym(module, name);
    if (!symbol || out_size != sizeof(symbol))
        return false;
    memcpy(out, &symbol, out_size);
    return true;
}

static nvvmResult ensure_nvvm_loaded_locked(void)
{
    const char *configured_path = getenv("NVK_CUDA_LIBNVVM");
    if (!configured_path || configured_path[0] != '/') {
        (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                       "NVK_CUDA_LIBNVVM must name an absolute NVIDIA libNVVM path");
        return NVVM_ERROR_INVALID_INPUT;
    }

    char canonical_path[PATH_MAX];
    if (strnlen(configured_path, sizeof(canonical_path)) >= sizeof(canonical_path) ||
        !realpath(configured_path, canonical_path)) {
        (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                       "could not resolve the configured NVK_CUDA_LIBNVVM path");
        return NVVM_ERROR_INVALID_INPUT;
    }
    struct stat info;
    if (stat(canonical_path, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                       "the configured NVK_CUDA_LIBNVVM path is not a regular file");
        return NVVM_ERROR_INVALID_INPUT;
    }

    if (g_nvvm_module) {
        if (strcmp(canonical_path, g_nvvm_path) != 0) {
            (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                           "NVK_CUDA_LIBNVVM changed after the vendor backend was loaded");
            return NVVM_ERROR_INVALID_INPUT;
        }
        return initialize_nvvm_locale_locked();
    }
    if (g_nvvm_load_failed)
        return NVVM_ERROR_COMPILATION;

    nvvmResult locale_status = initialize_nvvm_locale_locked();
    if (locale_status != NVVM_SUCCESS)
        return locale_status;

    char error[sizeof(g_nvvm_load_error)] = {0};
    elfhost_module *module = elfhost_load_with_overrides(
        canonical_path, nvk_nvvm_locale_resolve, &g_nvvm_locale,
        error, sizeof(error));
    if (!module) {
        destroy_nvvm_locale_locked();
        g_nvvm_load_failed = true;
        (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                       "elfhost could not load the configured NVIDIA libNVVM: %s",
                       error[0] ? error : "unknown loader error");
        return NVVM_ERROR_COMPILATION;
    }
    int unresolved = elfhost_unresolved(module);
    if (unresolved != 0) {
        destroy_nvvm_locale_locked();
        g_nvvm_load_failed = true;
        (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error),
                       "elfhost could not resolve %d libNVVM imports", unresolved);
        return NVVM_ERROR_COMPILATION;
    }

    struct nvvm_vendor_api api = {0};
#define LOAD_NVVM_SYMBOL(field, symbol_name) \
    do { \
        if (!load_symbol(module, symbol_name, &api.field, sizeof(api.field))) { \
            destroy_nvvm_locale_locked(); \
            g_nvvm_load_failed = true; \
            (void)snprintf(g_nvvm_load_error, sizeof(g_nvvm_load_error), \
                           "configured libNVVM is missing public export %s", \
                           symbol_name); \
            return NVVM_ERROR_COMPILATION; \
        } \
    } while (0)
    LOAD_NVVM_SYMBOL(get_error_string, "nvvmGetErrorString");
    LOAD_NVVM_SYMBOL(version, "nvvmVersion");
    LOAD_NVVM_SYMBOL(ir_version, "nvvmIRVersion");
    LOAD_NVVM_SYMBOL(create_program, "nvvmCreateProgram");
    LOAD_NVVM_SYMBOL(destroy_program, "nvvmDestroyProgram");
    LOAD_NVVM_SYMBOL(add_module, "nvvmAddModuleToProgram");
    LOAD_NVVM_SYMBOL(lazy_add_module, "nvvmLazyAddModuleToProgram");
    LOAD_NVVM_SYMBOL(compile_program, "nvvmCompileProgram");
    LOAD_NVVM_SYMBOL(verify_program, "nvvmVerifyProgram");
    LOAD_NVVM_SYMBOL(get_result_size, "nvvmGetCompiledResultSize");
    LOAD_NVVM_SYMBOL(get_result, "nvvmGetCompiledResult");
    LOAD_NVVM_SYMBOL(get_log_size, "nvvmGetProgramLogSize");
    LOAD_NVVM_SYMBOL(get_log, "nvvmGetProgramLog");
#undef LOAD_NVVM_SYMBOL

    (void)snprintf(g_nvvm_path, sizeof(g_nvvm_path), "%s", canonical_path);
    g_nvvm_api = api;
    g_nvvm_module = module;
    g_nvvm_load_error[0] = '\0';
    return NVVM_SUCCESS;
}

nvvmResult nvk_vendor_nvvm_versions(int versions[6])
{
    if (!versions)
        return NVVM_ERROR_INVALID_INPUT;
    for (size_t i = 0; i < 6; ++i)
        versions[i] = -1;

    pthread_mutex_lock(&g_nvvm_lock);
    nvvmResult status = ensure_nvvm_loaded_locked();
    if (status == NVVM_SUCCESS) {
        int major = 0, minor = 0;
        int ir_major = 0, ir_minor = 0, debug_major = 0, debug_minor = 0;
        status = g_nvvm_api.version(&major, &minor);
        if (status == NVVM_SUCCESS)
            status = g_nvvm_api.ir_version(&ir_major, &ir_minor,
                                           &debug_major, &debug_minor);
        if (status == NVVM_SUCCESS) {
            versions[0] = major;
            versions[1] = minor;
            versions[2] = ir_major;
            versions[3] = ir_minor;
            versions[4] = debug_major;
            versions[5] = debug_minor;
        }
        destroy_nvvm_locale_locked();
    }
    pthread_mutex_unlock(&g_nvvm_lock);
    return status;
}

static nvvmResult validate_option_inputs(
    const struct nvk_nvvm_backend_request *request,
    const char **diagnostic)
{
    *diagnostic = NULL;
    if (request->option_count > NVK_NVVM_MAX_OPTIONS ||
        (request->option_count && !request->options)) {
        *diagnostic = "NVVM option list is invalid or exceeds the supported limit";
        return NVVM_ERROR_INVALID_INPUT;
    }
    for (size_t i = 0; i < request->option_count; ++i) {
        const char *option = request->options[i];
        if (!option) {
            *diagnostic = "NVVM option list contains a null string";
            return NVVM_ERROR_INVALID_INPUT;
        }
        size_t length = strnlen(option, NVK_NVVM_MAX_OPTION_BYTES + 1u);
        if (length > NVK_NVVM_MAX_OPTION_BYTES) {
            *diagnostic = "NVVM option exceeds the supported string limit";
            return NVVM_ERROR_INVALID_INPUT;
        }
    }
    return NVVM_SUCCESS;
}

static void capture_program_log(nvvmProgram program,
                                struct nvk_nvvm_backend_reply *reply,
                                nvvmResult primary_status)
{
    size_t size = 0;
    nvvmResult status = g_nvvm_api.get_log_size(program, &size);
    if (status == NVVM_SUCCESS && size > 0 && size <= NVK_NVVM_MAX_LOG_BYTES) {
        char *buffer = calloc(size, 1u);
        if (!buffer) {
            if (primary_status == NVVM_SUCCESS)
                reply->status = NVVM_ERROR_OUT_OF_MEMORY;
            return;
        }
        status = g_nvvm_api.get_log(program, buffer);
        if (status == NVVM_SUCCESS) {
            if (buffer[size - 1u] != '\0' ||
                (size > 1u && memchr(buffer, '\0', size - 1u) != NULL)) {
                free(buffer);
                if (primary_status == NVVM_SUCCESS)
                    reply->status = NVVM_ERROR_COMPILATION;
                set_reply_log(reply,
                              "NVIDIA NVVM returned a malformed program log");
                return;
            }
            reply->log = buffer;
            reply->log_size = size;
            return;
        }
        free(buffer);
    }
    if (primary_status == NVVM_SUCCESS) {
        reply->status = status == NVVM_SUCCESS ? NVVM_ERROR_COMPILATION : status;
        if (size > NVK_NVVM_MAX_LOG_BYTES)
            set_reply_log(reply, "NVIDIA NVVM program log exceeded the %zu-byte limit",
                          NVK_NVVM_MAX_LOG_BYTES);
    }
}

static void capture_compiled_result(nvvmProgram program,
                                    struct nvk_nvvm_backend_reply *reply)
{
    size_t size = 0;
    nvvmResult status = g_nvvm_api.get_result_size(program, &size);
    if (status != NVVM_SUCCESS) {
        reply->status = status;
        return;
    }
    if (size == 0 || size > NVK_NVVM_MAX_RESULT_BYTES) {
        reply->status = NVVM_ERROR_COMPILATION;
        set_reply_log(reply, "NVIDIA NVVM compiled result has an invalid size (%zu bytes)",
                      size);
        return;
    }
    char *buffer = calloc(size, 1u);
    if (!buffer) {
        reply->status = NVVM_ERROR_OUT_OF_MEMORY;
        return;
    }
    status = g_nvvm_api.get_result(program, buffer);
    if (status != NVVM_SUCCESS) {
        free(buffer);
        reply->status = status;
        return;
    }
    if (buffer[size - 1u] != '\0' ||
        (size > 1u && memchr(buffer, '\0', size - 1u) != NULL)) {
        free(buffer);
        reply->status = NVVM_ERROR_COMPILATION;
        set_reply_log(reply, "NVIDIA NVVM returned a malformed compiled result");
        return;
    }
    reply->result = buffer;
    reply->result_size = size;
}

static void set_vendor_error_log(struct nvk_nvvm_backend_reply *reply)
{
    if (reply->log || reply->status == NVVM_SUCCESS || !g_nvvm_api.get_error_string)
        return;
    const char *message = g_nvvm_api.get_error_string(reply->status);
    if (message && *message)
        set_reply_log(reply, "%s", message);
}

void nvk_vendor_nvvm_run(const struct nvk_nvvm_backend_request *request,
                         struct nvk_nvvm_backend_reply *reply)
{
    if (!reply)
        return;
    memset(reply, 0, sizeof(*reply));
    reply->status = NVVM_ERROR_INVALID_INPUT;
    if (!request) {
        set_reply_log(reply, "NVVM request is null");
        return;
    }
    if (request->action != NVK_NVVM_BACKEND_VERIFY &&
        request->action != NVK_NVVM_BACKEND_COMPILE) {
        set_reply_log(reply, "NVVM request has an invalid action");
        return;
    }
    if (request->module_count > NVK_NVVM_MAX_MODULES ||
        (request->module_count && !request->modules)) {
        set_reply_log(reply, "NVVM module list is invalid or exceeds the supported limit");
        return;
    }
    size_t total_ir_bytes = 0;
    for (size_t i = 0; i < request->module_count; ++i) {
        const struct nvk_nvvm_backend_module *module = &request->modules[i];
        if (!module->data || module->size == 0 || module->lazy < 0 || module->lazy > 1 ||
            module->size > NVK_NVVM_MAX_IR_BYTES - total_ir_bytes ||
            (module->name && strnlen(module->name, NVK_NVVM_MAX_NAME_BYTES + 1u) >
                                 NVK_NVVM_MAX_NAME_BYTES)) {
            set_reply_log(reply, "NVVM module input is invalid or exceeds the supported limit");
            return;
        }
        total_ir_bytes += module->size;
    }
    const char *diagnostic = NULL;
    reply->status = validate_option_inputs(request, &diagnostic);
    if (reply->status != NVVM_SUCCESS) {
        set_reply_log(reply, "%s", diagnostic ? diagnostic : "NVVM options are invalid");
        return;
    }

    pthread_mutex_lock(&g_nvvm_lock);
    reply->status = ensure_nvvm_loaded_locked();
    if (reply->status != NVVM_SUCCESS) {
        set_reply_log(reply, "%s", g_nvvm_load_error[0] ? g_nvvm_load_error :
                      "could not load the configured NVIDIA libNVVM");
        pthread_mutex_unlock(&g_nvvm_lock);
        return;
    }

    nvvmProgram program = NULL;
    nvvmResult status = g_nvvm_api.create_program(&program);
    bool program_created = status == NVVM_SUCCESS && program != NULL;
    if (status == NVVM_SUCCESS && !program_created)
        status = NVVM_ERROR_PROGRAM_CREATION_FAILURE;
    if (program_created) {
        for (size_t i = 0; i < request->module_count; ++i) {
            const struct nvk_nvvm_backend_module *module = &request->modules[i];
            nvvm_add_module_fn add = module->lazy ? g_nvvm_api.lazy_add_module
                                                   : g_nvvm_api.add_module;
            status = add(program, module->data, module->size, module->name);
            if (status != NVVM_SUCCESS)
                break;
        }
    }
    if (program_created && status == NVVM_SUCCESS) {
        int option_count = (int)request->option_count;
        const char **options = option_count ? (const char **)request->options : NULL;
        status = request->action == NVK_NVVM_BACKEND_VERIFY
                   ? g_nvvm_api.verify_program(program, option_count, options)
                   : g_nvvm_api.compile_program(program, option_count, options);
    }
    reply->status = status;
    if (program_created) {
        capture_program_log(program, reply, status);
        if (request->action == NVK_NVVM_BACKEND_COMPILE &&
            reply->status == NVVM_SUCCESS)
            capture_compiled_result(program, reply);
        nvvmResult destroy_status = g_nvvm_api.destroy_program(&program);
        if (reply->status == NVVM_SUCCESS && destroy_status != NVVM_SUCCESS)
            reply->status = destroy_status;
    }
    set_vendor_error_log(reply);
    destroy_nvvm_locale_locked();
    pthread_mutex_unlock(&g_nvvm_lock);
}
