#define _DARWIN_C_SOURCE 1

#include "include/nvvm.h"
#include "nvvm_compile_internal.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct nvvm_module_snapshot {
    char *data;
    size_t size;
    char *name;
    int lazy;
};

struct _nvvmProgram {
    pthread_mutex_t mutex;
    struct _nvvmProgram *next;
    struct nvvm_module_snapshot *modules;
    size_t module_count;
    size_t module_capacity;
    size_t module_bytes;
    char *result;
    size_t result_size;
    char *log;
    size_t log_size;
};

static pthread_mutex_t g_program_registry_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct _nvvmProgram *g_programs;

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
clear_result(struct _nvvmProgram *program)
{
    free(program->result);
    program->result = NULL;
    program->result_size = 0;
}

static void
clear_log(struct _nvvmProgram *program)
{
    free(program->log);
    program->log = NULL;
    program->log_size = 0;
}

static void
clear_compile_state(struct _nvvmProgram *program)
{
    clear_result(program);
    clear_log(program);
}

static struct _nvvmProgram *
find_program_locked(nvvmProgram candidate)
{
    for (struct _nvvmProgram *program = g_programs; program;
         program = program->next) {
        if (program == candidate)
            return program;
    }
    return NULL;
}

static nvvmResult
lock_program(nvvmProgram candidate, struct _nvvmProgram **program_out)
{
    struct _nvvmProgram *program;

    if (!candidate || !program_out)
        return NVVM_ERROR_INVALID_PROGRAM;
    if (pthread_mutex_lock(&g_program_registry_mutex) != 0)
        return NVVM_ERROR_PROGRAM_CREATION_FAILURE;
    program = find_program_locked(candidate);
    if (!program || pthread_mutex_lock(&program->mutex) != 0) {
        pthread_mutex_unlock(&g_program_registry_mutex);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    pthread_mutex_unlock(&g_program_registry_mutex);
    *program_out = program;
    return NVVM_SUCCESS;
}

static void
unlock_program(struct _nvvmProgram *program)
{
    (void)pthread_mutex_unlock(&program->mutex);
}

static void
free_module_snapshots(struct _nvvmProgram *program)
{
    for (size_t i = 0; i < program->module_count; i++) {
        free(program->modules[i].data);
        free(program->modules[i].name);
    }
    free(program->modules);
    program->modules = NULL;
    program->module_count = 0;
    program->module_capacity = 0;
    program->module_bytes = 0;
}

static bool
known_result(nvvmResult result)
{
    return result >= NVVM_SUCCESS && result <= NVVM_ERROR_CANCELLED;
}

static nvvmResult
map_transport_status(enum nvk_nvvm_transport_status status)
{
    switch (status) {
    case NVK_NVVM_TRANSPORT_SUCCESS:
        return NVVM_SUCCESS;
    case NVK_NVVM_TRANSPORT_OUT_OF_MEMORY:
        return NVVM_ERROR_OUT_OF_MEMORY;
    case NVK_NVVM_TRANSPORT_TIMEOUT:
        return NVVM_ERROR_CANCELLED;
    case NVK_NVVM_TRANSPORT_ERROR:
    default:
        return NVVM_ERROR_COMPILATION;
    }
}

static nvvmResult
set_log_copy(struct _nvvmProgram *program, const char *log, size_t log_size)
{
    char *copy;

    if (log_size == 0) {
        if (log)
            return NVVM_ERROR_COMPILATION;
        clear_log(program);
        return NVVM_SUCCESS;
    }
    if (!log || log_size > NVK_NVVM_MAX_LOG_BYTES || log[log_size - 1] != '\0' ||
        (log_size > 1 && memchr(log, '\0', log_size - 1) != NULL))
        return NVVM_ERROR_COMPILATION;
    copy = malloc(log_size);
    if (!copy)
        return NVVM_ERROR_OUT_OF_MEMORY;
    memcpy(copy, log, log_size);
    clear_log(program);
    program->log = copy;
    program->log_size = log_size;
    return NVVM_SUCCESS;
}

static nvvmResult
set_local_log(struct _nvvmProgram *program, const char *message)
{
    size_t length = strlen(message);
    char *copy = malloc(length + 1);

    if (!copy)
        return NVVM_ERROR_OUT_OF_MEMORY;
    memcpy(copy, message, length + 1);
    clear_log(program);
    program->log = copy;
    program->log_size = length + 1;
    return NVVM_SUCCESS;
}

static nvvmResult
copy_options(int option_count,
             const char **options,
             char ***owned_options_out,
             const char ***options_out)
{
    char **owned = NULL;
    const char **views = NULL;

    *owned_options_out = NULL;
    *options_out = NULL;
    if (option_count < 0 || (size_t)option_count > NVK_NVVM_MAX_OPTIONS ||
        (option_count > 0 && !options))
        return NVVM_ERROR_INVALID_OPTION;
    if (option_count == 0)
        return NVVM_SUCCESS;
    owned = calloc((size_t)option_count, sizeof(*owned));
    views = calloc((size_t)option_count, sizeof(*views));
    if (!owned || !views) {
        free(views);
        free(owned);
        return NVVM_ERROR_OUT_OF_MEMORY;
    }
    for (int i = 0; i < option_count; i++) {
        size_t length = bounded_string_length(options[i],
                                               NVK_NVVM_MAX_OPTION_BYTES);
        if (length == SIZE_MAX) {
            for (int j = 0; j < i; j++)
                free(owned[j]);
            free(views);
            free(owned);
            return NVVM_ERROR_INVALID_OPTION;
        }
        owned[i] = malloc(length + 1);
        if (!owned[i]) {
            for (int j = 0; j < i; j++)
                free(owned[j]);
            free(views);
            free(owned);
            return NVVM_ERROR_OUT_OF_MEMORY;
        }
        memcpy(owned[i], options[i], length + 1);
        views[i] = owned[i];
    }
    *owned_options_out = owned;
    *options_out = views;
    return NVVM_SUCCESS;
}

static void
free_options(int option_count, char **owned, const char **views)
{
    if (owned) {
        for (int i = 0; i < option_count; i++)
            free(owned[i]);
    }
    free(owned);
    free(views);
}

static struct nvk_nvvm_backend_module *
make_backend_modules(const struct _nvvmProgram *program)
{
    struct nvk_nvvm_backend_module *modules;

    if (program->module_count == 0)
        return NULL;
    modules = calloc(program->module_count, sizeof(*modules));
    if (!modules)
        return NULL;
    for (size_t i = 0; i < program->module_count; i++) {
        modules[i].data = program->modules[i].data;
        modules[i].size = program->modules[i].size;
        modules[i].name = program->modules[i].name;
        modules[i].lazy = program->modules[i].lazy;
    }
    return modules;
}

static nvvmResult
run_backend(struct _nvvmProgram *program,
            enum nvk_nvvm_backend_action action,
            int option_count,
            const char **options,
            bool clear_previous_result)
{
    struct nvk_nvvm_backend_module *modules = NULL;
    struct nvk_nvvm_backend_request request;
    struct nvk_nvvm_backend_reply reply;
    char **owned_options = NULL;
    const char **option_views = NULL;
    enum nvk_nvvm_transport_status transport_status;
    nvvmResult status;

    status = copy_options(option_count, options, &owned_options, &option_views);
    if (status != NVVM_SUCCESS)
        return status;
    if (program->module_count == 0) {
        if (clear_previous_result)
            clear_result(program);
        (void)set_local_log(program, "No NVVM modules are present in the program.");
        free_options(option_count, owned_options, option_views);
        return NVVM_ERROR_NO_MODULE_IN_PROGRAM;
    }
    modules = make_backend_modules(program);
    if (!modules) {
        free_options(option_count, owned_options, option_views);
        return NVVM_ERROR_OUT_OF_MEMORY;
    }
    memset(&request, 0, sizeof(request));
    request.action = action;
    request.modules = modules;
    request.module_count = program->module_count;
    request.options = option_views;
    request.option_count = (size_t)option_count;
    memset(&reply, 0, sizeof(reply));
    reply.status = NVVM_ERROR_COMPILATION;

    if (clear_previous_result)
        clear_result(program);
    transport_status = nvk_nvvm_backend_run(&request, &reply);
    free(modules);
    free_options(option_count, owned_options, option_views);

    if (transport_status != NVK_NVVM_TRANSPORT_SUCCESS) {
        status = map_transport_status(transport_status);
        if (reply.log && reply.log_size > 0 &&
            set_log_copy(program, reply.log, reply.log_size) == NVVM_SUCCESS) {
            /* Keep a worker-provided transport diagnostic. */
        } else {
            (void)set_local_log(program, "NVVM compiler transport failed.");
        }
        nvk_nvvm_backend_free_reply(&reply);
        return status;
    }

    status = known_result(reply.status) ? reply.status : NVVM_ERROR_COMPILATION;
    if (set_log_copy(program, reply.log, reply.log_size) != NVVM_SUCCESS) {
        (void)set_local_log(program, "NVVM compiler returned an invalid log buffer.");
        status = NVVM_ERROR_COMPILATION;
    } else if (action == NVK_NVVM_BACKEND_VERIFY && status == NVVM_SUCCESS &&
               (reply.result || reply.result_size != 0)) {
        (void)set_local_log(program, "NVVM verifier returned unexpected result data.");
        status = NVVM_ERROR_COMPILATION;
    } else if (action == NVK_NVVM_BACKEND_COMPILE && status == NVVM_SUCCESS) {
        if (!reply.result || reply.result_size < 2 ||
            reply.result_size > NVK_NVVM_MAX_RESULT_BYTES ||
            reply.result[reply.result_size - 1] != '\0') {
            (void)set_local_log(program, "NVVM compiler returned an invalid PTX buffer.");
            status = NVVM_ERROR_COMPILATION;
        } else {
            program->result = malloc(reply.result_size);
            if (!program->result) {
                status = NVVM_ERROR_OUT_OF_MEMORY;
            } else {
                memcpy(program->result, reply.result, reply.result_size);
                program->result_size = reply.result_size;
            }
        }
    }
    if (status != NVVM_SUCCESS && action == NVK_NVVM_BACKEND_COMPILE)
        clear_result(program);
    nvk_nvvm_backend_free_reply(&reply);
    return status;
}

const char *
nvvmGetErrorString(nvvmResult result)
{
    switch (result) {
    case NVVM_SUCCESS: return "NVVM operation completed successfully";
    case NVVM_ERROR_OUT_OF_MEMORY: return "NVVM ran out of memory";
    case NVVM_ERROR_PROGRAM_CREATION_FAILURE: return "NVVM program creation failed";
    case NVVM_ERROR_IR_VERSION_MISMATCH: return "NVVM IR version mismatch";
    case NVVM_ERROR_INVALID_INPUT: return "Invalid NVVM input";
    case NVVM_ERROR_INVALID_PROGRAM: return "Invalid NVVM program";
    case NVVM_ERROR_INVALID_IR: return "Invalid NVVM IR";
    case NVVM_ERROR_INVALID_OPTION: return "Invalid NVVM compiler option";
    case NVVM_ERROR_NO_MODULE_IN_PROGRAM: return "No module in NVVM program";
    case NVVM_ERROR_COMPILATION: return "NVVM compilation failed";
    case NVVM_ERROR_CANCELLED: return "NVVM operation cancelled";
    default: return "Unknown NVVM result";
    }
}

static nvvmResult
query_versions(int versions[6])
{
    for (int i = 0; i < 6; i++)
        versions[i] = -1;
    enum nvk_nvvm_transport_status status =
        nvk_nvvm_backend_query_versions(versions);

    if (status != NVK_NVVM_TRANSPORT_SUCCESS)
        return map_transport_status(status);
    for (int i = 0; i < 6; i++) {
        if (versions[i] < 0)
            return NVVM_ERROR_COMPILATION;
    }
    return NVVM_SUCCESS;
}

nvvmResult
nvvmVersion(int *major, int *minor)
{
    int versions[6];
    nvvmResult status;

    if (!major || !minor)
        return NVVM_ERROR_INVALID_INPUT;
    status = query_versions(versions);
    if (status != NVVM_SUCCESS)
        return status;
    *major = versions[0];
    *minor = versions[1];
    return NVVM_SUCCESS;
}

nvvmResult
nvvmIRVersion(int *majorIR, int *minorIR, int *majorDbg, int *minorDbg)
{
    int versions[6];
    nvvmResult status;

    if (!majorIR || !minorIR || !majorDbg || !minorDbg)
        return NVVM_ERROR_INVALID_INPUT;
    status = query_versions(versions);
    if (status != NVVM_SUCCESS)
        return status;
    *majorIR = versions[2];
    *minorIR = versions[3];
    *majorDbg = versions[4];
    *minorDbg = versions[5];
    return NVVM_SUCCESS;
}

nvvmResult
nvvmCreateProgram(nvvmProgram *prog)
{
    struct _nvvmProgram *program;

    if (!prog)
        return NVVM_ERROR_INVALID_PROGRAM;
    *prog = NULL;
    program = calloc(1, sizeof(*program));
    if (!program)
        return NVVM_ERROR_OUT_OF_MEMORY;
    if (pthread_mutex_init(&program->mutex, NULL) != 0) {
        free(program);
        return NVVM_ERROR_PROGRAM_CREATION_FAILURE;
    }
    if (pthread_mutex_lock(&g_program_registry_mutex) != 0) {
        pthread_mutex_destroy(&program->mutex);
        free(program);
        return NVVM_ERROR_PROGRAM_CREATION_FAILURE;
    }
    program->next = g_programs;
    g_programs = program;
    pthread_mutex_unlock(&g_program_registry_mutex);
    *prog = program;
    return NVVM_SUCCESS;
}

nvvmResult
nvvmDestroyProgram(nvvmProgram *prog)
{
    struct _nvvmProgram *program;
    struct _nvvmProgram **link;

    if (!prog || !*prog)
        return NVVM_ERROR_INVALID_PROGRAM;
    if (pthread_mutex_lock(&g_program_registry_mutex) != 0)
        return NVVM_ERROR_PROGRAM_CREATION_FAILURE;
    link = &g_programs;
    while (*link && *link != *prog)
        link = &(*link)->next;
    if (!*link) {
        pthread_mutex_unlock(&g_program_registry_mutex);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    program = *link;
    if (pthread_mutex_lock(&program->mutex) != 0) {
        pthread_mutex_unlock(&g_program_registry_mutex);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    *link = program->next;
    pthread_mutex_unlock(&g_program_registry_mutex);
    free_module_snapshots(program);
    clear_compile_state(program);
    *prog = NULL;
    pthread_mutex_unlock(&program->mutex);
    pthread_mutex_destroy(&program->mutex);
    free(program);
    return NVVM_SUCCESS;
}

static nvvmResult
add_module(nvvmProgram candidate, const char *buffer, size_t size,
           const char *name, int lazy)
{
    struct _nvvmProgram *program;
    struct nvvm_module_snapshot module;
    char *name_copy = NULL;
    char *data_copy = NULL;
    size_t name_length = 0;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    if (!buffer || size == 0) {
        unlock_program(program);
        return NVVM_ERROR_INVALID_INPUT;
    }
    if (size > NVK_NVVM_MAX_IR_BYTES ||
        program->module_bytes > NVK_NVVM_MAX_IR_BYTES - size ||
        program->module_count >= NVK_NVVM_MAX_MODULES) {
        unlock_program(program);
        return NVVM_ERROR_OUT_OF_MEMORY;
    }
    if (name) {
        name_length = bounded_string_length(name, NVK_NVVM_MAX_NAME_BYTES);
        if (name_length == SIZE_MAX) {
            unlock_program(program);
            return NVVM_ERROR_INVALID_INPUT;
        }
        name_copy = malloc(name_length + 1);
        if (!name_copy) {
            unlock_program(program);
            return NVVM_ERROR_OUT_OF_MEMORY;
        }
        memcpy(name_copy, name, name_length + 1);
    } else {
        const char *unnamed = "<unnamed>";
        name_length = strlen(unnamed);
        name_copy = malloc(name_length + 1);
        if (!name_copy) {
            unlock_program(program);
            return NVVM_ERROR_OUT_OF_MEMORY;
        }
        memcpy(name_copy, unnamed, name_length + 1);
    }
    data_copy = malloc(size);
    if (!data_copy) {
        free(name_copy);
        unlock_program(program);
        return NVVM_ERROR_OUT_OF_MEMORY;
    }
    memcpy(data_copy, buffer, size);

    if (program->module_count == program->module_capacity) {
        size_t capacity = program->module_capacity ? program->module_capacity * 2 : 4;
        struct nvvm_module_snapshot *new_modules;
        if (capacity > NVK_NVVM_MAX_MODULES)
            capacity = NVK_NVVM_MAX_MODULES;
        if (capacity > SIZE_MAX / sizeof(*program->modules)) {
            free(data_copy);
            free(name_copy);
            unlock_program(program);
            return NVVM_ERROR_OUT_OF_MEMORY;
        }
        new_modules = realloc(program->modules, capacity * sizeof(*program->modules));
        if (!new_modules) {
            free(data_copy);
            free(name_copy);
            unlock_program(program);
            return NVVM_ERROR_OUT_OF_MEMORY;
        }
        program->modules = new_modules;
        program->module_capacity = capacity;
    }
    module.data = data_copy;
    module.size = size;
    module.name = name_copy;
    module.lazy = lazy;
    program->modules[program->module_count++] = module;
    program->module_bytes += size;
    clear_compile_state(program);
    unlock_program(program);
    return NVVM_SUCCESS;
}

nvvmResult
nvvmAddModuleToProgram(nvvmProgram prog, const char *buffer,
                       size_t size, const char *name)
{
    return add_module(prog, buffer, size, name, 0);
}

nvvmResult
nvvmLazyAddModuleToProgram(nvvmProgram prog, const char *buffer,
                           size_t size, const char *name)
{
    return add_module(prog, buffer, size, name, 1);
}

nvvmResult
nvvmCompileProgram(nvvmProgram candidate, int numOptions, const char **options)
{
    struct _nvvmProgram *program;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    status = run_backend(program, NVK_NVVM_BACKEND_COMPILE,
                         numOptions, options, true);
    unlock_program(program);
    return status;
}

nvvmResult
nvvmVerifyProgram(nvvmProgram candidate, int numOptions, const char **options)
{
    struct _nvvmProgram *program;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    status = run_backend(program, NVK_NVVM_BACKEND_VERIFY,
                         numOptions, options, false);
    unlock_program(program);
    return status;
}

nvvmResult
nvvmGetCompiledResultSize(nvvmProgram candidate, size_t *bufferSizeRet)
{
    struct _nvvmProgram *program;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    if (!bufferSizeRet || !program->result || program->result_size == 0) {
        unlock_program(program);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    *bufferSizeRet = program->result_size;
    unlock_program(program);
    return NVVM_SUCCESS;
}

nvvmResult
nvvmGetCompiledResult(nvvmProgram candidate, char *buffer)
{
    struct _nvvmProgram *program;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    if (!buffer || !program->result || program->result_size == 0) {
        unlock_program(program);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    memcpy(buffer, program->result, program->result_size);
    unlock_program(program);
    return NVVM_SUCCESS;
}

nvvmResult
nvvmGetProgramLogSize(nvvmProgram candidate, size_t *bufferSizeRet)
{
    struct _nvvmProgram *program;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    if (!bufferSizeRet) {
        unlock_program(program);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    *bufferSizeRet = program->log ? program->log_size : 1;
    unlock_program(program);
    return NVVM_SUCCESS;
}

nvvmResult
nvvmGetProgramLog(nvvmProgram candidate, char *buffer)
{
    struct _nvvmProgram *program;
    nvvmResult status = lock_program(candidate, &program);

    if (status != NVVM_SUCCESS)
        return status;
    if (!buffer) {
        unlock_program(program);
        return NVVM_ERROR_INVALID_PROGRAM;
    }
    if (program->log)
        memcpy(buffer, program->log, program->log_size);
    else
        buffer[0] = '\0';
    unlock_program(program);
    return NVVM_SUCCESS;
}
