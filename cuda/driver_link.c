#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "driver_state_lock.h"
#include "cubin_elf.h"
#include "driver_link_internal.h"
#include "ptx_loader.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define NVK_LINK_MAX_INPUTS NVK_PTX_LINK_MAX_INPUTS
#define NVK_LINK_MAX_NAME_BYTES 255u
#define NVK_LINK_MAX_TOTAL_INPUT_BYTES (256u * 1024u * 1024u)
#define NVK_LINK_MAX_PTX_BYTES (64u * 1024u * 1024u)
#define NVK_LINK_MAX_CUBIN_BYTES (256u * 1024u * 1024u)
#define NVK_LINK_MAX_LOG_BYTES (1024u * 1024u)
#define NVK_LINK_INTERNAL_LOG_BYTES (64u * 1024u)

typedef enum nvk_link_lifecycle {
    NVK_LINK_OPEN = 0,
    NVK_LINK_COMPLETED,
    NVK_LINK_FAILED
} nvk_link_lifecycle;

struct CUlinkState_st {
    struct CUlinkState_st *next;
    CUcontext context;
    nvk_ptx_link_input *inputs;
    size_t input_count;
    size_t input_capacity;
    size_t total_input_bytes;
    size_t total_ptx_payload_bytes;
    uint8_t *image;
    size_t image_size;
    nvk_link_lifecycle lifecycle;
    char *info_log;
    size_t info_log_capacity;
    size_t info_log_length;
    char *error_log;
    size_t error_log_capacity;
    size_t error_log_length;
    float *wall_time_ms;
    void **option_values;
    unsigned int info_log_size_index;
    unsigned int error_log_size_index;
    bool info_log_size_index_valid;
    bool error_log_size_index_valid;
    bool verbose;
    nvk_ptx_compile_options compile_options;
};

static CUlinkState g_link_states;

typedef struct nvk_link_create_options {
    char *info_log;
    size_t info_log_capacity;
    char *error_log;
    size_t error_log_capacity;
    float *wall_time_ms;
    unsigned int info_log_size_index;
    unsigned int error_log_size_index;
    bool info_log_size_index_valid;
    bool error_log_size_index_valid;
    bool verbose;
    bool target_present;
    uintptr_t target;
    bool target_from_context;
    nvk_ptx_compile_options compile_options;
} nvk_link_create_options;

static CUlinkState find_link_state(CUlinkState candidate)
{
    for (CUlinkState state = g_link_states; state; state = state->next)
        if (state == candidate)
            return state;
    return NULL;
}

static void append_log(char *buffer, size_t capacity, size_t *length,
                       const char *message)
{
    if (!buffer || capacity == 0 || !length || !message || !message[0])
        return;
    if (*length >= capacity)
        *length = capacity - 1;
    size_t remaining = capacity - *length;
    bool add_newline = *length != 0 && remaining > 1;
    if (add_newline) {
        buffer[*length] = '\n';
        ++*length;
        --remaining;
    }
    size_t message_length = strlen(message);
    size_t copy_length = message_length < remaining - 1
                             ? message_length
                             : remaining - 1;
    if (copy_length)
        memcpy(buffer + *length, message, copy_length);
    *length += copy_length;
    buffer[*length] = '\0';
}

static size_t log_bytes_filled(size_t length, size_t capacity)
{
    if (length == 0 || capacity == 0)
        return 0;
    return length < capacity ? length + 1u : capacity;
}

static void update_log_size_option(CUlinkState state, bool info_log)
{
    if (!state->option_values)
        return;
    if (info_log && state->info_log_size_index_valid) {
        size_t bytes = log_bytes_filled(state->info_log_length,
                                        state->info_log_capacity);
        state->option_values[state->info_log_size_index] =
            (void *)(uintptr_t)bytes;
    } else if (!info_log && state->error_log_size_index_valid) {
        size_t bytes = log_bytes_filled(state->error_log_length,
                                        state->error_log_capacity);
        state->option_values[state->error_log_size_index] =
            (void *)(uintptr_t)bytes;
    }
}

static void record_link_error(CUlinkState state, const char *message)
{
    append_log(state->error_log, state->error_log_capacity,
               &state->error_log_length, message);
    update_log_size_option(state, false);
}

static void record_create_error(const nvk_link_create_options *options,
                                void **option_values,
                                const char *message)
{
    if (!options || !options->error_log || !options->error_log_capacity)
        return;
    size_t length = 0;
    options->error_log[0] = '\0';
    append_log(options->error_log, options->error_log_capacity, &length,
               message);
    if (option_values && options->error_log_size_index_valid) {
        size_t bytes = log_bytes_filled(length, options->error_log_capacity);
        option_values[options->error_log_size_index] =
            (void *)(uintptr_t)bytes;
    }
}

static void initialize_create_outputs(const nvk_link_create_options *options,
                                      void **option_values)
{
    if (!options)
        return;
    if (options->info_log && options->info_log_capacity)
        options->info_log[0] = '\0';
    if (options->error_log && options->error_log_capacity)
        options->error_log[0] = '\0';
    if (option_values && options->info_log_size_index_valid)
        option_values[options->info_log_size_index] = NULL;
    if (option_values && options->error_log_size_index_valid)
        option_values[options->error_log_size_index] = NULL;
    if (options->wall_time_ms)
        *options->wall_time_ms = 0.0f;
}

static CUresult current_context_for_link(CUcontext *context,
                                         CUdevice *device,
                                         int *major,
                                         int *minor)
{
    CUresult result;
    CUcontext current = NULL;
    CUdevice current_device = 0;
    int current_major = 0;
    int current_minor = 0;

    result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS)
        return result;
    if (!current)
        return CUDA_ERROR_INVALID_CONTEXT;
    result = cuCtxGetDevice(&current_device);
    if (result != CUDA_SUCCESS)
        return result;
    result = cuDeviceComputeCapability(&current_major, &current_minor,
                                       current_device);
    if (result != CUDA_SUCCESS)
        return result;
    if (context)
        *context = current;
    if (device)
        *device = current_device;
    if (major)
        *major = current_major;
    if (minor)
        *minor = current_minor;
    return CUDA_SUCCESS;
}

static CUresult check_link_context(CUlinkState candidate,
                                   CUlinkState *state_out)
{
    CUcontext current = NULL;
    CUresult result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS)
        return result;
    if (!current)
        return CUDA_ERROR_INVALID_CONTEXT;
    CUlinkState state = find_link_state(candidate);
    if (!state)
        return CUDA_ERROR_INVALID_HANDLE;
    if (state->context != current)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (state_out)
        *state_out = state;
    return CUDA_SUCCESS;
}

static bool option_bit(CUjit_option option, uint32_t *bit)
{
    if (option < 0 || option >= 32 || !bit)
        return false;
    *bit = UINT32_C(1) << (unsigned int)option;
    return true;
}

static bool is_known_compute_target(uintptr_t target)
{
    switch (target) {
    case 30:
    case 32:
    case 35:
    case 37:
    case 50:
    case 52:
    case 53:
    case 60:
    case 61:
    case 62:
    case 70:
    case 72:
    case 75:
    case 80:
    case 86:
    case 87:
    case 89:
    case 90:
    case 100:
    case 101:
    case 103:
    case 107:
    case 110:
    case 120:
    case 121:
        return true;
    default:
        return false;
    }
}

static CUresult parse_create_options(unsigned int count,
                                     CUjit_option *options,
                                     void **values,
                                     nvk_link_create_options *parsed)
{
    if (!parsed || (count != 0 && (!options || !values)) || count > 32)
        return CUDA_ERROR_INVALID_VALUE;
    memset(parsed, 0, sizeof(*parsed));
    parsed->info_log_size_index = UINT_MAX;
    parsed->error_log_size_index = UINT_MAX;
    uint32_t seen = 0;
    bool info_buffer_seen = false;
    bool info_size_seen = false;
    bool error_buffer_seen = false;
    bool error_size_seen = false;

    for (unsigned int index = 0; index < count; ++index) {
        CUjit_option option = options[index];
        uintptr_t value = (uintptr_t)values[index];
        uint32_t bit = 0;
        if (!option_bit(option, &bit))
            return CUDA_ERROR_NOT_SUPPORTED;
        if (seen & bit)
            return CUDA_ERROR_INVALID_VALUE;
        seen |= bit;

        switch (option) {
        case CU_JIT_WALL_TIME:
            if (!values[index])
                return CUDA_ERROR_INVALID_VALUE;
            parsed->wall_time_ms = (float *)values[index];
            break;
        case CU_JIT_INFO_LOG_BUFFER:
            if (!values[index])
                return CUDA_ERROR_INVALID_VALUE;
            parsed->info_log = (char *)values[index];
            info_buffer_seen = true;
            break;
        case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES:
            if (value > NVK_LINK_MAX_LOG_BYTES)
                return CUDA_ERROR_INVALID_VALUE;
            parsed->info_log_capacity = (size_t)value;
            parsed->info_log_size_index = index;
            parsed->info_log_size_index_valid = true;
            info_size_seen = true;
            break;
        case CU_JIT_ERROR_LOG_BUFFER:
            if (!values[index])
                return CUDA_ERROR_INVALID_VALUE;
            parsed->error_log = (char *)values[index];
            error_buffer_seen = true;
            break;
        case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES:
            if (value > NVK_LINK_MAX_LOG_BYTES)
                return CUDA_ERROR_INVALID_VALUE;
            parsed->error_log_capacity = (size_t)value;
            parsed->error_log_size_index = index;
            parsed->error_log_size_index_valid = true;
            error_size_seen = true;
            break;
        case CU_JIT_TARGET_FROM_CUCONTEXT:
            parsed->target_from_context = true;
            break;
        case CU_JIT_TARGET:
            parsed->target_present = true;
            parsed->target = value;
            break;
        case CU_JIT_LOG_VERBOSE:
            if (value > 1u)
                return CUDA_ERROR_INVALID_VALUE;
            parsed->verbose = value != 0;
            break;
        case CU_JIT_GENERATE_DEBUG_INFO:
            parsed->compile_options.generate_debug_info = value != 0;
            break;
        case CU_JIT_GENERATE_LINE_INFO:
            parsed->compile_options.generate_line_info = value != 0;
            break;
        case CU_JIT_MAX_REGISTERS:
            if (value > UINT32_MAX)
                return CUDA_ERROR_INVALID_VALUE;
            parsed->compile_options.has_max_registers = true;
            parsed->compile_options.max_registers = (uint32_t)value;
            break;
        default:
            /* Valid CUDA options outside the implemented linker subset must
             * not be silently treated as if they affected compilation. */
            return CUDA_ERROR_NOT_SUPPORTED;
        }
    }

    if (info_buffer_seen != info_size_seen ||
        error_buffer_seen != error_size_seen ||
        (info_buffer_seen && parsed->info_log_capacity == 0) ||
        (error_buffer_seen && parsed->error_log_capacity == 0) ||
        (parsed->info_log && parsed->error_log == parsed->info_log) ||
        (parsed->target_present && parsed->target_from_context))
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

static CUresult validate_add_options(unsigned int count,
                                     CUjit_option *options,
                                     void **values)
{
    if (count == 0)
        return CUDA_SUCCESS;
    if (!options || !values || count > 32)
        return CUDA_ERROR_INVALID_VALUE;
    uint32_t seen = 0;
    for (unsigned int index = 0; index < count; ++index) {
        CUjit_option option = options[index];
        uint32_t bit = 0;
        if (!option_bit(option, &bit))
            return CUDA_ERROR_NOT_SUPPORTED;
        if (seen & bit)
            return CUDA_ERROR_INVALID_VALUE;
        seen |= bit;
        switch (option) {
        case CU_JIT_WALL_TIME:
        case CU_JIT_INFO_LOG_BUFFER:
        case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES:
        case CU_JIT_ERROR_LOG_BUFFER:
        case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES:
        case CU_JIT_TARGET_FROM_CUCONTEXT:
        case CU_JIT_TARGET:
            /* NVIDIA disallows linker-wide output/target options on Add*. */
            return CUDA_ERROR_INVALID_VALUE;
        default:
            /* Input-specific compiler options are not yet consumed by the
             * nvJitLink helper. Reject instead of claiming they were applied. */
            return CUDA_ERROR_NOT_SUPPORTED;
        }
    }
    return CUDA_SUCCESS;
}

static CUresult copy_input_name(const char *name, size_t ordinal,
                                const char *kind, char **name_out)
{
    char generated[NVK_LINK_MAX_NAME_BYTES + 1u];
    if (!name) {
        int count = snprintf(generated, sizeof(generated), "<cuda-link-%s-%zu>",
                             kind, ordinal);
        if (count < 0 || (size_t)count >= sizeof(generated))
            return CUDA_ERROR_INVALID_VALUE;
        name = generated;
    }
    size_t length = strnlen(name, NVK_LINK_MAX_NAME_BYTES + 1u);
    if (length > NVK_LINK_MAX_NAME_BYTES)
        return CUDA_ERROR_INVALID_VALUE;
    char *copy = malloc(length + 1u);
    if (!copy)
        return CUDA_ERROR_OUT_OF_MEMORY;
    memcpy(copy, name, length);
    copy[length] = '\0';
    *name_out = copy;
    return CUDA_SUCCESS;
}

static CUresult normalize_input_data(CUjitInputType type,
                                     const void *data,
                                     size_t size,
                                     uint8_t **data_out,
                                     size_t *size_out,
                                     size_t *payload_size_out,
                                     int *helper_type_out)
{
    if (!data || !size || !data_out || !size_out || !payload_size_out ||
        !helper_type_out)
        return CUDA_ERROR_INVALID_VALUE;
    *data_out = NULL;
    *size_out = 0;
    *payload_size_out = 0;
    switch (type) {
    case CU_JIT_INPUT_CUBIN: {
        if (size > NVK_LINK_MAX_CUBIN_BYTES)
            return CUDA_ERROR_INVALID_VALUE;
        uint8_t *copy = malloc(size);
        if (!copy)
            return CUDA_ERROR_OUT_OF_MEMORY;
        memcpy(copy, data, size);
        *data_out = copy;
        *size_out = size;
        *payload_size_out = size;
        *helper_type_out = NVK_PTX_LINK_INPUT_CUBIN;
        return CUDA_SUCCESS;
    }
    case CU_JIT_INPUT_PTX: {
        const uint8_t *bytes = data;
        size_t payload_size = size;
        const uint8_t *terminator = memchr(bytes, '\0', size);
        if (terminator) {
            size_t terminator_offset = (size_t)(terminator - bytes);
            if (terminator_offset + 1u != size)
                return CUDA_ERROR_INVALID_PTX;
            payload_size = terminator_offset;
        }
        if (payload_size == 0 || payload_size > NVK_LINK_MAX_PTX_BYTES ||
            payload_size == SIZE_MAX)
            return CUDA_ERROR_INVALID_PTX;
        uint8_t *copy = malloc(payload_size + 1u);
        if (!copy)
            return CUDA_ERROR_OUT_OF_MEMORY;
        memcpy(copy, bytes, payload_size);
        copy[payload_size] = '\0';
        *data_out = copy;
        *size_out = payload_size + 1u;
        *payload_size_out = payload_size;
        *helper_type_out = NVK_PTX_LINK_INPUT_PTX;
        return CUDA_SUCCESS;
    }
    default:
        return (int)type < 0 || (int)type >= CU_JIT_NUM_INPUT_TYPES
                   ? CUDA_ERROR_INVALID_VALUE
                   : CUDA_ERROR_NOT_SUPPORTED;
    }
}

static CUresult append_input(CUlinkState state,
                             CUjitInputType type,
                             const void *data,
                             size_t size,
                             const char *name,
                             const char *kind)
{
    if (state->lifecycle != NVK_LINK_OPEN)
        return CUDA_ERROR_INVALID_VALUE;
    if (state->input_count >= NVK_LINK_MAX_INPUTS)
        return CUDA_ERROR_NOT_SUPPORTED;

    uint8_t *copy = NULL;
    size_t helper_size = 0;
    size_t payload_size = 0;
    int helper_type = 0;
    CUresult result = normalize_input_data(type, data, size, &copy,
                                           &helper_size, &payload_size,
                                           &helper_type);
    if (result != CUDA_SUCCESS)
        return result;
    size_t ptx_payload = type == CU_JIT_INPUT_PTX ? payload_size : 0;
    if (helper_size > NVK_LINK_MAX_TOTAL_INPUT_BYTES -
                          state->total_input_bytes ||
        ptx_payload > NVK_LINK_MAX_PTX_BYTES -
                          state->total_ptx_payload_bytes) {
        free(copy);
        return CUDA_ERROR_NOT_SUPPORTED;
    }

    char *name_copy = NULL;
    result = copy_input_name(name, state->input_count, kind, &name_copy);
    if (result != CUDA_SUCCESS) {
        free(copy);
        return result;
    }

    if (state->input_count == state->input_capacity) {
        size_t new_capacity = state->input_capacity ? state->input_capacity * 2u : 4u;
        if (new_capacity > NVK_LINK_MAX_INPUTS)
            new_capacity = NVK_LINK_MAX_INPUTS;
        if (new_capacity > SIZE_MAX / sizeof(*state->inputs)) {
            free(copy);
            free(name_copy);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        nvk_ptx_link_input *inputs = realloc(
            state->inputs, new_capacity * sizeof(*state->inputs));
        if (!inputs) {
            free(copy);
            free(name_copy);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        state->inputs = inputs;
        state->input_capacity = new_capacity;
    }

    nvk_ptx_link_input *input = &state->inputs[state->input_count++];
    input->type = helper_type;
    input->data = copy;
    input->size = helper_size;
    input->name = name_copy;
    state->total_input_bytes += helper_size;
    state->total_ptx_payload_bytes += ptx_payload;
    return CUDA_SUCCESS;
}

static void free_link_inputs(CUlinkState state)
{
    for (size_t index = 0; index < state->input_count; ++index) {
        free((void *)state->inputs[index].data);
        free((void *)state->inputs[index].name);
    }
    free(state->inputs);
    state->inputs = NULL;
    state->input_count = 0;
    state->input_capacity = 0;
    state->total_input_bytes = 0;
    state->total_ptx_payload_bytes = 0;
}

void nvk_driver_link_context_destroy(CUcontext context)
{
    if (!context)
        return;

    CUlinkState *link = &g_link_states;
    while (*link) {
        CUlinkState state = *link;
        if (state->context != context) {
            link = &state->next;
            continue;
        }

        *link = state->next;
        free_link_inputs(state);
        free(state->image);
        state->image = NULL;
        state->image_size = 0;
        free(state);
    }
}

static CUresult read_link_file(const char *path,
                               CUjitInputType type,
                               uint8_t **data_out,
                               size_t *size_out)
{
    if (!path || !path[0] || !data_out || !size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *data_out = NULL;
    *size_out = 0;
    size_t maximum = type == CU_JIT_INPUT_PTX
                         ? NVK_LINK_MAX_PTX_BYTES + 1u
                         : NVK_LINK_MAX_CUBIN_BYTES;
    int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0)
        return errno == ENOENT || errno == ENOTDIR
                   ? CUDA_ERROR_FILE_NOT_FOUND
                   : CUDA_ERROR_INVALID_VALUE;
    struct stat status;
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size <= 0 || (uint64_t)status.st_size > maximum) {
        close(descriptor);
        return CUDA_ERROR_INVALID_VALUE;
    }
    size_t size = (size_t)status.st_size;
    uint8_t *data = malloc(size);
    if (!data) {
        close(descriptor);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    size_t amount_read = 0;
    while (amount_read < size) {
        ssize_t amount = read(descriptor, data + amount_read, size - amount_read);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            free(data);
            close(descriptor);
            return CUDA_ERROR_UNKNOWN;
        }
        amount_read += (size_t)amount;
    }
    if (close(descriptor) != 0) {
        free(data);
        return CUDA_ERROR_UNKNOWN;
    }
    *data_out = data;
    *size_out = size;
    return CUDA_SUCCESS;
}

static bool is_sm86_cubin(const uint8_t *image, size_t size)
{
    return nvk_cubin_elf_is_sm86(image, size);
}

static CUresult map_linker_result(int result, bool has_ptx)
{
    switch (result) {
    case NVK_PTX_SUCCESS:
        return CUDA_SUCCESS;
    case NVK_PTX_INVALID_SOURCE:
        return has_ptx ? CUDA_ERROR_INVALID_PTX : CUDA_ERROR_INVALID_IMAGE;
    case NVK_PTX_COMPILER_NOT_FOUND:
        return CUDA_ERROR_JIT_COMPILER_NOT_FOUND;
    default:
        return CUDA_ERROR_UNKNOWN;
    }
}

CUresult cuLinkCreate_v2(unsigned int num_options,
                         CUjit_option *options,
                         void **option_values,
                         CUlinkState *state_out)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!state_out)
        return CUDA_ERROR_INVALID_VALUE;
    *state_out = NULL;
    nvk_link_create_options parsed;
    CUresult result = parse_create_options(num_options, options,
                                           option_values, &parsed);
    if (result != CUDA_SUCCESS)
        return result;
    initialize_create_outputs(&parsed, option_values);

    if (parsed.target_present && !is_known_compute_target(parsed.target)) {
        record_create_error(&parsed, option_values,
                            "requested JIT target value is not a known CUDA compute target");
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (parsed.target_present && parsed.target != CU_TARGET_COMPUTE_86) {
        record_create_error(&parsed, option_values,
                            "requested JIT target is not supported; this backend targets sm_86");
        return CUDA_ERROR_NO_BINARY_FOR_GPU;
    }

    CUcontext context = NULL;
    int major = 0, minor = 0;
    result = current_context_for_link(&context, NULL, &major, &minor);
    if (result != CUDA_SUCCESS)
        return result;
    if (major != 8 || minor != 6) {
        record_create_error(&parsed, option_values,
                            "current CUDA context is not an sm_86 device");
        return CUDA_ERROR_NO_BINARY_FOR_GPU;
    }

    CUlinkState state = calloc(1, sizeof(*state));
    if (!state)
        return CUDA_ERROR_OUT_OF_MEMORY;
    state->context = context;
    state->lifecycle = NVK_LINK_OPEN;
    state->info_log = parsed.info_log;
    state->info_log_capacity = parsed.info_log_capacity;
    state->error_log = parsed.error_log;
    state->error_log_capacity = parsed.error_log_capacity;
    state->wall_time_ms = parsed.wall_time_ms;
    state->option_values =
        (parsed.info_log_size_index_valid ||
         parsed.error_log_size_index_valid) ? option_values : NULL;
    state->info_log_size_index = parsed.info_log_size_index;
    state->error_log_size_index = parsed.error_log_size_index;
    state->info_log_size_index_valid = parsed.info_log_size_index_valid;
    state->error_log_size_index_valid = parsed.error_log_size_index_valid;
    state->verbose = parsed.verbose;
    state->compile_options = parsed.compile_options;
    if (state->info_log && state->info_log_capacity) {
        state->info_log[0] = '\0';
        state->info_log_length = 0;
        update_log_size_option(state, true);
    }
    if (state->error_log && state->error_log_capacity) {
        state->error_log[0] = '\0';
        state->error_log_length = 0;
        update_log_size_option(state, false);
    }
    if (state->wall_time_ms)
        *state->wall_time_ms = 0.0f;
    state->next = g_link_states;
    g_link_states = state;
    *state_out = state;
    return CUDA_SUCCESS;
}

CUresult cuLinkAddData_v2(CUlinkState candidate,
                          CUjitInputType type,
                          void *data,
                          size_t size,
                          const char *name,
                          unsigned int num_options,
                          CUjit_option *options,
                          void **option_values)
{
    NVK_CUDA_DRIVER_GUARD();
    CUlinkState state = NULL;
    CUresult result = check_link_context(candidate, &state);
    if (result != CUDA_SUCCESS)
        return result;
    if (state->lifecycle != NVK_LINK_OPEN)
        return CUDA_ERROR_INVALID_VALUE;
    result = validate_add_options(num_options, options, option_values);
    if (result != CUDA_SUCCESS) {
        record_link_error(state, "cuLinkAddData: per-input JIT options are unsupported or invalid");
        return result;
    }
    if (type != CU_JIT_INPUT_CUBIN && type != CU_JIT_INPUT_PTX) {
        record_link_error(state, "cuLinkAddData: only sm_86 CUBIN and PTX inputs are supported");
        return (int)type < 0 || (int)type >= CU_JIT_NUM_INPUT_TYPES
                   ? CUDA_ERROR_INVALID_VALUE
                   : CUDA_ERROR_NOT_SUPPORTED;
    }
    result = append_input(state, type, data, size, name, "data");
    if (result != CUDA_SUCCESS)
        record_link_error(state, "cuLinkAddData: invalid or unsupported input data");
    return result;
}

CUresult cuLinkAddFile_v2(CUlinkState candidate,
                          CUjitInputType type,
                          const char *path,
                          unsigned int num_options,
                          CUjit_option *options,
                          void **option_values)
{
    NVK_CUDA_DRIVER_GUARD();
    CUlinkState state = NULL;
    CUresult result = check_link_context(candidate, &state);
    if (result != CUDA_SUCCESS)
        return result;
    if (state->lifecycle != NVK_LINK_OPEN)
        return CUDA_ERROR_INVALID_VALUE;
    result = validate_add_options(num_options, options, option_values);
    if (result != CUDA_SUCCESS) {
        record_link_error(state, "cuLinkAddFile: per-input JIT options are unsupported or invalid");
        return result;
    }
    if (type != CU_JIT_INPUT_CUBIN && type != CU_JIT_INPUT_PTX) {
        record_link_error(state, "cuLinkAddFile: only sm_86 CUBIN and PTX files are supported");
        return (int)type < 0 || (int)type >= CU_JIT_NUM_INPUT_TYPES
                   ? CUDA_ERROR_INVALID_VALUE
                   : CUDA_ERROR_NOT_SUPPORTED;
    }
    uint8_t *data = NULL;
    size_t size = 0;
    result = read_link_file(path, type, &data, &size);
    if (result != CUDA_SUCCESS) {
        record_link_error(state, "cuLinkAddFile: input file could not be read");
        return result;
    }
    const char *name = path;
    const char *separator = strrchr(path, '/');
    if (separator && separator[1])
        name = separator + 1;
    result = append_input(state, type, data, size, name, "file");
    free(data);
    if (result != CUDA_SUCCESS)
        record_link_error(state, "cuLinkAddFile: invalid or unsupported input file");
    return result;
}

CUresult cuLinkComplete(CUlinkState candidate,
                        void **cubin_out,
                        size_t *size_out)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!cubin_out)
        return CUDA_ERROR_INVALID_VALUE;
    *cubin_out = NULL;
    if (size_out)
        *size_out = 0;
    CUlinkState state = NULL;
    CUresult result = check_link_context(candidate, &state);
    if (result != CUDA_SUCCESS)
        return result;
    if (state->lifecycle != NVK_LINK_OPEN || state->input_count == 0)
        return CUDA_ERROR_INVALID_VALUE;

    char *info = calloc(NVK_LINK_INTERNAL_LOG_BYTES, 1u);
    char *error = calloc(NVK_LINK_INTERNAL_LOG_BYTES, 1u);
    if (!info || !error) {
        free(info);
        free(error);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    state->lifecycle = NVK_LINK_FAILED;
    uint8_t *image = NULL;
    size_t image_size = 0;
    float wall_time_ms = 0.0f;
    bool has_ptx = false;
    for (size_t index = 0; index < state->input_count; ++index)
        if (state->inputs[index].type == NVK_PTX_LINK_INPUT_PTX)
            has_ptx = true;

    int helper_result = nvk_ptx_link_memory_with_options(
        state->inputs, state->input_count, state->verbose,
        &state->compile_options,
        &image, &image_size, &wall_time_ms,
        info, NVK_LINK_INTERNAL_LOG_BYTES,
        error, NVK_LINK_INTERNAL_LOG_BYTES);
    append_log(state->info_log, state->info_log_capacity,
               &state->info_log_length, info);
    update_log_size_option(state, true);
    append_log(state->error_log, state->error_log_capacity,
               &state->error_log_length, error);
    update_log_size_option(state, false);
    if (state->wall_time_ms)
        *state->wall_time_ms = wall_time_ms;
    free(info);
    free(error);
    free_link_inputs(state);

    result = map_linker_result(helper_result, has_ptx);
    if (result != CUDA_SUCCESS) {
        free(image);
        if (!state->error_log_length)
            record_link_error(state, result == CUDA_ERROR_JIT_COMPILER_NOT_FOUND
                                          ? "PTX compiler/linker helper is unavailable"
                                          : "nvJitLink rejected the requested input set");
        return result;
    }
    if (!is_sm86_cubin(image, image_size)) {
        free(image);
        record_link_error(state, "nvJitLink returned an invalid or non-sm_86 cubin");
        return CUDA_ERROR_INVALID_IMAGE;
    }

    state->image = image;
    state->image_size = image_size;
    state->lifecycle = NVK_LINK_COMPLETED;
    *cubin_out = state->image;
    if (size_out)
        *size_out = state->image_size;
    return CUDA_SUCCESS;
}

CUresult cuLinkDestroy(CUlinkState candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!candidate)
        return CUDA_ERROR_INVALID_HANDLE;
    CUcontext current = NULL;
    CUresult context_result = cuCtxGetCurrent(&current);
    if (context_result != CUDA_SUCCESS)
        return context_result;
    CUlinkState *link = &g_link_states;
    while (*link && *link != candidate)
        link = &(*link)->next;
    if (!*link)
        return CUDA_ERROR_INVALID_HANDLE;
    CUlinkState state = *link;
    if (current && state->context != current)
        return CUDA_ERROR_INVALID_CONTEXT;
    *link = state->next;
    free_link_inputs(state);
    free(state->image);
    state->image = NULL;
    state->image_size = 0;
    state->lifecycle = NVK_LINK_FAILED;
    free(state);
    return CUDA_SUCCESS;
}
