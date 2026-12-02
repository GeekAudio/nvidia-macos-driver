#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _DEFAULT_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include <cuda.h>
#include <nvJitLink.h>

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    kElementCount = 257,
    kGuardWords = 2,
    kBlockSize = 128,
    kLogCapacity = 8192,
    kPtxGuardBytes = 16,
    kMaxInputBytes = 16 * 1024 * 1024
};

static const uint32_t kInputGuard = 0xa55a39c7u;
static const uint32_t kOutputGuard = 0xd00dfeedu;

static const char kCallerPtx[] =
    ".version 8.8\n"
    ".target sm_86\n"
    ".address_size 64\n"
    ".extern .func (.param .b32 transform_result) nvk_link_transform("
    "    .param .b32 transform_input);\n"
    ".visible .entry nvk_link_caller(\n"
    "    .param .u64 .ptr .global .align 4 input,\n"
    "    .param .u64 .ptr .global .align 4 output,\n"
    "    .param .u32 count\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<6>;\n"
    "    .param .b32 call_input;\n"
    "    .param .b32 call_result;\n"
    "    ld.param.u64 %rd1, [input];\n"
    "    ld.param.u64 %rd2, [output];\n"
    "    ld.param.u32 %r1, [count];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    mul.wide.u32 %rd3, %r5, 4;\n"
    "    add.s64 %rd4, %rd1, %rd3;\n"
    "    add.s64 %rd5, %rd2, %rd3;\n"
    "    ld.global.u32 %r6, [%rd4];\n"
    "    st.param.b32 [call_input], %r6;\n"
    "    call.uni (call_result), nvk_link_transform, (call_input);\n"
    "    ld.param.b32 %r7, [call_result];\n"
    "    st.global.u32 [%rd5], %r7;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static const char kCalleePtx[] =
    ".version 8.8\n"
    ".target sm_86\n"
    ".address_size 64\n"
    ".visible .func (.param .b32 transform_result) nvk_link_transform("
    "    .param .b32 transform_input)\n"
    "{\n"
    "    .reg .b32 %r<3>;\n"
    "    ld.param.b32 %r1, [transform_input];\n"
    "    mul.lo.u32 %r2, %r1, 3;\n"
    "    add.u32 %r2, %r2, 7;\n"
    "    st.param.b32 [transform_result], %r2;\n"
    "    ret;\n"
    "}\n";

static const char kMalformedPtx[] =
    ".version 8.8\n"
    ".target sm_86\n"
    ".address_size 64\n"
    ".visible .entry broken( { this is not valid PTX }\n";

typedef struct LinkDiagnostics {
    char info[kLogCapacity];
    char error[kLogCapacity];
    size_t info_size;
    size_t error_size;
} LinkDiagnostics;

typedef struct DeviceState {
    CUcontext context;
    CUstream stream;
    CUdeviceptr input_storage;
    CUdeviceptr output_storage;
} DeviceState;

typedef struct RelativePtxFile {
    char filename[4096];
    char full_path[4096];
    char directory[4096];
    int directory_created;
    int file_created;
} RelativePtxFile;

typedef enum LinkInput {
    kPtxInput,
    kLtoInput
} LinkInput;

static const char *link_result_name(nvJitLinkResult result)
{
    switch (result) {
    case NVJITLINK_SUCCESS: return "NVJITLINK_SUCCESS";
    case NVJITLINK_ERROR_UNRECOGNIZED_OPTION: return "NVJITLINK_ERROR_UNRECOGNIZED_OPTION";
    case NVJITLINK_ERROR_MISSING_ARCH: return "NVJITLINK_ERROR_MISSING_ARCH";
    case NVJITLINK_ERROR_INVALID_INPUT: return "NVJITLINK_ERROR_INVALID_INPUT";
    case NVJITLINK_ERROR_PTX_COMPILE: return "NVJITLINK_ERROR_PTX_COMPILE";
    case NVJITLINK_ERROR_NVVM_COMPILE: return "NVJITLINK_ERROR_NVVM_COMPILE";
    case NVJITLINK_ERROR_INTERNAL: return "NVJITLINK_ERROR_INTERNAL";
    case NVJITLINK_ERROR_THREADPOOL: return "NVJITLINK_ERROR_THREADPOOL";
    case NVJITLINK_ERROR_UNRECOGNIZED_INPUT: return "NVJITLINK_ERROR_UNRECOGNIZED_INPUT";
    case NVJITLINK_ERROR_FINALIZE: return "NVJITLINK_ERROR_FINALIZE";
    default: return "NVJITLINK_ERROR_UNKNOWN";
    }
}

static int require_link(nvJitLinkResult result, const char *operation)
{
    if (result == NVJITLINK_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            link_result_name(result), (int)result);
    return 0;
}

static int require_cuda(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed: %s (%s), status=%d\n", operation,
            name ? name : "unknown CUDA error",
            description ? description : "no description", (int)result);
    return 0;
}

static void print_diagnostics(const LinkDiagnostics *diagnostics)
{
    if (diagnostics->error[0])
        fprintf(stderr, "nvJitLink error log: %s\n", diagnostics->error);
    if (diagnostics->info[0])
        fprintf(stderr, "nvJitLink info log: %s\n", diagnostics->info);
}

static int read_one_log(nvJitLinkHandle handle,
                        nvJitLinkResult (*size_fn)(nvJitLinkHandle, size_t *),
                        nvJitLinkResult (*get_fn)(nvJitLinkHandle, char *),
                        char *buffer, size_t capacity, size_t *actual_size,
                        const char *label)
{
    size_t required = 0;
    if (!require_link(size_fn(handle, &required), label))
        return 0;
    if (required > capacity) {
        fprintf(stderr, "%s size %zu is outside buffer capacity %zu\n",
                label, required, capacity);
        return 0;
    }
    memset(buffer, 0xa5, capacity);
    if (required == 0) {
        if (capacity < 2 || !require_link(get_fn(handle, buffer), label))
            return 0;
        if (buffer[0] != '\0' || (unsigned char)buffer[1] != 0xa5u) {
            fprintf(stderr,
                    "%s empty-log contract failed (byte0=%u, byte1=0x%02x)\n",
                    label, (unsigned char)buffer[0],
                    (unsigned char)buffer[1]);
            return 0;
        }
        for (size_t i = 1; i < capacity; ++i) {
            if ((unsigned char)buffer[i] != 0xa5u) {
                fprintf(stderr, "%s empty-log write escaped byte 0 at %zu\n",
                        label, i);
                return 0;
            }
        }
        *actual_size = 0;
        return 1;
    }
    if (!require_link(get_fn(handle, buffer), label))
        return 0;
    if (buffer[required - 1] != '\0') {
        fprintf(stderr, "%s terminator is not at reported size %zu\n",
                label, required);
        return 0;
    }
    for (size_t i = required; i < capacity; ++i) {
        if ((unsigned char)buffer[i] != 0xa5u) {
            fprintf(stderr, "%s wrote beyond reported size %zu at byte %zu\n",
                    label, required, i);
            return 0;
        }
    }
    *actual_size = required;
    return 1;
}

static int get_diagnostics(nvJitLinkHandle handle,
                           LinkDiagnostics *diagnostics)
{
    memset(diagnostics, 0, sizeof(*diagnostics));
    return read_one_log(handle, nvJitLinkGetErrorLogSize,
                        nvJitLinkGetErrorLog, diagnostics->error,
                        sizeof(diagnostics->error), &diagnostics->error_size,
                        "nvJitLinkGetErrorLog") &&
           read_one_log(handle, nvJitLinkGetInfoLogSize,
                        nvJitLinkGetInfoLog, diagnostics->info,
                        sizeof(diagnostics->info), &diagnostics->info_size,
                        "nvJitLinkGetInfoLog");
}

static int run_create_failure(const char *label,
                              uint32_t option_count,
                              const char **options,
                              nvJitLinkResult expected)
{
    nvJitLinkHandle handle = NULL;
    LinkDiagnostics diagnostics = {0};
    int passed = 0;
    nvJitLinkResult status = nvJitLinkCreate(&handle, option_count, options);

    if (status != expected) {
        fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n",
                label, link_result_name(status), (int)status,
                link_result_name(expected), (int)expected);
        goto cleanup;
    }
    if (!handle) {
        fprintf(stderr, "%s returned the expected error without a live handle\n",
                label);
        goto cleanup;
    }
    if (!get_diagnostics(handle, &diagnostics)) {
        print_diagnostics(&diagnostics);
        goto cleanup;
    }
    print_diagnostics(&diagnostics);
    if (!require_link(nvJitLinkDestroy(&handle), "nvJitLinkDestroy(create error)"))
        return 0;
    handle = NULL;
    printf("PASS %s returned %s (%d) with readable bounded logs and a destroyable handle\n",
           label, link_result_name(status), (int)status);
    passed = 1;

cleanup:
    if (handle && !require_link(nvJitLinkDestroy(&handle),
                                "nvJitLinkDestroy(create error cleanup)"))
        passed = 0;
    return passed;
}

static int run_create_error_regressions(void)
{
    const char *missing_arch[] = {"-lto"};
    const char *bad_option[] = {
        "-arch=sm_86", "-nvidia-option-that-does-not-exist"};
    return run_create_failure("nvJitLinkCreate(missing arch)",
                              1, missing_arch,
                              NVJITLINK_ERROR_MISSING_ARCH) &&
           run_create_failure("nvJitLinkCreate(bad option)",
                              2, bad_option,
                              NVJITLINK_ERROR_UNRECOGNIZED_OPTION);
}

static nvJitLinkResult create_link(nvJitLinkHandle *handle, int use_lto)
{
    const char *ptx_options[] = {"-arch=sm_86", "-verbose"};
    const char *lto_options[] = {"-arch=sm_86", "-lto", "-verbose"};
    if (use_lto)
        return nvJitLinkCreate(handle, 3, lto_options);
    return nvJitLinkCreate(handle, 2, ptx_options);
}

static int run_failure_diagnostics(void)
{
    nvJitLinkHandle handle = NULL;
    LinkDiagnostics diagnostics;
    int passed = 0;

    if (!require_link(create_link(&handle, 0), "nvJitLinkCreate(malformed)"))
        goto cleanup;
    if (!handle) {
        fprintf(stderr, "nvJitLinkCreate returned success with a null handle\n");
        goto cleanup;
    }

    nvJitLinkResult status = nvJitLinkAddData(
        handle, NVJITLINK_INPUT_PTX, kMalformedPtx,
        sizeof(kMalformedPtx) - 1, "malformed.cu");
    if (status == NVJITLINK_SUCCESS)
        status = nvJitLinkComplete(handle);
    if (status != NVJITLINK_ERROR_INVALID_INPUT &&
        status != NVJITLINK_ERROR_PTX_COMPILE) {
        fprintf(stderr, "malformed PTX returned %s (%d)\n",
                link_result_name(status), (int)status);
        goto cleanup;
    }
    if (!get_diagnostics(handle, &diagnostics)) {
        print_diagnostics(&diagnostics);
        goto cleanup;
    }
    if (diagnostics.error[0] == '\0') {
        fprintf(stderr, "malformed PTX returned no error diagnostic\n");
        print_diagnostics(&diagnostics);
        goto cleanup;
    }
    printf("PASS malformed PTX isolated status=%s (%d), error log=%zu bytes\n",
           link_result_name(status), (int)status, diagnostics.error_size);
    passed = 1;

cleanup:
    if (handle && !require_link(nvJitLinkDestroy(&handle),
                                "nvJitLinkDestroy(malformed)"))
        passed = 0;
    return passed;
}

static int read_lto_file(const char *path, void **bytes_out, size_t *size_out)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "cannot open LTO IR %s\n", path);
        return 0;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "cannot seek LTO IR %s\n", path);
        fclose(file);
        return 0;
    }
    long length = ftell(file);
    if (length <= 0 || (unsigned long)length > kMaxInputBytes) {
        fprintf(stderr, "LTO IR %s has invalid size %ld\n", path, length);
        fclose(file);
        return 0;
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "cannot rewind LTO IR %s\n", path);
        fclose(file);
        return 0;
    }
    void *bytes = malloc((size_t)length);
    if (!bytes) {
        fprintf(stderr, "out of memory reading %s\n", path);
        fclose(file);
        return 0;
    }
    size_t read_count = fread(bytes, 1, (size_t)length, file);
    int close_status = fclose(file);
    if (read_count != (size_t)length || close_status != 0) {
        fprintf(stderr, "short read from LTO IR %s\n", path);
        free(bytes);
        return 0;
    }
    *bytes_out = bytes;
    *size_out = (size_t)length;
    return 1;
}

static int create_relative_ptx_file(RelativePtxFile *file,
                                    const char *ptx, size_t ptx_size)
{
    memset(file, 0, sizeof(*file));
    const char *tmpdir = getenv("TMPDIR");
    const char *bases[2] = {
        (tmpdir && tmpdir[0] == '/') ? tmpdir : "/tmp",
        "/tmp"
    };
    for (size_t i = 0; i < 2 && !file->directory_created; ++i) {
        if (i != 0 && strcmp(bases[i], bases[0]) == 0)
            continue;
        size_t base_length = strlen(bases[i]);
        const char *separator =
            base_length > 0 && bases[i][base_length - 1] == '/' ? "" : "/";
        int path_length = snprintf(file->directory, sizeof(file->directory),
                                   "%s%snvjitlink-public-XXXXXX",
                                   bases[i], separator);
        if (path_length < 0 || path_length >= (int)sizeof(file->directory))
            continue;
        if (mkdtemp(file->directory))
            file->directory_created = 1;
    }
    if (!file->directory_created) {
        fprintf(stderr, "cannot create private PTX directory: %s\n",
                strerror(errno));
        return 0;
    }
    memcpy(file->filename, "callee.ptx", sizeof("callee.ptx"));
    int path_length = snprintf(file->full_path, sizeof(file->full_path),
                               "%s/%s", file->directory, file->filename);
    if (path_length < 0 || path_length >= (int)sizeof(file->full_path)) {
        fprintf(stderr, "private PTX path is too long\n");
        return 0;
    }
    int descriptor = open(file->full_path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (descriptor < 0) {
        fprintf(stderr, "cannot create private PTX input: %s\n",
                strerror(errno));
        return 0;
    }
    file->file_created = 1;
    size_t written = 0;
    while (written < ptx_size) {
        ssize_t amount = write(descriptor, ptx + written, ptx_size - written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            fprintf(stderr, "writing relative PTX file failed: %s\n",
                    amount < 0 ? strerror(errno) : "short write");
            (void)close(descriptor);
            return 0;
        }
        written += (size_t)amount;
    }
    if (close(descriptor) != 0) {
        fprintf(stderr, "closing relative PTX file failed: %s\n",
                strerror(errno));
        return 0;
    }
    return 1;
}

static int remove_relative_ptx_file(RelativePtxFile *file)
{
    int passed = 1;
    if (file->file_created) {
        if (unlink(file->full_path) != 0) {
            fprintf(stderr, "unlink relative callee.ptx failed: %s\n",
                    strerror(errno));
            passed = 0;
        } else
            file->file_created = 0;
    }
    if (file->directory_created) {
        if (rmdir(file->directory) != 0) {
            fprintf(stderr, "remove private PTX directory failed: %s\n",
                    strerror(errno));
            passed = 0;
        } else
            file->directory_created = 0;
    }
    return passed;
}

static int add_relative_ptx_file(nvJitLinkHandle handle,
                                 const RelativePtxFile *file)
{
    int original_directory = open(".", O_RDONLY);
    if (original_directory < 0) {
        fprintf(stderr, "cannot save current directory: %s\n",
                strerror(errno));
        return 0;
    }
    if (chdir(file->directory) != 0) {
        fprintf(stderr, "cannot enter private PTX directory: %s\n",
                strerror(errno));
        (void)close(original_directory);
        return 0;
    }

    nvJitLinkResult status = nvJitLinkAddFile(
        handle, NVJITLINK_INPUT_PTX, file->filename);
    int restore_status = fchdir(original_directory);
    int restore_errno = errno;
    (void)close(original_directory);
    if (restore_status != 0) {
        fprintf(stderr, "cannot restore current directory after AddFile: %s\n",
                strerror(restore_errno));
        return 0;
    }
    return require_link(status, "nvJitLinkAddFile(relative callee PTX)");
}

static int initialize_device(DeviceState *state)
{
    memset(state, 0, sizeof(*state));
    CUdevice device;
    return require_cuda(cuInit(0), "cuInit") &&
           require_cuda(cuDeviceGet(&device, 0), "cuDeviceGet") &&
           require_cuda(cuCtxCreate_v2(&state->context, 0, device),
                        "cuCtxCreate_v2") &&
           require_cuda(cuStreamCreate(&state->stream,
                                       CU_STREAM_NON_BLOCKING),
                        "cuStreamCreate");
}

static int upload_buffers(DeviceState *state,
                          uint32_t *host_input,
                          uint32_t *host_output)
{
    const size_t bytes =
        (kElementCount + 2u * kGuardWords) * sizeof(uint32_t);
    for (size_t i = 0; i < kElementCount + 2u * kGuardWords; ++i) {
        host_input[i] = kInputGuard;
        host_output[i] = kOutputGuard;
    }
    for (uint32_t i = 0; i < kElementCount; ++i)
        host_input[kGuardWords + i] = i;

    return require_cuda(cuMemAlloc_v2(&state->input_storage, bytes),
                        "cuMemAlloc(input)") &&
           require_cuda(cuMemAlloc_v2(&state->output_storage, bytes),
                        "cuMemAlloc(output)") &&
           require_cuda(cuMemcpyHtoD_v2(state->input_storage, host_input,
                                        bytes),
                        "cuMemcpyHtoD(input)") &&
           require_cuda(cuMemcpyHtoD_v2(state->output_storage, host_output,
                                        bytes),
                        "cuMemcpyHtoD(output sentinel)");
}

static uint32_t expected_transform(uint32_t value)
{
    return value * 3u + 7u;
}

static int launch_and_check(DeviceState *state,
                            CUfunction kernel,
                            const char *kernel_name,
                            uint32_t *host_input,
                            uint32_t *host_output)
{
    CUdeviceptr device_input = state->input_storage +
                               kGuardWords * sizeof(uint32_t);
    CUdeviceptr device_output = state->output_storage +
                                kGuardWords * sizeof(uint32_t);
    unsigned int count = kElementCount;
    void *parameters[] = {&device_input, &device_output, &count};
    unsigned int grid = (kElementCount + kBlockSize - 1u) / kBlockSize;
    if (!require_cuda(cuLaunchKernel(kernel, grid, 1, 1,
                                     kBlockSize, 1, 1, 0,
                                     state->stream, parameters, NULL),
                      "cuLaunchKernel") ||
        !require_cuda(cuStreamSynchronize(state->stream),
                      "cuStreamSynchronize") ||
        !require_cuda(cuMemcpyDtoH_v2(host_output, state->output_storage,
                                      (kElementCount + 2u * kGuardWords) *
                                          sizeof(uint32_t)),
                      "cuMemcpyDtoH(output)") ||
        !require_cuda(cuMemcpyDtoH_v2(host_input, state->input_storage,
                                      (kElementCount + 2u * kGuardWords) *
                                          sizeof(uint32_t)),
                      "cuMemcpyDtoH(input)"))
        return 0;

    for (size_t i = 0; i < kGuardWords; ++i) {
        size_t right = kGuardWords + kElementCount + i;
        if (host_input[i] != kInputGuard || host_input[right] != kInputGuard ||
            host_output[i] != kOutputGuard ||
            host_output[right] != kOutputGuard) {
            fprintf(stderr, "%s guard changed at %zu\n", kernel_name, i);
            return 0;
        }
    }
    for (uint32_t i = 0; i < kElementCount; ++i) {
        uint32_t expected = expected_transform(i);
        uint32_t actual = host_output[kGuardWords + i];
        if (actual != expected) {
            fprintf(stderr,
                    "%s mismatch at %u: expected %u, got %u\n",
                    kernel_name, i, expected, actual);
            return 0;
        }
    }
    printf("PASS %s (%u numeric values, input/output guards, explicit stream)\n",
           kernel_name, (unsigned)kElementCount);
    return 1;
}

static int execute_cubin_image(const void *cubin, size_t cubin_size,
                               const char *kernel_name)
{
    DeviceState device = {0};
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    uint32_t host_input[kElementCount + 2 * kGuardWords];
    uint32_t host_output[kElementCount + 2 * kGuardWords];
    int passed = 0;

    if (!cubin || cubin_size == 0) {
        fprintf(stderr, "%s: empty cubin image\n", kernel_name);
        goto cleanup;
    }
    if (!initialize_device(&device) ||
        !require_cuda(cuModuleLoadDataEx(&module, cubin, 0, NULL, NULL),
                      "cuModuleLoadDataEx(linked cubin)") ||
        !require_cuda(cuModuleGetFunction(&kernel, module, kernel_name),
                      "cuModuleGetFunction(linked entry)") ||
        !upload_buffers(&device, host_input, host_output) ||
        !launch_and_check(&device, kernel, kernel_name,
                          host_input, host_output))
        goto cleanup;
    passed = 1;

cleanup:
    if (module && !require_cuda(cuModuleUnload(module),
                                "cuModuleUnload(linked cubin)"))
        passed = 0;
    if (device.output_storage &&
        !require_cuda(cuMemFree_v2(device.output_storage),
                      "cuMemFree(output)"))
        passed = 0;
    if (device.input_storage &&
        !require_cuda(cuMemFree_v2(device.input_storage),
                      "cuMemFree(input)"))
        passed = 0;
    if (device.stream && !require_cuda(cuStreamDestroy_v2(device.stream),
                                       "cuStreamDestroy"))
        passed = 0;
    if (device.context && !require_cuda(cuCtxDestroy_v2(device.context),
                                        "cuCtxDestroy_v2"))
        passed = 0;
    return passed;
}

static int run_linked_kernel(LinkInput input_kind,
                             const char *lto_dir,
                             const char *kernel_name)
{
    nvJitLinkHandle handle = NULL;
    LinkDiagnostics diagnostics = {0};
    RelativePtxFile relative_file = {0};
    void *cubin = NULL;
    size_t cubin_size = 0;
    void *caller_ltoir = NULL;
    void *callee_ltoir = NULL;
    size_t caller_size = 0;
    size_t callee_size = 0;
    char caller_path[4096];
    char callee_path[4096];
    int passed = 0;

    if (!require_link(create_link(&handle, input_kind == kLtoInput),
                      "nvJitLinkCreate(success)") || !handle)
        goto cleanup;
    if (input_kind == kPtxInput) {
        if (!require_link(nvJitLinkAddData(
                              handle, NVJITLINK_INPUT_PTX, kCallerPtx,
                              sizeof(kCallerPtx) - 1, "caller.ptx"),
                          "nvJitLinkAddData(caller PTX)") ||
            !create_relative_ptx_file(&relative_file, kCalleePtx,
                                      sizeof(kCalleePtx) - 1) ||
            !add_relative_ptx_file(handle, &relative_file))
            goto cleanup;
    } else {
        if (snprintf(caller_path, sizeof(caller_path), "%s/caller.ltoir",
                     lto_dir) >= (int)sizeof(caller_path) ||
            snprintf(callee_path, sizeof(callee_path), "%s/callee.ltoir",
                     lto_dir) >= (int)sizeof(callee_path)) {
            fprintf(stderr, "LTO input path is too long\n");
            goto cleanup;
        }
        if (!read_lto_file(caller_path, &caller_ltoir, &caller_size) ||
            !read_lto_file(callee_path, &callee_ltoir, &callee_size))
            goto cleanup;
        if (!require_link(nvJitLinkAddData(
                              handle, NVJITLINK_INPUT_LTOIR, caller_ltoir,
                              caller_size, "caller.ltoir"),
                          "nvJitLinkAddData(caller LTO IR)") ||
            !require_link(nvJitLinkAddData(
                              handle, NVJITLINK_INPUT_LTOIR, callee_ltoir,
                              callee_size, "callee.ltoir"),
                          "nvJitLinkAddData(callee LTO IR)"))
            goto cleanup;
    }

    nvJitLinkResult complete_status = nvJitLinkComplete(handle);
    if (!remove_relative_ptx_file(&relative_file))
        goto cleanup;
    if (!require_link(complete_status, "nvJitLinkComplete") ||
        !require_link(nvJitLinkGetLinkedCubinSize(handle, &cubin_size),
                      "nvJitLinkGetLinkedCubinSize") ||
        cubin_size == 0 || cubin_size > kMaxInputBytes) {
        fprintf(stderr, "nvJitLink returned invalid cubin size %zu\n",
                cubin_size);
        goto cleanup;
    }
    cubin = malloc(cubin_size);
    if (!cubin) {
        fprintf(stderr, "out of memory for %zu-byte linked cubin\n",
                cubin_size);
        goto cleanup;
    }
    if (!require_link(nvJitLinkGetLinkedCubin(handle, cubin),
                      "nvJitLinkGetLinkedCubin") ||
        !get_diagnostics(handle, &diagnostics)) {
        print_diagnostics(&diagnostics);
        goto cleanup;
    }
    print_diagnostics(&diagnostics);
    if (!require_link(nvJitLinkDestroy(&handle),
                      "nvJitLinkDestroy(after cubin copy)"))
        goto cleanup;
    handle = NULL;
    if (!execute_cubin_image(cubin, cubin_size, kernel_name))
        goto cleanup;
    free(cubin);
    cubin = NULL;

    if (input_kind == kPtxInput)
        printf("PASS public native nvJitLink PTX cross-module API, cubin=%zu bytes\n",
               cubin_size);
    else
        printf("PASS public native nvJitLink LTO-IR pair, cubin=%zu bytes\n",
               cubin_size);
    passed = 1;

cleanup:
    if (relative_file.file_created &&
        !remove_relative_ptx_file(&relative_file))
        passed = 0;
    free(caller_ltoir);
    free(callee_ltoir);
    free(cubin);
    if (handle && !require_link(nvJitLinkDestroy(&handle),
                                "nvJitLinkDestroy(success)"))
        passed = 0;
    return passed;
}

static int run_lto_ptx_round_trip(const char *lto_dir)
{
    const char *ptx_options[] = {
        "-arch=sm_86", "-lto", "-ptx", "-verbose"};
    const char *cubin_options[] = {"-arch=sm_86", "-verbose"};
    nvJitLinkHandle ptx_handle = NULL;
    nvJitLinkHandle cubin_handle = NULL;
    LinkDiagnostics diagnostics = {0};
    void *caller_ltoir = NULL;
    void *callee_ltoir = NULL;
    size_t caller_size = 0;
    size_t callee_size = 0;
    void *linked_ptx = NULL;
    size_t linked_ptx_size = 0;
    void *cubin = NULL;
    size_t cubin_size = 0;
    char caller_path[4096];
    char callee_path[4096];
    int passed = 0;

    if (snprintf(caller_path, sizeof(caller_path), "%s/caller.ltoir",
                 lto_dir) >= (int)sizeof(caller_path) ||
        snprintf(callee_path, sizeof(callee_path), "%s/callee.ltoir",
                 lto_dir) >= (int)sizeof(callee_path)) {
        fprintf(stderr, "LTO input path is too long\n");
        goto cleanup;
    }
    if (!read_lto_file(caller_path, &caller_ltoir, &caller_size) ||
        !read_lto_file(callee_path, &callee_ltoir, &callee_size))
        goto cleanup;

    if (!require_link(nvJitLinkCreate(&ptx_handle, 4, ptx_options),
                      "nvJitLinkCreate(LTO PTX)") || !ptx_handle ||
        !require_link(nvJitLinkAddData(
                          ptx_handle, NVJITLINK_INPUT_LTOIR, caller_ltoir,
                          caller_size, "caller.ltoir"),
                      "nvJitLinkAddData(LTO caller for PTX)") ||
        !require_link(nvJitLinkAddData(
                          ptx_handle, NVJITLINK_INPUT_LTOIR, callee_ltoir,
                          callee_size, "callee.ltoir"),
                      "nvJitLinkAddData(LTO callee for PTX)") ||
        !require_link(nvJitLinkComplete(ptx_handle),
                      "nvJitLinkComplete(LTO PTX)") ||
        !require_link(nvJitLinkGetLinkedPtxSize(ptx_handle,
                                                &linked_ptx_size),
                      "nvJitLinkGetLinkedPtxSize") ||
        linked_ptx_size == 0 || linked_ptx_size > kMaxInputBytes) {
        fprintf(stderr, "nvJitLink returned invalid linked PTX size %zu\n",
                linked_ptx_size);
        goto cleanup;
    }
    linked_ptx = malloc(linked_ptx_size + kPtxGuardBytes);
    if (!linked_ptx) {
        fprintf(stderr, "out of memory for %zu-byte linked PTX\n",
                linked_ptx_size);
        goto cleanup;
    }
    memset((char *)linked_ptx + linked_ptx_size, 0xa5, kPtxGuardBytes);
    if (!require_link(nvJitLinkGetLinkedPtx(ptx_handle, linked_ptx),
                      "nvJitLinkGetLinkedPtx") ||
        ((char *)linked_ptx)[linked_ptx_size - 1] != '\0') {
        fprintf(stderr, "linked PTX is not NUL-terminated at reported size %zu\n",
                linked_ptx_size);
        goto cleanup;
    }
    for (size_t i = 0; i < kPtxGuardBytes; ++i) {
        if (((unsigned char *)linked_ptx)[linked_ptx_size + i] != 0xa5u) {
            fprintf(stderr, "nvJitLinkGetLinkedPtx wrote into guard byte %zu\n",
                    i);
            goto cleanup;
        }
    }
    if (!strstr((const char *)linked_ptx, "nvk_lto_caller")) {
        fprintf(stderr, "linked PTX does not contain nvk_lto_caller\n");
        goto cleanup;
    }
    if (!get_diagnostics(ptx_handle, &diagnostics)) {
        print_diagnostics(&diagnostics);
        goto cleanup;
    }
    print_diagnostics(&diagnostics);
    if (!require_link(nvJitLinkDestroy(&ptx_handle),
                      "nvJitLinkDestroy(after PTX copy)"))
        goto cleanup;
    ptx_handle = NULL;

    if (!require_link(nvJitLinkCreate(&cubin_handle, 2, cubin_options),
                      "nvJitLinkCreate(PTX to cubin)") || !cubin_handle ||
        !require_link(nvJitLinkAddData(
                          cubin_handle, NVJITLINK_INPUT_PTX, linked_ptx,
                          linked_ptx_size, "linked-lto.ptx"),
                      "nvJitLinkAddData(linked LTO PTX)") ||
        !require_link(nvJitLinkComplete(cubin_handle),
                      "nvJitLinkComplete(PTX to cubin)") ||
        !require_link(nvJitLinkGetLinkedCubinSize(cubin_handle, &cubin_size),
                      "nvJitLinkGetLinkedCubinSize(PTX to cubin)") ||
        cubin_size == 0 || cubin_size > kMaxInputBytes) {
        fprintf(stderr, "nvJitLink returned invalid round-trip cubin size %zu\n",
                cubin_size);
        goto cleanup;
    }
    cubin = malloc(cubin_size);
    if (!cubin) {
        fprintf(stderr, "out of memory for %zu-byte round-trip cubin\n",
                cubin_size);
        goto cleanup;
    }
    if (!require_link(nvJitLinkGetLinkedCubin(cubin_handle, cubin),
                      "nvJitLinkGetLinkedCubin(PTX to cubin)") ||
        !get_diagnostics(cubin_handle, &diagnostics)) {
        print_diagnostics(&diagnostics);
        goto cleanup;
    }
    print_diagnostics(&diagnostics);
    if (!require_link(nvJitLinkDestroy(&cubin_handle),
                      "nvJitLinkDestroy(after round-trip cubin copy)"))
        goto cleanup;
    cubin_handle = NULL;
    if (!execute_cubin_image(cubin, cubin_size, "nvk_lto_caller"))
        goto cleanup;
    printf("PASS public nvJitLink LTO -> linked PTX (%zu bytes incl NUL) -> PTX link -> cubin (%zu bytes)\n",
           linked_ptx_size, cubin_size);
    passed = 1;

cleanup:
    free(caller_ltoir);
    free(callee_ltoir);
    free(linked_ptx);
    free(cubin);
    if (ptx_handle && !require_link(nvJitLinkDestroy(&ptx_handle),
                                    "nvJitLinkDestroy(LTO PTX cleanup)"))
        passed = 0;
    if (cubin_handle && !require_link(nvJitLinkDestroy(&cubin_handle),
                                      "nvJitLinkDestroy(PTX cubin cleanup)"))
        passed = 0;
    return passed;
}

int main(int argc, char **argv)
{
    const char *lto_dir = NULL;
    if (argc == 3 && strcmp(argv[1], "--lto-dir") == 0)
        lto_dir = argv[2];
    else if (argc != 1) {
        fprintf(stderr, "usage: %s [--lto-dir DIR]\n", argv[0]);
        return 2;
    }

    unsigned int major = 0, minor = 0;
    if (!require_link(nvJitLinkVersion(&major, &minor),
                      "nvJitLinkVersion"))
        return 1;
    if (major != 12 || minor != 9) {
        fprintf(stderr, "expected nvJitLink 12.9, got %u.%u\n", major, minor);
        return 1;
    }
    printf("nvJitLink API version %u.%u\n", major, minor);

    if (!run_create_error_regressions())
        return 1;
    if (!run_failure_diagnostics())
        return 1;
    if (!run_linked_kernel(kPtxInput, NULL, "nvk_link_caller"))
        return 1;
    if (lto_dir) {
        if (!run_linked_kernel(kLtoInput, lto_dir, "nvk_lto_caller") ||
            !run_lto_ptx_round_trip(lto_dir))
            return 1;
    }
    return 0;
}
