/*
 * Public NVRTC acceptance client. It compiles two independent programs in
 * parallel from source plus an in-memory template header and -D options,
 * obtains PTX/CUBIN and a template's lowered name, recompiles one program,
 * then launches all three generated images on non-default streams and checks
 * every result and both output guards.
 */

#include <cuda.h>
#include <nvrtc.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kElementCount = 259,
    kBlockSize = 128,
    kGuardCount = 2,
    kGuardWords = kElementCount + kGuardCount,
    kMaxLogBytes = 4 * 1024 * 1024,
    kMaxPtxBytes = 16 * 1024 * 1024,
    kMaxCubinBytes = 64 * 1024 * 1024,
    kGuardTailBytes = 32
};

static const uint32_t kGuard = UINT32_C(0xdeadbeef);

static const char kHeader[] =
    "#ifndef NVRTC_MEMORY_TEMPLATE_HPP\n"
    "#define NVRTC_MEMORY_TEMPLATE_HPP\n"
    "template <unsigned int Bias>\n"
    "__device__ __forceinline__ unsigned int nvrtc_add_bias(unsigned int value) {\n"
    "  return value + Bias;\n"
    "}\n"
    "#endif\n";

static const char kSource[] =
    "#include \"nvrtc_memory_template.hpp\"\n"
    "#ifndef NVRTC_BIAS\n"
    "#error NVRTC_BIAS must be provided through -D\n"
    "#endif\n"
    "template <unsigned int Scale>\n"
    "__global__ void nvrtc_transform_kernel(const unsigned int *input,\n"
    "                                       unsigned int *output,\n"
    "                                       unsigned int count) {\n"
    "  unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "  if (index < count)\n"
    "    output[index] = nvrtc_add_bias<NVRTC_BIAS>(input[index] * Scale);\n"
    "}\n";

static const char kInvalidSource[] =
    "extern \"C\" __global__ void nvrtc_broken_kernel( {\n"
    "  this is intentionally not valid CUDA C++;\n"
    "}\n";

static const char *const kHeaderSources[] = {kHeader};
static const char *const kHeaderNames[] = {"nvrtc_memory_template.hpp"};
static const char kNameExpression[] = "nvrtc_transform_kernel<5>";
static const char kMissingNameExpression[] = "nvrtc_missing_kernel<5>";

static int all_bytes_equal(const unsigned char *bytes,
                           size_t size,
                           unsigned char value)
{
    for (size_t index = 0; index < size; ++index) {
        if (bytes[index] != value)
            return 0;
    }
    return 1;
}

typedef struct CompileJob {
    nvrtcProgram program;
    int option_count;
    const char *const *options;
    nvrtcResult result;
} CompileJob;

typedef struct FlowCallbackState {
    atomic_uint calls;
    atomic_uint invalid_arguments;
} FlowCallbackState;

static int count_flow_callback(void *payload, void *reserved)
{
    FlowCallbackState *state = payload;
    if (!state)
        return 1;
    if (reserved)
        atomic_store_explicit(&state->invalid_arguments, 1u,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&state->calls, 1u, memory_order_relaxed);
    return 0;
}

static void report_nvrtc(const char *operation, nvrtcResult result)
{
    const char *description = nvrtcGetErrorString(result);
    fprintf(stderr, "%s: %s (%d)\n", operation,
            description ? description : "<no NVRTC error string>",
            (int)result);
}

static int check_nvrtc(const char *operation, nvrtcResult result)
{
    if (result == NVRTC_SUCCESS)
        return 1;
    report_nvrtc(operation, result);
    return 0;
}

static int expect_nvrtc(const char *operation,
                        nvrtcResult actual,
                        nvrtcResult expected)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s returned ", operation);
    report_nvrtc("actual", actual);
    fprintf(stderr, "expected ");
    report_nvrtc(operation, expected);
    return 0;
}

static int check_cuda(const char *operation, CUresult result)
{
    if (result == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s: %s (%s), status=%d\n", operation,
            name ? name : "<unknown CUDA error>",
            description ? description : "<no CUDA error string>",
            (int)result);
    return 0;
}

static void *compile_program_thread(void *opaque)
{
    CompileJob *job = opaque;
    job->result = nvrtcCompileProgram(job->program,
                                      job->option_count,
                                      job->options);
    return NULL;
}

static int create_program(nvrtcProgram *program,
                          const char *source,
                          const char *name)
{
    return check_nvrtc(name,
                       nvrtcCreateProgram(program, source, name,
                                          1, kHeaderSources, kHeaderNames));
}

static int get_program_log(nvrtcProgram program,
                           const char *label,
                           int require_diagnostic,
                           const char *required_text)
{
    size_t size = 0;
    char *buffer = NULL;
    int passed = 0;

    if (!check_nvrtc("nvrtcGetProgramLogSize",
                     nvrtcGetProgramLogSize(program, &size)))
        goto cleanup;
    if (size == 0 || size > kMaxLogBytes) {
        fprintf(stderr, "%s reported unreasonable log size %zu\n", label, size);
        goto cleanup;
    }
    buffer = malloc(size + kGuardTailBytes);
    if (!buffer) {
        fprintf(stderr, "%s log allocation failed\n", label);
        goto cleanup;
    }
    memset(buffer, 0xa5, size + kGuardTailBytes);
    if (!check_nvrtc("nvrtcGetProgramLog", nvrtcGetProgramLog(program, buffer)))
        goto cleanup;
    if (buffer[size - 1] != '\0' ||
        memchr(buffer, '\0', size) == NULL ||
        !all_bytes_equal((const unsigned char *)buffer + size,
                         kGuardTailBytes, 0xa5)) {
        fprintf(stderr, "%s log has invalid termination or overwrote its guard\n",
                label);
        goto cleanup;
    }
    if (require_diagnostic && buffer[0] == '\0') {
        fprintf(stderr, "%s compilation failure returned an empty log\n", label);
        goto cleanup;
    }
    if (required_text && !strstr(buffer, required_text)) {
        fprintf(stderr, "%s log does not contain expected text: %s\n",
                label, required_text);
        goto cleanup;
    }
    printf("%s log (%zu bytes): %s\n", label, size,
           buffer[0] ? buffer : "<empty>");
    passed = 1;

cleanup:
    free(buffer);
    return passed;
}

static int get_ptx(nvrtcProgram program,
                   const char *label,
                   const char *lowered_name,
                   char **ptx_out,
                   size_t *size_out)
{
    size_t size = 0;
    char *ptx = NULL;
    int passed = 0;

    *ptx_out = NULL;
    *size_out = 0;
    if (!check_nvrtc("nvrtcGetPTXSize", nvrtcGetPTXSize(program, &size)))
        goto cleanup;
    if (size < 2 || size > kMaxPtxBytes) {
        fprintf(stderr, "%s reported unreasonable PTX size %zu\n", label, size);
        goto cleanup;
    }
    ptx = malloc(size + kGuardTailBytes);
    if (!ptx) {
        fprintf(stderr, "%s PTX allocation failed\n", label);
        goto cleanup;
    }
    memset(ptx, 0xa5, size + kGuardTailBytes);
    if (!check_nvrtc("nvrtcGetPTX", nvrtcGetPTX(program, ptx)))
        goto cleanup;
    if (ptx[size - 1] != '\0' ||
        memchr(ptx, 0xa5, size) != NULL ||
        !all_bytes_equal((const unsigned char *)ptx + size,
                         kGuardTailBytes, 0xa5)) {
        fprintf(stderr, "%s PTX has invalid size/termination or overwrote its guard\n",
                label);
        goto cleanup;
    }
    if (!strstr(ptx, ".target sm_86") ||
        !strstr(ptx, ".entry") ||
        (lowered_name && !strstr(ptx, lowered_name))) {
        fprintf(stderr, "%s PTX is missing sm_86 or the named template entry\n",
                label);
        goto cleanup;
    }
    *ptx_out = ptx;
    *size_out = size;
    ptx = NULL;
    printf("%s PTX size=%zu target=sm_86\n", label, size);
    passed = 1;

cleanup:
    free(ptx);
    return passed;
}

static int get_cubin(nvrtcProgram program,
                     const char *label,
                     char **cubin_out,
                     size_t *size_out)
{
    size_t size = 0;
    char *cubin = NULL;
    int passed = 0;

    *cubin_out = NULL;
    *size_out = 0;
    if (!check_nvrtc("nvrtcGetCUBINSize", nvrtcGetCUBINSize(program, &size)))
        goto cleanup;
    if (size < 4 || size > kMaxCubinBytes) {
        fprintf(stderr, "%s reported invalid sm_86 CUBIN size %zu\n", label, size);
        goto cleanup;
    }
    cubin = malloc(size + kGuardTailBytes);
    if (!cubin) {
        fprintf(stderr, "%s CUBIN allocation failed\n", label);
        goto cleanup;
    }
    memset(cubin, 0xa5, size + kGuardTailBytes);
    if (!check_nvrtc("nvrtcGetCUBIN", nvrtcGetCUBIN(program, cubin)))
        goto cleanup;
    if ((unsigned char)cubin[0] != 0x7f || cubin[1] != 'E' ||
        cubin[2] != 'L' || cubin[3] != 'F' ||
        !all_bytes_equal((const unsigned char *)cubin + size,
                         kGuardTailBytes, 0xa5)) {
        fprintf(stderr, "%s CUBIN is not a bounded ELF image\n", label);
        goto cleanup;
    }
    *cubin_out = cubin;
    *size_out = size;
    cubin = NULL;
    printf("%s CUBIN size=%zu bytes\n", label, size);
    passed = 1;

cleanup:
    free(cubin);
    return passed;
}

static int get_lowered_name(nvrtcProgram program,
                            const char *expression,
                            char *output,
                            size_t output_capacity,
                            const char *label)
{
    const char *lowered = NULL;
    if (!check_nvrtc(label,
                     nvrtcGetLoweredName(program, expression, &lowered)))
        return 0;
    if (!lowered || !lowered[0] || strlen(lowered) >= output_capacity) {
        fprintf(stderr, "%s returned an empty or oversized lowered name\n", label);
        return 0;
    }
    strcpy(output, lowered);
    return 1;
}

static int run_image(CUcontext context,
                     const void *image,
                     size_t image_size,
                     int is_ptx,
                     const char *kernel_name,
                     uint32_t bias,
                     const uint32_t *input,
                     const char *label)
{
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUstream stream = NULL;
    CUdeviceptr device_input = 0;
    CUdeviceptr device_output = 0;
    uint32_t output[kGuardWords];
    size_t input_bytes = (size_t)kElementCount * sizeof(input[0]);
    size_t output_bytes = sizeof(output);
    uint32_t count = kElementCount;
    int launch_submitted = 0;
    int passed = 0;
    unsigned char *image_snapshot = NULL;

    if (!is_ptx) {
        if (!image || image_size < 4u) {
            fprintf(stderr, "%s received an invalid CUBIN image\n", label);
            return 0;
        }
        image_snapshot = malloc(image_size);
        if (!image_snapshot) {
            fprintf(stderr, "%s CUBIN snapshot allocation failed\n", label);
            return 0;
        }
        memcpy(image_snapshot, image, image_size);
    }
    for (size_t index = 0; index < kGuardWords; ++index)
        output[index] = kGuard;

    if (is_ptx) {
        if (!check_cuda("cuModuleLoadDataEx(PTX)",
                        cuModuleLoadDataEx(&module, image, 0, NULL, NULL)))
            goto cleanup;
    } else if (!check_cuda("cuModuleLoadData(CUBIN)",
                           cuModuleLoadData(&module, image))) {
        goto cleanup;
    }
    if (!check_cuda("cuModuleGetFunction(template lowered name)",
                    cuModuleGetFunction(&function, module, kernel_name)) ||
        !check_cuda("cuStreamCreate(non-default)", cuStreamCreate(&stream, 0)) ||
        !check_cuda("cuMemAlloc(input)", cuMemAlloc_v2(&device_input, input_bytes)) ||
        !check_cuda("cuMemAlloc(output)", cuMemAlloc_v2(&device_output, output_bytes)) ||
        !check_cuda("cuMemcpyHtoD(input)",
                    cuMemcpyHtoD_v2(device_input, input, input_bytes)) ||
        !check_cuda("cuMemcpyHtoD(output guards)",
                    cuMemcpyHtoD_v2(device_output, output, output_bytes)))
        goto cleanup;

    CUdeviceptr device_payload = device_output + sizeof(uint32_t);
    void *arguments[] = {&device_input, &device_payload, &count};
    if (!check_cuda("cuLaunchKernel(non-default stream)",
                    cuLaunchKernel(function,
                                   (kElementCount + kBlockSize - 1) / kBlockSize,
                                   1, 1, kBlockSize, 1, 1, 0,
                                   stream, arguments, NULL)))
        goto cleanup;
    launch_submitted = 1;
    if (!check_cuda("cuStreamSynchronize", cuStreamSynchronize(stream)) ||
        !check_cuda("cuMemcpyDtoH(results and guards)",
                    cuMemcpyDtoH_v2(output, device_output, output_bytes)))
        goto cleanup;

    if (output[0] != kGuard || output[kElementCount + 1] != kGuard) {
        fprintf(stderr, "%s output guard changed: before=%08x after=%08x\n",
                label, output[0], output[kElementCount + 1]);
        goto cleanup;
    }
    for (uint32_t index = 0; index < kElementCount; ++index) {
        const uint32_t expected = input[index] * 5u + bias;
        if (output[index + 1] != expected) {
            fprintf(stderr, "%s index=%u expected=%08x got=%08x\n",
                    label, index, expected, output[index + 1]);
            goto cleanup;
        }
    }
    printf("PASS %s: %u values, guards intact, non-default stream\n",
           label, kElementCount);
    passed = 1;

cleanup:
    if (stream && launch_submitted)
        (void)cuStreamSynchronize(stream);
    if (device_output &&
        !check_cuda("cuMemFree(output)", cuMemFree_v2(device_output)))
        passed = 0;
    if (device_input &&
        !check_cuda("cuMemFree(input)", cuMemFree_v2(device_input)))
        passed = 0;
    if (stream &&
        !check_cuda("cuStreamDestroy", cuStreamDestroy_v2(stream)))
        passed = 0;
    if (module &&
        !check_cuda("cuModuleUnload", cuModuleUnload(module)))
        passed = 0;
    if (image_snapshot && memcmp(image_snapshot, image, image_size) != 0) {
        fprintf(stderr, "%s changed the caller-owned CUBIN bytes\n", label);
        passed = 0;
    }
    free(image_snapshot);
    (void)context;
    return passed;
}

static int test_failure_paths(void)
{
    nvrtcProgram broken = NULL;
    nvrtcProgram bad_option = NULL;
    const char *const arch_option[] = {"--gpu-architecture=compute_86"};
    const char *const invalid_option[] = {"--nvk-nvrtc-option-does-not-exist"};
    int passed = 0;

    if (!expect_nvrtc("nvrtcVersion(NULL, minor)",
                      nvrtcVersion(NULL, &(int){0}), NVRTC_ERROR_INVALID_INPUT) ||
        !expect_nvrtc("nvrtcCompileProgram(NULL)",
                      nvrtcCompileProgram(NULL, 0, NULL), NVRTC_ERROR_INVALID_PROGRAM) ||
        !expect_nvrtc("nvrtcGetPTXSize(NULL)",
                      nvrtcGetPTXSize(NULL, &(size_t){0}), NVRTC_ERROR_INVALID_PROGRAM))
        goto cleanup;

    if (!create_program(&broken, kInvalidSource, "nvrtc_invalid_source.cu"))
        goto cleanup;
    nvrtcResult compile_result = nvrtcCompileProgram(broken, 1, arch_option);
    if (!expect_nvrtc("invalid-source compilation",
                      compile_result, NVRTC_ERROR_COMPILATION) ||
        !get_program_log(broken, "invalid-source compilation", 1, NULL))
        goto cleanup;

    if (!create_program(&bad_option, kSource, "nvrtc_invalid_option.cu"))
        goto cleanup;
    if (!expect_nvrtc("invalid compile option",
                      nvrtcCompileProgram(bad_option, 1, invalid_option),
                      NVRTC_ERROR_INVALID_OPTION))
        goto cleanup;
    /* NVIDIA NVRTC 12.9.86 returns INVALID_OPTION, keeps the diagnostic,
       and exposes no generated image after this first failed compile. */
    if (!get_program_log(bad_option, "invalid-option compilation", 1,
                         "--nvk-nvrtc-option-does-not-exist"))
        goto cleanup;
    size_t failed_ptx_size = SIZE_MAX;
    size_t failed_cubin_size = SIZE_MAX;
    if (!check_nvrtc("nvrtcGetPTXSize(after invalid option)",
                     nvrtcGetPTXSize(bad_option, &failed_ptx_size)) ||
        failed_ptx_size != 1 ||
        !check_nvrtc("nvrtcGetCUBINSize(after invalid option)",
                     nvrtcGetCUBINSize(bad_option, &failed_cubin_size)) ||
        failed_cubin_size != 0) {
        fprintf(stderr,
                "invalid-option getters expected PTX size 1 and CUBIN size 0; got %zu and %zu\n",
                failed_ptx_size, failed_cubin_size);
        goto cleanup;
    }
    passed = 1;

cleanup:
    if (broken)
        (void)nvrtcDestroyProgram(&broken);
    if (bad_option)
        (void)nvrtcDestroyProgram(&bad_option);
    return passed;
}

static int test_owned_inputs(void)
{
    char source[] =
        "#include \"nvrtc_mutable_header.hpp\"\n"
        "extern \"C\" __global__ void nvrtc_deep_copy_kernel(unsigned int *out) {\n"
        "  out[0] = NVRTC_MUTABLE_VALUE;\n"
        "}\n";
    char header[] = "#define NVRTC_MUTABLE_VALUE 0x1234u\n";
    char include_name[] = "nvrtc_mutable_header.hpp";
    char program_name[] = "nvrtc_deep_copy.cu";
    char expression[] = "nvrtc_deep_copy_kernel";
    const char *header_sources[] = {header};
    const char *header_names[] = {include_name};
    const char *const options[] = {
        "--gpu-architecture=compute_86", "--std=c++14"
    };
    nvrtcProgram program = NULL;
    char *ptx = NULL;
    size_t ptx_size = 0;
    char lowered_buffer[512] = {0};
    const char *lowered = lowered_buffer;
    int passed = 0;

    if (!check_nvrtc("nvrtcCreateProgram(deep-copy inputs)",
                     nvrtcCreateProgram(&program, source, program_name,
                                        1, header_sources, header_names)))
        goto cleanup;
    memset(source, 'x', sizeof(source) - 1u);
    memset(header, 'x', sizeof(header) - 1u);
    memset(include_name, 'x', sizeof(include_name) - 1u);
    memset(program_name, 'x', sizeof(program_name) - 1u);
    if (!check_nvrtc("nvrtcAddNameExpression(deep-copy input)",
                     nvrtcAddNameExpression(program, expression)))
        goto cleanup;
    memset(expression, 'x', sizeof(expression) - 1u);
    if (!check_nvrtc("nvrtcCompileProgram(deep-copy inputs)",
                     nvrtcCompileProgram(program,
                                         (int)(sizeof(options) / sizeof(options[0])),
                                         options)) ||
        !get_program_log(program, "deep-copy input compilation", 0, NULL) ||
        !get_lowered_name(program, "nvrtc_deep_copy_kernel", lowered_buffer,
                          sizeof(lowered_buffer),
                          "nvrtcGetLoweredName(deep-copy input)") ||
        !strstr(lowered, "nvrtc_deep_copy_kernel") ||
        !get_ptx(program, "deep-copy compute_86 program", lowered,
                 &ptx, &ptx_size))
        goto cleanup;
    puts("PASS NVRTC deep-copied source, header, include name, program name, and expression");
    passed = 1;

cleanup:
    free(ptx);
    if (program) {
        nvrtcResult result = nvrtcDestroyProgram(&program);
        if (result != NVRTC_SUCCESS) {
            report_nvrtc("nvrtcDestroyProgram(deep-copy inputs)", result);
            passed = 0;
        }
    }
    return passed;
}

int main(int argc, char **argv)
{
    int flow_callback_enabled =
        argc == 2 && strcmp(argv[1], "--flow-callback") == 0;
    if (argc > 2 || (argc == 2 && !flow_callback_enabled)) {
        fputs("usage: nvrtc_compile_run [--flow-callback]\n", stderr);
        return EXIT_FAILURE;
    }
    const char *const ptx_options[] = {
        "--gpu-architecture=compute_86", "--std=c++14", "-DNVRTC_BIAS=37"
    };
    const char *const cubin_options[] = {
        "--gpu-architecture=sm_86", "--std=c++14", "-DNVRTC_BIAS=73"
    };
    const char *const recompile_options[] = {
        "--gpu-architecture=compute_86", "--std=c++14", "-DNVRTC_BIAS=41"
    };
    const char *const invalid_option_after_success[] = {
        "--gpu-architecture=compute_86", "--std=c++14", "-DNVRTC_BIAS=43",
        "--nvk-nvrtc-option-does-not-exist"
    };
    nvrtcProgram ptx_program = NULL;
    nvrtcProgram cubin_program = NULL;
    char *ptx = NULL;
    char *recompiled_ptx = NULL;
    char *cubin = NULL;
    size_t ptx_size = 0;
    size_t recompiled_ptx_size = 0;
    size_t cubin_size = 0;
    char ptx_lowered_name[512] = {0};
    char cubin_lowered_name[512] = {0};
    char recompiled_lowered_name[512] = {0};
    const char *stable_lowered_name = NULL;
    CUdevice device = 0;
    CUcontext context = NULL;
    uint32_t input[kElementCount];
    int major = 0;
    int minor = 0;
    int passed = 0;
    pthread_t ptx_thread;
    pthread_t cubin_thread;
    int ptx_thread_started = 0;
    int cubin_thread_started = 0;
    const char *lowered_before_compile = NULL;
    CompileJob ptx_job = {0};
    CompileJob cubin_job = {0};
    FlowCallbackState flow_state;
    atomic_init(&flow_state.calls, 0u);
    atomic_init(&flow_state.invalid_arguments, 0u);

    if (!check_nvrtc("nvrtcVersion", nvrtcVersion(&major, &minor)))
        goto cleanup;
    printf("NVRTC version %d.%d\n", major, minor);
    if (major != 12 || minor != 9) {
        fprintf(stderr, "expected the pinned NVRTC 12.9 API, got %d.%d\n",
                major, minor);
        goto cleanup;
    }
    const char *success_name = nvrtcGetErrorString(NVRTC_SUCCESS);
    const char *invalid_option_name = nvrtcGetErrorString(NVRTC_ERROR_INVALID_OPTION);
    if (!success_name || !success_name[0] ||
        !invalid_option_name || !invalid_option_name[0]) {
        fprintf(stderr, "nvrtcGetErrorString returned an empty description\n");
        goto cleanup;
    }
    if (strcmp(nvrtcGetErrorString((nvrtcResult)999),
               "NVRTC_ERROR unknown") != 0) {
        fprintf(stderr, "nvrtcGetErrorString(unknown) differs from CUDA 12.9.86\n");
        goto cleanup;
    }

    if (!create_program(&ptx_program, kSource, "nvrtc_template_ptx.cu") ||
        !create_program(&cubin_program, kSource, "nvrtc_template_cubin.cu"))
        goto cleanup;
    if (!check_nvrtc("nvrtcAddNameExpression(PTX)",
                     nvrtcAddNameExpression(ptx_program, kNameExpression)) ||
        !check_nvrtc("nvrtcAddNameExpression(CUBIN)",
                     nvrtcAddNameExpression(cubin_program, kNameExpression)))
        goto cleanup;
    if (flow_callback_enabled &&
        !check_nvrtc("nvrtcSetFlowCallback(CUBIN)",
                     nvrtcSetFlowCallback(cubin_program, count_flow_callback,
                                          &flow_state)))
        goto cleanup;
    if (!expect_nvrtc("nvrtcGetLoweredName before compilation",
                      nvrtcGetLoweredName(ptx_program, kNameExpression,
                                          &lowered_before_compile),
                      NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION))
        goto cleanup;

    size_t precompile_ptx_size = SIZE_MAX;
    size_t precompile_cubin_size = SIZE_MAX;
    size_t precompile_log_size = SIZE_MAX;
    char precompile_ptx[2] = {(char)0xa5, (char)0xa5};
    char precompile_cubin[2] = {(char)0xa5, (char)0xa5};
    char precompile_log[2] = {(char)0xa5, (char)0xa5};
    if (!check_nvrtc("nvrtcGetPTXSize(before compile)",
                     nvrtcGetPTXSize(ptx_program, &precompile_ptx_size)) ||
        !check_nvrtc("nvrtcGetCUBINSize(before compile)",
                     nvrtcGetCUBINSize(ptx_program, &precompile_cubin_size)) ||
        !check_nvrtc("nvrtcGetProgramLogSize(before compile)",
                     nvrtcGetProgramLogSize(ptx_program, &precompile_log_size)) ||
        precompile_ptx_size != 1 || precompile_cubin_size != 0 ||
        precompile_log_size != 1 ||
        !check_nvrtc("nvrtcGetPTX(before compile)",
                     nvrtcGetPTX(ptx_program, precompile_ptx)) ||
        !check_nvrtc("nvrtcGetCUBIN(before compile)",
                     nvrtcGetCUBIN(ptx_program, precompile_cubin)) ||
        !check_nvrtc("nvrtcGetProgramLog(before compile)",
                     nvrtcGetProgramLog(ptx_program, precompile_log)) ||
        precompile_ptx[0] != '\0' || precompile_log[0] != '\0' ||
        precompile_ptx[1] != (char)0xa5 ||
        precompile_cubin[0] != (char)0xa5 ||
        precompile_cubin[1] != (char)0xa5 ||
        precompile_log[1] != (char)0xa5 ||
        !expect_nvrtc("nvrtcGetPTXSize(NULL output)",
                      nvrtcGetPTXSize(ptx_program, NULL),
                      NVRTC_ERROR_INVALID_INPUT) ||
        !expect_nvrtc("nvrtcGetPTX(NULL output)",
                      nvrtcGetPTX(ptx_program, NULL),
                      NVRTC_ERROR_INVALID_INPUT) ||
        !expect_nvrtc("nvrtcGetCUBINSize(NULL output)",
                      nvrtcGetCUBINSize(ptx_program, NULL),
                      NVRTC_ERROR_INVALID_INPUT) ||
        !expect_nvrtc("nvrtcGetCUBIN(NULL output)",
                      nvrtcGetCUBIN(ptx_program, NULL),
                      NVRTC_ERROR_INVALID_INPUT) ||
        !expect_nvrtc("nvrtcGetProgramLogSize(NULL output)",
                      nvrtcGetProgramLogSize(ptx_program, NULL),
                      NVRTC_ERROR_INVALID_INPUT) ||
        !expect_nvrtc("nvrtcGetProgramLog(NULL output)",
                      nvrtcGetProgramLog(ptx_program, NULL),
                      NVRTC_ERROR_INVALID_INPUT)) {
        fprintf(stderr,
                "precompile getters should report empty PTX/log, no CUBIN, and preserve the zero-byte getter guard\n");
        goto cleanup;
    }

    ptx_job.program = ptx_program;
    ptx_job.option_count = (int)(sizeof(ptx_options) / sizeof(ptx_options[0]));
    ptx_job.options = ptx_options;
    cubin_job.program = cubin_program;
    cubin_job.option_count = (int)(sizeof(cubin_options) / sizeof(cubin_options[0]));
    cubin_job.options = cubin_options;
    if (pthread_create(&ptx_thread, NULL, compile_program_thread, &ptx_job) != 0) {
        fprintf(stderr, "could not start PTX NVRTC compile thread\n");
        goto cleanup;
    }
    ptx_thread_started = 1;
    if (pthread_create(&cubin_thread, NULL, compile_program_thread, &cubin_job) != 0) {
        fprintf(stderr, "could not start CUBIN NVRTC compile thread\n");
        goto cleanup;
    }
    cubin_thread_started = 1;
    if (pthread_join(ptx_thread, NULL) != 0) {
        fprintf(stderr, "could not join PTX NVRTC compile thread\n");
        goto cleanup;
    }
    ptx_thread_started = 0;
    if (pthread_join(cubin_thread, NULL) != 0) {
        fprintf(stderr, "could not join CUBIN NVRTC compile thread\n");
        goto cleanup;
    }
    cubin_thread_started = 0;
    if (!check_nvrtc("parallel PTX compilation", ptx_job.result)) {
        (void)get_program_log(ptx_program, "parallel PTX compilation", 1, NULL);
        goto cleanup;
    }
    if (!check_nvrtc("parallel CUBIN compilation", cubin_job.result)) {
        (void)get_program_log(cubin_program, "parallel CUBIN compilation", 1, NULL);
        goto cleanup;
    }
    if (flow_callback_enabled) {
        unsigned int callback_count = atomic_load_explicit(
            &flow_state.calls, memory_order_relaxed);
        unsigned int invalid_arguments = atomic_load_explicit(
            &flow_state.invalid_arguments, memory_order_relaxed);
        if (!callback_count || invalid_arguments) {
            fprintf(stderr,
                    "flow callback delivery failed (callbacks=%u, invalid arguments=%u)\n",
                    callback_count, invalid_arguments);
            goto cleanup;
        }
        printf("NVRTC flow callback delivered %u event(s)\n", callback_count);
    }
    if (!get_program_log(ptx_program, "PTX compilation", 0, NULL) ||
        !get_program_log(cubin_program, "CUBIN compilation", 0, NULL) ||
        !get_lowered_name(ptx_program, kNameExpression, ptx_lowered_name,
                          sizeof(ptx_lowered_name), "nvrtcGetLoweredName(PTX)") ||
        !get_lowered_name(cubin_program, kNameExpression, cubin_lowered_name,
                          sizeof(cubin_lowered_name), "nvrtcGetLoweredName(CUBIN)") ||
        !get_ptx(ptx_program, "parallel compute_86 program", ptx_lowered_name,
                 &ptx, &ptx_size) ||
        !get_cubin(cubin_program, "parallel sm_86 program", &cubin, &cubin_size))
        goto cleanup;
    if (!check_nvrtc("nvrtcGetLoweredName(PTX stable pointer)",
                     nvrtcGetLoweredName(ptx_program, kNameExpression,
                                         &stable_lowered_name)))
        goto cleanup;

    size_t virtual_cubin_size = SIZE_MAX;
    if (!check_nvrtc("nvrtcGetCUBINSize(compute_86)",
                     nvrtcGetCUBINSize(ptx_program, &virtual_cubin_size)) ||
        virtual_cubin_size != 0) {
        fprintf(stderr, "virtual compute_86 program should report no CUBIN (got %zu)\n",
                virtual_cubin_size);
        goto cleanup;
    }
    const char *missing_name = NULL;
    if (!expect_nvrtc("nvrtcGetLoweredName(unregistered template)",
                      nvrtcGetLoweredName(ptx_program, kMissingNameExpression,
                                          &missing_name),
                      NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID) ||
        !expect_nvrtc("nvrtcAddNameExpression after compile",
                      nvrtcAddNameExpression(ptx_program, kMissingNameExpression),
                      NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION))
        goto cleanup;

    if (!check_cuda("cuInit", cuInit(0)) ||
        !check_cuda("cuDeviceGet", cuDeviceGet(&device, 0)) ||
        !check_cuda("cuCtxCreate", cuCtxCreate_v2(&context, 0, device)))
        goto cleanup;
    for (uint32_t index = 0; index < kElementCount; ++index)
        input[index] = UINT32_C(17) + index * UINT32_C(29);

    if (!run_image(context, ptx, ptx_size, 1, ptx_lowered_name,
                   37, input, "NVRTC PTX bias=37") ||
        !run_image(context, cubin, cubin_size, 0, cubin_lowered_name,
                   73, input, "NVRTC CUBIN bias=73"))
        goto cleanup;

    if (!check_nvrtc("nvrtcCompileProgram(recompile existing handle)",
                     nvrtcCompileProgram(ptx_program,
                                         (int)(sizeof(recompile_options) /
                                               sizeof(recompile_options[0])),
                                         recompile_options)) ||
        !get_program_log(ptx_program, "recompiled PTX program", 0, NULL) ||
        !get_lowered_name(ptx_program, kNameExpression, recompiled_lowered_name,
                          sizeof(recompiled_lowered_name),
                          "nvrtcGetLoweredName(recompiled PTX)") ||
        !get_ptx(ptx_program, "recompiled compute_86 program",
                 recompiled_lowered_name, &recompiled_ptx,
                 &recompiled_ptx_size))
        goto cleanup;
    if (strcmp(ptx_lowered_name, recompiled_lowered_name) != 0) {
        fprintf(stderr, "template lowered name changed across recompile\n");
        goto cleanup;
    }
    if (!stable_lowered_name ||
        strcmp(stable_lowered_name, ptx_lowered_name) != 0) {
        fprintf(stderr,
                "previously returned lowered-name pointer was not valid after recompile\n");
        goto cleanup;
    }
    if (!run_image(context, recompiled_ptx, recompiled_ptx_size, 1,
                   recompiled_lowered_name, 41, input,
                   "recompiled NVRTC PTX bias=41"))
        goto cleanup;

    if (!expect_nvrtc("invalid option after successful recompile",
                      nvrtcCompileProgram(ptx_program,
                                          (int)(sizeof(invalid_option_after_success) /
                                                sizeof(invalid_option_after_success[0])),
                                          invalid_option_after_success),
                      NVRTC_ERROR_INVALID_OPTION) ||
        !get_program_log(ptx_program, "invalid option after successful recompile", 1,
                         "--nvk-nvrtc-option-does-not-exist"))
        goto cleanup;
    size_t invalidated_ptx_size = SIZE_MAX;
    if (!check_nvrtc("nvrtcGetPTXSize(after failed recompile)",
                     nvrtcGetPTXSize(ptx_program, &invalidated_ptx_size)) ||
        invalidated_ptx_size != 1) {
        fprintf(stderr,
                "failed recompilation should invalidate prior PTX (expected size 1, got %zu)\n",
                invalidated_ptx_size);
        goto cleanup;
    }

    if (!test_failure_paths() || !test_owned_inputs())
        goto cleanup;
    passed = 1;

cleanup:
    if (ptx_thread_started)
        (void)pthread_join(ptx_thread, NULL);
    if (cubin_thread_started)
        (void)pthread_join(cubin_thread, NULL);
    free(recompiled_ptx);
    free(cubin);
    free(ptx);
    if (context &&
        !check_cuda("cuCtxDestroy", cuCtxDestroy_v2(context)))
        passed = 0;
    if (cubin_program) {
        nvrtcResult result = nvrtcDestroyProgram(&cubin_program);
        if (result != NVRTC_SUCCESS) {
            report_nvrtc("nvrtcDestroyProgram(CUBIN)", result);
            passed = 0;
        }
    }
    if (ptx_program) {
        nvrtcResult result = nvrtcDestroyProgram(&ptx_program);
        if (result != NVRTC_SUCCESS) {
            report_nvrtc("nvrtcDestroyProgram(PTX)", result);
            passed = 0;
        }
    }
    if (!passed)
        return EXIT_FAILURE;
    puts("PASS NVRTC 12.9 source/header/-D, parallel isolation, names, recompile, PTX/CUBIN execution, invalid-option semantics");
    return EXIT_SUCCESS;
}
