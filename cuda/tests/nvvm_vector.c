/*
 * End-to-end public NVVM API regression: compile a small vector-add kernel
 * with default or explicit architecture options, load the original PTX,
 * and validate every value plus both output guards.
 *
 * Build with NVIDIA CUDA 12.9 compatible headers and the SDK libraries:
 *   clang -std=c11 -Wall -Wextra -Werror \
 *     -I"$NVVM_INCLUDE" -I"$CUDA_INCLUDE" tests/nvvm_vector.c \
 *     -L"$NVVM_LIBRARY_DIR" -L"$CUDA_LIBRARY_DIR" \
 *     -lnvvm -lcuda -o nvvm_vector
 *
 * Use --arch compute_86 --expect-target sm_86 on the RTX 3080. Without an
 * architecture option, NVIDIA libNVVM 12.9.86 emits virtual sm_52 PTX.
 * The installed NVK importer rejects the corresponding linked image.
 */

#include <cuda.h>
#include <nvvm.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kElementCount = 259,
    kGuardCount = 2,
    kBlockSize = 64,
    kLogCapacity = 4096
};

static const uint32_t kGuard = UINT32_C(0xdeadbeef);

static const char kVectorModule[] =
    "target triple = \"nvptx64-nvidia-cuda\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64\"\n"
    "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() readnone\n"
    "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() readnone\n"
    "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() readnone\n"
    "define void @vector_add(i32 addrspace(1)* %left, i32 addrspace(1)* %right, i32 addrspace(1)* %output, i32 %count) {\n"
    "entry:\n"
    "  %block = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()\n"
    "  %block_size = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()\n"
    "  %thread = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n"
    "  %base = mul i32 %block, %block_size\n"
    "  %index = add i32 %base, %thread\n"
    "  %active = icmp ult i32 %index, %count\n"
    "  br i1 %active, label %work, label %done\n"
    "work:\n"
    "  %left_ptr = getelementptr inbounds i32, i32 addrspace(1)* %left, i32 %index\n"
    "  %right_ptr = getelementptr inbounds i32, i32 addrspace(1)* %right, i32 %index\n"
    "  %output_ptr = getelementptr inbounds i32, i32 addrspace(1)* %output, i32 %index\n"
    "  %left_value = load i32, i32 addrspace(1)* %left_ptr, align 4\n"
    "  %right_value = load i32, i32 addrspace(1)* %right_ptr, align 4\n"
    "  %sum = add i32 %left_value, %right_value\n"
    "  store i32 %sum, i32 addrspace(1)* %output_ptr, align 4\n"
    "  br label %done\n"
    "done:\n"
    "  ret void\n"
    "}\n"
    "!nvvm.annotations = !{!0}\n"
    "!0 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @vector_add, !\"kernel\", i32 1}\n"
    "!nvvmir.version = !{!1}\n"
    "!1 = !{i32 2, i32 0, i32 3, i32 1}\n";

static int check_cuda(CUresult result, const char *operation)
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

static int check_nvvm(nvvmResult result, const char *operation)
{
    if (result == NVVM_SUCCESS)
        return 1;
    const char *description = nvvmGetErrorString(result);
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            description ? description : "no NVVM error string", (int)result);
    return 0;
}

static void print_nvvm_log(nvvmProgram program, const char *operation)
{
    size_t size = 0;
    if (nvvmGetProgramLogSize(program, &size) != NVVM_SUCCESS || size == 0 ||
        size > kLogCapacity)
        return;

    char log[kLogCapacity];
    memset(log, 0, sizeof(log));
    if (nvvmGetProgramLog(program, log) == NVVM_SUCCESS && log[0] != '\0')
        fprintf(stderr, "%s log:\n%s\n", operation, log);
}

static int read_target(const char *ptx,
                       char *target,
                       size_t target_capacity)
{
    const char *start = strstr(ptx, ".target ");
    if (!start)
        return 0;
    start += strlen(".target ");
    const char *end = start;
    while (*end != '\0' && *end != '\n' && *end != '\r' &&
           *end != ' ' && *end != '\t')
        ++end;
    size_t length = (size_t)(end - start);
    if (length == 0 || length >= target_capacity)
        return 0;
    memcpy(target, start, length);
    target[length] = '\0';
    return 1;
}

static int parse_arguments(int argc,
                           char **argv,
                           const char **expected_target,
                           int *use_compute_86)
{
    *expected_target = NULL;
    *use_compute_86 = 0;
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--expect-target") == 0 &&
            index + 1 < argc && !*expected_target) {
            *expected_target = argv[++index];
        } else if (strcmp(argv[index], "--arch") == 0 &&
                   index + 1 < argc && !*use_compute_86 &&
                   strcmp(argv[index + 1], "compute_86") == 0) {
            ++index;
            *use_compute_86 = 1;
        } else {
            fprintf(stderr,
                    "usage: %s [--arch compute_86] [--expect-target sm_52|sm_86]\n",
                    argv[0]);
            return 0;
        }
    }
    if (*expected_target && strcmp(*expected_target, "sm_52") != 0 &&
        strcmp(*expected_target, "sm_86") != 0) {
        fprintf(stderr, "expected target must be sm_52 or sm_86\n");
        return 0;
    }
    return 1;
}

int main(int argc, char **argv)
{
    const char *expected_target = NULL;
    int use_compute_86 = 0;
    if (!parse_arguments(argc, argv, &expected_target, &use_compute_86))
        return EXIT_FAILURE;

    nvvmProgram program = NULL;
    char *ptx = NULL;
    size_t ptx_size = 0;
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUdeviceptr left_device = 0;
    CUdeviceptr right_device = 0;
    CUdeviceptr output_device = 0;
    uint32_t *left = NULL;
    uint32_t *right = NULL;
    uint32_t *output = NULL;
    char target[32] = {0};
    char device_name[256] = {0};
    int passed = 0;
    const char *nvvm_options[] = {"-arch=compute_86"};
    const int nvvm_option_count = use_compute_86 ? 1 : 0;

    if (!check_nvvm(nvvmCreateProgram(&program), "nvvmCreateProgram") ||
        !check_nvvm(nvvmAddModuleToProgram(program, kVectorModule,
                                           sizeof(kVectorModule) - 1,
                                           "nvvm_vector_add.ll"),
                    "nvvmAddModuleToProgram"))
        goto cleanup;

    if (use_compute_86)
        puts("NVVM option: -arch=compute_86");
    else
        puts("NVVM options: none");
    if (!check_nvvm(nvvmVerifyProgram(program, nvvm_option_count,
                                     nvvm_option_count ? nvvm_options : NULL),
                    "nvvmVerifyProgram")) {
        print_nvvm_log(program, "nvvmVerifyProgram");
        goto cleanup;
    }
    if (!check_nvvm(nvvmCompileProgram(program, nvvm_option_count,
                                      nvvm_option_count ? nvvm_options : NULL),
                    "nvvmCompileProgram")) {
        print_nvvm_log(program, "nvvmCompileProgram");
        goto cleanup;
    }
    if (!check_nvvm(nvvmGetCompiledResultSize(program, &ptx_size),
                    "nvvmGetCompiledResultSize") ||
        ptx_size < 2 || ptx_size > 16u * 1024u * 1024u) {
        fprintf(stderr, "compiled PTX size is invalid: %zu\n", ptx_size);
        goto cleanup;
    }
    ptx = calloc(ptx_size, 1);
    if (!ptx) {
        fprintf(stderr, "could not allocate %zu bytes for compiled PTX\n",
                ptx_size);
        goto cleanup;
    }
    if (!check_nvvm(nvvmGetCompiledResult(program, ptx),
                    "nvvmGetCompiledResult")) {
        print_nvvm_log(program, "nvvmGetCompiledResult");
        goto cleanup;
    }
    if (ptx[ptx_size - 1] != '\0' || !read_target(ptx, target, sizeof(target))) {
        fprintf(stderr, "compiled result is not NUL-terminated PTX with a target\n");
        goto cleanup;
    }
    printf("NVVM PTX target: %s (%zu bytes)\n", target, ptx_size - 1);
    if (expected_target && strcmp(target, expected_target) != 0) {
        fprintf(stderr, "expected PTX target %s, got %s\n",
                expected_target, target);
        goto cleanup;
    }
    puts("NVK JIT target: sm_86");

    if (!check_cuda(cuInit(0), "cuInit") ||
        !check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check_cuda(cuDeviceGetName(device_name, sizeof(device_name), device),
                    "cuDeviceGetName") ||
        !check_cuda(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate_v2"))
        goto cleanup;
    printf("CUDA device: %s\n", device_name);

    /* JIT the real NVVM PTX through the public CUDA Driver API. */
    if (!check_cuda(cuModuleLoadDataEx(&module, ptx, 0, NULL, NULL),
                    "cuModuleLoadDataEx(NVVM PTX)") ||
        !check_cuda(cuModuleGetFunction(&function, module, "vector_add"),
                    "cuModuleGetFunction"))
        goto cleanup;

    const size_t input_bytes = (size_t)kElementCount * sizeof(uint32_t);
    const size_t output_bytes =
        (size_t)(kElementCount + kGuardCount) * sizeof(uint32_t);
    left = malloc(input_bytes);
    right = malloc(input_bytes);
    output = malloc(output_bytes);
    if (!left || !right || !output) {
        fprintf(stderr, "host allocation failed for %d vector elements\n",
                kElementCount);
        goto cleanup;
    }
    for (uint32_t index = 0; index < kElementCount; ++index) {
        left[index] = UINT32_C(101) + index * UINT32_C(13);
        right[index] = UINT32_C(4099) - index * UINT32_C(7);
    }
    for (int index = 0; index < kElementCount + kGuardCount; ++index)
        output[index] = kGuard;

    if (!check_cuda(cuMemAlloc_v2(&left_device, input_bytes),
                    "cuMemAlloc_v2(left)") ||
        !check_cuda(cuMemAlloc_v2(&right_device, input_bytes),
                    "cuMemAlloc_v2(right)") ||
        !check_cuda(cuMemAlloc_v2(&output_device, output_bytes),
                    "cuMemAlloc_v2(output)") ||
        !check_cuda(cuMemcpyHtoD_v2(left_device, left, input_bytes),
                    "cuMemcpyHtoD_v2(left)") ||
        !check_cuda(cuMemcpyHtoD_v2(right_device, right, input_bytes),
                    "cuMemcpyHtoD_v2(right)") ||
        !check_cuda(cuMemcpyHtoD_v2(output_device, output, output_bytes),
                    "cuMemcpyHtoD_v2(output guards)"))
        goto cleanup;

    CUdeviceptr output_data = output_device + sizeof(uint32_t);
    unsigned int count = kElementCount;
    void *arguments[] = {&left_device, &right_device, &output_data, &count};
    unsigned int grid_size =
        (kElementCount + kBlockSize - 1) / kBlockSize;
    if (!check_cuda(cuLaunchKernel(function, grid_size, 1, 1,
                                   kBlockSize, 1, 1, 0, NULL,
                                   arguments, NULL),
                    "cuLaunchKernel(vector_add)") ||
        !check_cuda(cuCtxSynchronize(), "cuCtxSynchronize") ||
        !check_cuda(cuMemcpyDtoH_v2(output, output_device, output_bytes),
                    "cuMemcpyDtoH_v2(output)"))
        goto cleanup;

    if (output[0] != kGuard || output[kElementCount + 1] != kGuard) {
        fprintf(stderr, "output guard changed: before=%08x after=%08x\n",
                output[0], output[kElementCount + 1]);
        goto cleanup;
    }
    for (uint32_t index = 0; index < kElementCount; ++index) {
        uint32_t expected = left[index] + right[index];
        uint32_t actual = output[index + 1];
        if (actual != expected) {
            fprintf(stderr,
                    "vector mismatch at %u: left=%u right=%u expected=%u actual=%u\n",
                    index, left[index], right[index], expected, actual);
            goto cleanup;
        }
    }

    printf("PASS vector_add n=%d block=%d target=%s; %d values and 2 guards verified\n",
           kElementCount, kBlockSize, target, kElementCount);
    passed = 1;

cleanup:
    if (context)
        (void)cuCtxSynchronize();
    if (module)
        (void)cuModuleUnload(module);
    if (left_device)
        (void)cuMemFree_v2(left_device);
    if (right_device)
        (void)cuMemFree_v2(right_device);
    if (output_device)
        (void)cuMemFree_v2(output_device);
    if (context)
        (void)cuCtxDestroy_v2(context);
    if (program) {
        nvvmResult destroy_result = nvvmDestroyProgram(&program);
        if (destroy_result != NVVM_SUCCESS || program != NULL) {
            fprintf(stderr, "nvvmDestroyProgram did not clear the handle\n");
            passed = 0;
        }
    }
    free(output);
    free(right);
    free(left);
    free(ptx);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
