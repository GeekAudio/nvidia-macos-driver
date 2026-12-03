#include <cuda.h>

#include <stdio.h>
#include <stdlib.h>

static void check(CUresult result, const char *call)
{
    if (result == CUDA_SUCCESS)
        return;

    const char *name = NULL;
    const char *message = NULL;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &message);
    fprintf(stderr, "%s returned %d (%s): %s\n", call, result,
            name ? name : "unknown", message ? message : "unknown");
    exit(1);
}

#define CHECK(call) check((call), #call)

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s device.sm_86.cubin FP32_VEC4_ENTRY\n", argv[0]);
        return 2;
    }

    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction function;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&device, 0));
    CHECK(cuDevicePrimaryCtxRetain(&context, device));
    CHECK(cuCtxSetCurrent(context));
    CHECK(cuModuleLoad(&module, argv[1]));
    CHECK(cuModuleGetFunction(&function, module, argv[2]));

    enum { Elements = 129 };
    int count = Elements;
    float threshold = 0.5f;
    float input[Elements];
    float output[Elements];
    for (int i = 0; i < Elements; i++)
        input[i] = (i % 11 - 5) / 4.0f;

    // The pinned Clang-emitted signature is (count, captured lambda, pointers).
    // ATen supplies pointers in output-then-input order. One 128-thread block
    // covers this input through the upstream loop's tail path.
    CUdeviceptr pointers[2];
    const size_t offsets[] = {0, sizeof(count), sizeof(count) + sizeof(threshold)};
    const size_t sizes[] = {sizeof(count), sizeof(threshold), sizeof(pointers)};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        size_t offset, size;
        CHECK(cuFuncGetParamInfo(function, i, &offset, &size));
        if (offset != offsets[i] || size != sizes[i]) {
            fprintf(stderr, "Unexpected CUDA parameter %zu, offset %zu, size %zu\n", i, offset, size);
            return 1;
        }
    }

    CHECK(cuMemAlloc(&pointers[0], sizeof(output)));
    CHECK(cuMemAlloc(&pointers[1], sizeof(input)));
    CHECK(cuMemcpyHtoD(pointers[1], input, sizeof(input)));
    void *arguments[] = {&count, &threshold, pointers};
    CHECK(cuLaunchKernel(function, 1, 1, 1, 128, 1, 1, 0, NULL, arguments, NULL));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(output, pointers[0], sizeof(output)));

    for (int i = 0; i < Elements; i++) {
        const float expected = input[i] < -threshold || input[i] > threshold ? input[i] : 0.0f;
        if (output[i] != expected) {
            fprintf(stderr, "Index %d returned %g, expected %g\n", i, output[i], expected);
            return 1;
        }
    }

    CHECK(cuMemFree(pointers[1]));
    CHECK(cuMemFree(pointers[0]));
    CHECK(cuModuleUnload(module));
    CHECK(cuCtxSetCurrent(NULL));
    CHECK(cuDevicePrimaryCtxRelease(device));
    printf("PASS upstream hardshrink FP32 cubin via CUDA Driver, %d values\n", count);
    return 0;
}
