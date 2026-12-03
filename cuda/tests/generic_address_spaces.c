#include <cuda.h>

#include <stdint.h>
#include <stdio.h>

enum { lane_count = 128 };

#define CUDA_CHECK(call) do { \
    CUresult status = (call); \
    if (status != CUDA_SUCCESS) { \
        const char *name = NULL; \
        (void)cuGetErrorName(status, &name); \
        fprintf(stderr, "%s returned %s (%d)\n", #call, name ? name : "unknown", (int)status); \
        return 1; \
    } \
} while (0)

static int check_kernel(CUmodule module, CUstream stream, CUdeviceptr allocation,
                        const char *name, int reverse)
{
    CUfunction function = NULL;
    uint32_t result[lane_count + 2];
    CUdeviceptr output = allocation + sizeof(result[0]);
    void *parameters[] = {&output};
    CUDA_CHECK(cuModuleGetFunction(&function, module, name));
    CUDA_CHECK(cuMemsetD8(allocation, 0xa5, sizeof(result)));
    CUDA_CHECK(cuLaunchKernel(function, 1, 1, 1, lane_count, 1, 1,
                               0, stream, parameters, NULL));
    CUDA_CHECK(cuStreamSynchronize(stream));
    CUDA_CHECK(cuMemcpyDtoH(result, allocation, sizeof(result)));
    if (result[0] != UINT32_C(0xa5a5a5a5) || result[lane_count + 1] != result[0]) {
        fprintf(stderr, "%s modified an output guard\n", name);
        return 1;
    }
    for (uint32_t lane = 0; lane < lane_count; ++lane) {
        uint32_t expected = reverse ? lane_count - 1 - lane : lane;
        if (result[lane + 1] != expected) {
            fprintf(stderr, "%s lane %u returned %u, expected %u\n",
                    name, lane, result[lane + 1], expected);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s generic_address_spaces.sm_86.cubin\n", argv[0]);
        return 2;
    }
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUstream stream = NULL;
    CUdeviceptr allocation = 0;
    CUDA_CHECK(cuInit(0));
    CUDA_CHECK(cuDeviceGet(&device, 0));
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&context, device));
    CUDA_CHECK(cuCtxSetCurrent(context));
    CUDA_CHECK(cuModuleLoad(&module, argv[1]));
    CUDA_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CUDA_CHECK(cuMemAlloc(&allocation, sizeof(uint32_t) * (lane_count + 2)));
    int failed = check_kernel(module, stream, allocation, "generic_local", 0) ||
                 check_kernel(module, stream, allocation, "generic_shared", 1);
    CUDA_CHECK(cuMemFree(allocation));
    CUDA_CHECK(cuStreamDestroy(stream));
    CUDA_CHECK(cuModuleUnload(module));
    CUDA_CHECK(cuCtxSetCurrent(NULL));
    CUDA_CHECK(cuDevicePrimaryCtxRelease(device));
    if (failed)
        return 1;
    puts("PASS SM86 generic shared and local addresses, 256 guarded GPU values");
    return 0;
}
