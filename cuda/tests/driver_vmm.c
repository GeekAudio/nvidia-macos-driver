#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>

#define DRIVER_CHECK(expression, expected) do { \
    CUresult status = (expression); \
    if (status != (expected)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #expression, status, (expected)); \
        return 1; \
    } \
} while (0)
#define CUDA_CHECK(expression) DRIVER_CHECK(expression, CUDA_SUCCESS)
#define ASSERT(expression) do { \
    if (!(expression)) { \
        fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expression); \
        return 1; \
    } \
} while (0)

int main(int argc, char **argv)
{
    if (argc != 2) {
        fputs("usage: driver_vmm vector_add.sm_86.cubin\n", stderr);
        return 2;
    }
    CUDA_CHECK(cuInit(0));
    CUdevice device;
    CUDA_CHECK(cuDeviceGet(&device, 0));
    int supported = 0;
    CUDA_CHECK(cuDeviceGetAttribute(&supported,
        CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));
    if (!supported) {
        puts("SKIP the selected NVK renderer does not expose sparse CUDA VMM");
        return 0;
    }
    CUcontext primary;
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
    CUDA_CHECK(cuCtxSetCurrent(primary));

    const CUmemAllocationProp prop = {
        .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = device},
    };
    size_t page = 0;
    CUDA_CHECK(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    ASSERT(page == 65536);
    CUdeviceptr base;
    CUDA_CHECK(cuMemAddressReserve(&base, 3 * page, 2 * page, 0, 0));
    ASSERT(base % (2 * page) == 0);
    void *entry = NULL;
    CUdriverProcAddressQueryResult query_result;
    CUDA_CHECK(cuGetProcAddress_v2("cuMemMap", &entry, 10020, 0, &query_result));
    ASSERT(entry != NULL && query_result == CU_GET_PROC_ADDRESS_SUCCESS);

    CUmemGenericAllocationHandle left, right;
    CUDA_CHECK(cuMemCreate(&left, page, &prop, 0));
    CUDA_CHECK(cuMemCreate(&right, page, &prop, 0));
    CUDA_CHECK(cuMemMap(base, page, 0, left, 0));
    DRIVER_CHECK(cuMemMap(base, page, 0, right, 0), CUDA_ERROR_INVALID_VALUE);
    CUDA_CHECK(cuMemMap(base + page, page, 0, right, 0));
    DRIVER_CHECK(cuMemAddressFree(base, 3 * page), CUDA_ERROR_INVALID_VALUE);
    DRIVER_CHECK(cuMemFree(base), CUDA_ERROR_INVALID_VALUE);
    DRIVER_CHECK(cuMemFreeAsync(base, NULL), CUDA_ERROR_INVALID_VALUE);

    unsigned long long access = 42;
    const uint32_t a[2] = {11, 12}, b[2] = {21, 22};
    CUDA_CHECK(cuMemGetAccess(&access, &prop.location, base));
    ASSERT(access == CU_MEM_ACCESS_FLAGS_PROT_NONE);
    DRIVER_CHECK(cuMemcpyHtoD(base, a, sizeof(a)), CUDA_ERROR_INVALID_VALUE);
    ASSERT(cudaMemcpy((void *)(uintptr_t)base, a, sizeof(a), cudaMemcpyDefault) != cudaSuccess);

    CUmemAccessDesc desc = {.location = prop.location, .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    DRIVER_CHECK(cuMemSetAccess(base, 3 * page, &desc, 1), CUDA_ERROR_INVALID_VALUE);
    CUDA_CHECK(cuMemGetAccess(&access, &prop.location, base));
    ASSERT(access == CU_MEM_ACCESS_FLAGS_PROT_NONE);
    CUDA_CHECK(cuMemSetAccess(base, 2 * page, &desc, 1));
    CUDA_CHECK(cuMemGetAccess(&access, &prop.location, base + page));
    ASSERT(access == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    CUDA_CHECK(cuMemRelease(left));
    CUmemGenericAllocationHandle retained;
    CUDA_CHECK(cuMemRetainAllocationHandle(&retained, (void *)(uintptr_t)(base + 16)));
    ASSERT(retained == left);

    CUdeviceptr input_a = base + page - sizeof(uint32_t), input_b = base + page + 32;
    CUdeviceptr output = base + page + 64;
    ASSERT(cudaMemcpy((void *)(uintptr_t)input_a, a, sizeof(a), cudaMemcpyDefault) == cudaSuccess);
    CUDA_CHECK(cuMemcpyHtoD(input_b, b, sizeof(b)));
    CUDA_CHECK(cuMemsetD8(output, 0xa5, sizeof(a)));

    CUmodule module;
    CUfunction function;
    CUDA_CHECK(cuModuleLoad(&module, argv[1]));
    CUDA_CHECK(cuModuleGetFunction(&function, module, "vector_add"));
    unsigned length = 2;
    void *arguments[] = {&input_a, &input_b, &output, &length};
    CUDA_CHECK(cuLaunchKernel(function, 1, 1, 1, 64, 1, 1, 0, NULL, arguments, NULL));
    uint32_t actual[2] = {0};
    CUDA_CHECK(cuMemcpyDtoH(actual, output, sizeof(actual)));
    ASSERT(actual[0] == 32 && actual[1] == 34);
    puts("PASS VMM two physical mappings, cross-page Runtime copy and RTX cubin execution");

    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    CUDA_CHECK(cuMemSetAccess(base, page, &desc, 1));
    DRIVER_CHECK(cuMemcpyDtoH(actual, input_a, sizeof(actual)), CUDA_ERROR_INVALID_VALUE);
    CUDA_CHECK(cuMemcpyDtoH(actual, output, sizeof(actual)));
    ASSERT(actual[0] == 32 && actual[1] == 34);
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUDA_CHECK(cuMemSetAccess(base, page, &desc, 1));
    CUDA_CHECK(cuMemcpyDtoH(actual, input_a, sizeof(actual)));
    ASSERT(actual[0] == a[0] && actual[1] == a[1]);

    CUresult alias = cuMemMap(base + 2 * page, page, 0, retained, 0);
    ASSERT(alias == CUDA_SUCCESS || alias == CUDA_ERROR_NOT_SUPPORTED);
    if (alias == CUDA_SUCCESS) {
        CUDA_CHECK(cuMemSetAccess(base + 2 * page, page, &desc, 1));
        const uint32_t marker = 0x1badf00du;
        CUDA_CHECK(cuMemcpyHtoD(input_a, &marker, sizeof(marker)));
        CUDA_CHECK(cuMemcpyDtoH(actual, base + 3 * page - 4, sizeof(marker)));
        ASSERT(actual[0] == marker);
        CUDA_CHECK(cuMemcpyHtoD(input_a, &a[0], sizeof(a[0])));
        puts("PASS VMM simultaneous alias shares the physical storage");
    }
    CUDA_CHECK(cuMemUnmap(base, page));
    if (alias != CUDA_SUCCESS)
        CUDA_CHECK(cuMemMap(base + 2 * page, page, 0, retained, 0));
    CUDA_CHECK(cuMemRelease(retained));
    CUDA_CHECK(cuMemSetAccess(base + 2 * page, page, &desc, 1));
    CUDA_CHECK(cuMemcpyDtoH(actual, base + 3 * page - 4, sizeof(uint32_t)));
    ASSERT(actual[0] == a[0]);
    CUDA_CHECK(cuMemUnmap(base + page, page));
    CUDA_CHECK(cuMemRelease(right));
    CUDA_CHECK(cuMemUnmap(base + 2 * page, page));
    CUDA_CHECK(cuMemAddressFree(base, 3 * page));
    CUDA_CHECK(cuModuleUnload(module));
    CUDA_CHECK(cuCtxSetCurrent(NULL));
    CUDA_CHECK(cuDevicePrimaryCtxRelease(device));
    puts("PASS VMM access revoke, out-of-order unmap, retain/release and physical remap");
    return 0;
}
