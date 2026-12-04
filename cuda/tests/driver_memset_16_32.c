#include <cuda.h>
#if __has_include(<cudaTypedefs.h>)
#include <cudaTypedefs.h>
#else
typedef CUresult (*PFN_cuMemsetD16)(CUdeviceptr, unsigned short, size_t);
typedef CUresult (*PFN_cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
typedef CUresult (*PFN_cuMemsetD16Async)(CUdeviceptr, unsigned short, size_t, CUstream);
typedef CUresult (*PFN_cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
typedef CUresult (*PFN_cuMemsetD2D16)(CUdeviceptr, size_t, unsigned short, size_t, size_t);
typedef CUresult (*PFN_cuMemsetD2D32)(CUdeviceptr, size_t, unsigned int, size_t, size_t);
typedef CUresult (*PFN_cuMemsetD2D16Async)(CUdeviceptr, size_t, unsigned short, size_t, size_t, CUstream);
typedef CUresult (*PFN_cuMemsetD2D32Async)(CUdeviceptr, size_t, unsigned int, size_t, size_t, CUstream);
typedef PFN_cuMemsetD16 PFN_cuMemsetD16_v7000_ptds;
typedef PFN_cuMemsetD32Async PFN_cuMemsetD32Async_v7000_ptsz;
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BUFFER_SIZE = 512 };

_Static_assert(_Generic(&cuMemsetD16, PFN_cuMemsetD16: 1, default: 0),
               "cuMemsetD16 CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD32, PFN_cuMemsetD32: 1, default: 0),
               "cuMemsetD32 CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD16Async, PFN_cuMemsetD16Async: 1, default: 0),
               "cuMemsetD16Async CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD32Async, PFN_cuMemsetD32Async: 1, default: 0),
               "cuMemsetD32Async CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD2D16, PFN_cuMemsetD2D16: 1, default: 0),
               "cuMemsetD2D16 CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD2D32, PFN_cuMemsetD2D32: 1, default: 0),
               "cuMemsetD2D32 CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD2D16Async, PFN_cuMemsetD2D16Async: 1, default: 0),
               "cuMemsetD2D16Async CUDA 12.9 ABI");
_Static_assert(_Generic(&cuMemsetD2D32Async, PFN_cuMemsetD2D32Async: 1, default: 0),
               "cuMemsetD2D32Async CUDA 12.9 ABI");

static int check(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    fprintf(stderr, "FAIL %s returned %d\n", operation, (int)result);
    return 0;
}

static int check_proc(const char *name, int version, uint64_t flags,
                      void **address_out)
{
    void *address = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (!check(cuGetProcAddress_v2(name, &address, version, flags, &status),
               "cuGetProcAddress_v2"))
        return 0;
    if (!address || status != CU_GET_PROC_ADDRESS_SUCCESS) {
        fprintf(stderr, "FAIL resolver did not expose %s version %d flags %#llx\n",
                name, version, (unsigned long long)flags);
        return 0;
    }
    if (address_out)
        *address_out = address;
    return 1;
}

static void expect16(unsigned char *bytes, size_t offset, size_t pitch,
                     size_t width, size_t height, unsigned short value)
{
    for (size_t row = 0; row < height; ++row) {
        for (size_t column = 0; column < width; ++column) {
            size_t position = offset + row * pitch + column * 2;
            bytes[position] = (unsigned char)value;
            bytes[position + 1] = (unsigned char)(value >> 8);
        }
    }
}

static void expect32(unsigned char *bytes, size_t offset, size_t pitch,
                     size_t width, size_t height, unsigned int value)
{
    for (size_t row = 0; row < height; ++row) {
        for (size_t column = 0; column < width; ++column) {
            size_t position = offset + row * pitch + column * 4;
            bytes[position] = (unsigned char)value;
            bytes[position + 1] = (unsigned char)(value >> 8);
            bytes[position + 2] = (unsigned char)(value >> 16);
            bytes[position + 3] = (unsigned char)(value >> 24);
        }
    }
}

static int check_captured_memset_parameters(CUgraph graph)
{
    size_t count = 0;
    if (!check(cuGraphGetNodes(graph, NULL, &count), "cuGraphGetNodes count") ||
        count != 2) {
        fprintf(stderr, "FAIL expected two captured memset nodes, found %zu\n",
                count);
        return 0;
    }
    CUgraphNode nodes[2];
    if (!check(cuGraphGetNodes(graph, nodes, &count), "cuGraphGetNodes") ||
        count != 2)
        return 0;

    int found_d16 = 0;
    int found_d32 = 0;
    for (size_t index = 0; index < count; ++index) {
        CUDA_MEMSET_NODE_PARAMS params = {0};
        if (!check(cuGraphMemsetNodeGetParams(nodes[index], &params),
                   "cuGraphMemsetNodeGetParams"))
            return 0;
        if (params.elementSize == 2 && params.width == 5 && params.pitch == 14 &&
            params.height == 2 && params.value == 0xBEEF)
            found_d16++;
        else if (params.elementSize == 4 && params.width == 3 &&
                 params.pitch == 12 && params.height == 1 &&
                 params.value == 0x0BADF00D)
            found_d32++;
        else {
            fprintf(stderr, "FAIL captured memset params size=%u width=%zu "
                            "pitch=%zu height=%zu value=%#x\n",
                    params.elementSize, params.width, params.pitch,
                    params.height, params.value);
            return 0;
        }
    }
    return found_d16 == 1 && found_d32 == 1;
}

int main(void)
{
    static const char *const symbols[] = {
        "cuMemsetD16", "cuMemsetD16Async",
        "cuMemsetD32", "cuMemsetD32Async",
        "cuMemsetD2D16", "cuMemsetD2D16Async",
        "cuMemsetD2D32", "cuMemsetD2D32Async"
    };
    unsigned char expected[BUFFER_SIZE];
    unsigned char actual[BUFFER_SIZE];
    CUdevice device = 0;
    CUcontext context = NULL;
    CUdeviceptr allocation = 0;
    CUstream stream = NULL;
    CUgraph graph = NULL;
    CUgraphExec executable = NULL;
    void *d16_ptds_address = NULL;
    void *d32_async_ptsz_address = NULL;
    int passed = 0;

    if (!check(cuInit(0), "cuInit") ||
        !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuDevicePrimaryCtxRetain(&context, device),
               "cuDevicePrimaryCtxRetain") ||
        !check(cuCtxSetCurrent(context), "cuCtxSetCurrent") ||
        !check(cuMemAlloc(&allocation, BUFFER_SIZE), "cuMemAlloc") ||
        !check(cuStreamCreate(&stream, CU_STREAM_DEFAULT), "cuStreamCreate"))
        goto cleanup;

    for (size_t index = 0; index < sizeof(symbols) / sizeof(symbols[0]); ++index) {
        if (!check_proc(symbols[index], 3020, CU_GET_PROC_ADDRESS_LEGACY_STREAM,
                        NULL) ||
            !check_proc(symbols[index], 7000,
                        CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, NULL))
            goto cleanup;
    }
    if (!check_proc("cuMemsetD16", 2000, 0, NULL) ||
        !check_proc("cuMemsetD32", 2000, 0, NULL) ||
        !check_proc("cuMemsetD2D16", 2000, 0, NULL) ||
        !check_proc("cuMemsetD2D32", 2000, 0, NULL))
        goto cleanup;
    if (!check_proc("cuMemsetD16", 7000,
                    CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                    &d16_ptds_address) ||
        !check_proc("cuMemsetD32Async", 7000,
                    CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                    &d32_async_ptsz_address))
        goto cleanup;

    memset(expected, 0xC7, sizeof(expected));
    if (!check(cuMemcpyHtoD(allocation, expected, sizeof(expected)),
               "cuMemcpyHtoD"))
        goto cleanup;

    if (!check(cuMemsetD16Async(allocation + 20, 0x6DA3, 6, stream),
               "cuMemsetD16Async") ||
        !check(cuMemsetD2D16Async(allocation + 84, 18, 0x9B27, 4, 3, stream),
               "cuMemsetD2D16Async") ||
        !check(cuMemsetD32Async(allocation + 164, 0x13579BDF, 3, stream),
               "cuMemsetD32Async") ||
        !check(cuMemsetD2D32Async(allocation + 256, 20, 0x2468ACE0, 4, 3,
                                  stream),
               "cuMemsetD2D32Async") ||
        !check(cuStreamSynchronize(stream), "cuStreamSynchronize"))
        goto cleanup;
    expect16(expected, 20, 12, 6, 1, 0x6DA3);
    expect16(expected, 84, 18, 4, 3, 0x9B27);
    expect32(expected, 164, 12, 3, 1, 0x13579BDF);
    expect32(expected, 256, 20, 4, 3, 0x2468ACE0);

    if (!check(cuMemsetD16(allocation + 2, 0xA55A, 5), "cuMemsetD16") ||
        !check(cuMemsetD2D16(allocation + 40, 14, 0x5AA5, 5, 3),
               "cuMemsetD2D16") ||
        !check(cuMemsetD32(allocation + 144, 0x12345678, 4), "cuMemsetD32") ||
        !check(cuMemsetD2D32(allocation + 184, 28, 0x87654321, 3, 3),
               "cuMemsetD2D32"))
        goto cleanup;
    expect16(expected, 2, 10, 5, 1, 0xA55A);
    expect16(expected, 40, 14, 5, 3, 0x5AA5);
    expect32(expected, 144, 16, 4, 1, 0x12345678);
    expect32(expected, 184, 28, 3, 3, 0x87654321);

    if (cuMemsetD16(allocation + 1, 1, 1) != CUDA_ERROR_INVALID_VALUE ||
        cuMemsetD32Async(allocation + 2, 1, 1, stream) != CUDA_ERROR_INVALID_VALUE ||
        cuMemsetD2D16Async(allocation, 15, 1, 1, 2, stream) != CUDA_ERROR_INVALID_VALUE ||
        cuMemsetD2D32(allocation, 14, 1, 1, 2) != CUDA_ERROR_INVALID_VALUE) {
        fprintf(stderr, "FAIL misaligned D16/D32 operands were accepted\n");
        goto cleanup;
    }

    if (!check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL),
               "cuStreamBeginCapture") ||
        !check(cuMemsetD2D16Async(allocation + 320, 14, 0xBEEF, 5, 2, stream),
               "captured cuMemsetD2D16Async") ||
        !check(cuMemsetD32Async(allocation + 400, 0x0BADF00D, 3, stream),
               "captured cuMemsetD32Async") ||
        !check(cuStreamEndCapture(stream, &graph), "cuStreamEndCapture") ||
        !check_captured_memset_parameters(graph) ||
        !check(cuGraphInstantiateWithFlags(&executable, graph, 0),
               "cuGraphInstantiateWithFlags") ||
        !check(cuGraphLaunch(executable, stream), "cuGraphLaunch") ||
        !check(cuStreamSynchronize(stream), "cuStreamSynchronize graph replay"))
        goto cleanup;
    expect16(expected, 320, 14, 5, 2, 0xBEEF);
    expect32(expected, 400, 12, 3, 1, 0x0BADF00D);

    _Static_assert(sizeof(PFN_cuMemsetD16_v7000_ptds) == sizeof(void *),
                   "CUDA PTDS function pointer ABI");
    _Static_assert(sizeof(PFN_cuMemsetD32Async_v7000_ptsz) == sizeof(void *),
                   "CUDA PTSZ function pointer ABI");
    PFN_cuMemsetD16_v7000_ptds memset_d16_ptds = NULL;
    PFN_cuMemsetD32Async_v7000_ptsz memset_d32_async_ptsz = NULL;
    memcpy(&memset_d16_ptds, &d16_ptds_address, sizeof(memset_d16_ptds));
    memcpy(&memset_d32_async_ptsz, &d32_async_ptsz_address,
           sizeof(memset_d32_async_ptsz));
    if (!check(memset_d16_ptds(allocation + 460, 0xDA7A, 4),
               "resolved cuMemsetD16 PTDS") ||
        !check(memset_d32_async_ptsz(allocation + 480, 0x13572468, 2, stream),
               "resolved cuMemsetD32Async PTSZ") ||
        !check(cuStreamSynchronize(stream), "cuStreamSynchronize resolved calls") ||
        !check(cuCtxSynchronize(), "cuCtxSynchronize resolved PTDS call"))
        goto cleanup;
    expect16(expected, 460, 8, 4, 1, 0xDA7A);
    expect32(expected, 480, 8, 2, 1, 0x13572468);

    if (!check(cuMemcpyDtoH(actual, allocation, sizeof(actual)),
               "cuMemcpyDtoH"))
        goto cleanup;
    if (memcmp(actual, expected, sizeof(actual)) != 0) {
        fprintf(stderr, "FAIL D16/D32 pattern or row padding differs\n");
        goto cleanup;
    }
    puts("PASS CUDA Driver D16/D32 1D/2D, PTDS resolution, alignment, and graph replay fixture");
    passed = 1;

cleanup:
    if (executable && !check(cuGraphExecDestroy(executable), "cuGraphExecDestroy"))
        passed = 0;
    if (graph && !check(cuGraphDestroy(graph), "cuGraphDestroy"))
        passed = 0;
    if (stream && !check(cuStreamDestroy(stream), "cuStreamDestroy"))
        passed = 0;
    if (allocation && !check(cuMemFree(allocation), "cuMemFree"))
        passed = 0;
    if (context) {
        (void)cuCtxSetCurrent(NULL);
        if (!check(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease"))
            passed = 0;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
