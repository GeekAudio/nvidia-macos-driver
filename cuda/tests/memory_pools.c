#include <cuda.h>
#include <cuda_runtime_api.h>

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

_Static_assert(sizeof(CUmemPoolProps) == 88, "CUDA 12.9 Driver pool ABI");
_Static_assert(sizeof(struct cudaMemPoolProps) == 88, "CUDA 12.9 Runtime pool ABI");
_Static_assert(offsetof(CUmemPoolProps, maxSize) == 24, "Driver maxSize offset");
_Static_assert(offsetof(struct cudaMemPoolProps, usage) == 32, "Runtime usage offset");

#define CHECK(call, expected) do { \
    int result = (call); \
    if (result != (expected)) { \
        fprintf(stderr, "%s returned %d (expected %d)\n", #call, result, (int)(expected)); \
        exit(1); \
    } \
} while (0)
#define RT(call) CHECK(call, cudaSuccess)
#define DR(call) CHECK(call, CUDA_SUCCESS)

enum { Bytes = 4096 };

static uint64_t attribute(cudaMemPool_t pool, enum cudaMemPoolAttr attr)
{
    uint64_t bytes = UINT64_MAX;
    RT(cudaMemPoolGetAttribute(pool, attr, &bytes));
    return bytes;
}

static void check_bytes(const unsigned char *data, unsigned char expected)
{
    for (unsigned i = 0; i < Bytes; ++i) {
        if (data[i] != expected) {
            fprintf(stderr, "byte %u: %u, expected %u\n", i, data[i], expected);
            exit(1);
        }
    }
}

static void check_driver_lookup(void)
{
    CUdriverProcAddressQueryResult status;
    void *entry = NULL;
    DR(cuGetProcAddress_v2("cuMemAllocAsync", &entry, 11010,
                          CU_GET_PROC_ADDRESS_DEFAULT, &status));
    assert(entry == NULL && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress_v2("cuMemAllocAsync", &entry, 11020,
                          CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    assert(entry && status == CU_GET_PROC_ADDRESS_SUCCESS);
    CUresult (*alloc_ptds)(CUdeviceptr *, size_t, CUstream) = entry;
    DR(cuGetProcAddress_v2("cuMemFreeAsync", &entry, 11020,
                          CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    assert(entry && status == CU_GET_PROC_ADDRESS_SUCCESS);
    CUresult (*free_ptds)(CUdeviceptr, CUstream) = entry;
    CUdeviceptr ptr;
    DR(alloc_ptds(&ptr, Bytes, NULL));
    DR(cuMemsetD8Async(ptr, 0x51, Bytes, CU_STREAM_PER_THREAD));
    DR(free_ptds(ptr, NULL));
    DR(cuStreamSynchronize(CU_STREAM_PER_THREAD));
}

int main(void)
{
    int supported = 0;
    struct cudaDeviceProp properties;
    RT(cudaGetDeviceProperties(&properties, 0));
    RT(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0));
    assert(supported && properties.memoryPoolsSupported);
    DR(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, 0));
    assert(supported);
    RT(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolSupportedHandleTypes, 0));
    assert(!supported);
    RT(cudaDeviceGetAttribute(&supported, cudaDevAttrHostNumaMemoryPoolsSupported, 0));
    assert(!supported);
    check_driver_lookup();

    cudaMemPool_t default_pool, pool, current;
    RT(cudaDeviceGetDefaultMemPool(&default_pool, 0));
    DR(cuDeviceGetMemPool(&current, 0));
    assert(default_pool == current);
    assert(attribute(default_pool, cudaMemPoolAttrReservedMemCurrent) == 0);
    CHECK(cudaMemPoolDestroy(default_pool), cudaErrorInvalidValue);

    struct cudaMemPoolProps props = {
        .allocType = cudaMemAllocationTypePinned,
        .location = { cudaMemLocationTypeDevice, 0 },
        .maxSize = 1 << 20
    };
    RT(cudaMemPoolCreate(&pool, &props));
    struct cudaMemAccessDesc access = { props.location, cudaMemAccessFlagsProtReadWrite };
    enum cudaMemAccessFlags flags;
    RT(cudaMemPoolSetAccess(pool, &access, 1));
    RT(cudaMemPoolGetAccess(&flags, pool, &props.location));
    assert(flags == access.flags);
    RT(cudaDeviceSetMemPool(0, pool));
    RT(cudaDeviceGetMemPool(&current, 0));
    assert(current == pool);
    uint64_t threshold = UINT64_MAX;
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    assert(attribute(pool, cudaMemPoolAttrReleaseThreshold) == threshold);

    cudaStream_t a, b;
    cudaEvent_t joined;
    RT(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&joined, cudaEventDisableTiming));
    unsigned char *host;
    RT(cudaMallocHost((void **)&host, 3 * Bytes));
    void *first, *reused, *independent;
    CHECK(cudaMallocAsync(&first, props.maxSize + 1, a), cudaErrorMemoryAllocation);
    RT(cudaMallocAsync(&first, 0, a));
    assert(first == NULL);
    RT(cudaFreeAsync(NULL, a));

    int disabled = 0;
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolReuseFollowEventDependencies, &disabled));
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolReuseAllowOpportunistic, &disabled));
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolReuseAllowInternalDependencies, &disabled));
    RT(cudaMallocAsync(&first, Bytes, a));
    uint64_t reserved = attribute(pool, cudaMemPoolAttrReservedMemCurrent);
    assert(reserved >= Bytes);
    assert(attribute(pool, cudaMemPoolAttrUsedMemCurrent) == Bytes);
    RT(cudaMemPoolTrimTo(pool, 0));
    assert(attribute(pool, cudaMemPoolAttrReservedMemCurrent) == reserved);
    RT(cudaMemsetAsync(first, 0x63, Bytes, a));
    RT(cudaMemcpyAsync(host, first, Bytes, cudaMemcpyDeviceToHost, a));
    RT(cudaFreeAsync(first, a));
    size_t address_size;
    CHECK(cuMemGetAddressRange(NULL, &address_size, (CUdeviceptr)(uintptr_t)first), CUDA_ERROR_INVALID_VALUE);
    RT(cudaMallocFromPoolAsync(&independent, Bytes, pool, b));
    assert(independent != first);
    RT(cudaMallocFromPoolAsync(&reused, Bytes, pool, a));
    assert(reused == first);
    RT(cudaMemsetAsync(reused, 0x9a, Bytes, a));
    RT(cudaMemcpyAsync(host + Bytes, reused, Bytes, cudaMemcpyDeviceToHost, a));
    RT(cudaFreeAsync(reused, a));

    int enabled = 1;
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolReuseFollowEventDependencies, &enabled));
    RT(cudaEventRecord(joined, a));
    RT(cudaStreamWaitEvent(b, joined, 0));
    RT(cudaMallocFromPoolAsync(&reused, Bytes, pool, b));
    assert(reused == first);
    RT(cudaMemsetAsync(reused, 0x2c, Bytes, b));
    RT(cudaMemcpyAsync(host + 2 * Bytes, reused, Bytes, cudaMemcpyDeviceToHost, b));
    RT(cudaFreeAsync(reused, b));
    RT(cudaStreamSynchronize(b));
    check_bytes(host, 0x63);
    check_bytes(host + Bytes, 0x9a);
    check_bytes(host + 2 * Bytes, 0x2c);
    assert(attribute(pool, cudaMemPoolAttrReservedMemCurrent) == 2 * reserved);
    assert(attribute(pool, cudaMemPoolAttrUsedMemCurrent) == Bytes);
    assert(attribute(pool, cudaMemPoolAttrUsedMemHigh) == 2 * Bytes);

    RT(cudaMemPoolTrimTo(pool, reserved));
    assert(attribute(pool, cudaMemPoolAttrReservedMemCurrent) == reserved);
    uint64_t zero = 0;
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero));
    assert(attribute(pool, cudaMemPoolAttrReservedMemHigh) == reserved);
    RT(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero));
    assert(attribute(pool, cudaMemPoolAttrUsedMemHigh) == Bytes);

    RT(cudaMemPoolDestroy(pool));
    CHECK(cudaMemPoolTrimTo(pool, 0), cudaErrorInvalidValue);
    RT(cudaDeviceGetMemPool(&current, 0));
    assert(current == default_pool);
    RT(cudaFreeAsync(independent, b));
    RT(cudaStreamSynchronize(b));

    void *ordinary;
    RT(cudaMalloc(&ordinary, Bytes));
    RT(cudaMemsetAsync(ordinary, 0xd7, Bytes, b));
    RT(cudaMemcpyAsync(host, ordinary, Bytes, cudaMemcpyDeviceToHost, b));
    RT(cudaFreeAsync(ordinary, b));
    RT(cudaStreamSynchronize(b));
    check_bytes(host, 0xd7);

    RT(cudaMallocAsync(&ordinary, Bytes, b));
    RT(cudaMemsetAsync(ordinary, 0x4f, Bytes, b));
    RT(cudaEventRecord(joined, b));
    RT(cudaEventSynchronize(joined));
    RT(cudaFree(ordinary));
    RT(cudaStreamSynchronize(NULL));
    assert(attribute(default_pool, cudaMemPoolAttrReservedMemCurrent) == 0);

    RT(cudaStreamBeginCapture(a, cudaStreamCaptureModeGlobal));
    CHECK(cudaMallocAsync(&reused, Bytes, a), cudaErrorStreamCaptureUnsupported);
    cudaGraph_t unsupported_graph = NULL;
    CHECK(cudaStreamEndCapture(a, &unsupported_graph), cudaErrorStreamCaptureInvalidated);
    assert(unsupported_graph == NULL);
    RT(cudaFreeHost(host));
    RT(cudaEventDestroy(joined));
    RT(cudaStreamDestroy(a));
    RT(cudaStreamDestroy(b));
    printf("PASS %s, stream-ordered pools, 16384 verified GPU bytes\n", properties.name);
    return 0;
}
