#include "cuda.h"
#include "cuda_runtime_api.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { ELEMENTS = 257, GUARD_WORDS = 2 };

static int expect_cuda(cudaError_t actual, cudaError_t expected, const char *label)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s: expected CUDA runtime status %d, got %d\n",
            label, (int)expected, (int)actual);
    return 0;
}

static int expect_driver(CUresult actual, CUresult expected, const char *label)
{
    if (actual == expected)
        return 1;
    const char *name = NULL;
    (void)cuGetErrorName(actual, &name);
    fprintf(stderr, "%s: expected CUDA Driver status %d, got %s (%d)\n",
            label, (int)expected, name ? name : "unknown", (int)actual);
    return 0;
}

static int test_entrypoint_versions(void)
{
    void *function = NULL;
    enum cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    if (!expect_cuda(cudaGetDriverEntryPointByVersion(
                         "cuMemHostRegister", &function, 6050,
                         cudaEnableDefault, &status),
                     cudaSuccess, "register entry point at CUDA 6.5") ||
        status != cudaDriverEntryPointSuccess || !function) {
        fprintf(stderr, "cuMemHostRegister v6.5 entry point was not resolved\n");
        return 0;
    }

    function = (void *)(uintptr_t)1;
    status = cudaDriverEntryPointSuccess;
    if (!expect_cuda(cudaGetDriverEntryPointByVersion(
                         "cuMemHostRegister", &function, 6040,
                         cudaEnableDefault, &status),
                     cudaSuccess, "register entry point before CUDA 6.5") ||
        status != cudaDriverEntryPointVersionNotSufficent || function) {
        fprintf(stderr, "cuMemHostRegister version check was not enforced\n");
        return 0;
    }

    function = NULL;
    status = cudaDriverEntryPointSymbolNotFound;
    if (!expect_cuda(cudaGetDriverEntryPointByVersion(
                         "cuMemHostGetDevicePointer", &function, 3020,
                         cudaEnableDefault, &status),
                     cudaSuccess, "host device pointer entry point") ||
        status != cudaDriverEntryPointSuccess || !function) {
        fprintf(stderr, "cuMemHostGetDevicePointer v3.2 entry point was not resolved\n");
        return 0;
    }
    return 1;
}

static int test_registered_host_copies(void)
{
    const size_t bytes = (size_t)ELEMENTS * sizeof(uint32_t);
    const size_t allocation_bytes = (size_t)(ELEMENTS + GUARD_WORDS) * sizeof(uint32_t);
    uint32_t *source = malloc(allocation_bytes);
    uint32_t *destination = malloc(bytes);
    void *unmapped = NULL;
    void *unmapped_address = NULL;
    uint32_t *device = NULL;
    cudaStream_t stream = NULL;
    int ok = 0;
    if (!source || !destination) {
        fprintf(stderr, "host-register copy test could not allocate CPU memory\n");
        goto done;
    }

    source[0] = UINT32_C(0x5a17c0de);
    source[ELEMENTS + 1] = UINT32_C(0x8e42b731);
    for (unsigned int i = 0; i < ELEMENTS; ++i)
        source[i + 1] = UINT32_C(0x10203040) + i * UINT32_C(7919);
    memset(destination, 0, bytes);

    if (!expect_cuda(cudaHostRegister(
                         source + 1, bytes,
                         cudaHostRegisterPortable | cudaHostRegisterReadOnly),
                     cudaSuccess, "runtime host register"))
        goto done;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        fprintf(stderr, "could not query page size for invalid-range test\n");
        goto unregister_runtime;
    }
    unmapped = mmap(NULL, (size_t)page_size, PROT_NONE,
                    MAP_PRIVATE | MAP_ANON, -1, 0);
    if (unmapped == MAP_FAILED) {
        unmapped = NULL;
        fprintf(stderr, "could not reserve an unmapped address for test\n");
        goto unregister_runtime;
    }
    unmapped_address = unmapped;
    if (munmap(unmapped, (size_t)page_size) != 0) {
        fprintf(stderr, "could not release test-only address range\n");
        goto unregister_runtime;
    }
    unmapped = NULL;
    cudaError_t unmapped_result = cudaHostRegister(
        unmapped_address, sizeof(uint32_t), cudaHostRegisterDefault);
    if (unmapped_result != cudaErrorInvalidValue) {
        if (unmapped_result == cudaSuccess)
            (void)cudaHostUnregister(unmapped_address);
        fprintf(stderr, "unmapped registration returned %d instead of invalid value\n",
                (int)unmapped_result);
        goto unregister_runtime;
    }

    if (!expect_cuda(cudaHostRegister(
                         source + 1, bytes,
                         cudaHostRegisterPortable | cudaHostRegisterReadOnly),
                     cudaErrorHostMemoryAlreadyRegistered, "duplicate registration") ||
        !expect_cuda(cudaHostRegister(
                         source + 2, bytes - sizeof(uint32_t),
                         cudaHostRegisterPortable),
                     cudaErrorHostMemoryAlreadyRegistered, "overlapping registration") ||
        !expect_cuda(cudaHostRegister(
                         source, bytes, cudaHostRegisterMapped),
                     cudaErrorNotSupported, "mapped registration") ||
        !expect_cuda(cudaHostRegister(
                         source, SIZE_MAX, cudaHostRegisterDefault),
                     cudaErrorInvalidValue, "overflowing registration") ||
        !expect_cuda(cudaHostRegister(
                         source, 0, cudaHostRegisterDefault),
                     cudaErrorInvalidValue, "zero-size registration"))
        goto unregister_runtime;

    void *device_alias = (void *)(uintptr_t)1;
    if (!expect_cuda(cudaHostGetDevicePointer(&device_alias, source + 1, 0),
                     cudaErrorNotSupported, "external host registration mapping") ||
        device_alias != NULL)
        goto unregister_runtime;
    if (!expect_cuda(cudaFreeHost(source + 1), cudaErrorInvalidValue,
                     "do not free registered caller memory") ||
        !expect_cuda(cudaHostUnregister(source + 2),
                     cudaErrorHostMemoryNotRegistered,
                     "reject non-base unregister"))
        goto unregister_runtime;

    if (!expect_cuda(cudaMalloc((void **)&device, bytes), cudaSuccess,
                     "allocate copy destination") ||
        !expect_cuda(cudaStreamCreate(&stream), cudaSuccess,
                     "create registered transfer stream"))
        goto unregister_runtime;
    if (!expect_cuda(cudaMemcpyAsync(device, source + 1, bytes,
                                     cudaMemcpyHostToDevice, stream),
                     cudaSuccess, "staged async HtoD from registered memory") ||
        !expect_cuda(cudaStreamSynchronize(stream), cudaSuccess,
                     "synchronize registered HtoD") ||
        !expect_cuda(cudaMemcpyAsync(source + 1, device, bytes,
                                     cudaMemcpyDeviceToHost, stream),
                     cudaErrorInvalidValue, "reject DtoH to read-only registration") ||
        !expect_cuda(cudaMemcpyAsync(destination, device, bytes,
                                     cudaMemcpyDeviceToHost, stream),
                     cudaSuccess, "pageable DtoH after registered HtoD") ||
        !expect_cuda(cudaStreamSynchronize(stream), cudaSuccess,
                     "synchronize pageable DtoH"))
        goto unregister_runtime;

    for (unsigned int i = 0; i < ELEMENTS; ++i) {
        if (destination[i] != source[i + 1]) {
            fprintf(stderr, "registered HtoD data mismatch at %u\n", i);
            goto unregister_runtime;
        }
    }
    if (source[0] != UINT32_C(0x5a17c0de) ||
        source[ELEMENTS + 1] != UINT32_C(0x8e42b731)) {
        fprintf(stderr, "registered host guard word changed\n");
        goto unregister_runtime;
    }
    ok = 1;

unregister_runtime:
    if (!expect_cuda(cudaHostUnregister(source + 1), cudaSuccess,
                     "runtime host unregister"))
        ok = 0;
    if (!expect_cuda(cudaHostUnregister(source + 1),
                     cudaErrorHostMemoryNotRegistered,
                     "unregister after successful release"))
        ok = 0;
    if (!expect_cuda(cudaFreeHost(source), cudaErrorInvalidValue,
                     "do not free caller-owned host memory"))
        ok = 0;
    if (stream && !expect_cuda(cudaStreamDestroy(stream), cudaSuccess,
                               "destroy registered transfer stream"))
        ok = 0;
    if (device && !expect_cuda(cudaFree(device), cudaSuccess,
                               "free registered transfer device buffer"))
        ok = 0;

done:
    if (unmapped)
        (void)munmap(unmapped, 1);
    free(destination);
    free(source);
    return ok;
}

static int test_driver_flags_and_context_lifetime(void)
{
    const size_t bytes = 8192;
    unsigned char *host = malloc(bytes);
    CUdevice device = 0;
    CUcontext primary = NULL;
    CUcontext temporary = NULL;
    int ok = 0;
    if (!host) {
        fprintf(stderr, "driver host-register test could not allocate CPU memory\n");
        return 0;
    }
    memset(host, 0x6d, bytes);

    if (!expect_driver(cuDeviceGet(&device, 0), CUDA_SUCCESS,
                       "select device for driver registration") ||
        !expect_driver(cuCtxGetCurrent(&primary), CUDA_SUCCESS,
                       "get primary current context") ||
        !primary)
        goto done;

    if (!expect_driver(cuCtxCreate(&temporary, 0, device), CUDA_SUCCESS,
                       "create temporary context") ||
        !expect_driver(cuMemHostRegister(host, bytes,
                                         CU_MEMHOSTREGISTER_PORTABLE |
                                             CU_MEMHOSTREGISTER_READ_ONLY),
                       CUDA_SUCCESS, "driver portable read-only register") ||
        !expect_driver(cuMemHostRegister(host, bytes,
                                         CU_MEMHOSTREGISTER_PORTABLE),
                       CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED,
                       "driver duplicate registration") ||
        !expect_driver(cuMemHostRegister(host + 1, bytes - 1,
                                         CU_MEMHOSTREGISTER_PORTABLE),
                       CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED,
                       "driver overlapping registration") ||
        !expect_driver(cuMemHostRegister(host, bytes,
                                         CU_MEMHOSTREGISTER_DEVICEMAP |
                                             CU_MEMHOSTREGISTER_PORTABLE),
                       CUDA_ERROR_NOT_SUPPORTED, "driver mapped registration"))
        goto destroy_temporary;

    CUcontext registered_context = NULL;
    CUdeviceptr registered_start = 0;
    size_t registered_size = 0;
    unsigned int registered_type = 0;
    CUdeviceptr host_address = (CUdeviceptr)(uintptr_t)host;
    if (!expect_driver(cuPointerGetAttribute(
                           &registered_context, CU_POINTER_ATTRIBUTE_CONTEXT,
                           host_address), CUDA_SUCCESS,
                       "query registered host context") ||
        !expect_driver(cuPointerGetAttribute(
                           &registered_start,
                           CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                           host_address), CUDA_SUCCESS,
                       "query registered host base") ||
        !expect_driver(cuPointerGetAttribute(
                           &registered_size, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
                           host_address), CUDA_SUCCESS,
                       "query registered host size") ||
        !expect_driver(cuPointerGetAttribute(
                           &registered_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                           host_address), CUDA_SUCCESS,
                       "query registered host memory type") ||
        registered_context != temporary || registered_start != host_address ||
        registered_size != bytes || registered_type != CU_MEMORYTYPE_HOST) {
        fprintf(stderr, "portable host registration returned incorrect pointer metadata\n");
        goto unregister_portable;
    }

    CUdeviceptr device_pointer = 99;
    if (!expect_driver(cuMemHostGetDevicePointer(&device_pointer, host, 0),
                       CUDA_ERROR_NOT_SUPPORTED,
                       "no fake mapping for OS-registered memory") ||
        device_pointer != 0)
        goto unregister_portable;

    if (!expect_driver(cuCtxDestroy(temporary), CUDA_SUCCESS,
                       "destroy registering context with portable range"))
        goto unregister_portable;
    temporary = NULL;
    if (!expect_driver(cuCtxSetCurrent(primary), CUDA_SUCCESS,
                       "restore primary context") ||
        !expect_driver(cuMemHostUnregister(host), CUDA_SUCCESS,
                       "unregister portable range from another context"))
        goto done;

    if (!expect_driver(cuCtxCreate(&temporary, 0, device), CUDA_SUCCESS,
                       "create context for local registration") ||
        !expect_driver(cuMemHostRegister(host, bytes, 0), CUDA_SUCCESS,
                       "register context-local range") ||
        !expect_driver(cuCtxDestroy(temporary), CUDA_SUCCESS,
                       "destroy context and release local registration"))
        goto destroy_temporary;
    temporary = NULL;
    if (!expect_driver(cuCtxSetCurrent(primary), CUDA_SUCCESS,
                       "restore primary after local context destroy") ||
        !expect_driver(cuMemHostUnregister(host),
                       CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED,
                       "local registration removed with its context"))
        goto done;

    ok = 1;
    goto done;

unregister_portable:
    if (temporary && cuCtxDestroy(temporary) == CUDA_SUCCESS)
        temporary = NULL;
    if (primary)
        (void)cuCtxSetCurrent(primary);
    (void)cuMemHostUnregister(host);
    goto done;

destroy_temporary:
    if (temporary)
        (void)cuCtxDestroy(temporary);
done:
    free(host);
    return ok;
}

static int test_cuda_host_alloc_device_mapping(const char *cubin_path)
{
    const unsigned int count = ELEMENTS;
    const size_t bytes = (size_t)(count + GUARD_WORDS) * sizeof(uint32_t);
    uint32_t *a = NULL;
    uint32_t *b = NULL;
    uint32_t *out = NULL;
    uint32_t *readback = malloc((size_t)count * sizeof(uint32_t));
    CUmodule module = NULL;
    CUfunction function = NULL;
    int ok = 0;

    if (!readback) {
        fprintf(stderr, "host-mapped test could not allocate readback memory\n");
        goto done;
    }
    if (!expect_cuda(cudaHostAlloc((void **)&a, bytes, cudaHostAllocDefault),
                     cudaSuccess, "allocate pinned host input A") ||
        !expect_cuda(cudaHostAlloc((void **)&b, bytes, cudaHostAllocDefault),
                     cudaSuccess, "allocate pinned host input B") ||
        !expect_cuda(cudaHostAlloc((void **)&out, bytes, cudaHostAllocDefault),
                     cudaSuccess, "allocate pinned host output"))
        goto done;
    if (!expect_cuda(cudaHostRegister(a, bytes, cudaHostRegisterPortable),
                     cudaErrorHostMemoryAlreadyRegistered,
                     "reject registering cudaHostAlloc memory"))
        goto done;

    a[0] = UINT32_C(0x13579bdf);
    b[0] = UINT32_C(0x2468ace0);
    out[0] = UINT32_C(0xdeadbeef);
    a[count + 1] = UINT32_C(0x31415926);
    b[count + 1] = UINT32_C(0x27182818);
    out[count + 1] = UINT32_C(0xfedcba98);
    for (unsigned int i = 0; i < count; ++i) {
        a[i + 1] = UINT32_C(0x101) + i * UINT32_C(17);
        b[i + 1] = UINT32_C(0x1001) + i * UINT32_C(31);
        out[i + 1] = 0;
    }

    void *a_alias = NULL;
    void *b_alias = NULL;
    void *out_alias = NULL;
    if (!expect_cuda(cudaHostGetDevicePointer(&a_alias, a + 1, 0),
                     cudaSuccess, "get VkBuffer BDA for host A") ||
        !expect_cuda(cudaHostGetDevicePointer(&b_alias, b + 1, 0),
                     cudaSuccess, "get VkBuffer BDA for host B") ||
        !expect_cuda(cudaHostGetDevicePointer(&out_alias, out + 1, 0),
                     cudaSuccess, "get VkBuffer BDA for host output") ||
        !a_alias || !b_alias || !out_alias) {
        fprintf(stderr, "host-allocation device pointers were null\n");
        goto done;
    }

    if (!expect_driver(cuModuleLoad(&module, cubin_path), CUDA_SUCCESS,
                       "load vector-add cubin") ||
        !expect_driver(cuModuleGetFunction(&function, module, "vector_add"),
                       CUDA_SUCCESS, "resolve vector-add kernel"))
        goto done;

    unsigned int memory_type = 0;
    if (!expect_driver(cuPointerGetAttribute(
                           &memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                           (CUdeviceptr)(uintptr_t)out_alias),
                       CUDA_SUCCESS, "classify mapped host BDA") ||
        memory_type != CU_MEMORYTYPE_DEVICE) {
        fprintf(stderr, "mapped host BDA was not classified as device-accessible\n");
        goto done;
    }

    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a_alias;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b_alias;
    CUdeviceptr device_out = (CUdeviceptr)(uintptr_t)out_alias;
    void *arguments[] = {&device_a, &device_b, &device_out, (void *)&count};
    if (!expect_driver(cuLaunchKernel(function, (count + 63) / 64, 1, 1,
                                      64, 1, 1, 0, NULL,
                                      arguments, NULL),
                       CUDA_SUCCESS, "launch kernel on mapped host VkBuffers") ||
        !expect_driver(cuCtxSynchronize(), CUDA_SUCCESS,
                       "synchronize host-mapped vector-add"))
        goto done;

    for (unsigned int i = 0; i < count; ++i) {
        if (out[i + 1] != a[i + 1] + b[i + 1]) {
            fprintf(stderr, "host mapped BDA vector-add mismatch at %u\n", i);
            goto done;
        }
    }
    if (a[0] != UINT32_C(0x13579bdf) ||
        b[0] != UINT32_C(0x2468ace0) ||
        out[0] != UINT32_C(0xdeadbeef) ||
        a[count + 1] != UINT32_C(0x31415926) ||
        b[count + 1] != UINT32_C(0x27182818) ||
        out[count + 1] != UINT32_C(0xfedcba98)) {
        fprintf(stderr, "host mapped BDA vector-add modified a guard word\n");
        goto done;
    }
    if (!expect_cuda(cudaMemcpy(readback, out_alias,
                                (size_t)count * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost),
                     cudaSuccess, "copy from mapped host BDA") )
        goto done;
    for (unsigned int i = 0; i < count; ++i) {
        if (readback[i] != out[i + 1]) {
            fprintf(stderr, "mapped host BDA copy mismatch at %u\n", i);
            goto done;
        }
    }
    ok = 1;

done:
    if (module && !expect_driver(cuModuleUnload(module), CUDA_SUCCESS,
                                 "unload vector-add cubin"))
        ok = 0;
    if (out && !expect_cuda(cudaFreeHost(out), cudaSuccess,
                            "free pinned host output"))
        ok = 0;
    if (b && !expect_cuda(cudaFreeHost(b), cudaSuccess,
                          "free pinned host input B"))
        ok = 0;
    if (a && !expect_cuda(cudaFreeHost(a), cudaSuccess,
                          "free pinned host input A"))
        ok = 0;
    free(readback);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vector-add-cubin>\n", argv[0]);
        return 2;
    }
    if (!test_entrypoint_versions() || !test_registered_host_copies() ||
        !test_driver_flags_and_context_lifetime() ||
        !test_cuda_host_alloc_device_mapping(argv[1]))
        return 1;
    puts("PASS: mlock registration, Portable|ReadOnly staging, context cleanup, honest mapping status, and 257-element mapped-VkBuffer vector-add with guards");
    return 0;
}
