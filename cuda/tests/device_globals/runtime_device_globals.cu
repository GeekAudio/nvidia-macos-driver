#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

extern "C" {
__device__ unsigned int writable_value[2] = {7, 9};
__constant__ unsigned int constant_value[2] = {5, 6};

__global__ void device_globals_probe(unsigned int *output)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;

    output[0] = writable_value[0] + constant_value[0];
    writable_value[1] += 1;
    output[1] = writable_value[1];
    output[2] = constant_value[1];
}
}

static bool check(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return true;

    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(error), static_cast<int>(error));
    return false;
}

static bool check_value(unsigned int actual, unsigned int expected,
                        const char *description)
{
    if (actual == expected)
        return true;

    std::fprintf(stderr, "%s: expected %u, got %u\n",
                 description, expected, actual);
    return false;
}

int main()
{
    cudaStream_t stream = nullptr;
    unsigned int *device_output = nullptr;
    unsigned int *pinned_input = nullptr;
    unsigned int *pinned_output = nullptr;
    unsigned int *kernel_output = nullptr;
    void *kernel_arguments[1] = {nullptr};
    void *writable_address = nullptr;
    void *constant_address = nullptr;
    size_t writable_size = 0;
    size_t constant_size = 0;
    unsigned int initial_writable[2] = {0, 0};
    unsigned int initial_constant[2] = {0, 0};
    unsigned int addressed_writable = 0;
    unsigned int synchronous_writable = 11;
    unsigned int synchronous_constant = 13;
    unsigned int synchronous_result = 0;
    unsigned int synchronous_constant_result = 0;
    unsigned int async_writable = 21;
    unsigned int async_constant = 23;
    cudaKernel_t registered_kernel = nullptr;
    cudaKernel_t repeated_kernel = nullptr;
    unsigned int unregistered_value = 0;
    void *unregistered_address = reinterpret_cast<void *>(std::uintptr_t{0x1234});
    size_t unregistered_size = 17;
    int exit_status = EXIT_FAILURE;

    if (!check(cudaGetSymbolAddress(&writable_address, writable_value),
               "cudaGetSymbolAddress(writable_value)"))
        goto cleanup;
    if (!check(cudaGetSymbolAddress(&constant_address, constant_value),
               "cudaGetSymbolAddress(constant_value)"))
        goto cleanup;
    if (!check(cudaGetSymbolSize(&writable_size, writable_value),
               "cudaGetSymbolSize(writable_value)"))
        goto cleanup;
    if (!check(cudaGetSymbolSize(&constant_size, constant_value),
               "cudaGetSymbolSize(constant_value)"))
        goto cleanup;
    if (!check_value(static_cast<unsigned int>(writable_size), sizeof(writable_value),
                     "writable symbol size") ||
        !check_value(static_cast<unsigned int>(constant_size), sizeof(constant_value),
                     "constant symbol size"))
        goto cleanup;

    if (!check(cudaMemcpyFromSymbol(initial_writable, writable_value,
                                   sizeof(initial_writable)),
               "cudaMemcpyFromSymbol(writable_value)"))
        goto cleanup;
    if (!check(cudaMemcpyFromSymbol(initial_constant, constant_value,
                                   sizeof(initial_constant)),
               "cudaMemcpyFromSymbol(constant_value)"))
        goto cleanup;
    if (!check_value(initial_writable[0], 7, "writable initializer") ||
        !check_value(initial_writable[1], 9, "writable initializer offset") ||
        !check_value(initial_constant[0], 5, "constant initializer") ||
        !check_value(initial_constant[1], 6, "constant initializer offset"))
        goto cleanup;

    if (cudaGetSymbolAddress(&unregistered_address, unregistered_value) !=
            cudaErrorInvalidSymbol ||
        cudaGetSymbolSize(&unregistered_size, unregistered_value) !=
            cudaErrorInvalidSymbol ||
        unregistered_address != reinterpret_cast<void *>(std::uintptr_t{0x1234}) ||
        unregistered_size != 17) {
        std::fprintf(stderr, "unregistered symbol lookup violated its error contract\n");
        goto cleanup;
    }
    (void)cudaGetLastError();

    if (cudaMemcpyToSymbol(writable_value, &synchronous_writable,
                           sizeof(synchronous_writable), writable_size,
                           cudaMemcpyHostToDevice) != cudaErrorInvalidValue) {
        std::fprintf(stderr, "out-of-range synchronous symbol copy was accepted\n");
        goto cleanup;
    }
    (void)cudaGetLastError();
    if (!check(cudaMemcpyFromSymbol(initial_writable, writable_value,
                                    sizeof(initial_writable)),
               "cudaMemcpyFromSymbol after rejected range") ||
        !check_value(initial_writable[0], 7, "rejected range left symbol unchanged") ||
        !check_value(initial_writable[1], 9, "rejected range left symbol tail unchanged"))
        goto cleanup;

    if (!check(cudaMemcpy(&addressed_writable, writable_address,
                          sizeof(addressed_writable), cudaMemcpyDeviceToHost),
               "cudaMemcpy(symbol address)"))
        goto cleanup;
    if (!check_value(addressed_writable, initial_writable[0],
                     "symbol address aliases writable storage"))
        goto cleanup;

    if (!check(cudaMemcpyToSymbol(writable_value, &synchronous_writable,
                                 sizeof(synchronous_writable), sizeof(unsigned int)),
               "cudaMemcpyToSymbol(writable_value)"))
        goto cleanup;
    if (!check(cudaMemcpyToSymbol(constant_value, &synchronous_constant,
                                 sizeof(synchronous_constant), sizeof(unsigned int)),
               "cudaMemcpyToSymbol(constant_value)"))
        goto cleanup;

    if (!check(cudaMemcpyFromSymbol(&synchronous_result, writable_value,
                                   sizeof(synchronous_result), sizeof(unsigned int)),
               "cudaMemcpyFromSymbol after synchronous write"))
        goto cleanup;
    if (!check_value(synchronous_result, synchronous_writable,
                     "synchronous symbol write"))
        goto cleanup;
    if (!check(cudaMemcpyFromSymbol(&synchronous_constant_result, constant_value,
                                   sizeof(synchronous_constant_result),
                                   sizeof(unsigned int)),
               "cudaMemcpyFromSymbol after synchronous constant write"))
        goto cleanup;
    if (!check_value(synchronous_constant_result, synchronous_constant,
                     "synchronous constant symbol write"))
        goto cleanup;

    if (!check(cudaMalloc(reinterpret_cast<void **>(&device_output),
                          3 * sizeof(*device_output)),
               "cudaMalloc(device_output)"))
        goto cleanup;
    if (!check(cudaMallocHost(reinterpret_cast<void **>(&pinned_input),
                              2 * sizeof(*pinned_input)),
               "cudaMallocHost(pinned_input)"))
        goto cleanup;
    if (!check(cudaMallocHost(reinterpret_cast<void **>(&pinned_output),
                              5 * sizeof(*pinned_output)),
               "cudaMallocHost(pinned_output)"))
        goto cleanup;
    if (!check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags"))
        goto cleanup;

    if (cudaMemcpyToSymbolAsync(writable_value, &async_writable,
                                sizeof(async_writable), writable_size,
                                cudaMemcpyHostToDevice, stream) != cudaErrorInvalidValue) {
        std::fprintf(stderr, "out-of-range asynchronous symbol copy was accepted\n");
        goto cleanup;
    }
    (void)cudaGetLastError();

    pinned_input[0] = async_writable;
    pinned_input[1] = async_constant;
    if (!check(cudaMemcpyToSymbolAsync(writable_value, &pinned_input[0],
                                       sizeof(pinned_input[0]), sizeof(unsigned int),
                                       cudaMemcpyHostToDevice, stream),
               "cudaMemcpyToSymbolAsync(writable_value)"))
        goto cleanup;
    if (!check(cudaMemcpyToSymbolAsync(constant_value, &pinned_input[1],
                                       sizeof(pinned_input[1]), sizeof(unsigned int),
                                       cudaMemcpyHostToDevice, stream),
               "cudaMemcpyToSymbolAsync(constant_value)"))
        goto cleanup;

    device_globals_probe<<<1, 1, 0, stream>>>(device_output);
    if (!check(cudaGetLastError(), "device_globals_probe launch"))
        goto cleanup;
    if (!check(cudaMemcpyFromSymbolAsync(&pinned_output[0], writable_value,
                                         sizeof(pinned_output[0]), sizeof(unsigned int),
                                         cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyFromSymbolAsync(writable_value)"))
        goto cleanup;
    if (!check(cudaMemcpyFromSymbolAsync(&pinned_output[1], constant_value,
                                         sizeof(pinned_output[1]), sizeof(unsigned int),
                                         cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyFromSymbolAsync(constant_value)"))
        goto cleanup;
    if (!check(cudaMemcpyAsync(&pinned_output[2], device_output,
                              3 * sizeof(*device_output),
                              cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync(device_output)"))
        goto cleanup;
    if (!check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"))
        goto cleanup;

    if (!check_value(pinned_output[0], async_writable + 1,
                     "async symbol write and kernel update") ||
        !check_value(pinned_output[1], async_constant,
                     "async constant symbol write") ||
        !check_value(pinned_output[2], 7 + 5,
                     "kernel read of both globals") ||
        !check_value(pinned_output[3], async_writable + 1,
                     "kernel writable global update") ||
        !check_value(pinned_output[4], async_constant,
                     "kernel constant global read"))
        goto cleanup;

    /* Resolve the compiler-registered entry after its ordinary launch, then
     * launch its Runtime handle and verify the same module globals continue
     * from the state observed above. */
    if (!check(cudaGetKernel(&registered_kernel,
                             reinterpret_cast<const void *>(&device_globals_probe)),
               "cudaGetKernel(device_globals_probe)"))
        goto cleanup;
    if (!registered_kernel ||
        !check(cudaGetKernel(&repeated_kernel,
                             reinterpret_cast<const void *>(&device_globals_probe)),
               "repeat cudaGetKernel(device_globals_probe)") ||
        repeated_kernel != registered_kernel) {
        std::fprintf(stderr, "cudaGetKernel did not return a stable registered handle\n");
        goto cleanup;
    }

    kernel_output = device_output;
    kernel_arguments[0] = &kernel_output;
    if (!check(cudaLaunchKernel(reinterpret_cast<const void *>(registered_kernel),
                                dim3(1, 1, 1), dim3(1, 1, 1), kernel_arguments,
                                0, stream),
               "launch registered device_globals_probe handle"))
        goto cleanup;
    if (!check(cudaMemcpyFromSymbolAsync(&pinned_output[0], writable_value,
                                         sizeof(pinned_output[0]), sizeof(unsigned int),
                                         cudaMemcpyDeviceToHost, stream),
               "read writable global after handle launch"))
        goto cleanup;
    if (!check(cudaMemcpyFromSymbolAsync(&pinned_output[1], constant_value,
                                         sizeof(pinned_output[1]), sizeof(unsigned int),
                                         cudaMemcpyDeviceToHost, stream),
               "read constant global after handle launch"))
        goto cleanup;
    if (!check(cudaMemcpyAsync(&pinned_output[2], device_output,
                              3 * sizeof(*device_output),
                              cudaMemcpyDeviceToHost, stream),
               "read handle launch output"))
        goto cleanup;
    if (!check(cudaStreamSynchronize(stream),
               "synchronize registered handle launch"))
        goto cleanup;
    if (!check_value(pinned_output[0], async_writable + 2,
                     "handle launch continued registered writable global") ||
        !check_value(pinned_output[1], async_constant,
                     "handle launch used registered constant global") ||
        !check_value(pinned_output[2], 7 + 5,
                     "handle launch read registered globals") ||
        !check_value(pinned_output[3], async_writable + 2,
                     "handle launch updated registered writable global") ||
        !check_value(pinned_output[4], async_constant,
                     "handle launch read registered constant global"))
        goto cleanup;

    std::printf("PASS device globals: symbol addresses, sizes, sync/async copies, and kernel access\n");
    std::printf("PASS cudaGetKernel: stable registered handle shares device globals after regular launch\n");
    exit_status = EXIT_SUCCESS;

cleanup:
    if (stream && !check(cudaStreamDestroy(stream), "cudaStreamDestroy"))
        exit_status = EXIT_FAILURE;
    if (pinned_output && !check(cudaFreeHost(pinned_output), "cudaFreeHost(pinned_output)"))
        exit_status = EXIT_FAILURE;
    if (pinned_input && !check(cudaFreeHost(pinned_input), "cudaFreeHost(pinned_input)"))
        exit_status = EXIT_FAILURE;
    if (device_output && !check(cudaFree(device_output), "cudaFree(device_output)"))
        exit_status = EXIT_FAILURE;
    return exit_status;
}
