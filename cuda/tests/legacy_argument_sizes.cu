#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

struct ByteTriplet {
    uint8_t values[3];
};

struct ByteFive {
    uint8_t values[5];
};

/* This body mirrors the checked-in PTX fixture; the host-only build embeds its
 * NVIDIA nvJitLink cubin to keep the launch arguments and metadata fixed. */
extern "C" __global__ void legacy_argument_sizes_kernel(
    uint32_t *output,
    bool enabled,
    int16_t bias,
    ByteTriplet three_bytes,
    ByteFive five_bytes,
    uint32_t count)
{
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;

    uint32_t value = enabled ? 1000u : 0u;
    value += static_cast<uint16_t>(bias);
    value += static_cast<uint32_t>(three_bytes.values[0]) * 3u;
    value += static_cast<uint32_t>(three_bytes.values[1]) * 5u;
    value += static_cast<uint32_t>(three_bytes.values[2]) * 7u;
    for (uint32_t byte = 0; byte < 5; ++byte)
        value += static_cast<uint32_t>(five_bytes.values[byte]) * (byte + 11u);
    output[index] = value + index * 13u;
}

#ifndef __CUDA_ARCH__
static bool check(cudaError_t result, const char *operation)
{
    if (result == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(result), static_cast<int>(result));
    return false;
}

static bool check_runtime_parameter_info()
{
    const void *function = reinterpret_cast<const void *>(
        legacy_argument_sizes_kernel);
    static const size_t expected_offsets[] = { 0, 8, 10, 12, 15, 20 };
    static const size_t expected_sizes[] = { 8, 1, 2, 3, 5, 4 };
    for (size_t index = 0;
         index < sizeof(expected_sizes) / sizeof(expected_sizes[0]);
         ++index) {
        size_t offset = static_cast<size_t>(-1);
        size_t size = static_cast<size_t>(-1);
        if (!check(cudaFuncGetParamInfo(function, index, &offset, &size),
                   "cudaFuncGetParamInfo"))
            return false;
        if (offset != expected_offsets[index] || size != expected_sizes[index]) {
            std::fprintf(stderr,
                         "parameter %zu metadata invalid: expected offset=%zu size=%zu got offset=%zu size=%zu\n",
                         index, expected_offsets[index], expected_sizes[index],
                         offset, size);
            return false;
        }
        std::printf("PASS Runtime parameter %zu offset=%zu size=%zu\n",
                    index, offset, size);
    }

    size_t guarded_offset = 0x13579u;
    size_t guarded_size = 0x2468u;
    const cudaError_t oversized_index = cudaFuncGetParamInfo(
        function, static_cast<size_t>(-1), &guarded_offset, &guarded_size);
    if (oversized_index != cudaErrorInvalidValue ||
        guarded_offset != 0x13579u || guarded_size != 0x2468u) {
        std::fprintf(stderr,
                     "Runtime SIZE_MAX index changed guards or returned %s (%d)\n",
                     cudaGetErrorString(oversized_index),
                     static_cast<int>(oversized_index));
        return false;
    }

    const cudaError_t null_size = cudaFuncGetParamInfo(
        function, 0, &guarded_offset, nullptr);
    if (null_size != cudaErrorInvalidValue || guarded_offset != 0x13579u) {
        std::fprintf(stderr,
                     "Runtime null size changed offset guard or returned %s (%d)\n",
                     cudaGetErrorString(null_size), static_cast<int>(null_size));
        return false;
    }

    const cudaError_t null_offset = cudaFuncGetParamInfo(
        function, 0, nullptr, &guarded_size);
    if (null_offset != cudaErrorInvalidValue || guarded_size != 0x2468u) {
        std::fprintf(stderr,
                     "Runtime null offset changed size guard or returned %s (%d)\n",
                     cudaGetErrorString(null_offset), static_cast<int>(null_offset));
        return false;
    }

    const void *bogus_function = reinterpret_cast<const void *>(UINTPTR_MAX);
    const cudaError_t invalid_function = cudaFuncGetParamInfo(
        bogus_function, 0, &guarded_offset, &guarded_size);
    if (invalid_function != cudaErrorInvalidValue ||
        guarded_offset != 0x13579u || guarded_size != 0x2468u) {
        std::fprintf(stderr,
                     "Runtime bogus function changed guards or returned %s (%d)\n",
                     cudaGetErrorString(invalid_function),
                     static_cast<int>(invalid_function));
        return false;
    }
    /* The runtime bridge records each expected invalid query as the thread's
     * last error. Consume it so the later launch assertion sees launch status. */
    (void)cudaGetLastError();
    return true;
}

int main()
{
    constexpr uint32_t count = 67;
    constexpr uint32_t sentinel = 0xdeadbeefu;
    constexpr uint32_t allocation_count = count + 2;
    uint32_t output[allocation_count];
    uint32_t *device_output = nullptr;
    const bool enabled = true;
    const int16_t bias = -23;
    const ByteTriplet three_bytes = {{2, 11, 19}};
    const ByteFive five_bytes = {{3, 7, 13, 17, 29}};
    bool passed = false;

    static_assert(sizeof(bool) == 1, "fixture requires a 1-byte bool argument");
    static_assert(sizeof(int16_t) == 2, "fixture requires a 2-byte short argument");
    static_assert(sizeof(ByteTriplet) == 3, "fixture requires a 3-byte aggregate argument");
    static_assert(sizeof(ByteFive) == 5, "fixture requires a 5-byte aggregate argument");

    if (!check_runtime_parameter_info())
        return 1;

    for (uint32_t i = 0; i < allocation_count; ++i)
        output[i] = sentinel;

    do {
        if (!check(cudaMalloc(&device_output, sizeof(output)), "cudaMalloc(output)"))
            break;
        if (!check(cudaMemcpy(device_output, output, sizeof(output),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy(output guards)"))
            break;

        legacy_argument_sizes_kernel<<<dim3((count + 31u) / 32u), dim3(32u)>>>(
            device_output + 1, enabled, bias, three_bytes, five_bytes, count);
        if (!check(cudaGetLastError(), "legacy cudaLaunch"))
            break;
        if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"))
            break;
        if (!check(cudaMemcpy(output, device_output, sizeof(output),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy(result and guards)"))
            break;

        if (output[0] != sentinel || output[count + 1] != sentinel) {
            std::fprintf(stderr, "output guard modified: before=%08x after=%08x\n",
                         output[0], output[count + 1]);
            break;
        }

        for (uint32_t i = 0; i < count; ++i) {
            uint32_t expected = 1000u + static_cast<uint16_t>(bias);
            expected += static_cast<uint32_t>(three_bytes.values[0]) * 3u;
            expected += static_cast<uint32_t>(three_bytes.values[1]) * 5u;
            expected += static_cast<uint32_t>(three_bytes.values[2]) * 7u;
            for (uint32_t byte = 0; byte < 5; ++byte)
                expected += static_cast<uint32_t>(five_bytes.values[byte]) * (byte + 11u);
            expected += i * 13u;
            if (output[i + 1] != expected) {
                std::fprintf(stderr, "index=%u expected=%08x got=%08x\n",
                             i, expected, output[i + 1]);
                break;
            }
            if (i + 1 == count)
                passed = true;
        }
    } while (false);

    if (device_output)
        (void)cudaFree(device_output);
    if (!passed)
        return 1;

    std::printf("PASS legacy cudaSetupArgument/cudaLaunch: sizes=1,2,3,5; n=%u; guards intact\n",
                count);
    return 0;
}
#endif
