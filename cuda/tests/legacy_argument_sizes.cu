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
