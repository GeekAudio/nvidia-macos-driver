#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <limits>

#ifdef NVK_OCCUPANCY_ORACLE
#include <cuda_occupancy.h>
#endif

extern "C" void __device_stub__vector_add(const unsigned int *,
                                           const unsigned int *,
                                           unsigned int *, unsigned int);

static bool check(cudaError_t actual, cudaError_t expected, const char *operation)
{
    if (actual == expected)
        return true;
    std::fprintf(stderr, "%s: got %s (%d), expected %s (%d)\n", operation,
                 cudaGetErrorString(actual), static_cast<int>(actual),
                 cudaGetErrorString(expected), static_cast<int>(expected));
    return false;
}

static int occupancy(const void *function, int block_size, size_t dynamic_shared,
                     unsigned int flags)
{
    int blocks = -1;
    const cudaError_t error = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        &blocks, function, block_size, dynamic_shared, flags);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "occupancy(%d, %zu, %u): %s (%d)\n", block_size,
                     dynamic_shared, flags, cudaGetErrorString(error),
                     static_cast<int>(error));
        return -1;
    }
    return blocks;
}

int main()
{
    const void *function = reinterpret_cast<const void *>(
        &__device_stub__vector_add);
    cudaDeviceProp device{};
    cudaFuncAttributes function_attributes{};
    if (!check(cudaGetDeviceProperties(&device, 0), cudaSuccess,
               "cudaGetDeviceProperties") ||
        !check(cudaFuncGetAttributes(&function_attributes, function), cudaSuccess,
               "cudaFuncGetAttributes"))
        return 1;

    if (device.major != 8 || device.minor != 6 || device.warpSize != 32 ||
        device.maxThreadsPerMultiProcessor != 1536 ||
        device.regsPerBlock != 65536 || device.regsPerMultiprocessor != 65536 ||
        device.sharedMemPerMultiprocessor != 100u * 1024u ||
        device.maxBlocksPerMultiProcessor != 16 || device.multiProcessorCount <= 0 ||
        function_attributes.maxThreadsPerBlock != 1024 ||
        function_attributes.numRegs <= 0 || function_attributes.sharedSizeBytes != 0 ||
        function_attributes.maxDynamicSharedSizeBytes <= 0) {
        std::fprintf(stderr, "unexpected SM 8.6 occupancy inputs\n");
        return 1;
    }

    const int block_sizes[] = { 1, 31, 32, 33, 64, 128, 256, 512, 1024, 1025 };
    const size_t maximum_dynamic =
        static_cast<size_t>(function_attributes.maxDynamicSharedSizeBytes);
    const size_t dynamic_sizes[] = {
        0, 1, 128, 4096, 32768,
        maximum_dynamic > 128 ? maximum_dynamic - 128 : maximum_dynamic,
        maximum_dynamic, maximum_dynamic + 1
    };
    unsigned int checked_cases = 0;

#ifdef NVK_OCCUPANCY_ORACLE
    cudaOccDeviceProp oracle_device(device);
    cudaOccFuncAttributes oracle_function(function_attributes);
    cudaOccDeviceState oracle_state;
#endif

    for (int block_size : block_sizes) {
        for (size_t dynamic_shared : dynamic_sizes) {
            int expected = -1;
#ifdef NVK_OCCUPANCY_ORACLE
            cudaOccResult oracle_result{};
            const cudaOccError oracle_status = cudaOccMaxActiveBlocksPerMultiprocessor(
                &oracle_result, &oracle_device, &oracle_function, &oracle_state,
                block_size, dynamic_shared);
            if (oracle_status != CUDA_OCC_SUCCESS) {
                std::fprintf(stderr, "official CUDA 12.9 calculator rejected case "
                             "block=%d dynamic=%zu status=%d\n", block_size,
                             dynamic_shared, static_cast<int>(oracle_status));
                return 1;
            }
            expected = oracle_result.activeBlocksPerMultiprocessor;
#else
            if (dynamic_shared == 0) {
                switch (block_size) {
                case 1: case 31: case 32: case 33: case 64:
                    expected = 16;
                    break;
                case 128:
                    expected = 12;
                    break;
                case 256:
                    expected = 6;
                    break;
                case 512:
                    expected = 3;
                    break;
                case 1024:
                    expected = 1;
                    break;
                case 1025:
                    expected = 0;
                    break;
                default:
                    return 1;
                }
            } else {
                continue;
            }
#endif
            const int actual = occupancy(function, block_size, dynamic_shared,
                                         cudaOccupancyDefault);
            if (actual < 0 || actual != expected) {
                std::fprintf(stderr, "occupancy mismatch: block=%d dynamic=%zu "
                             "expected=%d actual=%d\n", block_size,
                             dynamic_shared, expected, actual);
                return 1;
            }
            ++checked_cases;

            if (dynamic_shared == 0) {
                const int with_disable_override = occupancy(
                    function, block_size, dynamic_shared,
                    cudaOccupancyDisableCachingOverride);
                if (with_disable_override != expected) {
                    std::fprintf(stderr, "SM 8.6 caching-override flag mismatch "
                                 "for block=%d: expected=%d actual=%d\n",
                                 block_size, expected, with_disable_override);
                    return 1;
                }
                ++checked_cases;
            }
        }
    }

    const int expected_typed = occupancy(function, 128, 0,
                                         cudaOccupancyDefault);
    int c_entry_blocks = -1;
    if (!check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &c_entry_blocks, function, 128, 0),
               cudaSuccess, "unflagged Runtime C entry") ||
        c_entry_blocks != expected_typed) {
        std::fprintf(stderr, "unflagged C entry mismatch: expected=%d actual=%d\n",
                     expected_typed, c_entry_blocks);
        return 1;
    }
    int typed_entry_blocks = -1;
    if (!check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &typed_entry_blocks, &__device_stub__vector_add, 128, 0),
               cudaSuccess, "typed C++ Runtime wrapper") ||
        typed_entry_blocks != expected_typed) {
        std::fprintf(stderr, "typed C++ wrapper mismatch: expected=%d actual=%d\n",
                     expected_typed, typed_entry_blocks);
        return 1;
    }
    checked_cases += 2;

    int untouched = 0x13579;
    if (!check(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                   &untouched, function, 0, 0, cudaOccupancyDefault),
               cudaErrorInvalidValue, "zero block size") ||
        untouched != 0x13579 ||
        !check(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                   nullptr, function, 64, 0, cudaOccupancyDefault),
               cudaErrorInvalidValue, "null result") ||
        !check(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                   &untouched, function, 64, 0, 2),
               cudaErrorInvalidValue, "unknown flags") ||
        untouched != 0x13579 ||
        !check(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                   &untouched, static_cast<const void *>(nullptr), 64, 0,
                   cudaOccupancyDefault),
               cudaErrorInvalidValue, "null function"))
        return 1;

    const void *unregistered = reinterpret_cast<const void *>(uintptr_t(1));
    if (!check(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                   &untouched, unregistered, 64, 0, cudaOccupancyDefault),
               cudaErrorInvalidDeviceFunction, "unregistered function") ||
        untouched != 0x13579)
        return 1;

    const int oversized = occupancy(function, 64,
                                    std::numeric_limits<size_t>::max(),
                                    cudaOccupancyDefault);
    if (oversized != 0) {
        std::fprintf(stderr, "oversized dynamic shared memory should yield 0 blocks, got %d\n",
                     oversized);
        return 1;
    }
    ++checked_cases;

#ifdef NVK_OCCUPANCY_ORACLE
    std::printf("PASS occupancy CUDA 12.9 inline oracle: %u cases; "
                "SM86 SMs=%d regs=%d/%d shared=%zu/%zu/%zu warp=%d blocks=%d\n",
                checked_cases, device.multiProcessorCount,
                device.regsPerBlock, device.regsPerMultiprocessor,
                device.sharedMemPerBlock, device.sharedMemPerMultiprocessor,
                device.sharedMemPerBlockOptin, device.warpSize,
                device.maxBlocksPerMultiProcessor);
#else
    std::printf("PASS occupancy SM86 baseline: %u cases; "
                "register limits, dynamic shared memory and flags checked\n",
                checked_cases);
#endif
    return 0;
}
