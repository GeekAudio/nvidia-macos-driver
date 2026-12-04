#include <cuda_runtime.h>

#include "cubin_elf.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr uint32_t wrapper_magic = 0x466243b1u;
constexpr uint32_t fatbin_magic = 0xba55ed50u;
constexpr unsigned int threads_per_block = 64;
constexpr uint32_t sentinel = 0xa5a5a5a5u;

void append_u16(std::vector<uint8_t> &bytes, uint16_t value)
{
    bytes.push_back(static_cast<uint8_t>(value));
    bytes.push_back(static_cast<uint8_t>(value >> 8));
}

void append_u32(std::vector<uint8_t> &bytes, uint32_t value)
{
    for (unsigned shift = 0; shift < 32; shift += 8)
        bytes.push_back(static_cast<uint8_t>(value >> shift));
}

void append_u64(std::vector<uint8_t> &bytes, uint64_t value)
{
    for (unsigned shift = 0; shift < 64; shift += 8)
        bytes.push_back(static_cast<uint8_t>(value >> shift));
}

bool check(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return true;

    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(error), static_cast<int>(error));
    return false;
}

void host_kernel_stub()
{
}

std::vector<uint8_t> make_fatbin(const std::vector<uint8_t> &cubin, unsigned target_sm)
{
    constexpr uint32_t object_header_size = 64;
    std::vector<uint8_t> object;
    std::vector<uint8_t> fatbin;

    append_u16(object, 2);                 // ELF cubin
    append_u16(object, 0);
    append_u32(object, object_header_size);
    append_u64(object, cubin.size());
    append_u32(object, 0);                 // uncompressed object
    append_u32(object, 0);
    append_u32(object, 0);
    append_u32(object, target_sm);
    object.resize(object_header_size, 0);
    object.insert(object.end(), cubin.begin(), cubin.end());

    append_u32(fatbin, fatbin_magic);
    append_u16(fatbin, 1);
    append_u16(fatbin, 16);
    append_u64(fatbin, object.size());
    fatbin.insert(fatbin.end(), object.begin(), object.end());
    return fatbin;
}

bool read_cubin(const char *path, std::vector<uint8_t> &bytes)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return false;
    bytes.assign(std::istreambuf_iterator<char>(input),
                 std::istreambuf_iterator<char>());
    return !input.bad() && !bytes.empty();
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s vector_add.cubin\n", argv[0]);
        return EXIT_FAILURE;
    }

    constexpr size_t capacity = 4099;
    constexpr std::array<unsigned int, 4> counts = {1, 64, 65, capacity};
    std::vector<uint8_t> cubin;
    if (!read_cubin(argv[1], cubin)) {
        std::fprintf(stderr, "could not read nonempty cubin %s\n", argv[1]);
        return EXIT_FAILURE;
    }

    unsigned target_sm = nvk_cubin_elf_physical_sm(cubin.data(), cubin.size());
    if (!nvk_cuda_supports_native_sm(target_sm)) {
        std::fprintf(stderr, "unsupported vector_add cubin target\n");
        return EXIT_FAILURE;
    }
    std::vector<uint8_t> fatbin = make_fatbin(cubin, target_sm);
    struct Wrapper {
        uint32_t magic;
        uint32_t version;
        const void *data;
        const void *filename_or_fatbins;
    } wrapper = {wrapper_magic, 1, fatbin.data(), nullptr};

    void **handle = __cudaRegisterFatBinary(&wrapper);
    if (!handle) {
        std::fprintf(stderr, "fatbin registration failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return EXIT_FAILURE;
    }

    const auto host_function = reinterpret_cast<const char *>(&host_kernel_stub);
    __cudaRegisterFunction(handle, host_function,
                           const_cast<char *>("vector_add"), "vector_add", -1,
                           nullptr, nullptr, nullptr, nullptr, nullptr);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "kernel registration failed: %s\n",
                     cudaGetErrorString(error));
        __cudaUnregisterFatBinary(handle);
        return EXIT_FAILURE;
    }

    std::array<uint32_t, capacity> a{};
    std::array<uint32_t, capacity> b{};
    std::array<uint32_t, capacity> result{};
    void *device_a = nullptr;
    void *device_b = nullptr;
    void *device_result = nullptr;
    int exit_status = EXIT_FAILURE;

    if (!check(cudaMalloc(&device_a, sizeof(a)), "cudaMalloc(a)"))
        goto cleanup;
    if (!check(cudaMalloc(&device_b, sizeof(b)), "cudaMalloc(b)"))
        goto cleanup;
    if (!check(cudaMalloc(&device_result, sizeof(result)), "cudaMalloc(result)"))
        goto cleanup;

    for (size_t run = 0; run < counts.size(); ++run) {
        const unsigned int count = counts[run];
        for (unsigned int index = 0; index < count; ++index) {
            a[index] = 0xffff0001u + index * 2654435761u + static_cast<uint32_t>(run);
            b[index] = (index ^ (0x87654321u + static_cast<uint32_t>(run) * 97u)) * 17u;
        }
        result.fill(sentinel);

        if (!check(cudaMemcpy(device_a, a.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "cudaMemcpy(a)"))
            goto cleanup;
        if (!check(cudaMemcpy(device_b, b.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "cudaMemcpy(b)"))
            goto cleanup;
        if (!check(cudaMemcpy(device_result, result.data(), sizeof(result), cudaMemcpyHostToDevice),
                   "cudaMemcpy(result init)"))
            goto cleanup;

        unsigned int n = count;
        void *arguments[] = {&device_a, &device_b, &device_result, &n};
        dim3 grid((count + threads_per_block - 1) / threads_per_block, 1, 1);
        dim3 block(threads_per_block, 1, 1);
        if (!check(cudaLaunchKernel(reinterpret_cast<const void *>(&host_kernel_stub),
                                    grid, block, arguments, 0, nullptr),
                   "cudaLaunchKernel"))
            goto cleanup;
        if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"))
            goto cleanup;
        if (!check(cudaMemcpy(result.data(), device_result, sizeof(result), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(result)"))
            goto cleanup;

        for (size_t index = 0; index < result.size(); ++index) {
            uint32_t expected = sentinel;
            if (index < count)
                expected = a[index] + b[index];
            if (result[index] != expected) {
                std::fprintf(stderr,
                             "n=%u index=%zu expected=%08x got=%08x\n",
                             count, index, expected, result[index]);
                goto cleanup;
            }
        }
        std::printf("PASS Runtime API vector_add n=%u\n", count);
    }

    exit_status = EXIT_SUCCESS;

cleanup:
    if (device_result && !check(cudaFree(device_result), "cudaFree(result)"))
        exit_status = EXIT_FAILURE;
    if (device_b && !check(cudaFree(device_b), "cudaFree(b)"))
        exit_status = EXIT_FAILURE;
    if (device_a && !check(cudaFree(device_a), "cudaFree(a)"))
        exit_status = EXIT_FAILURE;
    __cudaUnregisterFatBinary(handle);
    return exit_status;
}
