#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

extern "C" __global__ void vector_add(const unsigned int *left,
                                      const unsigned int *right,
                                      unsigned int *output,
                                      unsigned int count)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = left[index] + right[index];
}

static bool check(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(error), static_cast<int>(error));
    return false;
}

int main()
{
    constexpr unsigned int count = 65;
    unsigned int left[count];
    unsigned int right[count];
    unsigned int output[count];
    void *device_left = nullptr;
    void *device_right = nullptr;
    void *device_output = nullptr;
    bool passed = false;
    unsigned long long checksum = 0;

    for (unsigned int index = 0; index < count; ++index) {
        left[index] = 0xffff0001u + index * 2654435761u;
        right[index] = (index ^ 0x87654321u) * 17u;
        output[index] = 0;
    }

    static_assert(sizeof(cudaFuncAttributes) == 144, "CUDA 12.9 function ABI");
    static_assert(offsetof(cudaFuncAttributes, reserved) == 76, "CUDA 12.9 field offset");
    cudaFuncAttributes attr = {};
    const void *fn = reinterpret_cast<const void *>(&vector_add);
    if (!check(cudaFuncGetAttributes(&attr, fn), "registered function attributes") ||
        attr.ptxVersion != 86 || attr.binaryVersion != 86 || attr.numRegs != 12 ||
        attr.constSizeBytes != 380 || attr.localSizeBytes || attr.sharedSizeBytes ||
        attr.maxThreadsPerBlock != 1024 || attr.maxDynamicSharedSizeBytes <= 0)
        return 1;
    int original_limit = attr.maxDynamicSharedSizeBytes;
    if (!check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 128),
               "set registered kernel dynamic shared limit") ||
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, -1) !=
            cudaErrorInvalidValue || cudaGetLastError() != cudaErrorInvalidValue ||
        !check(cudaFuncGetAttributes(&attr, fn), "updated kernel attributes") ||
        attr.maxDynamicSharedSizeBytes != 128 ||
        !check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, original_limit),
               "restore registered kernel dynamic shared limit") ||
        !check(cudaFuncGetAttributes(&attr, fn), "restored kernel attributes"))
        return 1;
    cudaFuncAttributes saved = attr;
    if (cudaFuncGetAttributes(&attr, &saved) != cudaErrorInvalidDeviceFunction ||
        std::memcmp(&attr, &saved, sizeof(attr)) != 0 ||
        cudaGetLastError() != cudaErrorInvalidDeviceFunction)
        return 1;
    std::printf("PASS registered vector_add attributes PTX=%d binary=%d registers=%d"
                " maxThreads=%d maxDynamicShared=%d\n",
                attr.ptxVersion, attr.binaryVersion, attr.numRegs, attr.maxThreadsPerBlock,
                attr.maxDynamicSharedSizeBytes);

    do {
        if (!check(cudaMalloc(&device_left, sizeof(left)), "cudaMalloc(left)"))
            break;
        if (!check(cudaMalloc(&device_right, sizeof(right)), "cudaMalloc(right)"))
            break;
        if (!check(cudaMalloc(&device_output, sizeof(output)), "cudaMalloc(output)"))
            break;
        if (!check(cudaMemcpy(device_left, left, sizeof(left), cudaMemcpyHostToDevice),
                   "cudaMemcpy(left)"))
            break;
        if (!check(cudaMemcpy(device_right, right, sizeof(right), cudaMemcpyHostToDevice),
                   "cudaMemcpy(right)"))
            break;

        vector_add<<<dim3((count + 63u) / 64u), dim3(64u)>>>(
            static_cast<const unsigned int *>(device_left),
            static_cast<const unsigned int *>(device_right),
            static_cast<unsigned int *>(device_output), count);
        if (!check(cudaGetLastError(), "vector_add launch"))
            break;
        if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"))
            break;
        if (!check(cudaMemcpy(output, device_output, sizeof(output), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(output)"))
            break;

        bool outputs_match = true;
        for (unsigned int index = 0; index < count; ++index) {
            const unsigned int expected = left[index] + right[index];
            if (output[index] != expected) {
                std::fprintf(stderr, "index=%u expected=%08x got=%08x\n",
                             index, expected, output[index]);
                outputs_match = false;
                break;
            }
            checksum += output[index];
        }
        if (!outputs_match)
            break;
        passed = true;
    } while (false);

    if (device_output)
        (void)cudaFree(device_output);
    if (device_right)
        (void)cudaFree(device_right);
    if (device_left)
        (void)cudaFree(device_left);

    if (!passed)
        return 1;
    std::printf("PASS Clang CUDA host launch n=%u checksum=%llu\n",
                count, checksum);
    return 0;
}
