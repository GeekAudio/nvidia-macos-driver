#include <cuda_runtime_api.h>
#ifdef NVK_TEST_CUDNN
#include <cudnn.h>
#endif

#include <cstdio>

extern "C" cudaError_t launch_vector_add(
    const float *a, const float *b, float *c, int count);

int main()
{
#ifdef NVK_TEST_CUDNN
    cudnnHandle_t cudnn = nullptr;
    if (cudnnGetVersion() != CUDNN_VERSION || cudnnCreate(&cudnn) != CUDNN_STATUS_SUCCESS) {
        std::fprintf(stderr, "PyTorch's cuDNN target did not open the expected ABI\n");
        return 1;
    }
    if (cudnnDestroy(cudnn) != CUDNN_STATUS_SUCCESS)
        return 1;
    std::printf("PASS: PyTorch's cuDNN target loaded version %zu\n", cudnnGetVersion());
#endif
    constexpr int count = 513;
    float input_a[count];
    float input_b[count];
    float output[count];
    float *device_a = nullptr;
    float *device_b = nullptr;
    float *device_output = nullptr;
    int result = 1;

    for (int i = 0; i < count; ++i) {
        input_a[i] = static_cast<float>(i) * 0.25f - 64.0f;
        input_b[i] = static_cast<float>(i % 7) * 0.5f - 1.5f;
    }

    auto check = [](cudaError_t status, const char *operation) {
        if (status == cudaSuccess)
            return true;
        std::fprintf(stderr, "%s failed: %s\n", operation,
                     cudaGetErrorString(status));
        return false;
    };

    if (!check(cudaMalloc(reinterpret_cast<void **>(&device_a),
                         sizeof(input_a)),
               "cudaMalloc(a)"))
        goto cleanup;
    if (!check(cudaMalloc(reinterpret_cast<void **>(&device_b),
                         sizeof(input_b)),
               "cudaMalloc(b)"))
        goto cleanup;
    if (!check(cudaMalloc(reinterpret_cast<void **>(&device_output),
                         sizeof(output)),
               "cudaMalloc(output)"))
        goto cleanup;
    if (!check(cudaMemcpy(device_a, input_a, sizeof(input_a),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy(a)"))
        goto cleanup;
    if (!check(cudaMemcpy(device_b, input_b, sizeof(input_b),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy(b)"))
        goto cleanup;
    if (!check(launch_vector_add(device_a, device_b, device_output, count),
               "launch_vector_add"))
        goto cleanup;
    if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"))
        goto cleanup;
    if (!check(cudaMemcpy(output, device_output, sizeof(output),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(output)"))
        goto cleanup;

    for (int i = 0; i < count; ++i) {
        const float expected = input_a[i] + input_b[i];
        if (output[i] != expected) {
            std::fprintf(stderr,
                         "mismatch at %d: got %.9g, expected %.9g\n",
                         i, output[i], expected);
            goto cleanup;
        }
    }

    std::printf("PASS: vector addition matched for %d elements\n", count);
    result = 0;

cleanup:
    if (device_output)
        cudaFree(device_output);
    if (device_b)
        cudaFree(device_b);
    if (device_a)
        cudaFree(device_a);
    return result;
}
