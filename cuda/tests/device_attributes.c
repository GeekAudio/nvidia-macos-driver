#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdio.h>

static int
check_driver(CUresult result, CUresult expected, const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s: expected Driver status %d, got %d\n",
            operation, expected, result);
    return 0;
}

static int
check_runtime(cudaError_t result, cudaError_t expected, const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s: expected Runtime status %d, got %d\n",
            operation, expected, result);
    return 0;
}

int
main(void)
{
    int device_count = 0;
    int sm_count = 0;
    int cooperative_launch = -1;
    int vmm_supported = -1;
    int runtime_cooperative_launch = -1;
    CUresult sm_status;
    struct cudaDeviceProp properties;

    if (!check_driver(cuInit(0), CUDA_SUCCESS, "cuInit") ||
        !check_driver(cuDeviceGetCount(&device_count), CUDA_SUCCESS,
                      "cuDeviceGetCount") ||
        device_count != 1) {
        if (device_count != 1)
            fprintf(stderr, "expected one NVIDIA device, got %d\n",
                    device_count);
        return 1;
    }

    sm_status = cuDeviceGetAttribute(
        &sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0);
    if (sm_status != CUDA_SUCCESS && sm_status != CUDA_ERROR_NOT_SUPPORTED) {
        fprintf(stderr, "SM count query returned unexpected status %d\n",
                sm_status);
        return 1;
    }
    if (sm_status == CUDA_SUCCESS && sm_count <= 0) {
        fprintf(stderr, "supported SM count must be positive, got %d\n",
                sm_count);
        return 1;
    }

    if (!check_driver(cuDeviceGetAttribute(
                         &cooperative_launch,
                         CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, 0),
                     CUDA_SUCCESS, "cooperative launch attribute") ||
        !check_driver(cuDeviceGetAttribute(
                         &vmm_supported,
                         CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                         0),
                     CUDA_SUCCESS, "VMM attribute") ||
        cooperative_launch != 0 || (vmm_supported != 0 && vmm_supported != 1)) {
        fprintf(stderr, "unexpected CUDA cooperative-launch or VMM capability\n");
        return 1;
    }

    if (!check_runtime(cudaDeviceGetAttribute(
                          &runtime_cooperative_launch,
                          cudaDevAttrCooperativeLaunch, 0),
                      cudaSuccess, "Runtime cooperative launch attribute") ||
        runtime_cooperative_launch != 0 ||
        !check_runtime(cudaGetDeviceProperties_v2(&properties, 0),
                       cudaSuccess, "cudaGetDeviceProperties_v2"))
        return 1;

    int expected_sm_count = sm_status == CUDA_SUCCESS ? sm_count : 0;
    if (properties.multiProcessorCount != expected_sm_count ||
        properties.cooperativeLaunch != 0) {
        fprintf(stderr,
                "runtime properties mismatch: SMs=%d (expected %d), cooperative=%d\n",
                properties.multiProcessorCount, expected_sm_count,
                properties.cooperativeLaunch);
        return 1;
    }

    if (properties.major == 8 && (properties.minor == 6 || properties.minor == 9)) {
        int driver_limit = -1;
        int runtime_limit = -1;
        if (!check_driver(cuDeviceGetAttribute(
                              &driver_limit, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 0),
                          CUDA_SUCCESS, "Driver opt-in shared memory") ||
            !check_runtime(cudaDeviceGetAttribute(
                               &runtime_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0),
                           cudaSuccess, "Runtime opt-in shared memory"))
            return 1;
        if (driver_limit <= 0 || (size_t)driver_limit < properties.sharedMemPerBlock ||
            driver_limit > 99 * 1024 || runtime_limit != driver_limit ||
            properties.sharedMemPerBlockOptin != (size_t)driver_limit) {
            fprintf(stderr, "opt-in shared-memory mismatch: Driver=%d Runtime=%d property=%zu default=%zu\n",
                    driver_limit, runtime_limit, properties.sharedMemPerBlockOptin,
                    properties.sharedMemPerBlock);
            return 1;
        }
        printf("PASS sm_%d%d shared memory: default=%zu bytes, opt-in=%d bytes\n",
               properties.major, properties.minor, properties.sharedMemPerBlock, driver_limit);
    }

    printf("device attributes passed: SMs=%d cooperative=0 VMM=%d\n",
           properties.multiProcessorCount, vmm_supported);
    return 0;
}
