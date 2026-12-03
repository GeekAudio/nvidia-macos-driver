#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdio.h>

static int check_runtime(cudaError_t result,
                         cudaError_t expected,
                         const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s returned Runtime status %d, expected %d\n",
            operation, (int)result, (int)expected);
    return 0;
}

static int check_driver(CUresult result,
                        CUresult expected,
                        const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s returned Driver status %d, expected %d\n",
            operation, result, expected);
    return 0;
}

static int check_flags(unsigned int actual,
                       unsigned int expected,
                       const char *operation)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s returned flags 0x%x, expected 0x%x\n",
            operation, actual, expected);
    return 0;
}

int main(void)
{
    unsigned int flags = 0;
    if (!check_runtime(cudaSetDeviceFlags(0x03), cudaErrorInvalidValue,
                       "reject combined scheduling flags"))
        return 1;
    CUcontext current_context = NULL;
    if (!check_runtime(cudaInitDevice(1, 0, 0), cudaErrorInvalidDevice,
                       "reject invalid device initialization") ||
        !check_runtime(cudaInitDevice(0, 0, 0x02), cudaErrorInvalidValue,
                       "reject unknown initialization flag") ||
        !check_runtime(cudaInitDevice(0, 0x03, cudaInitDeviceFlagsAreValid),
                       cudaErrorInvalidValue, "reject invalid initialization scheduling flags"))
        return 1;
    if (!check_driver(cuCtxGetCurrent(&current_context),
                      CUDA_ERROR_NOT_INITIALIZED,
                      "invalid initialization does not start the Driver"))
        return 1;

    if (!check_driver(cuInit(0), CUDA_SUCCESS, "cuInit"))
        return 1;
    CUdevice device = -1;
    if (!check_driver(cuDeviceGet(&device, 0), CUDA_SUCCESS, "cuDeviceGet"))
        return 1;

    unsigned int primary_flags = ~0u;
    int active = -1;
    if (!check_driver(cuDevicePrimaryCtxGetState(device, &primary_flags, &active),
                      CUDA_SUCCESS, "initial primary state") ||
        !check_flags(primary_flags, 0, "initial primary flags") || active != 0) {
        fprintf(stderr, "new primary context should be inactive\n");
        return 1;
    }

    if (!check_driver(cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_YIELD),
                      CUDA_SUCCESS, "set inactive primary flags") ||
        !check_driver(cuDevicePrimaryCtxGetState(device, &primary_flags, &active),
                      CUDA_SUCCESS, "read configured primary state") ||
        !check_flags(primary_flags, CU_CTX_SCHED_YIELD,
                     "configured primary flags") || active != 0) {
        fprintf(stderr, "primary flags must be configurable before Runtime initialization\n");
        return 1;
    }

    if (!check_runtime(cudaInitDevice(device, 0x03, 0), cudaSuccess,
                       "initialize primary context without applying ignored flags") ||
        !check_driver(cuCtxGetCurrent(&current_context), CUDA_SUCCESS,
                      "read current context after initialization") ||
        current_context != NULL ||
        !check_driver(cuDevicePrimaryCtxGetState(device, &primary_flags, &active),
                      CUDA_SUCCESS, "primary state after initialization") ||
        active != 1 ||
        !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                       "Runtime initializes primary flags") ||
        !check_flags(flags, CU_CTX_SCHED_YIELD | cudaDeviceMapHost,
                     "runtime primary flags") ||
        !check_driver(cuDevicePrimaryCtxGetState(device, &primary_flags, &active),
                      CUDA_SUCCESS, "active primary state") ||
        !check_flags(primary_flags, flags, "active primary flags") || active != 1) {
        fprintf(stderr, "Runtime primary context did not preserve configured flags\n");
        return 1;
    }

    if (!check_driver(cuDevicePrimaryCtxSetFlags(device,
                                                CU_CTX_SCHED_BLOCKING_SYNC),
                      CUDA_SUCCESS, "overwrite active primary flags") ||
        !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                       "read overwritten primary flags") ||
        !check_flags(flags, CU_CTX_SCHED_BLOCKING_SYNC,
                     "overwritten primary flags"))
        return 1;

    unsigned int requested = cudaDeviceScheduleSpin |
                             cudaDeviceLmemResizeToMax |
                             cudaDeviceSyncMemops;
    unsigned int expected = requested | cudaDeviceMapHost;
    if (!check_runtime(cudaSetDeviceFlags(requested), cudaSuccess,
                       "set runtime flags on active device") ||
        !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                       "read runtime flags") ||
        !check_flags(flags, expected, "runtime flags with implicit map-host"))
        return 1;

    const unsigned int invalid_flags[] = {
        cudaDeviceScheduleMask,
        cudaDeviceMapHost,
        0x20u,
        0x40u,
        0x100u,
    };
    for (size_t index = 0;
         index < sizeof(invalid_flags) / sizeof(invalid_flags[0]); ++index) {
        if (!check_runtime(cudaSetDeviceFlags(invalid_flags[index]),
                           cudaErrorInvalidValue,
                           "reject unsupported Runtime flags") ||
            !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                           "read flags after invalid request") ||
            !check_flags(flags, expected,
                         "flags after invalid request"))
            return 1;
    }

    CUcontext primary_context = NULL;
    CUcontext explicit_context = NULL;
    if (!check_driver(cuCtxGetCurrent(&primary_context), CUDA_SUCCESS,
                      "save primary context handle") || !primary_context ||
        !check_driver(cuCtxCreate_v2(&explicit_context, CU_CTX_SCHED_YIELD,
                                    device),
                      CUDA_SUCCESS, "create explicit context") ||
        !check_driver(cuCtxGetFlags(&primary_flags), CUDA_SUCCESS,
                      "get explicit context flags") ||
        !check_flags(primary_flags, CU_CTX_SCHED_YIELD,
                     "explicit context flags") ||
        !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                       "Runtime reads driver context flags") ||
        !check_flags(flags, CU_CTX_SCHED_YIELD,
                     "Runtime reports driver context flags"))
        return 1;

    if (!check_driver(cuCtxSetFlags(CU_CTX_SCHED_BLOCKING_SYNC | CU_CTX_MAP_HOST),
                      CUDA_SUCCESS, "set explicit context flags") ||
        !check_driver(cuCtxGetFlags(&primary_flags), CUDA_SUCCESS,
                      "read explicit context flags") ||
        !check_flags(primary_flags,
                     CU_CTX_SCHED_BLOCKING_SYNC | CU_CTX_MAP_HOST,
                     "updated explicit context flags"))
        return 1;

    if (!check_runtime(cudaInitDevice(device, cudaDeviceScheduleYield,
                                      cudaInitDeviceFlagsAreValid),
                       cudaSuccess, "set flags on the requested primary context") ||
        !check_driver(cuCtxGetCurrent(&current_context), CUDA_SUCCESS,
                      "read context after primary initialization") ||
        current_context != explicit_context ||
        !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                       "read unchanged explicit context flags") ||
        !check_flags(flags, CU_CTX_SCHED_BLOCKING_SYNC | CU_CTX_MAP_HOST,
                     "explicit context flags after primary initialization") ||
        !check_runtime(cudaSetDevice(device), cudaSuccess,
                       "replace explicit context with primary context") ||
        !check_driver(cuCtxGetCurrent(&current_context), CUDA_SUCCESS,
                      "read context after cudaSetDevice") ||
        current_context != primary_context ||
        !check_runtime(cudaGetDeviceFlags(&flags), cudaSuccess,
                       "read primary flags after cudaSetDevice") ||
        !check_flags(flags, cudaDeviceScheduleYield | cudaDeviceMapHost,
                     "rebound primary context flags") ||
        !check_driver(cuCtxDestroy_v2(explicit_context), CUDA_SUCCESS,
                      "destroy explicit context"))
        return 1;

    unsigned char host_bytes[17] = {0};
    void *device_bytes = NULL;
    if (!check_runtime(cudaMalloc(&device_bytes, sizeof(host_bytes)), cudaSuccess,
                       "allocate from the selected primary context") ||
        !check_runtime(cudaMemset(device_bytes, 0x6d, sizeof(host_bytes)), cudaSuccess,
                       "fill memory in the selected primary context") ||
        !check_runtime(cudaMemcpy(host_bytes, device_bytes, sizeof(host_bytes),
                                  cudaMemcpyDeviceToHost),
                       cudaSuccess, "read memory from the selected primary context") ||
        !check_runtime(cudaFree(device_bytes), cudaSuccess, "release device allocation"))
        return 1;
    for (size_t index = 0; index < sizeof(host_bytes); ++index) {
        if (host_bytes[index] != 0x6d) {
            fprintf(stderr, "selected primary context readback mismatch at %zu\n", index);
            return 1;
        }
    }

    puts("PASS CUDA Runtime primary initialization and selection on GPU");
    puts("PASS Runtime and Driver device flag state");
    return 0;
}
