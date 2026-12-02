#include "../include/cuda_runtime_api.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int
check(cudaError_t actual, cudaError_t expected, const char *label)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s: expected %d, got %d (%s)\n", label,
            (int)expected, (int)actual, cudaGetErrorString(actual));
    return 0;
}

int
main(void)
{
    if (strcmp(cudaGetErrorName(cudaErrorPeerAccessAlreadyEnabled),
               "cudaErrorPeerAccessAlreadyEnabled") != 0 ||
        strcmp(cudaGetErrorName(cudaErrorPeerAccessNotEnabled),
               "cudaErrorPeerAccessNotEnabled") != 0) {
        fprintf(stderr, "peer access error names do not match the CUDA Runtime ABI\n");
        return EXIT_FAILURE;
    }

    int count = 0;
    if (!check(cudaGetDeviceCount(&count), cudaSuccess, "device count") ||
        count != 1) {
        if (count != 1)
            fprintf(stderr, "expected the single-device fixture, got %d\n", count);
        return EXIT_FAILURE;
    }

    int managed_memory = -1;
    int cooperative_launch = -1;
    if (!check(cudaDeviceGetAttribute(&managed_memory, cudaDevAttrManagedMemory, 0),
               cudaSuccess, "managed-memory device attribute") ||
        !check(cudaDeviceGetAttribute(&cooperative_launch,
                                      cudaDevAttrCooperativeLaunch, 0),
               cudaSuccess, "cooperative-launch device attribute") ||
        managed_memory != 0 || cooperative_launch != 0) {
        fprintf(stderr, "this fixture must advertise managedMemory=0 and cooperativeLaunch=0\n");
        return EXIT_FAILURE;
    }

    int can_access_peer = -1;
    if (!check(cudaDeviceCanAccessPeer(&can_access_peer, 0, 0), cudaSuccess,
               "self peer query") || can_access_peer != 0) {
        fprintf(stderr, "self peer query must report no distinct peer mapping\n");
        return EXIT_FAILURE;
    }
    can_access_peer = 7;
    if (!check(cudaDeviceCanAccessPeer(NULL, 0, 0), cudaErrorInvalidValue,
               "null peer output") ||
        !check(cudaDeviceCanAccessPeer(&can_access_peer, -1, 0),
               cudaErrorInvalidDevice, "negative peer ordinal") || can_access_peer != 7 ||
        !check(cudaDeviceCanAccessPeer(&can_access_peer, 0, 1),
               cudaErrorInvalidDevice, "out-of-range peer ordinal") ||
        !check(cudaDeviceEnablePeerAccess(0, 1), cudaErrorInvalidValue,
               "nonzero peer flags") ||
        !check(cudaDeviceEnablePeerAccess(-1, 0), cudaErrorInvalidDevice,
               "invalid peer enable") ||
        !check(cudaDeviceEnablePeerAccess(0, 0), cudaErrorInvalidDevice,
               "self peer enable"))
        return EXIT_FAILURE;

    void *managed = (void *)(uintptr_t)0x1234;
    if (!check(cudaMallocManaged(NULL, 4, 1), cudaErrorInvalidValue,
               "null managed output") ||
        !check(cudaMallocManaged(&managed, 0, 1), cudaErrorInvalidValue,
               "zero managed allocation") ||
        !check(cudaMallocManaged(&managed, 4, 0), cudaErrorInvalidValue,
               "invalid managed flags") ||
        !check(cudaMallocManaged(&managed, 4, cudaMemAttachSingle),
               cudaErrorInvalidValue, "single-stream managed flag") ||
        !check(cudaMallocManaged(&managed, 4, 3), cudaErrorInvalidValue,
               "combined managed flags") ||
        !check(cudaMallocManaged(&managed, 4, 1), cudaErrorNotSupported,
               "managed memory unavailable") || managed != (void *)(uintptr_t)0x1234) {
        fprintf(stderr, "failed managed-memory requests must not return or overwrite an allocation\n");
        return EXIT_FAILURE;
    }

    if (!check(cudaLaunchCooperativeKernel(NULL, (dim3){1, 1, 1},
                                           (dim3){1, 1, 1}, NULL, 0, NULL),
               cudaErrorInvalidDeviceFunction, "null cooperative function") ||
        !check(cudaLaunchCooperativeKernel((const void *)(uintptr_t)1,
                                           (dim3){0, 1, 1},
                                           (dim3){1, 1, 1}, NULL, 0, NULL),
               cudaErrorInvalidConfiguration,
               "zero cooperative grid dimension") ||
        !check(cudaLaunchCooperativeKernel((const void *)(uintptr_t)1,
                                           (dim3){1, 1, 1},
                                           (dim3){1, 1, 1}, NULL, 0, NULL),
               cudaErrorNotSupported,
               "cooperative launch unavailable") ||
        !check(cudaLaunchCooperativeKernel((const void *)(uintptr_t)1,
                                           (dim3){1, 1, 1},
                                           (dim3){1, 1, 1}, NULL, 0,
                                           (cudaStream_t)(uintptr_t)0x1234),
               cudaErrorInvalidResourceHandle,
               "invalid cooperative stream") ||
        !check(cudaLaunchCooperativeKernel((const void *)(uintptr_t)1,
                                           (dim3){1, 1, 1},
                                           (dim3){1, 1, 1}, NULL,
                                           (size_t)UINT32_MAX + 1, NULL),
               cudaErrorInvalidValue, "oversized cooperative shared memory"))
        return EXIT_FAILURE;

    puts("PASS peer-query/error semantics, unsupported managed memory, and cooperative-launch rejection");
    return EXIT_SUCCESS;
}
