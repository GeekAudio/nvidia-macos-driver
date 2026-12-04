#include "cuda_subset.h"
#include "include/cuda_runtime_api.h"

#include <assert.h>
#include <stdint.h>

static void check_driver(const char *symbol, int version,
                         uint64_t flags, void *expected,
                         CUdriverProcAddressQueryResult expected_status)
{
    void *function = (void *)(uintptr_t)1;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    assert(cuGetProcAddress_v2(symbol, &function, version, flags, &status) == CUDA_SUCCESS);
    assert(status == expected_status);
    assert(function == expected);
}

static void check_runtime(const char *symbol, unsigned int version,
                          unsigned long long flags, void *expected,
                          enum cudaDriverEntryPointQueryResult expected_status)
{
    void *function = (void *)(uintptr_t)1;
    enum cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    assert(cudaGetDriverEntryPointByVersion(symbol, &function, version,
                                            flags, &status) == cudaSuccess);
    assert(status == expected_status);
    assert(function == expected);
}

int main(void)
{
    check_driver("cuStreamBeginCaptureToGraph", 12029,
                 CU_GET_PROC_ADDRESS_DEFAULT, NULL,
                 CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_driver("cuStreamBeginCaptureToGraph", 12030,
                 CU_GET_PROC_ADDRESS_DEFAULT,
                 (void *)cuStreamBeginCaptureToGraph,
                 CU_GET_PROC_ADDRESS_SUCCESS);
    check_driver("cuStreamBeginCaptureToGraph", 12030,
                 CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                 (void *)cuStreamBeginCaptureToGraph_ptsz,
                 CU_GET_PROC_ADDRESS_SUCCESS);

    check_runtime("cuStreamBeginCaptureToGraph", 12029,
                  cudaEnableDefault, NULL,
                  cudaDriverEntryPointVersionNotSufficent);
    check_runtime("cuStreamBeginCaptureToGraph", 12030,
                  cudaEnableDefault,
                  (void *)cuStreamBeginCaptureToGraph,
                  cudaDriverEntryPointSuccess);
    check_runtime("cuStreamBeginCaptureToGraph", 12030,
                  cudaEnablePerThreadDefaultStream,
                  (void *)cuStreamBeginCaptureToGraph_ptsz,
                  cudaDriverEntryPointSuccess);

    check_driver("cuStreamUpdateCaptureDependencies", 11029,
                 CU_GET_PROC_ADDRESS_DEFAULT, NULL,
                 CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_driver("cuStreamUpdateCaptureDependencies", 11030,
                 CU_GET_PROC_ADDRESS_DEFAULT,
                 (void *)cuStreamUpdateCaptureDependencies,
                 CU_GET_PROC_ADDRESS_SUCCESS);
    check_driver("cuStreamUpdateCaptureDependencies", 11030,
                 CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                 (void *)cuStreamUpdateCaptureDependencies_ptsz,
                 CU_GET_PROC_ADDRESS_SUCCESS);
    check_driver("cuStreamUpdateCaptureDependencies", 12029,
                 CU_GET_PROC_ADDRESS_DEFAULT,
                 (void *)cuStreamUpdateCaptureDependencies,
                 CU_GET_PROC_ADDRESS_SUCCESS);
    check_driver("cuStreamUpdateCaptureDependencies_v2", 12029,
                 CU_GET_PROC_ADDRESS_DEFAULT, NULL,
                 CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_driver("cuStreamUpdateCaptureDependencies_v2", 12030,
                 CU_GET_PROC_ADDRESS_DEFAULT,
                 (void *)cuStreamUpdateCaptureDependencies_v2,
                 CU_GET_PROC_ADDRESS_SUCCESS);
    check_driver("cuStreamUpdateCaptureDependencies_v2", 12030,
                 CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                 (void *)cuStreamUpdateCaptureDependencies_v2_ptsz,
                 CU_GET_PROC_ADDRESS_SUCCESS);

    check_runtime("cuStreamUpdateCaptureDependencies", 11029,
                  cudaEnableDefault, NULL,
                  cudaDriverEntryPointVersionNotSufficent);
    check_runtime("cuStreamUpdateCaptureDependencies", 11030,
                  cudaEnableDefault,
                  (void *)cuStreamUpdateCaptureDependencies,
                  cudaDriverEntryPointSuccess);
    check_runtime("cuStreamUpdateCaptureDependencies", 11030,
                  cudaEnablePerThreadDefaultStream,
                  (void *)cuStreamUpdateCaptureDependencies_ptsz,
                  cudaDriverEntryPointSuccess);
    check_runtime("cuStreamUpdateCaptureDependencies_v2", 12029,
                  cudaEnableDefault, NULL,
                  cudaDriverEntryPointVersionNotSufficent);
    check_runtime("cuStreamUpdateCaptureDependencies_v2", 12030,
                  cudaEnableDefault,
                  (void *)cuStreamUpdateCaptureDependencies_v2,
                  cudaDriverEntryPointSuccess);
    check_runtime("cuStreamUpdateCaptureDependencies_v2", 12030,
                  cudaEnablePerThreadDefaultStream,
                  (void *)cuStreamUpdateCaptureDependencies_v2_ptsz,
                  cudaDriverEntryPointSuccess);
    return 0;
}
