#include <cuda.h>
#include <cuda_profiler_api.h>

#include <stdio.h>

#define CHECK(call, expected) do { \
    const int result = (int)(call); \
    if (result != (int)(expected)) { \
        fprintf(stderr, "%s: got %d, expected %d\n", #call, result, (int)(expected)); \
        return 1; \
    } \
} while (0)

int main(void)
{
    CHECK(cuInit(0), CUDA_SUCCESS);
    CHECK(cuProfilerStart(), CUDA_ERROR_INVALID_CONTEXT);
    CHECK(cuProfilerStop(), CUDA_ERROR_INVALID_CONTEXT);

    void *entry = NULL;
    CUdriverProcAddressQueryResult query = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress("cuProfilerStart", &entry, 4000, 0, &query), CUDA_SUCCESS);
    if (!entry || query != CU_GET_PROC_ADDRESS_SUCCESS)
        return 1;
    CHECK(cudaProfilerStart(), cudaSuccess);
    CHECK(cudaProfilerStart(), cudaSuccess);
    CHECK(((CUresult (*)(void))entry)(), CUDA_SUCCESS);
    CHECK(cudaProfilerStop(), cudaSuccess);
    CHECK(cudaProfilerStop(), cudaSuccess);
    CHECK(cuProfilerStop(), CUDA_SUCCESS);
    puts("PASS CUDA profiler control ABI and no-tool context lifecycle");
    return 0;
}
