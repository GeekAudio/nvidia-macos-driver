#include "runtime_internal.h"

#include <stdio.h>
#include <string.h>

/* The mapping-only host fixture links runtime_api.c with dead stripping, so
 * unrelated Runtime entry points do not initialize or access a GPU. */
CUresult
cuGetErrorString(CUresult error, const char **description)
{
    (void)error;
    if (description)
        *description = "stub";
    return CUDA_SUCCESS;
}

int
main(void)
{
    if (nvkCudaRuntimeFromDriver(CUDA_ERROR_CONTEXT_IS_DESTROYED) !=
        cudaErrorContextIsDestroyed) {
        fprintf(stderr, "Driver error 709 did not map to Runtime error 709\n");
        return 1;
    }
    if (strcmp(cudaGetErrorName(cudaErrorContextIsDestroyed),
               "cudaErrorContextIsDestroyed") != 0 ||
        strstr(cudaGetErrorString(cudaErrorContextIsDestroyed), "destroyed") ==
            NULL) {
        fprintf(stderr, "Runtime error 709 name or description is incorrect\n");
        return 1;
    }
    puts("host Runtime error mapping passed: Driver 709 -> Runtime 709");
    return 0;
}
