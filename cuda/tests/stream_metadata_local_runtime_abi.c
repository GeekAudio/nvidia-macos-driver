#include <cuda_runtime_api.h>

void nvk_stream_metadata_local_runtime_abi(void)
{
    cudaError_t (CUDARTAPI *get_id)(cudaStream_t, unsigned long long *) =
        cudaStreamGetId;
    cudaError_t (CUDARTAPI *get_id_ptsz)(cudaStream_t, unsigned long long *) =
        cudaStreamGetId_ptsz;
    cudaError_t (CUDARTAPI *get_device)(cudaStream_t, int *) =
        cudaStreamGetDevice;
    cudaError_t (CUDARTAPI *get_device_ptsz)(cudaStream_t, int *) =
        cudaStreamGetDevice_ptsz;
    (void)get_id;
    (void)get_id_ptsz;
    (void)get_device;
    (void)get_device_ptsz;
}
