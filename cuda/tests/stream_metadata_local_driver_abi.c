#include <cuda.h>

void nvk_stream_metadata_local_driver_abi(void)
{
    CUresult (*get_id)(CUstream, unsigned long long *) = cuStreamGetId;
    CUresult (*get_id_ptsz)(CUstream, unsigned long long *) = cuStreamGetId_ptsz;
    CUresult (*get_device)(CUstream, CUdevice *) = cuStreamGetDevice;
    CUresult (*get_device_ptsz)(CUstream, CUdevice *) = cuStreamGetDevice_ptsz;
    (void)get_id;
    (void)get_id_ptsz;
    (void)get_device;
    (void)get_device_ptsz;
}
