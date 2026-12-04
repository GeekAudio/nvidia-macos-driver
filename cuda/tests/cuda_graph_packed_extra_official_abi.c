#include <cuda.h>

_Static_assert(CU_LAUNCH_PARAM_END_AS_INT == 0x00,
               "CUDA 12.9 packed-parameter terminator ABI");
_Static_assert(CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT == 0x01,
               "CUDA 12.9 packed-parameter pointer tag ABI");
_Static_assert(CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT == 0x02,
               "CUDA 12.9 packed-parameter size tag ABI");

int main(void)
{
    return 0;
}
