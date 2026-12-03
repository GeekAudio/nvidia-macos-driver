#include <cuda_runtime.h>

__global__ void vector_add(const float *a, const float *b, float *c, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        c[index] = a[index] + b[index];
}

extern "C" cudaError_t launch_vector_add(
    const float *a, const float *b, float *c, int count)
{
    const int blocks = (count + 255) / 256;
    vector_add<<<blocks, 256>>>(a, b, c, count);
    return cudaGetLastError();
}
