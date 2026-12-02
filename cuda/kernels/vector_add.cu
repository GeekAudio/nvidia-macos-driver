// CUDA C reference for the fixed CUDA Driver API kernel ABI.
// Launch as a one-dimensional grid with 64 threads per block.
extern "C" __global__ void vector_add(
    const unsigned *a,
    const unsigned *b,
    unsigned *out,
    unsigned n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = a[i] + b[i];
  }
}
