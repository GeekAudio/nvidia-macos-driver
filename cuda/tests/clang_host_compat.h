#ifndef NVK_TEST_CLANG_HOST_COMPAT_H
#define NVK_TEST_CLANG_HOST_COMPAT_H

/* Apple Clang ships the CUDA parser but this machine has no CUDA Toolkit
 * headers. These definitions expose the small toolkit surface needed to
 * compile a host-only <<< >>> stub. They do not implement the CUDA runtime. */
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __global__
#define __global__ __attribute__((global))
#endif

#include <cuda_runtime.h>
#include <__clang_cuda_builtin_vars.h>

#endif
