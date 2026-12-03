#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/curand.h"
#include "kernels/curand/curand_philox_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CURAND_HANDLE_MAGIC UINT64_C(0x4e564b435552414e)
#define CURAND_KERNEL_ENV "NVK_CURAND_CUBIN"
#define CURAND_KERNEL_NAME "nvk_curand_philox_generate"

struct curandGenerator_st {
  uint64_t magic;
  curandRngType_t type;
  CUcontext context;
  unsigned long long context_id;
  unsigned long long seed;
  unsigned long long offset;
  cudaStream_t stream;
  CUmodule module;
  CUfunction function;
  struct curandGenerator_st *next;
};

static pthread_mutex_t g_generator_mutex = PTHREAD_MUTEX_INITIALIZER;
static curandGenerator_t g_generators;

static curandStatus_t map_runtime_error(cudaError_t error) {
  switch (error) {
  case cudaSuccess:
    return CURAND_STATUS_SUCCESS;
  case cudaErrorMemoryAllocation:
    return CURAND_STATUS_ALLOCATION_FAILED;
  case cudaErrorInvalidValue:
  case cudaErrorInvalidDevicePointer:
  case cudaErrorInvalidResourceHandle:
    return CURAND_STATUS_OUT_OF_RANGE;
  case cudaErrorNoDevice:
  case cudaErrorInvalidDevice:
  case cudaErrorDeviceUninitialized:
  case cudaErrorInitializationError:
    return CURAND_STATUS_INITIALIZATION_FAILED;
  default:
    return CURAND_STATUS_INTERNAL_ERROR;
  }
}

static curandStatus_t map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CURAND_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CURAND_STATUS_ALLOCATION_FAILED;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CURAND_STATUS_OUT_OF_RANGE;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_NO_DEVICE:
  case CUDA_ERROR_INVALID_DEVICE:
    return CURAND_STATUS_INITIALIZATION_FAILED;
  case CUDA_ERROR_NO_BINARY_FOR_GPU:
  case CUDA_ERROR_NOT_SUPPORTED:
    return CURAND_STATUS_ARCH_MISMATCH;
  default:
    return CURAND_STATUS_INTERNAL_ERROR;
  }
}

static curandGenerator_t find_generator(curandGenerator_t candidate) {
  for (curandGenerator_t generator = g_generators; generator;
       generator = generator->next) {
    if (generator == candidate && generator->magic == CURAND_HANDLE_MAGIC)
      return generator;
  }
  return NULL;
}

static curandStatus_t validate_current_context(curandGenerator_t generator) {
  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!current || current != generator->context)
    return CURAND_STATUS_NOT_INITIALIZED;

  unsigned long long context_id = 0;
  result = cuCtxGetId(current, &context_id);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  return context_id == generator->context_id ? CURAND_STATUS_SUCCESS
                                              : CURAND_STATUS_NOT_INITIALIZED;
}

static bool find_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/curand/curand_philox.sm_86.cubin",
      "../cuda/kernels/curand/curand_philox.sm_86.cubin",
      "kernels/curand/curand_philox.sm_86.cubin",
      "../share/nvk-cuda/kernels/curand/curand_philox.sm_86.cubin"};
  const char *override = getenv(CURAND_KERNEL_ENV);
  if (override && *override) {
    if (strlen(override) >= capacity || access(override, R_OK) != 0)
      return false;
    return snprintf(path, capacity, "%s", override) > 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)curandCreateGenerator, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static curandStatus_t ensure_kernel(curandGenerator_t generator) {
  if (generator->function)
    return CURAND_STATUS_SUCCESS;

  char path[PATH_MAX];
  if (!find_kernel_path(path, sizeof(path)))
    return CURAND_STATUS_INITIALIZATION_FAILED;

  CUmodule module = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  CUfunction function = NULL;
  result = cuModuleGetFunction(&function, module, CURAND_KERNEL_NAME);
  uint32_t parameter_count = 0;
  if (result == CUDA_SUCCESS)
    result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  size_t parameter_offset = 0, parameter_bytes = 0;
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_bytes);
  if (result != CUDA_SUCCESS || parameter_count != 1 || parameter_offset != 0 ||
      parameter_bytes != sizeof(nvk_curand_philox_params)) {
    (void)cuModuleUnload(module);
    return result == CUDA_SUCCESS ? CURAND_STATUS_INTERNAL_ERROR
                                  : map_driver_error(result);
  }

  generator->module = module;
  generator->function = function;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandCreateGenerator(curandGenerator_t *generator,
                                               curandRngType_t rng_type) {
  if (!generator)
    return CURAND_STATUS_OUT_OF_RANGE;
  *generator = NULL;
  if (rng_type != CURAND_RNG_PSEUDO_PHILOX4_32_10)
    return CURAND_STATUS_TYPE_ERROR;

  int device = 0;
  cudaError_t runtime_result = cudaGetDevice(&device);
  if (runtime_result != cudaSuccess)
    return map_runtime_error(runtime_result);
  (void)device;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!context)
    return CURAND_STATUS_INITIALIZATION_FAILED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  curandGenerator_t created = calloc(1, sizeof(*created));
  if (!created)
    return CURAND_STATUS_ALLOCATION_FAILED;
  created->magic = CURAND_HANDLE_MAGIC;
  created->type = rng_type;
  created->context = context;
  created->context_id = context_id;
  created->seed = 0;
  created->offset = 0;

  pthread_mutex_lock(&g_generator_mutex);
  created->next = g_generators;
  g_generators = created;
  pthread_mutex_unlock(&g_generator_mutex);
  *generator = created;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandDestroyGenerator(curandGenerator_t candidate) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  if (!generator) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_NOT_INITIALIZED;
  }
  curandStatus_t status = validate_current_context(generator);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  if (generator->module) {
    CUresult result = cuModuleUnload(generator->module);
    if (result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&g_generator_mutex);
      return map_driver_error(result);
    }
  }
  curandGenerator_t *link = &g_generators;
  while (*link && *link != generator)
    link = &(*link)->next;
  *link = generator->next;
  generator->magic = 0;
  free(generator);
  pthread_mutex_unlock(&g_generator_mutex);
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandSetPseudoRandomGeneratorSeed(
    curandGenerator_t candidate, unsigned long long seed) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_current_context(generator)
                                   : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS) {
    if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10)
      status = CURAND_STATUS_TYPE_ERROR;
    else
      generator->seed = seed;
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandSetGeneratorOffset(
    curandGenerator_t candidate, unsigned long long offset) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_current_context(generator)
                                   : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS)
    generator->offset = offset;
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandSetStream(curandGenerator_t candidate,
                                         cudaStream_t stream) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_current_context(generator)
                                   : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS) {
    CUcontext stream_context = NULL;
    CUresult result = cuStreamGetCtx((CUstream)stream, &stream_context);
    if (result != CUDA_SUCCESS)
      status = map_driver_error(result);
    else if (stream_context != generator->context)
      status = CURAND_STATUS_OUT_OF_RANGE;
    else
      generator->stream = stream;
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

static curandStatus_t validate_output_span(const void *output, size_t bytes) {
  if (!output || bytes == 0)
    return CURAND_STATUS_OUT_OF_RANGE;
  const CUdeviceptr pointer = (CUdeviceptr)(uintptr_t)output;
  CUdeviceptr base = 0;
  size_t allocation_bytes = 0;
  CUresult result = cuMemGetAddressRange_v2(&base, &allocation_bytes, pointer);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (pointer < base || (size_t)(pointer - base) > allocation_bytes ||
      bytes > allocation_bytes - (size_t)(pointer - base))
    return CURAND_STATUS_OUT_OF_RANGE;
  return CURAND_STATUS_SUCCESS;
}

static curandStatus_t generate(curandGenerator_t candidate, void *output,
                               size_t num, uint32_t mode, size_t element_bytes,
                               uint32_t words_per_output, double mean,
                               double stddev) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  if (!generator) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_NOT_INITIALIZED;
  }
  curandStatus_t status = validate_current_context(generator);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_TYPE_ERROR;
  }
  const bool normal_mode =
      mode == NVK_CURAND_PHILOX_MODE_NORMAL_F32 ||
      mode == NVK_CURAND_PHILOX_MODE_NORMAL_F64 ||
      mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32 ||
      mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64;
  if (normal_mode) {
    if (num & 1u) {
      pthread_mutex_unlock(&g_generator_mutex);
      return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    }
    if (!isfinite(mean) || !isfinite(stddev) || stddev < 0.0) {
      pthread_mutex_unlock(&g_generator_mutex);
      return CURAND_STATUS_OUT_OF_RANGE;
    }
  }
  if (num == 0) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_SUCCESS;
  }
  if (!output || element_bytes == 0 || words_per_output == 0 ||
      num > SIZE_MAX / element_bytes ||
      (unsigned long long)num > ULLONG_MAX / words_per_output) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_OUT_OF_RANGE;
  }
  const unsigned long long word_count =
      (unsigned long long)num * words_per_output;
  if (word_count > ULLONG_MAX - generator->offset) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_OUT_OF_RANGE;
  }

  status = validate_output_span(output, num * element_bytes);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  CUcontext stream_context = NULL;
  CUresult result = cuStreamGetCtx((CUstream)generator->stream, &stream_context);
  if (result != CUDA_SUCCESS || stream_context != generator->context) {
    pthread_mutex_unlock(&g_generator_mutex);
    return result != CUDA_SUCCESS ? map_driver_error(result)
                                  : CURAND_STATUS_OUT_OF_RANGE;
  }
  status = ensure_kernel(generator);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  int max_grid_x = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0) {
    pthread_mutex_unlock(&g_generator_mutex);
    return result == CUDA_SUCCESS ? CURAND_STATUS_INITIALIZATION_FAILED
                                  : map_driver_error(result);
  }
  uint64_t max_chunk = (uint64_t)(unsigned int)max_grid_x *
                       NVK_CURAND_PHILOX_BLOCK_SIZE;
  if (max_chunk > UINT32_MAX)
    max_chunk = UINT32_MAX;
  if (normal_mode)
    max_chunk &= ~UINT64_C(1);

  size_t completed = 0;
  while (completed < num) {
    const size_t remaining = num - completed;
    const uint32_t chunk = remaining > max_chunk ? (uint32_t)max_chunk
                                                  : (uint32_t)remaining;
    nvk_curand_philox_params params = {
        .output = (uint64_t)(uintptr_t)((unsigned char *)output +
                                       completed * element_bytes),
        .seed = generator->seed,
        .offset = generator->offset,
        .count = chunk,
        .mode = mode,
        .mean = mean,
        .stddev = stddev};
    const uint64_t work_items = chunk;
    const unsigned int grid_x = (unsigned int)(
        (work_items + NVK_CURAND_PHILOX_BLOCK_SIZE - 1u) /
        NVK_CURAND_PHILOX_BLOCK_SIZE);
    void *kernel_params[] = {&params};
    result = cuLaunchKernel(generator->function, grid_x, 1, 1,
                            NVK_CURAND_PHILOX_BLOCK_SIZE, 1, 1, 0,
                            (CUstream)generator->stream, kernel_params, NULL);
    if (result != CUDA_SUCCESS) {
      status = CURAND_STATUS_LAUNCH_FAILURE;
      break;
    }
    completed += chunk;
    generator->offset += (unsigned long long)chunk * words_per_output;
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandGenerate(curandGenerator_t generator,
                                        unsigned int *outputPtr, size_t num) {
  return generate(generator, outputPtr, num, NVK_CURAND_PHILOX_MODE_U32,
                  sizeof(*outputPtr), 1, 0.0f, 0.0f);
}

curandStatus_t CURANDAPI curandGenerateUniform(curandGenerator_t generator,
                                               float *outputPtr, size_t num) {
  return generate(generator, outputPtr, num,
                  NVK_CURAND_PHILOX_MODE_UNIFORM_F32, sizeof(*outputPtr), 1,
                  0.0f, 0.0f);
}

curandStatus_t CURANDAPI curandGenerateUniformDouble(
    curandGenerator_t generator, double *outputPtr, size_t num) {
  return generate(generator, outputPtr, num,
                  NVK_CURAND_PHILOX_MODE_UNIFORM_F64, sizeof(*outputPtr), 2,
                  0.0f, 0.0f);
}

curandStatus_t CURANDAPI curandGenerateNormal(curandGenerator_t generator,
                                              float *outputPtr, size_t n,
                                              float mean, float stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_NORMAL_F32, sizeof(*outputPtr), 1,
                  (double)mean, (double)stddev);
}

curandStatus_t CURANDAPI curandGenerateNormalDouble(
    curandGenerator_t generator, double *outputPtr, size_t n, double mean,
    double stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_NORMAL_F64, sizeof(*outputPtr), 1,
                  mean, stddev);
}

curandStatus_t CURANDAPI curandGenerateLogNormal(
    curandGenerator_t generator, float *outputPtr, size_t n, float mean,
    float stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32, sizeof(*outputPtr), 1,
                  (double)mean, (double)stddev);
}

curandStatus_t CURANDAPI curandGenerateLogNormalDouble(
    curandGenerator_t generator, double *outputPtr, size_t n, double mean,
    double stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64, sizeof(*outputPtr), 1,
                  mean, stddev);
}
