#ifndef NVK_CUSPARSE_TEST_UTIL_H
#define NVK_CUSPARSE_TEST_UTIL_H

#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CUDA(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cudaGetErrorString(status)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define SPARSE(call) do { \
    cusparseStatus_t status = (call); \
    if (status != CUSPARSE_STATUS_SUCCESS) { \
        fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cusparseGetErrorName(status)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void write_scalar(void *data, int i, bool fp64, double value)
{
    if (fp64)
        ((double *)data)[i] = value;
    else
        ((float *)data)[i] = (float)value;
}

static double read_scalar(const void *data, int i, bool fp64)
{
    return fp64 ? ((const double *)data)[i] : ((const float *)data)[i];
}

static void write_index(void *data, int i, bool wide, int value)
{
    if (wide)
        ((int64_t *)data)[i] = value;
    else
        ((int32_t *)data)[i] = value;
}

static void *upload(const void *values, size_t bytes)
{
    void *device = NULL;
    CUDA(cudaMalloc(&device, bytes));
    CUDA(cudaMemcpy(device, values, bytes, cudaMemcpyHostToDevice));
    return device;
}

#endif
