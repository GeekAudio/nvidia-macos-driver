#include <cufft.h>
#include <cuda_runtime_api.h>

#include <stdbool.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { kBatch = 2, kGuard = 2 };

static const float kSentinel = -913.25f;

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudaGetErrorString(status), (int)status);
    return 0;
}

static int check_cufft(cufftResult status, const char *operation)
{
    if (status == CUFFT_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: cuFFT status %d\n", operation,
            (int)status);
    return 0;
}

static cufftComplex sample_complex(int batch, int index)
{
    return (cufftComplex){(float)((batch + 2 * index) % 7 - 3),
                          (float)((2 * batch + index * 3) % 9 - 4)};
}

static int run_plan(int rank)
{
    const bool packed = rank == 2;
    const int rows = packed ? 4 : 1;
    const int columns = packed ? 8 : 5;
    const int length = rows * columns;
    const size_t stride = packed ? 1 : 2;
    const size_t input_distance = packed ? (size_t)length : 13;
    const size_t output_distance = packed ? (size_t)length : 14;
    const size_t input_count = 2 * kGuard + (kBatch - 1) * input_distance +
                               (size_t)(length - 1) * stride + 1;
    const size_t output_span = (kBatch - 1) * output_distance +
                               (size_t)(length - 1) * stride + 1;
    const size_t output_count = 2 * kGuard + output_span;
    long long int dimensions[] = {packed ? rows : columns, columns};
    long long int embed[] = {length};
    long long int *layout = packed ? NULL : embed;
    const long long int api_stride = packed ? LLONG_MIN : (long long int)stride;
    const long long int api_idist = packed ? LLONG_MAX : (long long int)input_distance;
    const long long int api_odist = packed ? LLONG_MAX : (long long int)output_distance;

    int passed = 0;
    cufftHandle plan = 0;
    cufftComplex *host_input = calloc(input_count, sizeof(*host_input));
    cufftComplex *host_output = calloc(output_count, sizeof(*host_output));
    cufftComplex *device_input = NULL;
    cufftComplex *device_output = NULL;
    size_t query_work_size = SIZE_MAX;
    size_t make_work_size = SIZE_MAX;
    if (!host_input || !host_output) {
        fputs("host allocation failed\n", stderr);
        goto cleanup;
    }
    for (size_t index = 0; index < input_count; ++index)
        host_input[index] = (cufftComplex){kSentinel, kSentinel};
    for (size_t index = 0; index < output_count; ++index)
        host_output[index] = (cufftComplex){kSentinel, kSentinel};
    for (int batch = 0; batch < kBatch; ++batch)
        for (int index = 0; index < length; ++index)
            host_input[kGuard + (size_t)batch * input_distance +
                       (size_t)index * stride] =
                sample_complex(batch, index);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               input_count * sizeof(*device_input)),
                    "cudaMalloc input") ||
        !check_cuda(cudaMalloc((void **)&device_output,
                               output_count * sizeof(*device_output)),
                    "cudaMalloc output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               input_count * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "copy input") ||
        !check_cuda(cudaMemcpy(device_output, host_output,
                               output_count * sizeof(*device_output),
                               cudaMemcpyHostToDevice),
                    "initialize output") ||
        !check_cufft(cufftCreate(&plan), "cufftCreate"))
        goto cleanup;

    long long int oversized_n[] = {(long long)INT_MAX + 1LL};
    if (cufftGetSizeMany64(plan, 1, oversized_n, NULL, 1, 1, NULL, 1, 1,
                           CUFFT_C2C, 1, &query_work_size) !=
            CUFFT_INVALID_SIZE || query_work_size != 0) {
        fputs("64-bit size query did not reject dimensions above int range\n",
              stderr);
        goto cleanup;
    }
    query_work_size = SIZE_MAX;
    if (!check_cufft(cufftGetSizeMany64(
                         plan, rank, dimensions, layout, api_stride,
                         api_idist, layout, api_stride, api_odist,
                         CUFFT_C2C, kBatch,
                         &query_work_size),
                     "cufftGetSizeMany64 C2C") ||
        query_work_size == SIZE_MAX) {
        fputs("64-bit size query returned an invalid workspace\n", stderr);
        goto cleanup;
    }
    size_t work_size = SIZE_MAX;
    if (cufftGetSize(plan, &work_size) != CUFFT_INVALID_PLAN) {
        fputs("64-bit size query configured the caller's plan\n", stderr);
        goto cleanup;
    }
    if (cufftMakePlanMany64(plan, 1, oversized_n, NULL, 1, 1, NULL, 1, 1,
                            CUFFT_C2C, 1, &make_work_size) !=
            CUFFT_INVALID_SIZE || make_work_size != 0) {
        fputs("64-bit plan did not reject dimensions above int range\n",
              stderr);
        goto cleanup;
    }
    if (!check_cufft(cufftMakePlanMany64(
                         plan, rank, dimensions, layout, api_stride,
                         api_idist, layout, api_stride, api_odist,
                         CUFFT_C2C, kBatch,
                         &make_work_size),
                     "cufftMakePlanMany64 C2C") ||
        !check_cufft(cufftGetSize(plan, &work_size), "cufftGetSize") ||
        make_work_size != query_work_size || make_work_size != work_size) {
        fputs("64-bit query and plan workspace sizes differ\n", stderr);
        goto cleanup;
    }
    if (!check_cufft(cufftExecC2C(plan, device_input + kGuard,
                                  device_output + kGuard, CUFFT_FORWARD),
                     "cufftExecC2C") ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize FFT") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               output_count * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy output"))
        goto cleanup;

    for (int batch = 0; batch < kBatch; ++batch) {
        for (int frequency = 0; frequency < length; ++frequency) {
            double expected_real = 0.0;
            double expected_imaginary = 0.0;
            for (int index = 0; index < length; ++index) {
                cufftComplex value = sample_complex(batch, index);
                double phase = (double)(frequency / columns) *
                               (index / columns) / rows +
                               (double)(frequency % columns) *
                               (index % columns) / columns;
                double angle = -6.2831853071795864769 * phase;
                double cosine = cos(angle);
                double sine = sin(angle);
                expected_real += value.x * cosine - value.y * sine;
                expected_imaginary += value.x * sine + value.y * cosine;
            }
            size_t offset = kGuard + (size_t)batch * output_distance +
                            (size_t)frequency * stride;
            cufftComplex actual = host_output[offset];
            if (fabs(actual.x - expected_real) > 1.0e-4 ||
                fabs(actual.y - expected_imaginary) > 1.0e-4) {
                fprintf(stderr,
                        "64-bit rank-%d C2C [%d,%d] differs from CPU DFT\n",
                        rank, batch, frequency);
                goto cleanup;
            }
        }
    }
    for (size_t offset = 0; offset < output_count; ++offset) {
        size_t position = offset >= kGuard ? (offset - kGuard) % output_distance : 0;
        bool logical = offset >= kGuard && offset < kGuard + output_span &&
                       position < (size_t)length * stride && position % stride == 0;
        if (!logical && (host_output[offset].x != kSentinel ||
                         host_output[offset].y != kSentinel)) {
            fprintf(stderr, "64-bit rank-%d C2C changed output gap %zu\n",
                    rank, offset);
            goto cleanup;
        }
    }
    printf("PASS cuFFT 64-bit %s batched C2C, workspace query and overflow checks\n",
           packed ? "packed rank-2" : "strided rank-1");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    return passed;
}

int main(void)
{
    return run_plan(1) && run_plan(2) ? 0 : 1;
}
