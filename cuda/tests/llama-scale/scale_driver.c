#include <cuda.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kBlockSize = 256, kGuardFloats = 4 };
static const char *kDefaultKernelEntry =
    "_ZL9scale_f32IfEvPKT_PS0_ffj5uint3S4_S4_jjjjjj";
static const float kInputGuard = 123456.75f;
static const float kOutputGuard = -234567.5f;
static const float kInputPadding = -3456.25f;
static const float kOutputPadding = 4567.125f;

typedef struct U3 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
} U3;

typedef struct ScaleCase {
    const char *name;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    uint32_t src_row_pad;
    uint32_t src_plane_pad;
    uint32_t src_batch_pad;
    uint32_t dst_row_pad;
    uint32_t dst_plane_pad;
    uint32_t dst_batch_pad;
    float scale;
    float bias;
} ScaleCase;

_Static_assert(sizeof(U3) == 3 * sizeof(uint32_t), "uint3 host ABI");

static int check_cuda(CUresult status, const char *operation) {
    if (status == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(status, &name);
    (void)cuGetErrorString(status, &description);
    fprintf(stderr, "%s failed: %s (%d): %s\n", operation,
            name ? name : "CUDA_ERROR_UNKNOWN", (int)status,
            description ? description : "no driver description");
    return 0;
}

static int fastdiv_values(uint32_t divisor, U3 *result) {
    if (divisor == 0 || !result)
        return 0;
    uint32_t log_divisor = 0;
    while (log_divisor < 32 && (UINT32_C(1) << log_divisor) < divisor)
        ++log_divisor;
    if (log_divisor == 32)
        return 0;
    const uint64_t numerator = UINT64_C(1) << 32;
    const uint64_t power = UINT64_C(1) << log_divisor;
    result->x = (uint32_t)(numerator * (power - divisor) / divisor + 1);
    result->y = log_divisor;
    result->z = divisor;
    return 1;
}

static uint32_t stride1(uint32_t ne0, uint32_t row_pad) {
    return ne0 + row_pad;
}

static uint32_t stride2(uint32_t ne0, uint32_t ne1, uint32_t row_pad,
                        uint32_t plane_pad) {
    return stride1(ne0, row_pad) * ne1 + plane_pad;
}

static uint32_t stride3(uint32_t ne0, uint32_t ne1, uint32_t ne2,
                        uint32_t row_pad, uint32_t plane_pad,
                        uint32_t batch_pad) {
    return stride2(ne0, ne1, row_pad, plane_pad) * ne2 + batch_pad;
}

static int checked_elements(const ScaleCase *test, uint32_t *count) {
    uint64_t value = (uint64_t)test->ne0 * test->ne1 * test->ne2 * test->ne3;
    if (!value || value > UINT32_MAX)
        return 0;
    *count = (uint32_t)value;
    return 1;
}

static int checked_span(uint32_t ne0, uint32_t ne1, uint32_t ne2,
                        uint32_t ne3, uint32_t row_stride,
                        uint32_t plane_stride, uint32_t batch_stride,
                        size_t *span) {
    uint64_t max_offset = (uint64_t)(ne0 - 1) +
                          (uint64_t)(ne1 - 1) * row_stride +
                          (uint64_t)(ne2 - 1) * plane_stride +
                          (uint64_t)(ne3 - 1) * batch_stride;
    if (max_offset >= SIZE_MAX / sizeof(float))
        return 0;
    *span = (size_t)max_offset + 1;
    return 1;
}

static void logical_coords(uint32_t linear, const ScaleCase *test,
                           uint32_t *i0, uint32_t *i1, uint32_t *i2,
                           uint32_t *i3) {
    *i0 = linear % test->ne0;
    uint32_t quotient = linear / test->ne0;
    *i1 = quotient % test->ne1;
    quotient /= test->ne1;
    *i2 = quotient % test->ne2;
    *i3 = quotient / test->ne2;
}

static size_t tensor_offset(uint32_t i0, uint32_t i1, uint32_t i2,
                            uint32_t i3, uint32_t row_stride,
                            uint32_t plane_stride, uint32_t batch_stride) {
    return (size_t)i0 + (size_t)i1 * row_stride +
           (size_t)i2 * plane_stride + (size_t)i3 * batch_stride;
}

static int run_case(CUfunction kernel, CUstream stream, CUevent event,
                    const ScaleCase *test) {
    CUdeviceptr source_storage = 0, destination_storage = 0;
    float *source_host = NULL, *source_actual = NULL;
    float *destination_host = NULL, *destination_actual = NULL;
    uint8_t *destination_written = NULL;
    uint32_t count = 0;
    uint32_t source_s1 = 0, source_s2 = 0, source_s3 = 0;
    uint32_t destination_s1 = 0, destination_s2 = 0, destination_s3 = 0;
    size_t source_span = 0, destination_span = 0;
    size_t source_storage_count = 0, destination_storage_count = 0;
    int passed = 0;

    if (!checked_elements(test, &count)) {
        fprintf(stderr, "%s: invalid element count\n", test->name);
        goto cleanup;
    }
    source_s1 = stride1(test->ne0, test->src_row_pad);
    source_s2 = stride2(test->ne0, test->ne1, test->src_row_pad,
                        test->src_plane_pad);
    source_s3 = stride3(test->ne0, test->ne1, test->ne2,
                        test->src_row_pad, test->src_plane_pad,
                        test->src_batch_pad);
    destination_s1 = stride1(test->ne0, test->dst_row_pad);
    destination_s2 = stride2(test->ne0, test->ne1, test->dst_row_pad,
                             test->dst_plane_pad);
    destination_s3 = stride3(test->ne0, test->ne1, test->ne2,
                             test->dst_row_pad, test->dst_plane_pad,
                             test->dst_batch_pad);
    if (!checked_span(test->ne0, test->ne1, test->ne2, test->ne3,
                      source_s1, source_s2, source_s3, &source_span) ||
        !checked_span(test->ne0, test->ne1, test->ne2, test->ne3,
                      destination_s1, destination_s2, destination_s3,
                      &destination_span)) {
        fprintf(stderr, "%s: invalid storage span\n", test->name);
        goto cleanup;
    }

    source_storage_count = source_span + 2u * kGuardFloats;
    destination_storage_count = destination_span + 2u * kGuardFloats;
    source_host = (float *)malloc(source_storage_count * sizeof(float));
    source_actual = (float *)malloc(source_storage_count * sizeof(float));
    destination_host =
        (float *)malloc(destination_storage_count * sizeof(float));
    destination_actual =
        (float *)malloc(destination_storage_count * sizeof(float));
    destination_written = (uint8_t *)calloc(destination_span, sizeof(uint8_t));
    if (!source_host || !source_actual || !destination_host ||
        !destination_actual || !destination_written) {
        fprintf(stderr, "%s: host allocation failed\n", test->name);
        goto cleanup;
    }

    for (size_t index = 0; index < source_storage_count; ++index)
        source_host[index] = kInputPadding;
    for (size_t index = 0; index < destination_storage_count; ++index)
        destination_host[index] = kOutputPadding;
    for (size_t index = 0; index < kGuardFloats; ++index) {
        source_host[index] = kInputGuard;
        source_host[kGuardFloats + source_span + index] = kInputGuard;
        destination_host[index] = kOutputGuard;
        destination_host[kGuardFloats + destination_span + index] =
            kOutputGuard;
    }

    for (uint32_t linear = 0; linear < count; ++linear) {
        uint32_t i0, i1, i2, i3;
        logical_coords(linear, test, &i0, &i1, &i2, &i3);
        const size_t source_index = tensor_offset(
            i0, i1, i2, i3, source_s1, source_s2, source_s3);
        const size_t destination_index = tensor_offset(
            i0, i1, i2, i3, destination_s1, destination_s2, destination_s3);
        const int integer_value = (int)((linear * 29u + 7u) % 97u) - 48;
        source_host[kGuardFloats + source_index] =
            (float)integer_value * 0.03125f +
            (float)(linear % 5u) * 0.0078125f;
        destination_host[kGuardFloats + destination_index] =
            (float)((int)(linear % 17u) - 8) * 0.0625f;
    }
    memcpy(source_actual, source_host,
           source_storage_count * sizeof(float));
    memcpy(destination_actual, destination_host,
           destination_storage_count * sizeof(float));

    if (!check_cuda(cuMemAlloc_v2(&source_storage,
                                 source_storage_count * sizeof(float)),
                    "cuMemAlloc(source)") ||
        !check_cuda(cuMemAlloc_v2(&destination_storage,
                                 destination_storage_count * sizeof(float)),
                    "cuMemAlloc(destination)"))
        goto cleanup;
    CUdeviceptr source = source_storage + kGuardFloats * sizeof(float);
    CUdeviceptr destination =
        destination_storage + kGuardFloats * sizeof(float);
    if (!check_cuda(cuMemcpyHtoD_v2(source_storage, source_host,
                                    source_storage_count * sizeof(float)),
                    "cuMemcpyHtoD(source+guards)") ||
        !check_cuda(cuMemcpyHtoD_v2(destination_storage, destination_host,
                                    destination_storage_count * sizeof(float)),
                    "cuMemcpyHtoD(destination+guards)"))
        goto cleanup;

    U3 ne0 = {0}, ne1 = {0}, ne2 = {0};
    if (!fastdiv_values(test->ne0, &ne0) ||
        !fastdiv_values(test->ne1, &ne1) ||
        !fastdiv_values(test->ne2, &ne2)) {
        fprintf(stderr, "%s: could not initialize ggml fast-div parameters\n",
                test->name);
        goto cleanup;
    }
    void *arguments[] = {
        (void *)&source,
        (void *)&destination,
        (void *)&test->scale,
        (void *)&test->bias,
        (void *)&count,
        (void *)&ne0,
        (void *)&ne1,
        (void *)&ne2,
        (void *)&source_s1,
        (void *)&source_s2,
        (void *)&source_s3,
        (void *)&destination_s1,
        (void *)&destination_s2,
        (void *)&destination_s3
    };
    const uint32_t grid_x = (count + kBlockSize - 1u) / kBlockSize;
    if (!check_cuda(cuLaunchKernel(kernel, grid_x, 1, 1, kBlockSize, 1, 1,
                                   0, stream, arguments, NULL),
                    "cuLaunchKernel(scale_f32)") ||
        !check_cuda(cuEventRecord(event, stream), "cuEventRecord(scale)") ||
        !check_cuda(cuEventSynchronize(event),
                    "cuEventSynchronize(scale)"))
        goto cleanup;
    if (!check_cuda(cuMemcpyDtoH_v2(source_actual, source_storage,
                                    source_storage_count * sizeof(float)),
                    "cuMemcpyDtoH(source)") ||
        !check_cuda(cuMemcpyDtoH_v2(destination_actual, destination_storage,
                                    destination_storage_count * sizeof(float)),
                    "cuMemcpyDtoH(destination)"))
        goto cleanup;

    if (memcmp(source_actual, source_host,
               source_storage_count * sizeof(float)) != 0) {
        fprintf(stderr, "%s: kernel modified source or source guards/padding\n",
                test->name);
        goto cleanup;
    }

    float maximum_error = 0.0f;
    for (uint32_t linear = 0; linear < count; ++linear) {
        uint32_t i0, i1, i2, i3;
        logical_coords(linear, test, &i0, &i1, &i2, &i3);
        const size_t source_index = tensor_offset(
            i0, i1, i2, i3, source_s1, source_s2, source_s3);
        const size_t destination_index = tensor_offset(
            i0, i1, i2, i3, destination_s1, destination_s2, destination_s3);
        const float input = source_host[kGuardFloats + source_index];
        const float initial = destination_host[kGuardFloats + destination_index];
        const float expected = test->scale * input + test->bias;
        const float actual = destination_actual[kGuardFloats + destination_index];
        const float error = fabsf(actual - expected);
        const float tolerance = 2.0e-6f + 2.0e-6f * fabsf(expected);
        if (!isfinite(expected) || !isfinite(actual) || error > tolerance) {
            fprintf(stderr,
                    "%s mismatch at logical %u: x=%.9g initial=%.9g "
                    "scale=%.9g bias=%.9g expected=%.9g actual=%.9g "
                    "error=%.3g limit=%.3g\n",
                    test->name, linear, input, initial, test->scale,
                    test->bias, expected, actual, error, tolerance);
            goto cleanup;
        }
        if (error > maximum_error)
            maximum_error = error;
        destination_written[destination_index] = 1;
    }

    for (size_t index = 0; index < kGuardFloats; ++index) {
        if (destination_actual[index] != kOutputGuard ||
            destination_actual[kGuardFloats + destination_span + index] !=
                kOutputGuard) {
            fprintf(stderr, "%s: output guard changed at boundary %zu\n",
                    test->name, index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < destination_span; ++index) {
        if (!destination_written[index] &&
            destination_actual[kGuardFloats + index] != kOutputPadding) {
            fprintf(stderr,
                    "%s: output padding changed at element %zu: expected "
                    "%.9g, got %.9g\n",
                    test->name, index, kOutputPadding,
                    destination_actual[kGuardFloats + index]);
            goto cleanup;
        }
    }

    printf("PASS %s k=%u grid=%u source_span=%zu destination_span=%zu "
           "scale=%.6g bias=%.6g max_abs_error=%.9g guards+padding\n",
           test->name, count, grid_x, source_span, destination_span,
           test->scale, test->bias, maximum_error);
    passed = 1;

cleanup:
    if (destination_storage)
        (void)cuMemFree_v2(destination_storage);
    if (source_storage)
        (void)cuMemFree_v2(source_storage);
    free(destination_actual);
    free(destination_host);
    free(destination_written);
    free(source_actual);
    free(source_host);
    return passed;
}

int main(int argc, char **argv) {
    static const ScaleCase cases[] = {
        {"single", 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1.25f, -0.25f},
        {"tail-255", 255, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1.5f, 0.375f},
        {"block-256", 256, 1, 1, 1, 0, 0, 0, 0, 0, 0, -0.75f, 0.5f},
        {"tail-257", 257, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0.0f, 1.25f},
        {"tail-513", 513, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1.25f, -0.5f},
        {"rank2-strided", 7, 3, 1, 1, 2, 0, 0, 4, 0, 0, 0.625f, -0.125f},
        {"rank3-strided", 7, 3, 4, 1, 2, 3, 0, 1, 5, 0, -1.5f, 0.25f},
        {"rank4-padded-tail", 13, 3, 4, 2, 3, 5, 7, 1, 4, 11, 1.125f,
         -0.75f},
        {"rank4-tail-1025", 5, 5, 41, 1, 2, 3, 0, 1, 2, 0, -0.5f, 1.375f},
        {"rank4-padded-420", 7, 3, 4, 5, 1, 4, 9, 2, 3, 5, 0.875f, 0.0f}
    };
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    CUstream stream = NULL;
    CUevent event = NULL;
    int passed = 0;

    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s <original-scale-cubin> [kernel-entry]\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    const char *kernel_entry = argc == 3 ? argv[2] : kDefaultKernelEntry;
    if (!check_cuda(cuInit(0), "cuInit") ||
        !check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check_cuda(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate") ||
        !check_cuda(cuModuleLoad(&module, argv[1]), "cuModuleLoad(original)") ||
        !check_cuda(cuModuleGetFunction(&kernel, module, kernel_entry),
                    "cuModuleGetFunction(scale_f32)") ||
        !check_cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
                    "cuStreamCreate(nonblocking)") ||
        !check_cuda(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate"))
        goto cleanup;

    for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        if (!run_case(kernel, stream, event, &cases[index]))
            goto cleanup;
    }
    printf("PASS original ggml scale_f32 driver harness: %zu cases, "
           "non-default stream, bias, partial tails, rank 1-4, "
           "independent CPU oracle, source/destination guards\n",
           sizeof(cases) / sizeof(cases[0]));
    passed = 1;

cleanup:
    if (context)
        (void)cuCtxSynchronize();
    if (event)
        (void)cuEventDestroy_v2(event);
    if (stream)
        (void)cuStreamDestroy_v2(stream);
    if (module)
        (void)cuModuleUnload(module);
    if (context)
        (void)cuCtxDestroy_v2(context);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
