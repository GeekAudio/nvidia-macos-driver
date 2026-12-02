#include "common.cuh"
#include "graph.cuh"
#include "scale.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr size_t kGuardFloats = 4;
constexpr float kInputGuard = 123456.75f;
constexpr float kOutputGuard = -234567.5f;
constexpr float kInputPadding = -3456.25f;
constexpr float kOutputPadding = 4567.125f;
uint32_t g_pdl_attribute_queries = 0;

struct ScaleCase {
    const char *name;
    uint32_t ne0, ne1, ne2, ne3;
    uint32_t src_row_pad, src_plane_pad, src_batch_pad;
    float scale, bias;
    bool inplace;
};

bool check_cuda(cudaError_t status, const char *operation) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(status), (int)status);
    return false;
}

uint32_t source_s1(const ScaleCase &test) {
    return test.ne0 + test.src_row_pad;
}

uint32_t source_s2(const ScaleCase &test) {
    return source_s1(test) * test.ne1 + test.src_plane_pad;
}

uint32_t source_s3(const ScaleCase &test) {
    return source_s2(test) * test.ne2 + test.src_batch_pad;
}

size_t tensor_span(const ScaleCase &test) {
    const uint64_t max_offset = (uint64_t)(test.ne0 - 1) +
        (uint64_t)(test.ne1 - 1) * source_s1(test) +
        (uint64_t)(test.ne2 - 1) * source_s2(test) +
        (uint64_t)(test.ne3 - 1) * source_s3(test);
    return (size_t)max_offset + 1;
}

void logical_coords(uint32_t linear, const ScaleCase &test,
                    uint32_t *i0, uint32_t *i1,
                    uint32_t *i2, uint32_t *i3) {
    *i0 = linear % test.ne0;
    uint32_t quotient = linear / test.ne0;
    *i1 = quotient % test.ne1;
    quotient /= test.ne1;
    *i2 = quotient % test.ne2;
    *i3 = quotient / test.ne2;
}

size_t source_offset(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                     const ScaleCase &test) {
    return (size_t)i0 + (size_t)i1 * source_s1(test) +
           (size_t)i2 * source_s2(test) + (size_t)i3 * source_s3(test);
}

bool run_case(ggml_backend_cuda_context &cuda_context, cudaStream_t stream,
              cudaEvent_t completion, const ScaleCase &test) {
    const uint64_t count64 = (uint64_t)test.ne0 * test.ne1 * test.ne2 * test.ne3;
    if (!count64 || count64 > UINT32_MAX) {
        std::fprintf(stderr, "%s: unsupported element count\n", test.name);
        return false;
    }
    const uint32_t count = (uint32_t)count64;
    const size_t span = tensor_span(test);
    const size_t source_storage_count = span + 2 * kGuardFloats;
    const size_t output_count = test.inplace ? span : count;
    const size_t destination_storage_count = output_count + 2 * kGuardFloats;
    std::vector<float> source_host(source_storage_count, kInputPadding);
    std::vector<float> source_actual(source_storage_count, 0.0f);
    std::vector<float> destination_host(destination_storage_count, kOutputPadding);
    std::vector<float> destination_actual(destination_storage_count, 0.0f);
    std::vector<uint8_t> destination_written(output_count, 0);
    for (size_t i = 0; i < kGuardFloats; ++i) {
        source_host[i] = source_host[kGuardFloats + span + i] = kInputGuard;
        destination_host[i] = destination_host[kGuardFloats + output_count + i] =
            kOutputGuard;
    }

    for (uint32_t linear = 0; linear < count; ++linear) {
        uint32_t i0, i1, i2, i3;
        logical_coords(linear, test, &i0, &i1, &i2, &i3);
        const size_t input_index = source_offset(i0, i1, i2, i3, test);
        const int integer_value = (int)((linear * 29u + 7u) % 97u) - 48;
        const float input = (float)integer_value * 0.03125f +
                            (float)(linear % 5u) * 0.0078125f;
        source_host[kGuardFloats + input_index] = input;
        if (test.inplace)
            destination_host[kGuardFloats + input_index] = input;
        else
            destination_host[kGuardFloats + linear] =
                (float)((int)(linear % 17u) - 8) * 0.0625f;
    }

    ggml_init_params init = {};
    init.mem_size = 8 * 1024 * 1024;
    init.no_alloc = false;
    ggml_context *ggml_context = ggml_init(init);
    if (!ggml_context) {
        std::fprintf(stderr, "%s: ggml_init failed\n", test.name);
        return false;
    }

    ggml_tensor *base = ggml_new_tensor_1d(ggml_context, GGML_TYPE_F32,
                                           (int64_t)span);
    ggml_tensor *source = ggml_view_4d(
        ggml_context, base, test.ne0, test.ne1, test.ne2, test.ne3,
        (size_t)source_s1(test) * sizeof(float),
        (size_t)source_s2(test) * sizeof(float),
        (size_t)source_s3(test) * sizeof(float), 0);
    ggml_tensor *destination = test.inplace
        ? ggml_scale_bias_inplace(ggml_context, source, test.scale, test.bias)
        : ggml_scale_bias(ggml_context, source, test.scale, test.bias);
    if (!base || !source || !destination) {
        std::fprintf(stderr, "%s: ggml tensor/op creation failed\n", test.name);
        ggml_free(ggml_context);
        return false;
    }

    void *device_source_storage = nullptr;
    void *device_destination_storage = nullptr;
    bool passed = false;
    float maximum_error = 0.0f;
    const float expected_guard = test.inplace ? kInputGuard : kOutputGuard;
    if (!check_cuda(cudaMalloc(&device_source_storage,
                               source_storage_count * sizeof(float)),
                    "cudaMalloc(source)"))
        goto cleanup;
    if (!test.inplace &&
        !check_cuda(cudaMalloc(&device_destination_storage,
                               destination_storage_count * sizeof(float)),
                    "cudaMalloc(destination)"))
        goto cleanup;

    if (!check_cuda(cudaMemcpy(device_source_storage, source_host.data(),
                               source_storage_count * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(source)"))
        goto cleanup;
    if (test.inplace) {
        std::memcpy(destination_host.data(), source_host.data(),
                    destination_storage_count * sizeof(float));
        device_destination_storage = device_source_storage;
    } else if (!check_cuda(cudaMemcpy(device_destination_storage,
                                      destination_host.data(),
                                      destination_storage_count * sizeof(float),
                                      cudaMemcpyHostToDevice),
                           "cudaMemcpy(destination)")) {
        goto cleanup;
    }

    source->data = (float *)device_source_storage + kGuardFloats;
    destination->data = (float *)device_destination_storage + kGuardFloats;
    cuda_context.streams[0][0] = stream;
    if (ggml_nelements(source) != (int64_t)count ||
        !ggml_is_contiguous_rows(source) ||
        !ggml_is_contiguous_rows(destination)) {
        std::fprintf(stderr, "%s: ggml op metadata did not satisfy scale contract\n",
                     test.name);
        goto cleanup;
    }

    ggml_cuda_op_scale(cuda_context, destination);
    if (!check_cuda(cudaEventRecord(completion, stream), "cudaEventRecord") ||
        !check_cuda(cudaEventSynchronize(completion), "cudaEventSynchronize"))
        goto cleanup;

    if (!check_cuda(cudaMemcpy(source_actual.data(), device_source_storage,
                               source_storage_count * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy(source result)") ||
        !check_cuda(cudaMemcpy(destination_actual.data(), device_destination_storage,
                               destination_storage_count * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy(destination result)"))
        goto cleanup;

    if (!test.inplace &&
        std::memcmp(source_actual.data(), source_host.data(),
                    source_storage_count * sizeof(float)) != 0) {
        std::fprintf(stderr, "%s: source data/guards/padding changed\n", test.name);
        goto cleanup;
    }

    for (uint32_t linear = 0; linear < count; ++linear) {
        uint32_t i0, i1, i2, i3;
        logical_coords(linear, test, &i0, &i1, &i2, &i3);
        const size_t input_index = source_offset(i0, i1, i2, i3, test);
        const size_t output_index = test.inplace ? input_index : linear;
        const float input = source_host[kGuardFloats + input_index];
        const float expected = test.scale * input + test.bias;
        const float actual = destination_actual[kGuardFloats + output_index];
        const float error = std::fabs(actual - expected);
        const float tolerance = 2.0e-6f + 2.0e-6f * std::fabs(expected);
        if (!std::isfinite(expected) || !std::isfinite(actual) || error > tolerance) {
            std::fprintf(stderr,
                         "%s mismatch logical=%u x=%.9g scale=%.9g bias=%.9g "
                         "expected=%.9g actual=%.9g error=%.3g limit=%.3g\n",
                         test.name, linear, input, test.scale, test.bias,
                         expected, actual, error, tolerance);
            goto cleanup;
        }
        maximum_error = std::max(maximum_error, error);
        destination_written[output_index] = 1;
    }

    for (size_t i = 0; i < kGuardFloats; ++i) {
        if (destination_actual[i] != expected_guard ||
            destination_actual[kGuardFloats + output_count + i] != expected_guard) {
            std::fprintf(stderr, "%s: destination guard changed\n", test.name);
            goto cleanup;
        }
    }
    for (size_t i = 0; i < output_count; ++i) {
        if (!destination_written[i] &&
            destination_actual[kGuardFloats + i] != destination_host[kGuardFloats + i]) {
            std::fprintf(stderr, "%s: unwritten destination padding changed at %zu\n",
                         test.name, i);
            goto cleanup;
        }
    }

    std::printf("PASS %s ggml scale_bias k=%u shape=%u,%u,%u,%u "
                "src_strides=%u,%u,%u scale=%.6g bias=%.6g inplace=%s "
                "max_abs_error=%.9g guards/padding stream=non-default\n",
                test.name, count, test.ne0, test.ne1, test.ne2, test.ne3,
                source_s1(test), source_s2(test), source_s3(test),
                test.scale, test.bias, test.inplace ? "yes" : "no", maximum_error);
    passed = true;

cleanup:
    if (!test.inplace && device_destination_storage)
        (void)cudaFree(device_destination_storage);
    if (device_source_storage)
        (void)cudaFree(device_source_storage);
    ggml_free(ggml_context);
    return passed;
}

uint16_t bfloat_bits(__nv_bfloat16 value) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool run_bf16_case(ggml_backend_cuda_context &cuda_context, cudaStream_t stream,
                   cudaEvent_t completion) {
    constexpr uint32_t count = 257;
    constexpr size_t guards = 4;
    constexpr uint16_t input_guard = 0x7f91;
    constexpr uint16_t output_guard = 0x7f92;
    constexpr uint16_t input_padding = 0x7f93;
    constexpr uint16_t output_padding = 0x7f94;
    constexpr float scale = 1.125f;
    constexpr float bias = -0.25f;
    const size_t storage_count = count + 2 * guards;
    std::vector<uint16_t> input_host(storage_count, input_padding);
    std::vector<uint16_t> input_actual(storage_count, 0);
    std::vector<uint16_t> output_host(storage_count, output_padding);
    std::vector<uint16_t> output_actual(storage_count, 0);
    for (size_t i = 0; i < guards; ++i) {
        input_host[i] = input_host[guards + count + i] = input_guard;
        output_host[i] = output_host[guards + count + i] = output_guard;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const float value = (float)((int)(i % 23u) - 11) * 0.03125f;
        input_host[guards + i] = bfloat_bits(__float2bfloat16_rn(value));
        output_host[guards + i] = 0x3f80;
    }

    ggml_init_params init = {};
    init.mem_size = 2 * 1024 * 1024;
    init.no_alloc = false;
    ggml_context *ggml_context = ggml_init(init);
    if (!ggml_context) {
        std::fprintf(stderr, "bf16-tail-257: ggml_init failed\n");
        return false;
    }
    ggml_tensor *source = ggml_new_tensor_4d(
        ggml_context, GGML_TYPE_BF16, count, 1, 1, 1);
    ggml_tensor *destination = ggml_scale_bias(ggml_context, source, scale, bias);
    if (!source || !destination) {
        std::fprintf(stderr, "bf16-tail-257: ggml tensor/op creation failed\n");
        ggml_free(ggml_context);
        return false;
    }

    void *device_input = nullptr;
    void *device_output = nullptr;
    bool passed = false;
    if (!check_cuda(cudaMalloc(&device_input, storage_count * sizeof(uint16_t)),
                    "cudaMalloc(bf16 source)"))
        goto cleanup;
    if (!check_cuda(cudaMalloc(&device_output, storage_count * sizeof(uint16_t)),
                    "cudaMalloc(bf16 destination)"))
        goto cleanup;
    if (!check_cuda(cudaMemcpy(device_input, input_host.data(),
                               storage_count * sizeof(uint16_t),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(bf16 source)") ||
        !check_cuda(cudaMemcpy(device_output, output_host.data(),
                               storage_count * sizeof(uint16_t),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(bf16 destination)"))
        goto cleanup;

    source->data = (uint16_t *)device_input + guards;
    destination->data = (uint16_t *)device_output + guards;
    cuda_context.streams[0][0] = stream;
    if (ggml_nelements(source) != count || source->type != GGML_TYPE_BF16 ||
        destination->type != GGML_TYPE_BF16 ||
        !ggml_is_contiguous_rows(source) ||
        !ggml_is_contiguous_rows(destination)) {
        std::fprintf(stderr, "bf16-tail-257: ggml BF16 metadata mismatch\n");
        goto cleanup;
    }

    ggml_cuda_op_scale(cuda_context, destination);
    if (!check_cuda(cudaEventRecord(completion, stream), "cudaEventRecord(BF16)") ||
        !check_cuda(cudaEventSynchronize(completion), "cudaEventSynchronize(BF16)"))
        goto cleanup;
    if (!check_cuda(cudaMemcpy(input_actual.data(), device_input,
                               storage_count * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy(bf16 source result)") ||
        !check_cuda(cudaMemcpy(output_actual.data(), device_output,
                               storage_count * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy(bf16 destination result)"))
        goto cleanup;
    if (input_actual != input_host) {
        std::fprintf(stderr, "bf16-tail-257: source data/guards/padding changed\n");
        goto cleanup;
    }
    for (size_t i = 0; i < guards; ++i) {
        if (output_actual[i] != output_guard ||
            output_actual[guards + count + i] != output_guard) {
            std::fprintf(stderr, "bf16-tail-257: output guard changed\n");
            goto cleanup;
        }
    }

    for (uint32_t i = 0; i < count; ++i) {
        __nv_bfloat16 input_bf16;
        std::memcpy(&input_bf16, &input_host[guards + i], sizeof(input_bf16));
        const float input = __bfloat162float(input_bf16);
        const __nv_bfloat16 expected_bf16 = __float2bfloat16_rn(scale * input + bias);
        const uint16_t expected_bits = bfloat_bits(expected_bf16);
        const uint16_t actual_bits = output_actual[guards + i];
        if (actual_bits != expected_bits) {
            std::fprintf(stderr,
                         "bf16-tail-257 mismatch at %u: input=%.9g expected_bits=%04x "
                         "actual_bits=%04x\n",
                         i, input, expected_bits, actual_bits);
            goto cleanup;
        }
    }
    std::printf("PASS bf16-tail-257 ggml scale_bias k=%u shape=%u,1,1,1 "
                "scale=%.6g bias=%.6g exact BF16 oracle guards stream=non-default\n",
                count, count, scale, bias);
    passed = true;

cleanup:
    if (device_output) (void)cudaFree(device_output);
    if (device_input) (void)cudaFree(device_input);
    ggml_free(ggml_context);
    return passed;
}
} // namespace

// Same layout and constructor initialization as the pinned upstream ggml CUDA
// source. The standalone regression does not link the unrelated full backend.
ggml_backend_cuda_context::ggml_backend_cuda_context(int device)
    : device(device),
      name(GGML_CUDA_NAME + std::to_string(device)),
      concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {}

ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;

void ggml_cuda_set_device(int device) {
    (void)cudaSetDevice(device);
}

bool ggml_cuda_kernel_can_use_pdl(const void *kernel) {
    const char *disable = std::getenv("GGML_CUDA_PDL");
    if (disable && std::atoi(disable) == 0) {
        std::fprintf(stderr,
                     "refusing host-wrapper test with GGML_CUDA_PDL=0; "
                     "this run must exercise upstream auto selection\n");
        std::exit(EXIT_FAILURE);
    }
    cudaFuncAttributes attributes = {};
    const cudaError_t status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) {
        std::fprintf(stderr,
                     "ggml_cuda_kernel_can_use_pdl: cudaFuncGetAttributes failed: %s (%d)\n",
                     cudaGetErrorString(status), (int)status);
        std::exit(EXIT_FAILURE);
    }
    if (attributes.ptxVersion != 86 || attributes.binaryVersion != 86) {
        std::fprintf(stderr,
                     "unexpected scale function attributes: ptxVersion=%d "
                     "binaryVersion=%d; pinned sm_86 cubin expected 86/86\n",
                     attributes.ptxVersion, attributes.binaryVersion);
        std::exit(EXIT_FAILURE);
    }
    ++g_pdl_attribute_queries;
    return attributes.ptxVersion >= 90;
}

void ggml_cuda_error(const char *statement, const char *function,
                     const char *file, int line, const char *message) {
    std::fprintf(stderr, "ggml CUDA wrapper error: %s at %s (%s:%d): %s\n",
                 statement, function, file, line, message);
    std::abort();
}

int main() {
    static const ScaleCase cases[] = {
        {"single", 1, 1, 1, 1, 0, 0, 0, 1.25f, -0.25f, false},
        {"tail-255", 255, 1, 1, 1, 0, 0, 0, 1.5f, 0.375f, false},
        {"block-256", 256, 1, 1, 1, 0, 0, 0, -0.75f, 0.5f, false},
        {"tail-257-zero-scale", 257, 1, 1, 1, 0, 0, 0, 0.0f, 1.25f, false},
        {"tail-513", 513, 1, 1, 1, 0, 0, 0, -1.25f, -0.5f, false},
        {"rank2-padded", 7, 3, 1, 1, 2, 0, 0, 0.625f, -0.125f, false},
        {"rank3-padded", 7, 3, 4, 1, 2, 3, 0, -1.5f, 0.25f, false},
        {"rank4-padded-tail", 13, 3, 4, 2, 3, 5, 7, 1.125f, -0.75f, false},
        {"rank4-tail-1025", 5, 5, 41, 1, 2, 3, 0, -0.5f, 1.375f, false},
        {"tail-257-inplace", 257, 1, 1, 1, 0, 0, 0, 0.875f, -0.25f, true},
    };

    if (!check_cuda(cudaSetDevice(0), "cudaSetDevice") ||
        !check_cuda(cudaFree(nullptr), "cuda runtime context init"))
        return EXIT_FAILURE;
    cudaStream_t stream = nullptr;
    cudaEvent_t completion = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags") ||
        !check_cuda(cudaEventCreateWithFlags(&completion, cudaEventDisableTiming),
                    "cudaEventCreateWithFlags")) {
        if (stream) (void)cudaStreamDestroy(stream);
        return EXIT_FAILURE;
    }

    ggml_backend_cuda_context cuda_context(0);
    cuda_context.streams[0][0] = stream;
    bool passed = true;
    for (const ScaleCase &test : cases) {
        if (!run_case(cuda_context, stream, completion, test)) {
            passed = false;
            break;
        }
    }
    if (passed && !run_bf16_case(cuda_context, stream, completion))
        passed = false;

    (void)cudaEventDestroy(completion);
    (void)cudaStreamDestroy(stream);
    cuda_context.streams[0][0] = nullptr;
    if (!passed)
        return EXIT_FAILURE;
    if (g_pdl_attribute_queries != sizeof(cases) / sizeof(cases[0]) + 1) {
        std::fprintf(stderr,
                     "expected %zu strict PDL attribute queries, observed %u\n",
                     sizeof(cases) / sizeof(cases[0]) + 1,
                     g_pdl_attribute_queries);
        return EXIT_FAILURE;
    }
    std::printf("PASS original b12921 ggml_cuda_op_scale host wrapper: %zu cases, "
                "registered embedded sm_86 cubin, strict ptxVersion/binaryVersion "
                "86/86 queried %u times (auto legacy path), "
                "real ggml tensors/scale_bias ops, non-default stream, CPU oracle, "
                "tails, padded views, guards, in-place, BF16\n",
                sizeof(cases) / sizeof(cases[0]) + 1, g_pdl_attribute_queries);
    return EXIT_SUCCESS;
}
