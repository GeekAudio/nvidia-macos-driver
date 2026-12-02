#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using CudaBackendInit = ggml_backend_t (*)(int device);

constexpr int64_t kDefaultInputWidth = 512;
constexpr int64_t kDefaultOutputRows = 384;
constexpr int64_t kQ8GroupSize = 32;

void print_dlerror(const char *prefix) {
    const char *error = dlerror();
    std::fprintf(stderr, "%s: %s\n", prefix, error ? error : "unknown dynamic-loader error");
}

bool parse_dimension(const char *text, int64_t minimum, int64_t maximum, int64_t *value) {
    if (!text || !value || *text == '\0') {
        return false;
    }
    char *end = nullptr;
    const long long parsed = std::strtoll(text, &end, 10);
    if (!end || *end != '\0' || parsed < minimum || parsed > maximum) {
        return false;
    }
    *value = static_cast<int64_t>(parsed);
    return true;
}

bool run_case(ggml_backend_t backend, int64_t input_width, int64_t output_rows) {
    const size_t input_count = static_cast<size_t>(input_width);
    const size_t output_count = static_cast<size_t>(output_rows);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, input_width);
    if (row_bytes == 0 || output_count > std::numeric_limits<size_t>::max() / row_bytes) {
        std::fprintf(stderr, "invalid Q4_K tensor size\n");
        return false;
    }
    const size_t quantized_bytes = output_count * row_bytes;

    std::vector<float> input(input_count);
    std::vector<float> source_weights(output_count * input_count);
    std::vector<uint8_t> quantized_weights(quantized_bytes);
    std::vector<float> dequantized_row(input_count);
    std::vector<float> output(output_count, 0.0f);
    std::vector<double> expected(output_count, 0.0);

    // Q4_K's upstream CUDA MMQ path uses Q8_1 activations in 32-value groups.
    // Each group here has exact max |q|=127, zero sum, and values q/256, so
    // Q8_1 produces the same integers with an exact binary scale of 1/256.
    for (int64_t group = 0; group < input_width / kQ8GroupSize; ++group) {
        for (int64_t lane = 0; lane < kQ8GroupSize; ++lane) {
            int quantized = 0;
            if (lane == 0) {
                quantized = 127;
            } else if (lane == 1) {
                quantized = -127;
            } else {
                const int64_t pair = (lane - 2) / 2;
                const int magnitude = 1 + static_cast<int>((group * 17 + pair * 13) % 63);
                quantized = (lane % 2 == 0) ? magnitude : -magnitude;
            }
            const int64_t column = group * kQ8GroupSize + lane;
            input[static_cast<size_t>(column)] = static_cast<float>(quantized) / 256.0f;
        }
    }
    for (int64_t row = 0; row < output_rows; ++row) {
        for (int64_t column = 0; column < input_width; ++column) {
            const double r = static_cast<double>(row);
            const double c = static_cast<double>(column);
            source_weights[static_cast<size_t>(row * input_width + column)] =
                static_cast<float>(
                    0.29 * std::sin(0.021 * c + 0.017 * r) +
                    0.22 * std::cos(0.009 * c - 0.031 * r) +
                    0.001 * static_cast<double>((row * 7 + column * 13) % 31 - 15));
        }
    }

    if (ggml_quantize_requires_imatrix(GGML_TYPE_Q4_K)) {
        std::fprintf(stderr, "Q4_K unexpectedly requires an importance matrix in this ggml build\n");
        return false;
    }
    const size_t written = ggml_quantize_chunk(
        GGML_TYPE_Q4_K, source_weights.data(), quantized_weights.data(),
        0, output_rows, input_width, nullptr);
    if (written != quantized_bytes) {
        std::fprintf(stderr, "ggml_quantize_chunk wrote %zu bytes, expected %zu\n",
                     written, quantized_bytes);
        return false;
    }

    const ggml_type_traits *traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    if (!traits || !traits->to_float || traits->blck_size != 256) {
        std::fprintf(stderr, "Q4_K CPU dequantization trait is unavailable or unexpected\n");
        return false;
    }
    for (int64_t row = 0; row < output_rows; ++row) {
        const void *encoded_row = quantized_weights.data() + static_cast<size_t>(row) * row_bytes;
        traits->to_float(encoded_row, dequantized_row.data(), input_width);
        double sum = 0.0;
        for (int64_t column = 0; column < input_width; ++column) {
            sum += static_cast<double>(dequantized_row[static_cast<size_t>(column)]) *
                   static_cast<double>(input[static_cast<size_t>(column)]);
        }
        expected[static_cast<size_t>(row)] = sum;
    }

    ggml_init_params init = {};
    init.mem_size = 4 * 1024 * 1024;
    init.mem_buffer = nullptr;
    init.no_alloc = true;
    ggml_context *ctx = ggml_init(init);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        return false;
    }

    ggml_tensor *weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, input_width, output_rows);
    ggml_tensor *token = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_width, 1);
    ggml_tensor *result = (weight && token) ? ggml_mul_mat(ctx, weight, token) : nullptr;
    ggml_cgraph *graph = result ? ggml_new_graph(ctx) : nullptr;
    if (!weight || !token || !result || !graph ||
        weight->ne[0] != input_width || weight->ne[1] != output_rows ||
        token->ne[0] != input_width || token->ne[1] != 1 ||
        result->ne[0] != output_rows || result->ne[1] != 1 ||
        weight->nb[1] != row_bytes || ggml_nbytes(weight) != quantized_bytes) {
        std::fprintf(stderr, "could not create contiguous Q4_K x FP32 one-token matmul tensors\n");
        ggml_free(ctx);
        return false;
    }

    ggml_build_forward_expand(graph, result);
    if (ggml_graph_n_nodes(graph) != 1 ||
        ggml_graph_node(graph, 0)->op != GGML_OP_MUL_MAT ||
        !ggml_backend_supports_op(backend, ggml_graph_node(graph, 0))) {
        std::fprintf(stderr, "CUDA backend does not support the single GGML_OP_MUL_MAT case\n");
        ggml_free(ctx);
        return false;
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        std::fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n");
        ggml_free(ctx);
        return false;
    }

    // Upload the exact block-quantized bytes used by the CPU reference.
    ggml_backend_tensor_set(weight, quantized_weights.data(), 0, quantized_bytes);
    ggml_backend_tensor_set(token, input.data(), 0, input_count * sizeof(float));
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    bool ok = status == GGML_STATUS_SUCCESS;
    if (!ok) {
        std::fprintf(stderr, "ggml_backend_graph_compute failed: status=%d\n",
                     static_cast<int>(status));
    }
    if (ok) {
        ggml_backend_tensor_get(result, output.data(), 0, output_count * sizeof(float));
        double max_abs_error = 0.0;
        double max_relative_error = 0.0;
        for (size_t i = 0; i < output_count; ++i) {
            const double actual = static_cast<double>(output[i]);
            const double error = std::fabs(actual - expected[i]);
            // The input pattern is exact under the upstream Q8_1 conversion;
            // this tolerance covers only the different FP32 accumulation order.
            const double tolerance = 2.0e-4 + 2.0e-4 * std::fabs(expected[i]);
            if (!std::isfinite(actual) || !std::isfinite(expected[i]) || error > tolerance) {
                std::fprintf(stderr,
                             "Q4_K matvec mismatch row=%zu expected=%.12g actual=%.12g "
                             "abs_error=%.4g tolerance=%.4g\n",
                             i, expected[i], actual, error, tolerance);
                ok = false;
                break;
            }
            max_abs_error = std::max(max_abs_error, error);
            max_relative_error = std::max(
                max_relative_error, error / std::max(std::fabs(expected[i]), 1.0e-12));
        }
        if (ok) {
            std::printf("PASS upstream ggml Q4_K one-token matmul: %lld x %lld, "
                        "quantized_weight_bytes=%zu, max_abs_error=%.9g, "
                        "max_relative_error=%.9g\n",
                        static_cast<long long>(input_width),
                        static_cast<long long>(output_rows), quantized_bytes,
                        max_abs_error, max_relative_error);
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr,
                     "usage: %s <full-libggml-cuda.dylib> [input_width:256|512] [output_rows:128..1024]\n",
                     argv[0]);
        return EXIT_FAILURE;
    }

    int64_t input_width = kDefaultInputWidth;
    int64_t output_rows = kDefaultOutputRows;
    if ((argc >= 3 && !parse_dimension(argv[2], 256, 512, &input_width)) ||
        (input_width != 256 && input_width != 512) ||
        (argc >= 4 && !parse_dimension(argv[3], 128, 1024, &output_rows))) {
        std::fprintf(stderr, "input width must be 256 or 512; output rows must be 128..1024\n");
        return EXIT_FAILURE;
    }

    void *library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!library) {
        print_dlerror("could not load the full CUDA backend with RTLD_NOW");
        return EXIT_FAILURE;
    }
    dlerror();
    auto init_backend = reinterpret_cast<CudaBackendInit>(
        dlsym(library, "ggml_backend_cuda_init"));
    if (!init_backend) {
        print_dlerror("ggml_backend_cuda_init is missing from the requested backend");
        dlclose(library);
        return EXIT_FAILURE;
    }

    ggml_backend_t backend = init_backend(0);
    if (!backend) {
        std::fprintf(stderr, "ggml_backend_cuda_init(0) returned null\n");
        dlclose(library);
        return EXIT_FAILURE;
    }
    const char *backend_name = ggml_backend_name(backend);
    if (!backend_name || std::strncmp(backend_name, "CUDA", 4) != 0) {
        std::fprintf(stderr, "unexpected backend selected: %s\n",
                     backend_name ? backend_name : "(null)");
        ggml_backend_free(backend);
        dlclose(library);
        return EXIT_FAILURE;
    }
    std::printf("using upstream backend: %s (RTLD_NOW)\n", backend_name);

    const bool ok = run_case(backend, input_width, output_rows);
    ggml_backend_free(backend);
    dlclose(library);
    ggml_quantize_free();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
