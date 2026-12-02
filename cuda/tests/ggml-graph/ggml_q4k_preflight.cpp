#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <gguf.h>

#include <dlfcn.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace {

using CudaBackendInit = ggml_backend_t (*)(int device);

constexpr int64_t kDefaultInputWidth = 512;
constexpr int64_t kDefaultOutputRows = 384;
constexpr int64_t kQ8GroupSize = 32;
constexpr size_t kMaximumPackedTensorBytes = 256u * 1024u * 1024u;

struct PackedQ4KWeight {
    int64_t input_width = 0;
    int64_t output_rows = 0;
    size_t row_bytes = 0;
    uint64_t file_offset = 0;
    std::vector<uint8_t> bytes;
};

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

bool load_gguf_q4k_weight(const char *path, const char *tensor_name,
                          PackedQ4KWeight *weight) {
    if (!path || !tensor_name || !weight) {
        std::fprintf(stderr, "GGUF mode requires a model path and tensor name\n");
        return false;
    }

    std::unique_ptr<FILE, int (*)(FILE *)> file(std::fopen(path, "rb"), &std::fclose);
    if (!file) {
        std::fprintf(stderr, "could not open GGUF model '%s': %s\n", path,
                     std::strerror(errno));
        return false;
    }

    struct stat file_status = {};
    if (::fstat(::fileno(file.get()), &file_status) != 0 || file_status.st_size < 0) {
        std::fprintf(stderr, "could not determine GGUF file size for '%s': %s\n",
                     path, std::strerror(errno));
        return false;
    }

    gguf_init_params init = {};
    init.no_alloc = true;
    init.ctx = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
        gguf_init_from_file_ptr(file.get(), init), &gguf_free);
    if (!metadata) {
        std::fprintf(stderr, "could not parse GGUF metadata from '%s'\n", path);
        return false;
    }

    const int64_t tensor_id = gguf_find_tensor(metadata.get(), tensor_name);
    if (tensor_id < 0) {
        std::fprintf(stderr, "GGUF tensor '%s' was not found in '%s'\n",
                     tensor_name, path);
        return false;
    }
    const enum ggml_type type = gguf_get_tensor_type(metadata.get(), tensor_id);
    if (type != GGML_TYPE_Q4_K) {
        const char *type_name = ggml_type_name(type);
        std::fprintf(stderr, "GGUF tensor '%s' has type %s (%d); this mode requires Q4_K\n",
                     tensor_name, type_name ? type_name : "unknown",
                     static_cast<int>(type));
        return false;
    }

    const int64_t *ne = gguf_get_tensor_ne(metadata.get(), tensor_id);
    if (!ne || ne[0] <= 0 || ne[1] <= 0 || ne[2] != 1 || ne[3] != 1) {
        std::fprintf(stderr,
                     "GGUF tensor '%s' is not a two-axis matrix: ne=[%lld,%lld,%lld,%lld]\n",
                     tensor_name, static_cast<long long>(ne ? ne[0] : 0),
                     static_cast<long long>(ne ? ne[1] : 0),
                     static_cast<long long>(ne ? ne[2] : 0),
                     static_cast<long long>(ne ? ne[3] : 0));
        return false;
    }

    const ggml_type_traits *traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    if (!traits || !traits->to_float || traits->blck_size != 256 ||
        ne[0] % traits->blck_size != 0) {
        std::fprintf(stderr, "Q4_K public CPU traits are unavailable or tensor width is invalid\n");
        return false;
    }
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, ne[0]);
    if (row_bytes == 0 || static_cast<uint64_t>(ne[1]) >
                              std::numeric_limits<size_t>::max() / row_bytes) {
        std::fprintf(stderr, "GGUF tensor '%s' packed size overflows size_t\n", tensor_name);
        return false;
    }
    const size_t expected_bytes = static_cast<size_t>(ne[1]) * row_bytes;
    const size_t metadata_bytes = gguf_get_tensor_size(metadata.get(), tensor_id);
    if (metadata_bytes != expected_bytes) {
        std::fprintf(stderr,
                     "GGUF tensor '%s' size mismatch: metadata=%zu, Q4_K matrix=%zu bytes\n",
                     tensor_name, metadata_bytes, expected_bytes);
        return false;
    }
    if (expected_bytes > kMaximumPackedTensorBytes) {
        std::fprintf(stderr,
                     "GGUF tensor '%s' is %zu bytes; refusing to load more than %zu bytes\n",
                     tensor_name, expected_bytes, kMaximumPackedTensorBytes);
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(metadata.get());
    const size_t tensor_offset = gguf_get_tensor_offset(metadata.get(), tensor_id);
    if (tensor_offset > std::numeric_limits<size_t>::max() - data_offset) {
        std::fprintf(stderr, "GGUF tensor '%s' absolute file offset overflows size_t\n",
                     tensor_name);
        return false;
    }
    const size_t absolute_offset = data_offset + tensor_offset;
    const uint64_t file_size = static_cast<uint64_t>(file_status.st_size);
    if (absolute_offset > file_size || expected_bytes > file_size - absolute_offset) {
        std::fprintf(stderr,
                     "GGUF tensor '%s' range is outside the file: offset=%zu bytes=%zu file=%llu\n",
                     tensor_name, absolute_offset, expected_bytes,
                     static_cast<unsigned long long>(file_size));
        return false;
    }
    if (absolute_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        std::fprintf(stderr, "GGUF tensor '%s' offset is not representable by off_t\n",
                     tensor_name);
        return false;
    }

    try {
        weight->bytes.resize(expected_bytes);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "could not allocate %zu bytes for GGUF tensor '%s'\n",
                     expected_bytes, tensor_name);
        return false;
    }
    if (::fseeko(file.get(), static_cast<off_t>(absolute_offset), SEEK_SET) != 0) {
        std::fprintf(stderr, "could not seek to GGUF tensor '%s': %s\n",
                     tensor_name, std::strerror(errno));
        weight->bytes.clear();
        return false;
    }
    const size_t bytes_read = std::fread(weight->bytes.data(), 1, expected_bytes, file.get());
    if (bytes_read != expected_bytes) {
        std::fprintf(stderr, "short read for GGUF tensor '%s': got %zu of %zu bytes\n",
                     tensor_name, bytes_read, expected_bytes);
        weight->bytes.clear();
        return false;
    }

    weight->input_width = ne[0];
    weight->output_rows = ne[1];
    weight->row_bytes = row_bytes;
    weight->file_offset = absolute_offset;
    std::printf("loaded one GGUF tensor: name=%s type=Q4_K shape=[%lld,%lld] "
                "packed_bytes=%zu file_offset=%llu\n",
                tensor_name, static_cast<long long>(ne[0]),
                static_cast<long long>(ne[1]), expected_bytes,
                static_cast<unsigned long long>(absolute_offset));
    return true;
}

bool run_case(ggml_backend_t backend, int64_t input_width, int64_t output_rows,
              bool varied_groups, const std::vector<uint8_t> *packed_weights = nullptr,
              const char *gguf_tensor_name = nullptr) {
    if (input_width <= 0 || output_rows <= 0 || input_width % 256 != 0 ||
        static_cast<uint64_t>(input_width) >
            std::numeric_limits<size_t>::max() / static_cast<uint64_t>(output_rows)) {
        std::fprintf(stderr, "invalid or overflowing Q4_K tensor dimensions\n");
        return false;
    }
    const size_t input_count = static_cast<size_t>(input_width);
    const size_t output_count = static_cast<size_t>(output_rows);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, input_width);
    if (row_bytes == 0 || output_count > std::numeric_limits<size_t>::max() / row_bytes) {
        std::fprintf(stderr, "invalid Q4_K tensor size\n");
        return false;
    }
    const size_t quantized_bytes = output_count * row_bytes;
    if (packed_weights && packed_weights->size() != quantized_bytes) {
        std::fprintf(stderr, "preloaded Q4_K byte count does not match requested matrix shape\n");
        return false;
    }

    std::vector<float> input(input_count);
    std::vector<float> source_weights;
    std::vector<uint8_t> synthetic_weights;
    if (!packed_weights) {
        source_weights.resize(output_count * input_count);
        synthetic_weights.resize(quantized_bytes);
    }
    const std::vector<uint8_t> &quantized_weights =
        packed_weights ? *packed_weights : synthetic_weights;
    std::vector<float> dequantized_row(input_count);
    std::vector<float> output(output_count, 0.0f);
    std::vector<double> expected(output_count, 0.0);
    size_t nonzero_activation_groups = 0;

    // Both cases are exactly representable in Q8_1, including the FP16 group sum.
    // The second varies the scale and exercises the Q4_K minimum correction.
    for (int64_t group = 0; group < input_width / kQ8GroupSize; ++group) {
        const float scale = varied_groups ? std::ldexp(1.0f, -7 - static_cast<int>(group % 3))
                                          : 1.0f / 256;
        double group_sum = 0.0;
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
                if (varied_groups && lane % 2 != 0) {
                    quantized += group % 2 == 0 ? 7 : -5;
                }
            }
            const int64_t column = group * kQ8GroupSize + lane;
            input[static_cast<size_t>(column)] = static_cast<float>(quantized) * scale;
            group_sum += static_cast<double>(input[static_cast<size_t>(column)]);
        }
        if (group_sum != 0.0) {
            ++nonzero_activation_groups;
        }
        if (varied_groups && group_sum == 0.0) {
            std::fprintf(stderr, "varied activation group %lld unexpectedly sums to zero\n",
                         static_cast<long long>(group));
            return false;
        }
    }
    if (!packed_weights) {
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
            GGML_TYPE_Q4_K, source_weights.data(), synthetic_weights.data(),
            0, output_rows, input_width, nullptr);
        if (written != quantized_bytes) {
            std::fprintf(stderr, "ggml_quantize_chunk wrote %zu bytes, expected %zu\n",
                         written, quantized_bytes);
            return false;
        }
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
            if (gguf_tensor_name) {
                std::printf("PASS actual GGUF Q4_K one-token matmul: tensor=%s "
                            "shape=[%lld,%lld], q8_groups=%s(%zu/%lld nonzero), "
                            "packed_weight_bytes=%zu, "
                            "max_abs_error=%.9g, max_relative_error=%.9g\n",
                            gguf_tensor_name, static_cast<long long>(input_width),
                            static_cast<long long>(output_rows),
                            varied_groups ? "nonzero-sum" : "zero-sum",
                            nonzero_activation_groups,
                            static_cast<long long>(input_width / kQ8GroupSize),
                            quantized_bytes, max_abs_error, max_relative_error);
            } else {
                std::printf("PASS upstream ggml Q4_K one-token matmul: %lld x %lld, "
                            "q8_groups=%s, quantized_weight_bytes=%zu, max_abs_error=%.9g, "
                            "max_relative_error=%.9g\n",
                            static_cast<long long>(input_width),
                            static_cast<long long>(output_rows),
                            varied_groups ? "varied" : "balanced", quantized_bytes,
                            max_abs_error, max_relative_error);
            }
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

} // namespace

int main(int argc, char **argv) {
    const bool gguf_mode = argc >= 3 && std::strcmp(argv[2], "--gguf") == 0;
    if ((gguf_mode && argc != 5) || (!gguf_mode && (argc < 2 || argc > 4))) {
        std::fprintf(stderr,
                     "usage: %s <libggml-cuda.dylib> [input_width:256|512] "
                     "[output_rows:128..1024]\n"
                     "       %s <libggml-cuda.dylib> --gguf <model.gguf> <tensor-name>\n",
                     argv[0],
                     argv[0]);
        return EXIT_FAILURE;
    }

    int64_t input_width = kDefaultInputWidth;
    int64_t output_rows = kDefaultOutputRows;
    PackedQ4KWeight gguf_weight;
    const char *gguf_tensor_name = nullptr;
    if (gguf_mode) {
        gguf_tensor_name = argv[4];
        if (!load_gguf_q4k_weight(argv[3], gguf_tensor_name, &gguf_weight)) {
            return EXIT_FAILURE;
        }
        input_width = gguf_weight.input_width;
        output_rows = gguf_weight.output_rows;
    } else {
        if ((argc >= 3 && !parse_dimension(argv[2], 256, 512, &input_width)) ||
            (input_width != 256 && input_width != 512) ||
            (argc >= 4 && !parse_dimension(argv[3], 128, 1024, &output_rows))) {
            std::fprintf(stderr, "input width must be 256 or 512; output rows must be 128..1024\n");
            return EXIT_FAILURE;
        }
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

    const bool ok = gguf_mode
        ? run_case(backend, input_width, output_rows, false, &gguf_weight.bytes,
                   gguf_tensor_name) &&
          run_case(backend, input_width, output_rows, true, &gguf_weight.bytes,
                   gguf_tensor_name)
        : run_case(backend, input_width, output_rows, false) &&
          run_case(backend, input_width, output_rows, true);
    ggml_backend_free(backend);
    dlclose(library);
    ggml_quantize_free();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
