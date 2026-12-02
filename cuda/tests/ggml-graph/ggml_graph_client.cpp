#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using CudaBackendInit = ggml_backend_t (*)(int device);

void print_dlerror(const char *prefix) {
    const char *error = dlerror();
    std::fprintf(stderr, "%s: %s\n", prefix, error ? error : "unknown dynamic-loader error");
}

bool is_expected_graph(const ggml_cgraph *graph,
                       bool scale_softmax,
                       bool rms_scale_weight) {
    if (!graph || ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph)) != 2) {
        std::fprintf(stderr, "expected exactly two graph nodes\n");
        return false;
    }
    const ggml_op expected_ops[2] = {
        rms_scale_weight ? GGML_OP_RMS_NORM : GGML_OP_SCALE,
        rms_scale_weight ? GGML_OP_MUL
                         : (scale_softmax ? GGML_OP_SOFT_MAX : GGML_OP_SCALE),
    };
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor *node = ggml_graph_node(const_cast<ggml_cgraph *>(graph), i);
        if (!node || node->op != expected_ops[i] || node->type != GGML_TYPE_F32) {
            std::fprintf(stderr, "unexpected upstream graph op/type at node %d\n", i);
            return false;
        }
    }
    return true;
}

bool compare_values(const std::vector<float> &input,
                    const std::vector<float> &actual,
                    const std::vector<float> &weights,
                    float scale0,
                    float scale1,
                    int graph_node_count,
                    bool scale_softmax,
                    bool rms_scale_weight,
                    bool partial_linkage) {
    if (input.size() != actual.size()) {
        std::fprintf(stderr, "input/output element counts differ\n");
        return false;
    }
    std::vector<float> expected(input.size());
    float rms_epsilon = 1.0e-6f;
    if (rms_scale_weight) {
        constexpr size_t kFeatures = 4096;
        const size_t rows = input.size() / kFeatures;
        if (input.size() != rows * kFeatures || weights.size() != kFeatures) {
            std::fprintf(stderr, "RMS-NORM/MUL reference shape mismatch\n");
            return false;
        }
        const double epsilon = static_cast<double>(rms_epsilon);
        for (size_t row = 0; row < rows; ++row) {
            double sum_squares = 0.0;
            for (size_t column = 0; column < kFeatures; ++column) {
                const double value = input[row * kFeatures + column];
                sum_squares += value * value;
            }
            const double mean_square = sum_squares / static_cast<double>(kFeatures);
            const double inverse_rms = 1.0 / std::sqrt(mean_square + epsilon);
            for (size_t column = 0; column < kFeatures; ++column) {
                const size_t index = row * kFeatures + column;
                expected[index] = static_cast<float>(
                    static_cast<double>(input[index]) * inverse_rms *
                    static_cast<double>(weights[column]));
            }
        }
    } else if (!scale_softmax) {
        for (size_t i = 0; i < input.size(); ++i) {
            expected[i] = (input[i] * scale0) * scale1;
        }
    } else {
        constexpr size_t kColumns = 17;
        const size_t rows = input.size() / kColumns;
        for (size_t row = 0; row < rows; ++row) {
            double maximum = -INFINITY;
            for (size_t column = 0; column < kColumns; ++column) {
                const double value = static_cast<double>(input[row * kColumns + column]) * scale0;
                if (value > maximum) {
                    maximum = value;
                }
            }
            double exponential_sum = 0.0;
            for (size_t column = 0; column < kColumns; ++column) {
                const double value = static_cast<double>(input[row * kColumns + column]) * scale0;
                exponential_sum += std::exp(value - maximum);
            }
            for (size_t column = 0; column < kColumns; ++column) {
                const double value = static_cast<double>(input[row * kColumns + column]) * scale0;
                expected[row * kColumns + column] =
                    static_cast<float>(std::exp(value - maximum) / exponential_sum);
            }
        }
    }

    float max_abs_error = 0.0f;
    float max_relative_error = 0.0f;
    for (size_t i = 0; i < input.size(); ++i) {
        const float error = std::fabs(actual[i] - expected[i]);
        const float tolerance = (scale_softmax || rms_scale_weight)
            ? 2.0e-5f + 2.0e-5f * std::fabs(expected[i])
            : 2.0e-6f + 2.0e-6f * std::fabs(expected[i]);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || error > tolerance) {
            std::fprintf(stderr,
                         "mismatch at %zu: input=%.9g expected=%.9g actual=%.9g "
                         "abs_error=%.3g tolerance=%.3g\n",
                         i, input[i], expected[i], actual[i], error, tolerance);
            return false;
        }
        if (error > max_abs_error) {
            max_abs_error = error;
        }
        const float relative_error = error / std::max(std::fabs(expected[i]), 1.0e-12f);
        if (relative_error > max_relative_error) {
            max_relative_error = relative_error;
        }
    }
    const char *pass_prefix = partial_linkage ? "PASS PARTIAL LINKAGE" : "PASS";
    const char *graph_name = rms_scale_weight
        ? "RMS_NORM -> MUL (row-shared FP32 weights)"
        : (scale_softmax ? "SCALE -> SOFT_MAX" : "SCALE -> SCALE");
    if (rms_scale_weight) {
        std::printf("%s upstream ggml graph compute: %d nodes %s, %zu F32 values, "
                    "epsilon=%.9g max_abs_error=%.9g max_relative_error=%.9g\n",
                    pass_prefix, graph_node_count, graph_name, actual.size(),
                    rms_epsilon, max_abs_error, max_relative_error);
    } else {
        std::printf("%s upstream ggml graph compute: %d nodes %s, "
                    "%zu F32 values, max_abs_error=%.9g\n",
                    pass_prefix, graph_node_count, graph_name,
                    actual.size(), max_abs_error);
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    bool lazy_probe = false;
    bool run_partial_backend = false;
    bool scale_softmax = false;
    bool rms_scale_weight = false;
    const char *backend_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lazy-probe") == 0) {
            lazy_probe = true;
        } else if (std::strcmp(argv[i], "--run-partial-backend") == 0) {
            run_partial_backend = true;
        } else if (std::strcmp(argv[i], "--scale-softmax") == 0) {
            scale_softmax = true;
        } else if (std::strcmp(argv[i], "--rms-scale-weight") == 0) {
            rms_scale_weight = true;
        } else if (!backend_path) {
            backend_path = argv[i];
        } else {
            backend_path = nullptr;
            break;
        }
    }
    if (lazy_probe && run_partial_backend) {
        std::fprintf(stderr, "--lazy-probe and --run-partial-backend are mutually exclusive\n");
        return EXIT_FAILURE;
    }
    if (scale_softmax && rms_scale_weight) {
        std::fprintf(stderr, "--scale-softmax and --rms-scale-weight select different graph modes\n");
        return EXIT_FAILURE;
    }
    if (!backend_path) {
        std::fprintf(stderr,
                     "usage: %s [--lazy-probe | --run-partial-backend] "
                     "[--scale-softmax | --rms-scale-weight] "
                     "<path-to-libggml-cuda.dylib>\n",
                     argv[0]);
        return EXIT_FAILURE;
    }

    const int loader_mode = (lazy_probe || run_partial_backend) ? RTLD_LAZY : RTLD_NOW;
    if (lazy_probe) {
        std::fprintf(stderr,
                     "warning: --lazy-probe is diagnostic only for incomplete backend dylibs\n");
    }
    if (run_partial_backend) {
        std::printf("linkage mode: PARTIAL LINKAGE (RTLD_LAZY; diagnostic run, not a complete backend)\n");
    }
    void *cuda_backend_library = dlopen(backend_path, loader_mode | RTLD_GLOBAL);
    if (!cuda_backend_library) {
        print_dlerror("could not load CUDA backend library");
        return EXIT_FAILURE;
    }

    dlerror();
    auto backend_init = reinterpret_cast<CudaBackendInit>(
        dlsym(cuda_backend_library, "ggml_backend_cuda_init"));
    if (!backend_init) {
        print_dlerror("ggml_backend_cuda_init is not exported by the requested library");
        dlclose(cuda_backend_library);
        return EXIT_FAILURE;
    }
    if (lazy_probe) {
        std::printf("PASS lazy backend probe: exported ggml_backend_cuda_init found; "
                    "initializer and GPU were not called\n");
        dlclose(cuda_backend_library);
        return EXIT_SUCCESS;
    }

    constexpr int64_t kScaleNe0 = 17;
    constexpr int64_t kScaleNe1 = 3;
    constexpr int64_t kRmsNe0 = 4096;
    constexpr int64_t kRmsNe1 = 4;
    constexpr float kScale0 = 1.25f;
    constexpr float kScale1 = -0.5f;
    constexpr float kRmsEpsilon = 1.0e-6f;
    const int64_t kNe0 = rms_scale_weight ? kRmsNe0 : kScaleNe0;
    const int64_t kNe1 = rms_scale_weight ? kRmsNe1 : kScaleNe1;
    const size_t kElementCount = static_cast<size_t>(kNe0 * kNe1);

    std::vector<float> input(kElementCount);
    std::vector<float> output(kElementCount, 0.0f);
    std::vector<float> weights(rms_scale_weight ? static_cast<size_t>(kRmsNe0) : 0);
    if (rms_scale_weight) {
        for (int64_t row = 0; row < kNe1; ++row) {
            for (int64_t column = 0; column < kNe0; ++column) {
                const size_t index = static_cast<size_t>(row * kNe0 + column);
                const double c = static_cast<double>(column);
                const double r = static_cast<double>(row);
                input[index] = static_cast<float>(
                    0.31 * std::sin(0.017 * c + 0.73 * r) +
                    0.19 * std::cos(0.0031 * c - 0.41 * r) +
                    0.0015 * static_cast<double>((column * 7 + row * 11) % 29 - 14));
            }
        }
        for (int64_t column = 0; column < kNe0; ++column) {
            const double c = static_cast<double>(column);
            weights[static_cast<size_t>(column)] = static_cast<float>(
                0.72 + 0.23 * std::sin(0.0037 * c) +
                0.07 * std::cos(0.017 * c) +
                0.0005 * static_cast<double>(column % 13));
        }
    } else {
        for (size_t i = 0; i < input.size(); ++i) {
            const int value = static_cast<int>((i * 29u + 7u) % 97u) - 48;
            input[i] = static_cast<float>(value) * 0.03125f +
                       static_cast<float>(i % 5u) * 0.0078125f;
        }
    }

    ggml_init_params init = {};
    init.mem_size = 2 * 1024 * 1024;
    init.mem_buffer = nullptr;
    init.no_alloc = true;
    ggml_context *ctx = ggml_init(init);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        dlclose(cuda_backend_library);
        return EXIT_FAILURE;
    }

    ggml_tensor *source = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNe0, kNe1);
    ggml_tensor *scaled = nullptr;
    ggml_tensor *weight_tensor = nullptr;
    ggml_tensor *result = nullptr;
    if (rms_scale_weight) {
        scaled = source ? ggml_rms_norm(ctx, source, kRmsEpsilon) : nullptr;
        weight_tensor = scaled ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kRmsNe0, 1) : nullptr;
        result = (scaled && weight_tensor) ? ggml_mul(ctx, scaled, weight_tensor) : nullptr;
    } else {
        scaled = source ? ggml_scale(ctx, source, kScale0) : nullptr;
        result = !scaled ? nullptr : (scale_softmax
            ? ggml_soft_max(ctx, scaled)
            : ggml_scale(ctx, scaled, kScale1));
    }
    ggml_cgraph *graph = result ? ggml_new_graph(ctx) : nullptr;
    if (!source || !scaled || !result || !graph) {
        std::fprintf(stderr, "could not create upstream ggml tensors/graph\n");
        ggml_free(ctx);
        dlclose(cuda_backend_library);
        return EXIT_FAILURE;
    }
    ggml_build_forward_expand(graph, result);
    if (!is_expected_graph(graph, scale_softmax, rms_scale_weight)) {
        ggml_free(ctx);
        dlclose(cuda_backend_library);
        return EXIT_FAILURE;
    }

    ggml_backend_t backend = backend_init(0);
    if (!backend) {
        std::fprintf(stderr, "ggml_backend_cuda_init(0) returned null\n");
        ggml_free(ctx);
        dlclose(cuda_backend_library);
        return EXIT_FAILURE;
    }
    std::printf("using upstream backend: %s\n", ggml_backend_name(backend));

    bool ok = true;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor *node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            std::fprintf(stderr, "CUDA backend reports unsupported op %s at node %d\n",
                         ggml_op_name(node->op), i);
            ok = false;
            break;
        }
    }

    ggml_backend_buffer_t buffer = nullptr;
    if (ok) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) {
            std::fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n");
            ok = false;
        }
    }
    if (ok) {
        ggml_backend_tensor_set(source, input.data(), 0, input.size() * sizeof(float));
        if (rms_scale_weight) {
            ggml_backend_tensor_set(weight_tensor, weights.data(), 0,
                                    weights.size() * sizeof(float));
        }
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "ggml_backend_graph_compute failed: status=%d\n",
                         static_cast<int>(status));
            ok = false;
        }
    }
    if (ok) {
        ggml_backend_tensor_get(result, output.data(), 0, output.size() * sizeof(float));
        ok = compare_values(input, output, weights, kScale0, kScale1,
                            ggml_graph_n_nodes(graph), scale_softmax,
                            rms_scale_weight, run_partial_backend);
    }

    if (buffer) {
        ggml_backend_buffer_free(buffer);
    }
    ggml_backend_free(backend);
    ggml_free(ctx);
    dlclose(cuda_backend_library);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
