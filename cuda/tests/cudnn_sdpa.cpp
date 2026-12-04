#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_backend.h>
#include "cudnn_test_float16.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef NVK_TEST_FRONTEND
#include <dlfcn.h>
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

namespace cudnn_frontend {
void *cudnn_dlhandle = nullptr;
}
#endif

namespace {
using Shape = std::array<int64_t, 4>;
enum Role { Q, K, V, O, STATS, SCALE, SEQ_Q, SEQ_KV, MAX, SUM_EXP, SEED, OFFSET, RNG_DUMP, ROLE_COUNT };
constexpr int B = 2, H = 4, HK = 1, HV = 2, SQ = 5, SK = 257, D = 32;
constexpr int guard = 32;
constexpr unsigned char canary = 0xa5;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }
void check(cudnnStatus_t status) { require(status == CUDNN_STATUS_SUCCESS, cudnnGetErrorString(status)); }

struct Buffer {
    void *data{};
    explicit Buffer(size_t bytes) { if (bytes) check(cudaMalloc(&data, bytes)); }
    ~Buffer() { if (data) cudaFree(data); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

struct Tensor {
    Shape dim, stride;
    cudnnDataType_t type;
    size_t width;
    std::vector<unsigned char> host, expected;
    Buffer buffer;

    Tensor(Shape shape, cudnnDataType_t data_type, size_t element_bytes)
        : Tensor(shape, data_type, element_bytes, ((shape[3] + 7) / 8) * 8 + 8) {}

    Tensor(Shape shape, cudnnDataType_t data_type, size_t element_bytes, int64_t row_stride)
        : dim(shape), stride{shape[1] * shape[2] * row_stride,
                             shape[2] * row_stride, row_stride, 1},
          type(data_type), width(element_bytes),
          host(2 * guard + stride[0] * dim[0] * width, canary), expected(host),
          buffer(host.size()) {}
    void *data() const { return static_cast<unsigned char *>(buffer.data) + guard; }
    size_t offset(int b, int h, int s, int d) const {
        return guard + width * (b * stride[0] + h * stride[1] + s * stride[2] + d);
    }
    void write(std::vector<unsigned char> &bytes, size_t at, float value) const {
        if (type == CUDNN_DATA_FLOAT)
            std::memcpy(&bytes[at], &value, sizeof(value));
        else {
            const uint16_t bits = cudnn_test_encode16(type, value);
            std::memcpy(&bytes[at], &bits, sizeof(bits));
        }
    }
    float read(const std::vector<unsigned char> &bytes, size_t at) const {
        if (type == CUDNN_DATA_FLOAT) {
            float value;
            std::memcpy(&value, &bytes[at], sizeof(value));
            return value;
        }
        uint16_t bits;
        std::memcpy(&bits, &bytes[at], sizeof(bits));
        return cudnn_test_decode16(type, bits);
    }
    void upload() { check(cudaMemcpy(buffer.data, host.data(), host.size(), cudaMemcpyHostToDevice)); }
    void verify(bool output, bool allow_one_ulp = false, const char *label = "attention output") const {
        std::vector<unsigned char> actual(host.size());
        check(cudaMemcpy(actual.data(), buffer.data, actual.size(), cudaMemcpyDeviceToHost));
        if (!output) {
            require(actual == host, "input or padding was overwritten");
            return;
        }
        auto comparison = actual;
        for (int b = 0; b < dim[0]; ++b)
            for (int h = 0; h < dim[1]; ++h)
                for (int s = 0; s < dim[2]; ++s)
                    for (int d = 0; d < dim[3]; ++d) {
                        const size_t at = offset(b, h, s, d);
                        const float got = read(actual, at), want = read(expected, at);
                        float tolerance = 2e-4f + 2e-5f * std::abs(want);
                        if (allow_one_ulp && type == CUDNN_DATA_HALF && std::isfinite(want)) {
                            const uint16_t magnitude_bits = cudnn_test_encode16(type, std::abs(want)) & 0x7fff;
                            if (magnitude_bits < 0x7bff) {
                                const float rounded = cudnn_test_decode16(type, magnitude_bits);
                                const float next = cudnn_test_decode16(type, magnitude_bits + 1);
                                tolerance = std::max(tolerance, next - rounded);
                            }
                        }
                        if (got != want && !(std::abs(got - want) <= tolerance)) {
                            std::fprintf(stderr, "%s (%d,%d,%d,%d) got %.9g expected %.9g\n", label,
                                         b, h, s, d, got, want);
                            throw std::runtime_error(label);
                        }
                        std::copy_n(expected.begin() + at, width, comparison.begin() + at);
                    }
        require(comparison == expected, label);
    }
};

struct Session {
    cudaStream_t stream{};
    cudnnHandle_t handle{};
    Session() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudnnCreate(&handle));
        check(cudnnSetStream(handle, stream));
    }
    ~Session() { cudnnDestroy(handle); cudaStreamDestroy(stream); }
};

struct Band {
    bool bottom_right = false;
    int left = -1;
    int right = -1;
};

struct Dropout {
    float probability = 0.0f;
    uint64_t seed = UINT64_C(0x31f0a6549b008cf2);
    uint64_t offset = 7;
    bool dump = false;
};

// Independent host reference for the SDK's logical row-major Philox mapping.
uint32_t philox_word(uint64_t seed, uint64_t index) {
    std::array<uint32_t, 4> c{(uint32_t)(index / 4), (uint32_t)(index >> 34), 0, 0};
    uint32_t k0 = seed, k1 = seed >> 32;
    for (int i = 0; i < 10; ++i) {
        const uint64_t a = UINT64_C(0xd2511f53) * c[0], b = UINT64_C(0xcd9e8d57) * c[2];
        c = {(uint32_t)(b >> 32) ^ c[1] ^ k0, (uint32_t)b,
             (uint32_t)(a >> 32) ^ c[3] ^ k1, (uint32_t)a};
        k0 += UINT32_C(0x9e3779b9);
        k1 += UINT32_C(0xbb67ae85);
    }
    return c[index % 4];
}

struct Data {
    const Band band;
    Dropout dropout;
    const bool stats, padding, log2, scale_on_device, score_stats, bias_enabled;
    const bool round_bias_probabilities, all_keys_masked_head, all_keys_masked_row;
    const bool empty_leading_tile_head;
    bool sink_enabled = false;
    const float scale;
    const int dv, sq, sk, hk, hv;
    const std::array<int32_t, B> q_len;
    const std::array<int64_t, B> kv_len;
    Tensor q, k, v, o, stats_out, scale_in, q_lengths, kv_lengths, max_out, sum_out;
    Tensor seed_in, offset_in, rng_dump, bias;
    std::unique_ptr<Tensor> sink;
    const std::array<Tensor *, ROLE_COUNT> tensors;

    Data(cudnnDataType_t storage, int value_depth, float scale_value, bool generate_stats,
         bool mask_padding, bool log2_stats, bool device_scale, bool score_outputs = false,
         Band diagonal = {}, std::array<int64_t, B> lengths = {213, 179}, int queries = SQ,
         int key_heads = HK, int value_heads = HV, Dropout dropout_value = {},
         bool additive_bias = false, Shape bias_shape = {1, H, 1, SK},
         cudnnDataType_t bias_storage = CUDNN_DATA_FLOAT, int key_length = SK,
         bool all_keys_masked_head = false, bool round_bias_probabilities = false,
         bool all_keys_masked_row = false, bool empty_leading_tile_head = false,
         int64_t bias_row_stride = 0)
        : band(diagonal), dropout(dropout_value), stats(generate_stats), padding(mask_padding), log2(log2_stats),
          scale_on_device(device_scale), score_stats(score_outputs), bias_enabled(additive_bias),
          round_bias_probabilities(round_bias_probabilities), all_keys_masked_head(all_keys_masked_head),
          all_keys_masked_row(all_keys_masked_row), empty_leading_tile_head(empty_leading_tile_head),
          scale(scale_value), dv(value_depth), sq(queries), sk(key_length), hk(key_heads), hv(value_heads),
          q_len{sq, sq - 2}, kv_len(lengths),
          q({B, H, sq, D}, storage, storage == CUDNN_DATA_FLOAT ? 4 : 2),
          k({B, hk, key_length, D}, storage, q.width), v({B, hv, key_length, dv}, storage, q.width),
          o({B, H, sq, dv}, storage, q.width), stats_out({B, H, sq, 1}, CUDNN_DATA_FLOAT, 4),
          scale_in({1, 1, 1, 1}, CUDNN_DATA_FLOAT, 4),
          q_lengths({B, 1, 1, 1}, CUDNN_DATA_INT32, 4),
          kv_lengths({B, 1, 1, 1}, CUDNN_DATA_INT64, 8),
          max_out({B, H, sq, 1}, CUDNN_DATA_FLOAT, 4), sum_out({B, H, sq, 1}, CUDNN_DATA_FLOAT, 4),
          seed_in({1, 1, 1, 1}, CUDNN_DATA_INT64, 8), offset_in({1, 1, 1, 1}, CUDNN_DATA_INT64, 8),
          rng_dump(dropout.dump ? Shape{B, H, sq, key_length} : Shape{1, 1, 1, 1}, CUDNN_DATA_FLOAT, 4),
          bias(bias_shape, bias_storage, bias_storage == CUDNN_DATA_FLOAT ? 4 : 2,
               bias_row_stride > 0 ? bias_row_stride : ((bias_shape[3] + 7) / 8) * 8 + 8),
          tensors{&q, &k, &v, &o, &stats_out, &scale_in, &q_lengths, &kv_lengths, &max_out, &sum_out,
                  &seed_in, &offset_in, &rng_dump} {
        for (int role : {Q, K, V}) {
            auto &tensor = *tensors[role];
            for (int b = 0; b < tensor.dim[0]; ++b)
                for (int h = 0; h < tensor.dim[1]; ++h)
                    for (int s = 0; s < tensor.dim[2]; ++s)
                        for (int d = 0; d < tensor.dim[3]; ++d) {
                            const int sample = (b * 17 + h * 31 + s * 23 + d * 19 + role * 43) % 211;
                            const float value = (sample - 105) * (role == V ? 0.01f : 0.0625f) +
                                                (role == V ? 0.0f : 3.0f);
                            tensor.write(tensor.host, tensor.offset(b, h, s, d), value);
                        }
        }
        for (int b = 0; b < B; ++b) {
            std::memcpy(&q_lengths.host[q_lengths.offset(b, 0, 0, 0)], &q_len[b], sizeof(q_len[b]));
            std::memcpy(&kv_lengths.host[kv_lengths.offset(b, 0, 0, 0)], &kv_len[b], sizeof(kv_len[b]));
        }
        scale_in.write(scale_in.host, scale_in.offset(0, 0, 0, 0), scale);
        std::memcpy(&seed_in.host[seed_in.offset(0, 0, 0, 0)], &dropout.seed, sizeof(dropout.seed));
        std::memcpy(&offset_in.host[offset_in.offset(0, 0, 0, 0)], &dropout.offset, sizeof(dropout.offset));
        for (int b = 0; b < bias.dim[0]; ++b)
            for (int h = 0; h < bias.dim[1]; ++h)
                for (int s = 0; s < bias.dim[2]; ++s)
                    for (int d = 0; d < bias.dim[3]; ++d) {
                        const int sample = (b * 17 + h * 13 + s * 7 + d * 5) % 31;
                        const bool masked_head = all_keys_masked_head && h == 0;
                        const bool masked_row = all_keys_masked_row && h == 1 && s == 0;
                        const bool empty_leading_tile = empty_leading_tile_head && h == 1 &&
                            d < bias.dim[3] / 2;
                        const float value = masked_head || masked_row || empty_leading_tile
                            ? -std::numeric_limits<float>::infinity() : (sample - 15) * 0.00390625f;
                        bias.write(bias.host, bias.offset(b, h, s, d), value);
                    }
        for (auto *tensor : tensors) tensor->upload();
        bias.upload();
        make_reference();
    }
    void make_reference() {
        std::vector<unsigned char> quantized_probability(q.width);
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < H; ++h)
                for (int s = 0; s < sq; ++s) {
                    const auto [first, last] = key_range(b, s);
                    std::vector<double> scores(sk);
                    double maximum = sink_enabled
                        ? sink->read(sink->host, sink->offset(0, h, 0, 0))
                        : -std::numeric_limits<double>::infinity();
                    for (int key = first; key < last; ++key) {
                        for (int d = 0; d < D; ++d) {
                            const double a = q.read(q.host, q.offset(b, h, s, d));
                            const double z = k.read(k.host, k.offset(b, h / (H / hk), key, d));
                            scores[key] += a * z;
                        }
                        scores[key] *= scale;
                        if (bias_enabled)
                            scores[key] += bias.read(bias.host, bias.offset(
                                bias.dim[0] == 1 ? 0 : b, bias.dim[1] == 1 ? 0 : h,
                                bias.dim[2] == 1 ? 0 : s, bias.dim[3] == 1 ? 0 : key));
                        maximum = std::max(maximum, scores[key]);
                    }
                    const bool all_masked = maximum == -std::numeric_limits<double>::infinity();
                    double sum = 0.0;
                    if (!all_masked)
                        for (int key = first; key < last; ++key) {
                            scores[key] = std::exp(scores[key] - maximum);
                            sum += scores[key];
                        }
                    if (!all_masked && sink_enabled)
                        sum += std::exp(sink->read(sink->host, sink->offset(0, h, 0, 0)) - maximum);
                    double lse = all_masked ? maximum : maximum + std::log(sum);
                    if (log2) lse *= std::log2(std::exp(1.0));
                    stats_out.write(stats_out.expected, stats_out.offset(b, h, s, 0), (float)lse);
                    max_out.write(max_out.expected, max_out.offset(b, h, s, 0), (float)maximum);
                    sum_out.write(sum_out.expected, sum_out.offset(b, h, s, 0), (float)sum);
                    if (dropout.dump)
                        for (int key = 0; key < sk; ++key)
                            rng_dump.write(rng_dump.expected, rng_dump.offset(b, h, s, key),
                                           keep(b, h, s, key) ? 1.0f : 0.0f);
                    if (all_masked) {
                        for (int d = 0; d < dv; ++d)
                            o.write(o.expected, o.offset(b, h, s, d), 0.0f);
                        continue;
                    }
                    for (int key = first; key < last; ++key) {
                        scores[key] *= dropout_multiplier(b, h, s, key);
                        if (bias_enabled && round_bias_probabilities) {
                            q.write(quantized_probability, 0, (float)(scores[key] / sum));
                            scores[key] = q.read(quantized_probability, 0);
                        }
                    }
                    for (int d = 0; d < dv; ++d) {
                        double value = 0.0;
                        for (int key = first; key < last; ++key)
                            value += scores[key] * v.read(v.host, v.offset(b, h / (H / hv), key, d));
                        const double denominator = bias_enabled && round_bias_probabilities ? 1.0 : sum;
                        o.write(o.expected, o.offset(b, h, s, d),
                                first < last ? (float)(value / denominator) : 0.0f);
                    }
                }
    }
    bool keep(int batch, int head, int query, int key) const {
        if (dropout.probability == 0.0f) return true;
        if (dropout.probability == 1.0f) return false;
        const uint64_t index = (((uint64_t)batch * H + head) * sq + query) * sk + key;
        const float keep_probability = 1.0f - dropout.probability;
        const uint64_t reject = (uint64_t)((1.0 - keep_probability) * 4294967296.0);
        return (uint64_t)philox_word(dropout.seed, dropout.offset + index) >= reject;
    }
    float dropout_multiplier(int batch, int head, int query, int key) const {
        return keep(batch, head, query, key) ? 1.0f / (1.0f - dropout.probability) : 0.0f;
    }
    void advance_dropout_offset(uint64_t offset) {
        dropout.offset = offset;
        std::memcpy(&offset_in.host[offset_in.offset(0, 0, 0, 0)], &offset, sizeof(offset));
        offset_in.upload();
        make_reference();
    }
    void enable_sink() {
        require(!sink_enabled, "attention sink enabled twice");
        sink_enabled = true;
        sink = std::make_unique<Tensor>(Shape{1, H, 1, 1}, CUDNN_DATA_FLOAT, 4, 1);
        for (int h = 0; h < H; ++h)
            sink->write(sink->host, sink->offset(0, h, 0, 0), (h - 1.5f) * 0.5f);
        sink->upload();
        make_reference();
    }
    std::array<int, 2> key_range(int batch, int query) const {
        const int valid_q = padding ? q_len[batch] : sq;
        const int valid_kv = padding ? static_cast<int>(kv_len[batch]) : sk;
        const int diagonal = query + (band.bottom_right ? valid_kv - valid_q : 0);
        const int first = band.left >= 0 ? std::max(0, diagonal - band.left + 1) : 0;
        const int last = query < valid_q ? valid_kv : 0;
        return {first, band.right >= 0 ? std::min(last, diagonal + band.right + 1) : last};
    }
    void reset_outputs() {
        o.upload();
        stats_out.upload();
        max_out.upload();
        sum_out.upload();
        rng_dump.upload();
    }
    bool present(int role) const {
        return role < STATS || (role == STATS && stats) || (role == SCALE && scale_on_device) ||
               (role >= SEQ_Q && role <= SEQ_KV && padding) ||
               ((role == SEED || role == OFFSET) && dropout.probability > 0.0f) ||
               (role == RNG_DUMP && dropout.dump);
    }
    void verify() const {
        for (int role = 0; role < ROLE_COUNT; ++role) {
            const bool output = role == O || (role == STATS && stats) ||
                                ((role == MAX || role == SUM_EXP) && score_stats) ||
                                (role == RNG_DUMP && dropout.dump);
            tensors[role]->verify(output, (bias_enabled || sink_enabled) &&
                                  tensors[role]->type == CUDNN_DATA_HALF && role == O);
        }
        bias.verify(false);
        if (sink_enabled) sink->verify(false);
        if (all_keys_masked_head || all_keys_masked_row) {
            std::vector<unsigned char> actual(o.host.size());
            check(cudaMemcpy(actual.data(), o.buffer.data, actual.size(), cudaMemcpyDeviceToHost));
            const std::array<unsigned char, 4> zero{};
            for (int b = 0; b < B; ++b)
                if (all_keys_masked_head)
                    for (int s = 0; s < sq; ++s)
                        for (int d = 0; d < dv; ++d)
                            require(std::memcmp(actual.data() + o.offset(b, 0, s, d), zero.data(), o.width) == 0,
                                    "fully masked attention head was not exact zero");
            if (all_keys_masked_row)
                for (int b = 0; b < B; ++b)
                    for (int d = 0; d < dv; ++d)
                        require(std::memcmp(actual.data() + o.offset(b, 1, 0, d), zero.data(), o.width) == 0,
                                "fully masked attention row was not exact zero");
        }
    }
};

template <class TestData, class Execute>
void execute_and_capture(const Session &session, TestData &data, Execute execute, size_t nodes = 0) {
    execute();
    check(cudaStreamSynchronize(session.stream));
    data.verify();
    data.reset_outputs();
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(session.stream, cudaStreamCaptureModeThreadLocal));
    execute();
    check(cudaStreamEndCapture(session.stream, &graph));
    if (nodes) {
        size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count));
        require(count == nodes, "unexpected number of captured SDPA training kernels");
    }
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, session.stream));
    check(cudaStreamSynchronize(session.stream));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    data.verify();
}

struct Gradients {
    enum { DQ, DK, DV, DOUT, COUNT };
    const bool fused;
    const bool bias_enabled;
    const bool sink_enabled;
    const bool negative_sink_vjp;
    Tensor dq, dk, dv, dout, dbias;
    std::unique_ptr<Tensor> dsink;
    std::array<Tensor *, COUNT> tensors;

    Gradients(Data &a, bool fused_graph, bool device_saved = false, bool packed_dbias = false,
              bool negative_native_sink_vjp = false)
        : fused(fused_graph), bias_enabled(a.bias_enabled), sink_enabled(a.sink_enabled),
          negative_sink_vjp(negative_native_sink_vjp),
          dq(a.q.dim, a.q.type, a.q.width, a.q.stride[2] + 8),
          dk(a.k.dim, a.k.type, a.k.width, a.k.stride[2] + 16),
          dv(a.v.dim, a.v.type, a.v.width, a.v.stride[2] + 24),
          dout(a.o.dim, a.o.type, a.o.width, a.o.stride[2] + 8),
          dbias(a.bias.dim, a.bias.type, a.bias.width,
                packed_dbias ? a.bias.stride[2] : a.bias.stride[2] + 16),
          dsink(a.sink_enabled
                    ? std::make_unique<Tensor>(Shape{1, H, 1, 1}, CUDNN_DATA_FLOAT, 4, 1)
                    : nullptr),
          tensors{&dq, &dk, &dv, &dout} {
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < H; ++h)
                for (int s = 0; s < a.sq; ++s)
                    for (int d = 0; d < a.dv; ++d) {
                        const float weight = ((b * 13 + h * 11 + s * 5 + d * 3) % 31 - 15) * 0.03125f;
                        dout.write(dout.host, dout.offset(b, h, s, d), weight);
                    }
        dout.upload();
        reset_outputs();
        make_reference(a);
        if (device_saved) {
            // Bias backward uses the GPU-produced O/LSE in place and checks them against expected below.
            if (!a.bias_enabled && !a.sink_enabled)
                for (auto *saved : {&a.o, &a.stats_out})
                    check(cudaMemcpy(saved->host.data(), saved->buffer.data, saved->host.size(),
                                     cudaMemcpyDeviceToHost));
        } else if (!fused) {
            a.o.host = a.o.expected;
            a.stats_out.host = a.stats_out.expected;
            a.o.upload();
            a.stats_out.upload();
        }
    }

    void make_reference(const Data &a) {
        std::array<std::vector<double>, 4> accum;
        std::array<double, H> sink_accum{};
        for (size_t role = 0; role < DOUT; ++role)
            accum[role].resize(tensors[role]->host.size() / tensors[role]->width);
        if (a.bias_enabled)
            accum[3].resize(dbias.host.size() / dbias.width);
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < H; ++h)
                for (int s = 0; s < a.sq; ++s) {
                    const int kh = h / (H / a.hk), vh = h / (H / a.hv);
                    const auto [first, last] = a.key_range(b, s);
                    const double lse = a.stats_out.read(a.stats_out.expected, a.stats_out.offset(b, h, s, 0));
                    if (lse == -std::numeric_limits<double>::infinity()) continue;
                    double delta = 0.0;
                    for (int d = 0; d < a.dv; ++d)
                        delta += (double)dout.read(dout.host, dout.offset(b, h, s, d)) *
                                 a.o.read(a.o.expected, a.o.offset(b, h, s, d));
                    if (a.sink_enabled) {
                        const double sink_value = a.sink->read(a.sink->host, a.sink->offset(0, h, 0, 0));
                        // Frontend 1.33 CompositeSDPABackwardNode emits the vendor graph sign,
                        // reduce(+exp(sink - stats) * dot(dO, O)); native Backend SDPA BWD
                        // uses the mathematical VJP with the opposite sign.
                        sink_accum[h] += (negative_sink_vjp ? -1.0 : 1.0) *
                                         std::exp(sink_value - lse) * delta;
                    }

                    for (int t = first; t < last; ++t) {
                        double score = 0.0, dprob = 0.0;
                        for (int d = 0; d < D; ++d)
                            score += (double)a.q.read(a.q.host, a.q.offset(b, h, s, d)) *
                                     a.k.read(a.k.host, a.k.offset(b, kh, t, d));
                        score *= a.scale;
                        if (a.bias_enabled)
                            score += a.bias.read(a.bias.host, a.bias.offset(
                                a.bias.dim[0] == 1 ? 0 : b, a.bias.dim[1] == 1 ? 0 : h,
                                a.bias.dim[2] == 1 ? 0 : s, a.bias.dim[3] == 1 ? 0 : t));
                        const double prob = std::exp(score - lse);
                        const double mask = a.dropout_multiplier(b, h, s, t);
                        for (int d = 0; d < a.dv; ++d) {
                            const double g = dout.read(dout.host, dout.offset(b, h, s, d));
                            dprob += g * a.v.read(a.v.host, a.v.offset(b, vh, t, d));
                            accum[DV][dv.offset(b, vh, t, d) / dv.width] += prob * mask * g;
                        }
                        const double dbias_value = prob * (dprob * mask - delta);
                        const double dscore = a.scale * dbias_value;
                        if (a.bias_enabled) {
                            const size_t offset = dbias.offset(
                                a.bias.dim[0] == 1 ? 0 : b, a.bias.dim[1] == 1 ? 0 : h,
                                a.bias.dim[2] == 1 ? 0 : s, a.bias.dim[3] == 1 ? 0 : t);
                            accum[3][offset / dbias.width] += dbias_value;
                        }
                        for (int d = 0; d < D; ++d) {
                            accum[DQ][dq.offset(b, h, s, d) / dq.width] +=
                                dscore * a.k.read(a.k.host, a.k.offset(b, kh, t, d));
                            accum[DK][dk.offset(b, kh, t, d) / dk.width] +=
                                dscore * a.q.read(a.q.host, a.q.offset(b, h, s, d));
                        }
                    }
                }
        for (size_t role = 0; role < accum.size(); ++role) {
            if (role == 3 && !a.bias_enabled) continue;
            auto &tensor = role == 3 ? dbias : *tensors[role];
            for (int b = 0; b < tensor.dim[0]; ++b)
                for (int h = 0; h < tensor.dim[1]; ++h)
                    for (int s = 0; s < tensor.dim[2]; ++s)
                        for (int d = 0; d < tensor.dim[3]; ++d) {
                            const size_t at = tensor.offset(b, h, s, d);
                            tensor.write(tensor.expected, at, (float)accum[role][at / tensor.width]);
                        }
        }
        if (a.sink_enabled) {
            bool nonzero = false;
            for (int h = 0; h < H; ++h) {
                const size_t at = dsink->offset(0, h, 0, 0);
                dsink->write(dsink->expected, at, (float)sink_accum[h]);
                nonzero = nonzero || sink_accum[h] != 0.0;
            }
            require(nonzero, "sink backward oracle produced only zero gradients");
        }
    }

    void reset_outputs() {
        for (size_t role = 0; role < DOUT; ++role)
            tensors[role]->upload();
        if (bias_enabled) dbias.upload();
        if (sink_enabled) dsink->upload();
    }

    void verify() const {
        const char *labels[] = {"dQ", "dK", "dV"};
        for (size_t role = 0; role < DOUT; ++role)
            tensors[role]->verify(true, false, labels[role]);
        tensors[DOUT]->verify(false);
        if (bias_enabled) dbias.verify(true, false, "dBias");
        if (sink_enabled) dsink->verify(true, false, "dSink");
    }
};

#ifndef NVK_TEST_FRONTEND
struct Descriptor {
    cudnnBackendDescriptor_t value{};
    ~Descriptor() { if (value) cudnnBackendDestroyDescriptor(value); }
    void create(cudnnBackendDescriptorType_t type) {
        check(cudnnBackendCreateDescriptor(type, &value));
    }
    void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
             const void *element, int64_t count = 1) {
        check(cudnnBackendSetAttribute(value, name, type, count, element));
    }
    void finalize() { check(cudnnBackendFinalize(value)); }
};

void describe_tensor(Descriptor &desc, const Shape &dim, const Shape &stride,
                     cudnnDataType_t type, int64_t uid, bool is_virtual, bool by_value) {
    const int64_t alignment = 16;
    desc.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    desc.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &type);
    desc.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, dim.data(), 4);
    desc.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, stride.data(), 4);
    desc.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
    desc.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment);
    if (is_virtual)
        desc.set(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, &is_virtual);
    if (by_value)
        desc.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, &by_value);
    desc.finalize();
}

struct BandGraph {
    Descriptor fill, left, right;
    std::array<Descriptor, 3> score;
    Descriptor right_op, left_op, graph;
    float fill_value = -std::numeric_limits<float>::infinity();
    float left_value = 0;
    int32_t right_value = 0;
    const std::array<int64_t, 3> uids{200, 201, 202};

    void build(const Data &data, const std::array<Descriptor, ROLE_COUNT> &tensors,
               std::vector<int64_t> &bound_uids, std::vector<void *> &addresses) {
        const Shape scalar{1, 1, 1, 1}, score_shape{B, H, data.sq, data.sk};
        const Shape score_stride{H * data.sq * data.sk, data.sq * data.sk, data.sk, 1};
        for (size_t i = 0; i < score.size(); ++i)
            describe_tensor(score[i], score_shape, score_stride, CUDNN_DATA_FLOAT, uids[i], true, false);
        const auto bind = [&](Descriptor &desc, cudnnDataType_t type, int64_t uid, void *value) {
            describe_tensor(desc, scalar, scalar, type, uid, false, true);
            bound_uids.push_back(uid);
            addresses.push_back(value);
        };
        left_value = (float)data.band.left;
        right_value = data.band.right;
        bind(fill, CUDNN_DATA_FLOAT, 210, &fill_value);
        bind(left, CUDNN_DATA_FLOAT, 211, &left_value);
        bind(right, CUDNN_DATA_INT32, 212, &right_value);
        const auto make_band = [&](Descriptor &op, cudnnPointwiseMode_t mode, size_t from,
                                   const Descriptor &bound, cudnnBackendAttributeName_t attr) {
            op.create(CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &score[from].value);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &score[from + 1].value);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &fill.value);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE, CUDNN_TYPE_POINTWISE_MODE, &mode);
            op.set(attr, CUDNN_TYPE_BACKEND_DESCRIPTOR, &bound.value);
            if (data.band.bottom_right) {
                require(data.padding, "test needs per-batch lengths for bottom-right alignment");
                op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC,
                       CUDNN_TYPE_BACKEND_DESCRIPTOR, &tensors[SEQ_Q].value);
                op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC,
                       CUDNN_TYPE_BACKEND_DESCRIPTOR, &tensors[SEQ_KV].value);
            }
            op.finalize();
        };
        make_band(right_op, CUDNN_POINTWISE_CMP_GE, 0, right,
                  CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC);
        make_band(left_op, CUDNN_POINTWISE_CMP_GT, 1, left,
                  CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC);
        const cudnnBackendDescriptor_t reversed[] = {left_op.value, right_op.value};
        graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, reversed, 2);
        graph.finalize();
    }

    void attach(Descriptor &sdpa, bool backward) const {
        sdpa.set(backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH,
                 CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value);
        sdpa.set(backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_INPUT_UID : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID,
                 CUDNN_TYPE_INT64, &uids.front());
        sdpa.set(backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID,
                 CUDNN_TYPE_INT64, &uids.back());
    }
};

struct ScoreBiasGraph {
    static constexpr int64_t score_uid = 300;
    static constexpr int64_t bias_uid = 301;
    static constexpr int64_t result_uid = 302;
    Descriptor score, bias, result, pointwise, operation, graph;

    void build(const Data &data) {
        const Shape shape{B, H, data.sq, data.sk};
        const Shape stride{H * data.sq * data.sk, data.sq * data.sk, data.sk, 1};
        describe_tensor(score, shape, stride, CUDNN_DATA_FLOAT, score_uid, true, false);
        describe_tensor(bias, data.bias.dim, data.bias.stride, data.bias.type, bias_uid, false, false);
        describe_tensor(result, shape, stride, CUDNN_DATA_FLOAT, result_uid, true, false);

        const cudnnPointwiseMode_t mode = CUDNN_POINTWISE_ADD;
        const cudnnDataType_t compute = CUDNN_DATA_FLOAT;
        pointwise.create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
        pointwise.set(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, &mode);
        pointwise.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, &compute);
        pointwise.finalize();

        const float alpha = 1.0f;
        operation.create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
        operation.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, &pointwise.value);
        operation.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, &score.value);
        operation.set(CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, &bias.value);
        operation.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, &result.value);
        operation.set(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1, CUDNN_TYPE_FLOAT, &alpha);
        operation.set(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2, CUDNN_TYPE_FLOAT, &alpha);
        operation.finalize();

        graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                  &operation.value);
        graph.finalize();
    }

    void attach(Descriptor &sdpa, bool backward) const {
        sdpa.set(backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH
                          : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH,
                 CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value);
        const int64_t input_uid = score_uid, output_uid = result_uid;
        sdpa.set(backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_INPUT_UID
                          : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID,
                 CUDNN_TYPE_INT64, &input_uid);
        sdpa.set(backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID
                          : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID,
                 CUDNN_TYPE_INT64, &output_uid);
    }
};

void run_backend(const Session &session, Data &data, Gradients *gradients = nullptr) {
    std::array<Descriptor, ROLE_COUNT> tensors;
    std::vector<void *> addresses;
    std::vector<int64_t> uids;
    const std::array<cudnnBackendAttributeName_t, SEQ_KV + 1> names{
        CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC,
        CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC,
        CUDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC,
        CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC, CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC};
    const std::array<cudnnBackendAttributeName_t, SEQ_KV + 1> backward_names{
        CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_KDESC,
        CUDNN_ATTR_OPERATION_SDPA_BWD_VDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_ODESC,
        CUDNN_ATTR_OPERATION_SDPA_BWD_STATSDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_SCALEDESC,
        CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_QDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KVDESC};
    const bool run_forward = !gradients || gradients->fused;
    const bool virtual_saved = gradients && gradients->fused;
    const bool reject_log2 = virtual_saved && data.log2;
    BandGraph band;
    ScoreBiasGraph score_bias;
    Descriptor scores, probabilities, softmax, sink_tensor, dsink_tensor;
    std::array<Descriptor, Gradients::COUNT> gradient_tensors;
    Descriptor dbias_tensor;
    const bool windowed = data.band.left >= 0 && data.band.right >= 0;
    Descriptor op, backward, graph, engine, config, plan, pack;
    if (run_forward) {
        op.create(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
        require(cudnnBackendFinalize(op.value) != CUDNN_STATUS_SUCCESS, "missing Q/K/V/O accepted");
    }
    if (gradients) {
        backward.create(CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR);
        require(cudnnBackendFinalize(backward.value) != CUDNN_STATUS_SUCCESS, "incomplete backward accepted");
    }
    if (data.bias_enabled) score_bias.build(data);
    for (int role = 0; role < ROLE_COUNT; ++role) {
        if (!data.present(role) || (role == RNG_DUMP && !run_forward)) continue;
        const auto &t = *data.tensors[role];
        auto &desc = tensors[role];
        const int64_t uid = 100 + role;
        const bool is_virtual = virtual_saved && (role == O || role == STATS);
        describe_tensor(desc, t.dim, t.stride, t.type, uid, is_virtual, false);
        if (role <= SEQ_KV) {
            if (run_forward && !(reject_log2 && role == STATS) &&
                !(data.sink_enabled && role == STATS))
                op.set(names[role], CUDNN_TYPE_BACKEND_DESCRIPTOR, &desc.value);
            if (gradients)
                backward.set(backward_names[role], CUDNN_TYPE_BACKEND_DESCRIPTOR, &desc.value);
        } else if (role == RNG_DUMP) {
            op.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_RNG_DUMP_DESC,
                   CUDNN_TYPE_BACKEND_DESCRIPTOR, &desc.value);
        } else {
            if (run_forward)
                op.set(role == SEED ? CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_SEED_DESC
                                    : CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_OFFSET_DESC,
                       CUDNN_TYPE_BACKEND_DESCRIPTOR, &desc.value);
            if (gradients)
                backward.set(role == SEED ? CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SEED_DESC
                                          : CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_OFFSET_DESC,
                             CUDNN_TYPE_BACKEND_DESCRIPTOR, &desc.value);
        }
        if (!is_virtual) {
            addresses.push_back(t.data());
            uids.push_back(uid);
        }
    }
    if (windowed) {
        band.build(data, tensors, uids, addresses);
        if (run_forward) band.attach(op, false);
        if (gradients) band.attach(backward, true);
    }
    if (data.bias_enabled) {
        addresses.push_back(data.bias.data());
        uids.push_back(ScoreBiasGraph::bias_uid);
        if (run_forward) score_bias.attach(op, false);
        if (gradients) score_bias.attach(backward, true);
    }
    if (data.sink_enabled) {
        const auto &sink = *data.sink;
        const int64_t sink_uid = 226;
        describe_tensor(sink_tensor, sink.dim, sink.stride, CUDNN_DATA_FLOAT, sink_uid, false, false);
        addresses.push_back(sink.data());
        uids.push_back(sink_uid);
        if (run_forward) {
            const Shape shape{B, H, data.sq, data.sk};
            const Shape stride{H * data.sq * data.sk, data.sq * data.sk, data.sk, 1};
            describe_tensor(scores, shape, stride, CUDNN_DATA_FLOAT, 400, true, false);
            describe_tensor(probabilities, shape, stride, CUDNN_DATA_FLOAT, 401, true, false);
            softmax.create(CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR);
            softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &scores.value);
            softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &probabilities.value);
            softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_SINK_DESC,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR, &sink_tensor.value);
            if (data.stats)
                softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC,
                            CUDNN_TYPE_BACKEND_DESCRIPTOR, &tensors[STATS].value);
            softmax.finalize();
            op.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC,
                   CUDNN_TYPE_BACKEND_DESCRIPTOR, &softmax.value);
        }
        if (gradients) {
            backward.set(CUDNN_ATTR_OPERATION_SDPA_BWD_SINK_DESC,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, &sink_tensor.value);
            const auto &tensor = *gradients->dsink;
            const int64_t dsink_uid = 227;
            describe_tensor(dsink_tensor, tensor.dim, tensor.stride, tensor.type,
                            dsink_uid, false, false);
            backward.set(CUDNN_ATTR_OPERATION_SDPA_BWD_DSINK_DESC,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, &dsink_tensor.value);
            addresses.push_back(tensor.data());
            uids.push_back(dsink_uid);
        }
    }
    if (reject_log2) {
        const Shape shape{B, H, data.sq, data.sk}, stride{H * data.sq * data.sk, data.sq * data.sk, data.sk, 1};
        describe_tensor(scores, shape, stride, CUDNN_DATA_FLOAT, 300, true, false);
        describe_tensor(probabilities, shape, stride, CUDNN_DATA_FLOAT, 301, true, false);
        const bool log2 = true;
        softmax.create(CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR);
        softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &scores.value);
        softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &probabilities.value);
        softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &tensors[STATS].value);
        softmax.set(CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2, CUDNN_TYPE_BOOLEAN, &log2);
        softmax.finalize();
        op.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &softmax.value);
    }
    if (run_forward) {
        if (data.dropout.probability > 0.0f)
            op.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_PROBABILITY,
                   CUDNN_TYPE_FLOAT, &data.dropout.probability);
        op.finalize();
    }
    if (gradients) {
        const std::array<cudnnBackendAttributeName_t, Gradients::COUNT> names{
            CUDNN_ATTR_OPERATION_SDPA_BWD_DQDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_DKDESC,
            CUDNN_ATTR_OPERATION_SDPA_BWD_DVDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_DODDESC};
        for (size_t role = 0; role < names.size(); ++role) {
            const auto &tensor = *gradients->tensors[role];
            const int64_t uid = 220 + role;
            auto &desc = gradient_tensors[role];
            describe_tensor(desc, tensor.dim, tensor.stride, tensor.type, uid, false, false);
            backward.set(names[role], CUDNN_TYPE_BACKEND_DESCRIPTOR, &desc.value);
            addresses.push_back(tensor.data());
            uids.push_back(uid);
        }
        if (data.bias_enabled) {
            const auto &tensor = gradients->dbias;
            const int64_t uid = 224;
            describe_tensor(dbias_tensor, tensor.dim, tensor.stride, tensor.type, uid, false, false);
            backward.set(CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, &dbias_tensor.value);
            addresses.push_back(tensor.data());
            uids.push_back(uid);
        }
        const float invalid_probability = data.dropout.probability ? 1.0f : 0.125f;
        backward.set(CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_PROBABILITY, CUDNN_TYPE_FLOAT, &invalid_probability);
        require(cudnnBackendFinalize(backward.value) == CUDNN_STATUS_BAD_PARAM,
                "backward accepted probability one or missing RNG state");
        backward.set(CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_PROBABILITY,
                     CUDNN_TYPE_FLOAT, &data.dropout.probability);
        backward.finalize();
    }
    std::vector<cudnnBackendDescriptor_t> operations;
    if (gradients) operations.push_back(backward.value);
    if (run_forward) operations.push_back(op.value);
    graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, operations.data(), operations.size());
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &session.handle);
    if (reject_log2) {
        require(cudnnBackendFinalize(graph.value) == CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN,
                "base-2 LSE accepted by the SDPA backward descriptor");
        std::puts("PASS cuDNN Backend SDPA backward rejects directly connected base-2 LSE");
        return;
    }
    graph.finalize();
    const int64_t index = 0;
    engine.create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    engine.set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value);
    engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, &index);
    engine.finalize();
    config.create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    config.set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, &engine.value);
    config.finalize();
    plan.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, &config.value);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &session.handle);
    plan.finalize();
    int64_t bytes = 0, returned = 0;
    check(cudnnBackendGetAttribute(plan.value, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                   CUDNN_TYPE_INT64, 1, &returned, &bytes));
    require(returned == 1 && (virtual_saved ? bytes > 0 : bytes == 0), "unexpected SDPA workspace");
    Buffer workspace((size_t)bytes);
    pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, addresses.data(), addresses.size());
    pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, uids.data(), uids.size());
    if (bytes) pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &workspace.data);
    pack.finalize();
    if (windowed) {
        band.fill_value = 0.0f;
        require(cudnnBackendExecute(session.handle, plan.value, pack.value) == CUDNN_STATUS_NOT_SUPPORTED,
                "unsupported finite fill was accepted");
        check(cudaStreamSynchronize(session.stream));
        data.o.verify(false);
        data.stats_out.verify(false);
        if (gradients)
            for (const auto *tensor : gradients->tensors)
                tensor->verify(false);
        band.fill_value = -std::numeric_limits<float>::infinity();
    }
    auto execute = [&] { check(cudnnBackendExecute(session.handle, plan.value, pack.value)); };
    if (gradients) {
        const size_t expected_nodes = (gradients->fused ? (data.bias_enabled ? 5 : 4)
                                                        : (data.bias_enabled ? 4 : 3)) +
                                      (data.sink_enabled ? 1 : 0);
        execute_and_capture(session, *gradients, execute, expected_nodes);
        for (size_t i = 0; i < data.tensors.size(); ++i)
            data.tensors[i]->verify(i == RNG_DUMP && data.dropout.dump && run_forward);
        if (data.bias_enabled) data.bias.verify(false);
        if (data.sink_enabled) data.sink->verify(false);
        const char *type = data.q.type == CUDNN_DATA_HALF ? "FP16" :
                           data.q.type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP32";
        if (data.sink_enabled) {
            std::printf("PASS cuDNN Backend SDPA fused %s, native negative dSink VJP, GPU-produced O/LSE, dQ/dK/dV and graph replay\n",
                        type);
            return;
        }
        std::printf("PASS cuDNN Backend SDPA backward %s, Sq=%d, %s%s%s%s, dQ/dK/dV%s and graph replay\n",
                    type, data.sq, gradients->fused ? "virtual saved tensors" : "external saved tensors",
                    windowed ? " with masked attention" : "",
                    data.dropout.probability > 0.0f ? " and seeded dropout" : "",
                    data.bias_enabled ? " and additive bias" : "",
                    data.bias_enabled ? "/dBias" : "");
        return;
    }
    execute_and_capture(session, data, execute);
    if (data.dropout.probability > 0.0f && data.dropout.probability < 1.0f) {
        const auto first_dump = data.rng_dump.expected;
        data.advance_dropout_offset(data.dropout.offset + 11);
        require(first_dump != data.rng_dump.expected, "Philox reference did not change its mask");
        execute_and_capture(session, data, execute);
        std::puts("PASS cuDNN Backend SDPA seeded dropout, exact mask and changed device offset");
        return;
    }
    std::printf("PASS cuDNN Backend SDPA FP32, Dv=%d, %s\n",
                data.dv, windowed ? "reversed diagonal band, invalid-fill preflight and graph replay" :
                data.padding ? "padding, device scale, LSE and graph replay" : "default scale and graph replay");
}
#else
namespace fe = cudnn_frontend;
void check(fe::error_t status) {
    if (status.is_bad()) throw std::runtime_error(status.get_message());
}
void select_libraries() {
    Dl_info info{};
    require(dladdr(reinterpret_cast<const void *>(&cudaRuntimeGetVersion), &info) &&
            setenv("CUDNN_FRONTEND_CUDART_LIB_NAME", info.dli_fname, 0) == 0, "CUDA runtime lookup failed");
    require(dladdr(reinterpret_cast<const void *>(&cudnnCreate), &info) &&
            (fe::cudnn_dlhandle = dlopen(info.dli_fname, RTLD_NOW)), "cuDNN library lookup failed");
}
fe::DataType_t frontend_type(const Tensor &tensor) {
    if (tensor.type == CUDNN_DATA_FLOAT) return fe::DataType_t::FLOAT;
    if (tensor.type == CUDNN_DATA_HALF) return fe::DataType_t::HALF;
    if (tensor.type == CUDNN_DATA_BFLOAT16) return fe::DataType_t::BFLOAT16;
    throw std::runtime_error("unsupported SDPA bias tensor type");
}
void run_frontend(const Session &session, Data &data, fe::DataType_t type,
                  fe::AttentionImplementation_t bias_implementation = fe::AttentionImplementation_t::COMPOSITE) {
    fe::graph::Graph graph;
    graph.set_io_data_type(type).set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    std::unordered_map<int64_t, void *> bindings;
    auto set_layout = [](fe::graph::Tensor_attributes &attr, const Tensor &t, fe::DataType_t dtype, int role) {
        attr.set_data_type(dtype).set_dim({t.dim.begin(), t.dim.end()})
            .set_stride({t.stride.begin(), t.stride.end()}).set_uid(100 + role);
    };
    auto input = [&](int role, fe::DataType_t dtype) {
        const auto &tensor = *data.tensors[role];
        fe::graph::Tensor_attributes attributes;
        set_layout(attributes, tensor, dtype, role);
        bindings[100 + role] = tensor.data();
        return graph.tensor(attributes);
    };
    auto options = fe::graph::SDPA_attributes().set_name("attention").set_attn_scale(data.scale)
        .set_generate_stats(data.stats).set_stats_use_log2(data.log2);
    if (data.bias_enabled || data.sink_enabled) {
        options.set_implementation(bias_implementation);
    }
    if (data.bias_enabled) {
        fe::graph::Tensor_attributes attributes;
        set_layout(attributes, data.bias, frontend_type(data.bias), 15);
        auto bias = graph.tensor(attributes);
        bindings[115] = data.bias.data();
        options.set_bias(bias);
    }
    if (data.sink_enabled) {
        fe::graph::Tensor_attributes attributes;
        set_layout(attributes, *data.sink, fe::DataType_t::FLOAT, 16);
        auto sink = graph.tensor(attributes);
        bindings[116] = data.sink->data();
        options.set_sink_token(sink);
    }
    if (data.padding) {
        options.set_padding_mask(true).set_seq_len_q(input(SEQ_Q, fe::DataType_t::INT32))
            .set_seq_len_kv(input(SEQ_KV, fe::DataType_t::INT64));
    }
    if (data.score_stats) {
        auto max = input(MAX, fe::DataType_t::FLOAT);
        max->set_output(true);
        auto sum = input(SUM_EXP, fe::DataType_t::FLOAT);
        sum->set_output(true);
        options.set_logit_max(max).set_score_sum_exp(sum);
    }
    options.set_diagonal_alignment(data.band.bottom_right
        ? fe::DiagonalAlignment_t::BOTTOM_RIGHT : fe::DiagonalAlignment_t::TOP_LEFT);
    if (data.band.left >= 0) options.set_diagonal_band_left_bound(data.band.left);
    if (data.band.right >= 0) options.set_diagonal_band_right_bound(data.band.right);
    if (data.dropout.probability > 0.0f) {
        options.set_dropout(data.dropout.probability, input(SEED, fe::DataType_t::INT64),
                            input(OFFSET, fe::DataType_t::INT64));
        if (data.dropout.dump) {
            auto rng = input(RNG_DUMP, fe::DataType_t::FLOAT);
            rng->set_output(true);
            options.set_rng_dump(rng);
        }
    }
    auto [o, stats] = graph.sdpa(input(Q, type), input(K, type), input(V, type), options);
    set_layout(o->set_output(true), data.o, type, O);
    bindings[100 + O] = data.o.data();
    if (data.stats) {
        set_layout(stats->set_output(true), data.stats_out, fe::DataType_t::FLOAT, STATS);
        bindings[100 + STATS] = data.stats_out.data();
    }
    check(graph.validate());
    check(graph.build_operation_graph(session.handle));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.check_support());
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t bytes = 0;
    check(graph.get_workspace_size(bytes));
    if (!data.bias_enabled && !data.sink_enabled)
        require(bytes == 0, "fused SDPA unexpectedly requested workspace");
    Buffer workspace((size_t)bytes);
    execute_and_capture(session, data, [&] { check(graph.execute(session.handle, bindings, workspace.data)); });
    if (data.bias_enabled || data.sink_enabled) {
        const char *implementation = bias_implementation == fe::AttentionImplementation_t::UNIFIED
            ? "Unified" : "COMPOSITE";
        const char *bias_type = data.bias.type == CUDNN_DATA_FLOAT ? "FP32" :
                                data.bias.type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP16";
        const char *modifier = data.sink_enabled && data.all_keys_masked_row
            ? "per-head sink and sink-only masked row"
            : data.sink_enabled ? "per-head sink" : data.empty_leading_tile_head
            ? "fully masked head and leading key tile"
            : data.band.left >= 0 || data.band.right >= 0
            ? "causal/sliding band" : "fully masked head";
        const char *statistics = data.score_stats ? "natural LSE plus row max/sum" :
            data.stats ? (data.log2 ? "base-2 LSE" : "natural LSE") : "no statistics";
        if (data.bias_enabled && data.sink_enabled)
            std::printf("PASS NVIDIA Frontend SDPA %s %s, broadcast %s bias and FP32 sink, %s, %s and graph replay\n",
                        implementation, type == fe::DataType_t::HALF ? "FP16" : "BF16",
                        bias_type, modifier, statistics);
        else if (data.sink_enabled)
            std::printf("PASS NVIDIA Frontend SDPA %s %s, FP32 per-head sink, %s, %s and graph replay\n",
                        implementation, type == fe::DataType_t::HALF ? "FP16" : "BF16",
                        modifier, statistics);
        else
            std::printf("PASS NVIDIA Frontend SDPA %s %s, broadcast %s bias, %s, %s and graph replay\n",
                        implementation,
                        type == fe::DataType_t::HALF ? "FP16" : "BF16",
                        bias_type, modifier, statistics);
        return;
    }
    const char *alignment = data.band.left < 0 && data.band.right < 0 ? "" :
        data.band.bottom_right ? "bottom-right band, " : "top-left band, ";
    std::printf("PASS NVIDIA Frontend SDPA %s, %s%s%s%s and graph replay\n",
                type == fe::DataType_t::HALF ? "FP16" : "BF16",
                data.padding ? "padding, " : "", alignment, data.dropout.probability > 0.0f ? "seeded dropout, " : "",
                data.stats ? (data.log2 ? "base-2 LSE" : "natural LSE") :
                data.score_stats ? "row maximum and sum of exponentials" : "inference");
}
void run_frontend_backward(const Session &session, Data &data, Gradients &gradients,
                           fe::DataType_t storage, bool deterministic, bool unified_forward = false) {
    fe::graph::Graph graph;
    graph.set_io_data_type(storage).set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    std::unordered_map<int64_t, void *> bindings;
    auto layout = [](fe::graph::Tensor_attributes &attr, const Tensor &t, fe::DataType_t type, int uid) {
        attr.set_data_type(type).set_dim({t.dim.begin(), t.dim.end()})
            .set_stride({t.stride.begin(), t.stride.end()}).set_uid(uid);
    };
    auto bind = [&](const Tensor &tensor, fe::DataType_t type, int uid) {
        fe::graph::Tensor_attributes attributes;
        layout(attributes, tensor, type, uid);
        bindings[uid] = tensor.data();
        return graph.tensor(attributes);
    };
    auto q = bind(data.q, storage, 100);
    auto k = bind(data.k, storage, 101);
    auto v = bind(data.v, storage, 102);
    auto o = bind(data.o, storage, 103);
    auto d_o = bind(gradients.dout, storage, 104);
    auto stats = bind(data.stats_out, fe::DataType_t::FLOAT, 105);
    auto options = fe::graph::SDPA_backward_attributes().set_name("attention_backward")
        .set_deterministic_algorithm(deterministic);
    if (data.bias_enabled) {
        options.set_bias(bind(data.bias, frontend_type(data.bias), 115));
        options.set_dbias(bind(gradients.dbias, frontend_type(gradients.dbias), 116));
    }
    if (data.sink_enabled) {
        options.set_sink_token(bind(*data.sink, fe::DataType_t::FLOAT, 117));
        options.set_dsink_token(bind(*gradients.dsink, fe::DataType_t::FLOAT, 118));
    }
    if (data.scale_on_device)
        options.set_attn_scale(bind(data.scale_in, fe::DataType_t::FLOAT, 109));
    else if (data.scale != 1.0f)
        options.set_attn_scale(data.scale);
    options.set_diagonal_alignment(data.band.bottom_right
        ? fe::DiagonalAlignment_t::BOTTOM_RIGHT : fe::DiagonalAlignment_t::TOP_LEFT);
    if (data.band.left >= 0) options.set_diagonal_band_left_bound(data.band.left);
    if (data.band.right >= 0) options.set_diagonal_band_right_bound(data.band.right);
    if (data.padding) {
        options.set_padding_mask(true).set_seq_len_q(bind(data.q_lengths, fe::DataType_t::INT32, 110))
            .set_seq_len_kv(bind(data.kv_lengths, fe::DataType_t::INT64, 111));
    }
    if (data.dropout.probability > 0.0f) {
        options.set_dropout(data.dropout.probability, bind(data.seed_in, fe::DataType_t::INT64, 112),
                            bind(data.offset_in, fe::DataType_t::INT64, 113));
        if (data.dropout.dump) {
            auto rng = bind(data.rng_dump, fe::DataType_t::FLOAT, 114);
            rng->set_output(true);
            options.set_rng_dump(rng);
        }
    }
    auto result = graph.sdpa_backward(q, k, v, o, d_o, stats, options);
    for (size_t role = 0; role < result.size(); ++role) {
        const int uid = 106 + (int)role;
        const auto &tensor = *gradients.tensors[role];
        layout(result[role]->set_output(true), tensor, storage, uid);
        bindings[uid] = tensor.data();
    }
    check(graph.validate());
    check(graph.build_operation_graph(session.handle));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.check_support());
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t bytes = 0;
    check(graph.get_workspace_size(bytes));
    Buffer workspace((size_t)bytes);
    const auto execute = [&] { check(graph.execute(session.handle, bindings, workspace.data)); };
    const auto snapshot_gradients = [&] {
        std::array<std::vector<unsigned char>, Gradients::DOUT> result;
        for (size_t role = 0; role < result.size(); ++role) {
            const auto &tensor = *gradients.tensors[role];
            result[role].resize(tensor.host.size());
            check(cudaMemcpy(result[role].data(), tensor.buffer.data, result[role].size(),
                             cudaMemcpyDeviceToHost));
        }
        return result;
    };
    if (deterministic) {
        execute();
        check(cudaStreamSynchronize(session.stream));
    }
    const auto direct = deterministic ? snapshot_gradients() : decltype(snapshot_gradients()){};
    const size_t expected_nodes = data.sink_enabled ? 0 : (data.bias_enabled ? 4 : 3);
    execute_and_capture(session, gradients, execute, expected_nodes);
    if (deterministic)
        require(snapshot_gradients() == direct, "deterministic CUDA Graph replay changed gradients");
    for (size_t i = 0; i < data.tensors.size(); ++i) {
        const bool output = ((data.bias_enabled || data.sink_enabled) && (i == O || i == STATS)) ||
                            (data.score_stats && (i == MAX || i == SUM_EXP));
        data.tensors[i]->verify(output || (i == RNG_DUMP && data.dropout.dump),
                                (data.bias_enabled || data.sink_enabled) &&
                                data.tensors[i]->type == CUDNN_DATA_HALF && i == O);
    }
    data.bias.verify(false);
    if (data.sink_enabled) data.sink->verify(false);
    if (data.bias_enabled || data.sink_enabled) data.verify();
    if (data.sink_enabled) {
        std::printf("PASS NVIDIA Frontend COMPOSITE SDPA backward %s, GPU-produced O/LSE, dQ/dK/dV, %svendor-sign dSink, %s and graph replay\n",
                    storage == fe::DataType_t::HALF ? "FP16" : "BF16",
                    data.bias_enabled ? "dBias, " : "",
                    data.all_keys_masked_row ? "sink-only masked row" : "per-head sink");
        return;
    }
    if (unified_forward) {
        std::puts("PASS NVIDIA Frontend COMPOSITE SDPA backward using Unified-forward GPU O/LSE, bias/dBias and graph replay");
        return;
    }
    std::printf("PASS NVIDIA Frontend SDPA backward %s %s %s%s%s%s, %s%sgraph replay\n",
                storage == fe::DataType_t::HALF ? "FP16" : "BF16",
                data.hk == H && data.hv == H ? "MHA" : "GQA",
                data.bias_enabled ? "broadcast bias/dBias, " : "",
                data.bias_enabled ? "GPU-produced O/LSE, " : "",
                data.padding ? "variable lengths, " : "",
                data.band.left >= 0 ? "sliding window" : data.band.right >= 0 ? "causal" : "dense",
                data.dropout.probability > 0.0f ? "seeded dropout, " : "",
                deterministic ? "bitwise deterministic " : "");
}

#endif
} // namespace

int main() {
    try {
        const Session session;
#ifndef NVK_TEST_FRONTEND
        Data dense(CUDNN_DATA_FLOAT, 144, 1.0f, false, false, false, false);
        run_backend(session, dense);
        Data masked(CUDNN_DATA_FLOAT, 33, -0.37f, true, true, false, true);
        run_backend(session, masked);
        Data window(CUDNN_DATA_FLOAT, 33, -0.37f, true, true, false, true, false, {false, 3, 2});
        run_backend(session, window);
        Data training(CUDNN_DATA_FLOAT, 33, 0.00390625f, true, false, false, true, false, {}, {213, 179}, 137);
        Gradients training_gradients(training, true);
        run_backend(session, training, &training_gradients);
        Data half(CUDNN_DATA_HALF, 40, 0.015625f, true, true, false, true, false, {false, 3, 0}, {213, 2});
        Gradients half_gradients(half, false);
        run_backend(session, half, &half_gradients);
        Data bf16(CUDNN_DATA_BFLOAT16, 144, 0.0078125f, true, true, false, true, false, {true, 129, 0}, {213, 2});
        Gradients bf16_gradients(bf16, true);
        run_backend(session, bf16, &bf16_gradients);
        Data log2(CUDNN_DATA_FLOAT, D, 0.03125f, true, false, true, true);
        Gradients incompatible(log2, true);
        run_backend(session, log2, &incompatible);
        Data dropout_forward(CUDNN_DATA_FLOAT, D, 0.015625f, true, true, false, true, false,
                             {true, 129, 0}, {213, 2}, SQ, HK, HV,
                             {0.25f, UINT64_C(0xf145fea6ba09880a), UINT64_C(0x40000000d), true});
        run_backend(session, dropout_forward);
        Data dropout_training(CUDNN_DATA_FLOAT, D, 0.0078125f, true, true, false, true, false,
                              {true, 129, 0}, {213, 2}, SQ, HK, HV,
                              {0.375f, UINT64_C(0x3849702fba092e1b), 31, true});
        Gradients dropout_gradients(dropout_training, true);
        run_backend(session, dropout_training, &dropout_gradients);
        Data backend_bias(CUDNN_DATA_HALF, D, 0.015625f, true, false, false, true, false,
                          {}, {256, 256}, 64, H, H, {}, true, {1, H, 64, 256},
                          CUDNN_DATA_HALF, 256, true, false, true, false, 256);
        Gradients backend_bias_gradients(backend_bias, true, false, true);
        run_backend(session, backend_bias, &backend_bias_gradients);
        Data backend_sink(CUDNN_DATA_HALF, D, 0.00390625f, true, false, false, true,
                          false, {}, {5, 5}, 3, H, H);
        backend_sink.enable_sink();
        Gradients backend_sink_gradients(backend_sink, true, false, false, true);
        run_backend(session, backend_sink, &backend_sink_gradients);
#else
        select_libraries();
        Data f16(CUDNN_DATA_HALF, D, 0.375f, false, false, false, false);
        run_frontend(session, f16, fe::DataType_t::HALF);
        Data padded(CUDNN_DATA_HALF, D, 0.1875f, true, true, false, false);
        run_frontend(session, padded, fe::DataType_t::HALF);
        Data bf16(CUDNN_DATA_BFLOAT16, D, -0.25f, true, false, true, false);
        run_frontend(session, bf16, fe::DataType_t::BFLOAT16);
        Data score_stats(CUDNN_DATA_BFLOAT16, D, 0.00390625f, false, false, false, false, true);
        run_frontend(session, score_stats, fe::DataType_t::BFLOAT16);
        Data top(CUDNN_DATA_HALF, D, 0.125f, true, false, false, false, false, {false, -1, 0});
        run_frontend(session, top, fe::DataType_t::HALF);
        Data bottom(CUDNN_DATA_BFLOAT16, D, 0.0625f, true, false, true, false, false, {true, -1, 0});
        run_frontend(session, bottom, fe::DataType_t::BFLOAT16);
        Data fixed_window(CUDNN_DATA_HALF, D, 0.125f, true, false, false, false, false,
                          {true, 4, 0});
        run_frontend(session, fixed_window, fe::DataType_t::HALF);
        Data local(CUDNN_DATA_HALF, D, 0.03125f, true, true, false, false, false,
                   {true, 129, 0}, {213, 2});
        run_frontend(session, local, fe::DataType_t::HALF);
        Data shifted(CUDNN_DATA_BFLOAT16, D, 0.25f, false, false, false, false, false,
                     {false, 2, 3});
        run_frontend(session, shifted, fe::DataType_t::BFLOAT16);
        Data backward(CUDNN_DATA_HALF, D, 0.0078125f, true, false, false, false);
        run_frontend(session, backward, fe::DataType_t::HALF);
        Gradients backward_gradients(backward, false, true);
        run_frontend_backward(session, backward, backward_gradients, fe::DataType_t::HALF, false);
        Data deterministic(CUDNN_DATA_BFLOAT16, D, 0.03125f, true, false, false, true, false,
                           {true, 129, 0}, {213, 179}, 17, H, H);
        run_frontend(session, deterministic, fe::DataType_t::BFLOAT16);
        Gradients deterministic_gradients(deterministic, false, true);
        run_frontend_backward(session, deterministic, deterministic_gradients, fe::DataType_t::BFLOAT16, true);
        Data causal(CUDNN_DATA_HALF, D, 0.015625f, true, false, false, false, false, {false, -1, 0});
        run_frontend(session, causal, fe::DataType_t::HALF);
        Gradients causal_gradients(causal, false, true);
        run_frontend_backward(session, causal, causal_gradients, fe::DataType_t::HALF, false);
        Data variable(CUDNN_DATA_BFLOAT16, D, 0.0078125f, true, true, false, false, false,
                      {true, 129, 0}, {213, 2});
        run_frontend(session, variable, fe::DataType_t::BFLOAT16);
        Gradients variable_gradients(variable, false, true);
        run_frontend_backward(session, variable, variable_gradients, fe::DataType_t::BFLOAT16, false);
        Data dropout(CUDNN_DATA_HALF, D, 0.03125f, true, false, false, false, false,
                     {}, {213, 179}, SQ, HK, HV, {0.25f, UINT64_C(0x79482fe0ea429b27), 19, true});
        run_frontend(session, dropout, fe::DataType_t::HALF);
        Gradients dropout_gradients(dropout, false, true);
        run_frontend_backward(session, dropout, dropout_gradients, fe::DataType_t::HALF, false);
        Data additive_bias(CUDNN_DATA_HALF, D, 0.015625f, true, false, false, false, false,
                           {}, {256, 256}, 64, H, H, {}, true, {1, H, 1, 256}, CUDNN_DATA_FLOAT, 256, true, true);
        run_frontend(session, additive_bias, fe::DataType_t::HALF);
        Gradients additive_bias_gradients(additive_bias, false, true);
        run_frontend_backward(session, additive_bias, additive_bias_gradients, fe::DataType_t::HALF, false);
        Data unified_bias_fp16(CUDNN_DATA_HALF, D, 0.015625f, true, false, false, false, true,
                               {}, {256, 256}, 64, H, H, {}, true, {1, H, 1, 256}, CUDNN_DATA_FLOAT, 256, true);
        run_frontend(session, unified_bias_fp16, fe::DataType_t::HALF, fe::AttentionImplementation_t::UNIFIED);
        Gradients unified_bias_fp16_gradients(unified_bias_fp16, false, true);
        run_frontend_backward(session, unified_bias_fp16, unified_bias_fp16_gradients,
                              fe::DataType_t::HALF, false, true);
        Data unified_bias_empty_leading(CUDNN_DATA_HALF, D, 0.015625f, true, false, false, false, true,
                                        {}, {256, 256}, 64, H, H, {}, true, {1, H, 1, 256},
                                        CUDNN_DATA_FLOAT, 256, true, false, false, true);
        run_frontend(session, unified_bias_empty_leading, fe::DataType_t::HALF,
                     fe::AttentionImplementation_t::UNIFIED);
        Data unified_bias_bf16(CUDNN_DATA_BFLOAT16, D, 0.015625f, true, false, false, false, false,
                               {false, -1, 0}, {256, 256}, 64, H, H, {}, true, {1, H, 1, 256},
                               CUDNN_DATA_BFLOAT16, 256);
        run_frontend(session, unified_bias_bf16, fe::DataType_t::BFLOAT16,
                     fe::AttentionImplementation_t::UNIFIED);
        Data unified_sink_fp16(CUDNN_DATA_HALF, D, 0.00390625f, true, false, false, false, true,
                               {}, {5, 5}, 3, H, H);
        unified_sink_fp16.enable_sink();
        run_frontend(session, unified_sink_fp16, fe::DataType_t::HALF,
                     fe::AttentionImplementation_t::UNIFIED);
        Data composite_sink_fp16(CUDNN_DATA_HALF, D, 0.00390625f, true, false, false, false, true,
                                 {}, {5, 5}, 3, H, H, {}, true, {1, H, 3, 5},
                                 CUDNN_DATA_FLOAT, 5, false, true, true);
        composite_sink_fp16.enable_sink();
        run_frontend(session, composite_sink_fp16, fe::DataType_t::HALF,
                     fe::AttentionImplementation_t::COMPOSITE);
        Gradients composite_sink_fp16_gradients(composite_sink_fp16, false, true);
        run_frontend_backward(session, composite_sink_fp16, composite_sink_fp16_gradients,
                              fe::DataType_t::HALF, false);
        Data composite_sink_bf16(CUDNN_DATA_BFLOAT16, D, 0.00390625f, true, false, false, false, true,
                                 {}, {5, 5}, 3, H, H, {}, true, {1, H, 3, 5},
                                 CUDNN_DATA_FLOAT, 5, false, true, true);
        composite_sink_bf16.enable_sink();
        run_frontend(session, composite_sink_bf16, fe::DataType_t::BFLOAT16,
                     fe::AttentionImplementation_t::COMPOSITE);
#endif
    } catch (const std::exception &error) {
        std::fprintf(stderr, "SDPA: %s\n", error.what());
        return 1;
    }
}
