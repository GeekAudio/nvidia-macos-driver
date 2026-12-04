#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

constexpr uint32_t wrapper_magic = 0x466243b1u;
constexpr uint32_t fatbin_magic = 0xba55ed50u;
constexpr uint32_t target_sm = 86;
constexpr unsigned int threads = 64;

void append_u16(std::vector<uint8_t> &bytes, uint16_t value)
{
    bytes.push_back(static_cast<uint8_t>(value));
    bytes.push_back(static_cast<uint8_t>(value >> 8));
}

void append_u32(std::vector<uint8_t> &bytes, uint32_t value)
{
    for (unsigned shift = 0; shift < 32; shift += 8)
        bytes.push_back(static_cast<uint8_t>(value >> shift));
}

void append_u64(std::vector<uint8_t> &bytes, uint64_t value)
{
    for (unsigned shift = 0; shift < 64; shift += 8)
        bytes.push_back(static_cast<uint8_t>(value >> shift));
}

std::vector<uint8_t> make_fatbin(const std::vector<uint8_t> &cubin)
{
    constexpr uint32_t object_header_size = 64;
    std::vector<uint8_t> object;
    std::vector<uint8_t> fatbin;
    append_u16(object, 2);
    append_u16(object, 0);
    append_u32(object, object_header_size);
    append_u64(object, cubin.size());
    append_u32(object, 0);
    append_u32(object, 0);
    append_u32(object, 0);
    append_u32(object, target_sm);
    object.resize(object_header_size, 0);
    object.insert(object.end(), cubin.begin(), cubin.end());
    append_u32(fatbin, fatbin_magic);
    append_u16(fatbin, 1);
    append_u16(fatbin, 16);
    append_u64(fatbin, object.size());
    fatbin.insert(fatbin.end(), object.begin(), object.end());
    return fatbin;
}

bool check(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(error), static_cast<int>(error));
    return false;
}

bool read_cubin(const char *path, std::vector<uint8_t> &bytes)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return false;
    bytes.assign(std::istreambuf_iterator<char>(input),
                 std::istreambuf_iterator<char>());
    return !input.bad() && !bytes.empty();
}

void host_kernel_stub(void)
{
}

bool capture_and_replay(const void *token, uint32_t *device_a,
                        uint32_t *device_b, uint32_t *device_out,
                        uint32_t expected, cudaStream_t stream)
{
    unsigned int count = 1;
    void *arguments[] = {&device_a, &device_b, &device_out, &count};
    const dim3 grid(1, 1, 1);
    const dim3 block(threads, 1, 1);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool passed = false;
    do {
        if (!check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                   "capture begin"))
            break;
        if (!check(cudaLaunchKernel(token, grid, block, arguments, 0, stream),
                   "captured Runtime launch"))
            break;
        if (!check(cudaStreamEndCapture(stream, &graph), "capture end"))
            break;

        size_t count_nodes = 0;
        if (!check(cudaGraphGetNodes(graph, nullptr, &count_nodes),
                   "captured graph node count") || count_nodes != 1) {
            std::fprintf(stderr, "capture did not produce one kernel node\n");
            break;
        }
        cudaGraphNode_t node = nullptr;
        count_nodes = 1;
        if (!check(cudaGraphGetNodes(graph, &node, &count_nodes),
                   "captured graph node query"))
            break;
        cudaKernelNodeParams params = {};
        if (!check(cudaGraphKernelNodeGetParams(node, &params),
                   "captured Runtime GetParams"))
            break;
        if (params.func != token || !params.kernelParams || params.extra) {
            std::fprintf(stderr, "capture did not preserve the exact Runtime function token\n");
            break;
        }
        if (!check(cudaGraphInstantiate(&exec, graph, 0),
                   "capture graph instantiate"))
            break;
        if (!check(cudaGraphLaunch(exec, stream), "capture graph launch") ||
            !check(cudaStreamSynchronize(stream), "capture graph synchronize"))
            break;
        uint32_t actual = 0;
        if (!check(cudaMemcpy(&actual, device_out, sizeof(actual),
                              cudaMemcpyDeviceToHost),
                   "capture output copy") || actual != expected) {
            std::fprintf(stderr, "captured replay result %u, expected %u\n",
                         actual, expected);
            break;
        }
        passed = true;
    } while (false);
    if (exec)
        (void)cudaGraphExecDestroy(exec);
    if (graph)
        (void)cudaGraphDestroy(graph);
    return passed;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s vector_add.sm_86.cubin\n", argv[0]);
        return 2;
    }

    std::vector<uint8_t> cubin;
    if (!read_cubin(argv[1], cubin)) {
        std::fprintf(stderr, "could not read nonempty cubin %s\n", argv[1]);
        return 1;
    }
    std::vector<uint8_t> fatbin = make_fatbin(cubin);
    struct Wrapper {
        uint32_t magic;
        uint32_t version;
        const void *data;
        const void *filename_or_fatbins;
    } wrapper = {wrapper_magic, 1, fatbin.data(), nullptr};

    void **registration = __cudaRegisterFatBinary(&wrapper);
    if (!registration) {
        std::fprintf(stderr, "fatbin registration failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const void *host_token = reinterpret_cast<const void *>(&host_kernel_stub);
    __cudaRegisterFunction(registration,
                           const_cast<char *>(reinterpret_cast<const char *>(host_token)),
                           const_cast<char *>("vector_add"), "vector_add", -1,
                           nullptr, nullptr, nullptr, nullptr, nullptr);

    cudaKernel_t kernel = nullptr;
    cudaGraph_t original = nullptr, clone = nullptr;
    cudaGraphExec_t old_exec = nullptr, updated_exec = nullptr;
    cudaStream_t stream = nullptr;
    uint32_t *device_a = nullptr, *device_b = nullptr;
    uint32_t *device_original = nullptr, *device_updated = nullptr;
    uint32_t *device_capture_host = nullptr, *device_capture_kernel = nullptr;
    bool passed = false;

    auto run = [&]() -> bool {
        if (!check(cudaGetLastError(), "registration status") ||
            !check(cudaGetKernel(&kernel, host_token), "cudaGetKernel"))
            return false;
        if (!check(cudaMalloc(reinterpret_cast<void **>(&device_a), sizeof(uint32_t)),
                   "cudaMalloc(a)" ) ||
            !check(cudaMalloc(reinterpret_cast<void **>(&device_b), sizeof(uint32_t)),
                   "cudaMalloc(b)") ||
            !check(cudaMalloc(reinterpret_cast<void **>(&device_original), sizeof(uint32_t)),
                   "cudaMalloc(original)") ||
            !check(cudaMalloc(reinterpret_cast<void **>(&device_updated), sizeof(uint32_t)),
                   "cudaMalloc(updated)") ||
            !check(cudaMalloc(reinterpret_cast<void **>(&device_capture_host), sizeof(uint32_t)),
                   "cudaMalloc(capture host)") ||
            !check(cudaMalloc(reinterpret_cast<void **>(&device_capture_kernel), sizeof(uint32_t)),
                   "cudaMalloc(capture kernel)"))
            return false;
        const uint32_t a = 19, b = 23;
        if (!check(cudaMemcpy(device_a, &a, sizeof(a), cudaMemcpyHostToDevice),
                   "copy a") ||
            !check(cudaMemcpy(device_b, &b, sizeof(b), cudaMemcpyHostToDevice),
                   "copy b") ||
            !check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "stream create"))
            return false;

        unsigned int count = 1;
        void *original_arguments[] = {
            &device_a, &device_b, &device_original, &count
        };
        cudaKernelNodeParams add = {};
        add.func = const_cast<void *>(host_token);
        add.gridDim = dim3(1, 1, 1);
        add.blockDim = dim3(threads, 1, 1);
        add.kernelParams = original_arguments;
        if (!check(cudaGraphCreate(&original, 0), "graph create"))
            return false;
        cudaGraphNode_t original_node = nullptr;
        if (!check(cudaGraphAddKernelNode(&original_node, original, nullptr, 0,
                                          &add), "Runtime graph add"))
            return false;
        cudaKernelNodeParams query = {};
        if (!check(cudaGraphKernelNodeGetParams(original_node, &query),
                   "Runtime getter after add") || query.func != host_token ||
            !query.kernelParams || query.extra)
            return false;
        if (!check(cudaGraphClone(&clone, original), "graph clone"))
            return false;
        cudaGraphNode_t clone_node = nullptr;
        if (!check(cudaGraphNodeFindInClone(&clone_node, original_node, clone),
                   "node find in clone") || !clone_node)
            return false;
        if (!check(cudaGraphInstantiate(&old_exec, clone, 0),
                   "instantiate pre-update snapshot"))
            return false;
        if (!check(cudaGraphDestroy(original), "destroy original graph"))
            return false;
        original = nullptr;
        query = {};
        if (!check(cudaGraphKernelNodeGetParams(clone_node, &query),
                   "Runtime getter after source destroy") || query.func != host_token)
            return false;

        uint32_t *updated_output_arg = device_updated;
        void *updated_arguments[] = {
            &device_a, &device_b, &updated_output_arg, &count
        };
        cudaKernelNodeParams update = add;
        update.func = reinterpret_cast<void *>(kernel);
        update.kernelParams = updated_arguments;
        update.gridDim = dim3(1, 1, 1);
        if (!check(cudaGraphKernelNodeSetParams(clone_node, &update),
                   "Runtime SetParams with cudaKernel_t"))
            return false;
        query = {};
        if (!check(cudaGraphKernelNodeGetParams(clone_node, &query),
                   "Runtime getter after cudaKernel_t update") ||
            query.func != reinterpret_cast<void *>(kernel) || !query.kernelParams ||
            query.extra)
            return false;
        /* SetParams is copy-in: changing the caller's pointer slot is harmless. */
        updated_output_arg = device_original;
        if (!check(cudaGraphInstantiate(&updated_exec, clone, 0),
                   "instantiate updated graph") ||
            !check(cudaGraphLaunch(old_exec, stream), "launch pre-update snapshot") ||
            !check(cudaGraphLaunch(updated_exec, stream), "launch updated snapshot") ||
            !check(cudaStreamSynchronize(stream), "snapshot synchronize"))
            return false;
        uint32_t result_original = 0, result_updated = 0;
        if (!check(cudaMemcpy(&result_original, device_original, sizeof(result_original),
                              cudaMemcpyDeviceToHost), "copy original result") ||
            !check(cudaMemcpy(&result_updated, device_updated, sizeof(result_updated),
                              cudaMemcpyDeviceToHost), "copy updated result") ||
            result_original != a + b || result_updated != a + b)
            return false;

        if (!capture_and_replay(host_token, device_a, device_b,
                                device_capture_host, a + b, stream))
            return false;
        if (!capture_and_replay(reinterpret_cast<const void *>(kernel),
                                device_a, device_b,
                                device_capture_kernel, a + b, stream))
            return false;
        return true;
    };

    passed = run();
    if (old_exec)
        (void)cudaGraphExecDestroy(old_exec);
    if (updated_exec)
        (void)cudaGraphExecDestroy(updated_exec);
    if (clone)
        (void)cudaGraphDestroy(clone);
    if (original)
        (void)cudaGraphDestroy(original);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (device_capture_kernel)
        (void)cudaFree(device_capture_kernel);
    if (device_capture_host)
        (void)cudaFree(device_capture_host);
    if (device_updated)
        (void)cudaFree(device_updated);
    if (device_original)
        (void)cudaFree(device_original);
    if (device_b)
        (void)cudaFree(device_b);
    if (device_a)
        (void)cudaFree(device_a);
    __cudaUnregisterFatBinary(registration);
    if (!passed)
        return 1;
    std::puts("PASS CUDA Runtime graph kernel-node token, clone/COW and capture replay");
    return 0;
}
