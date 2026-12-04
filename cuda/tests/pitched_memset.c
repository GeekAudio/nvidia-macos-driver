#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(CUDA_MEMSET_NODE_PARAMS) == sizeof(struct cudaMemsetParams),
               "Driver and Runtime memset node parameters share an ABI");
_Static_assert(offsetof(CUDA_MEMSET_NODE_PARAMS, dst) ==
                   offsetof(struct cudaMemsetParams, dst) &&
               offsetof(CUDA_MEMSET_NODE_PARAMS, pitch) ==
                   offsetof(struct cudaMemsetParams, pitch) &&
               offsetof(CUDA_MEMSET_NODE_PARAMS, value) ==
                   offsetof(struct cudaMemsetParams, value) &&
               offsetof(CUDA_MEMSET_NODE_PARAMS, elementSize) ==
                   offsetof(struct cudaMemsetParams, elementSize) &&
               offsetof(CUDA_MEMSET_NODE_PARAMS, width) ==
                   offsetof(struct cudaMemsetParams, width) &&
               offsetof(CUDA_MEMSET_NODE_PARAMS, height) ==
                   offsetof(struct cudaMemsetParams, height),
               "Driver and Runtime memset parameter fields share offsets");

#define GUARD2 ((size_t)29)
#define PITCH2 ((size_t)31)
#define ROWS2 ((size_t)7)
#define X2 ((size_t)3)
#define Y2 ((size_t)1)
#define WIDTH2 ((size_t)13)
#define HEIGHT2 ((size_t)3)
#define HOST_PITCH ((size_t)19)
#define BYTES2 (2 * GUARD2 + PITCH2 * ROWS2)

#define GUARD3 ((size_t)23)
#define PITCH3 ((size_t)37)
#define XSIZE3 ((size_t)33)
#define YSIZE3 ((size_t)4)
#define DEPTH3 ((size_t)3)
#define WIDTH3 ((size_t)12)
#define HEIGHT3 ((size_t)2)
#define DEPTH_FILL3 ((size_t)2)
#define START3 ((size_t)1)
#define BYTES3 (2 * GUARD3 + PITCH3 * YSIZE3 * DEPTH3)

#define RT(call) do { \
    cudaError_t status_ = (call); \
    if (status_ != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__, \
                #call, cudaGetErrorName(status_), (int)status_); \
        goto cleanup; \
    } \
} while (0)

#define DR(call) do { \
    CUresult status_ = (call); \
    if (status_ != CUDA_SUCCESS) { \
        const char *name_ = NULL; \
        (void)cuGetErrorName(status_, &name_); \
        fprintf(stderr, "%s:%d: %s failed: %s (%d)\n", __FILE__, __LINE__, \
                #call, name_ ? name_ : "CUDA Driver error", (int)status_); \
        goto cleanup; \
    } \
} while (0)

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", \
                __FILE__, __LINE__, #condition); \
        goto cleanup; \
    } \
} while (0)

static int invalid_status(cudaError_t status, const char *operation)
{
    if (status == cudaErrorInvalidValue || status == cudaErrorInvalidPitchValue) {
        (void)cudaGetLastError();
        return 1;
    }
    fprintf(stderr, "%s returned %s (%d), expected an invalid-extent error\n",
            operation, cudaGetErrorName(status), (int)status);
    return 0;
}

static int verify_2d(const unsigned char *bytes, size_t byte_count,
                     unsigned char guard, unsigned char value,
                     size_t pitch, size_t rows, size_t prefix,
                     size_t x, size_t y, size_t width, size_t height,
                     const char *label)
{
    for (size_t index = 0; index < byte_count; ++index) {
        unsigned char expected = guard;
        if (index >= prefix && index < prefix + pitch * rows) {
            size_t position = index - prefix;
            size_t row = position / pitch;
            size_t column = position % pitch;
            if (row >= y && row < y + height &&
                column >= x && column < x + width)
                expected = value;
        }
        if (bytes[index] != expected) {
            fprintf(stderr,
                    "%s mismatch at byte %zu: got 0x%02x, expected 0x%02x\n",
                    label, index, (unsigned)bytes[index], (unsigned)expected);
            return 0;
        }
    }
    return 1;
}

static int verify_3d(const unsigned char *bytes, size_t byte_count,
                     unsigned char guard, unsigned char value,
                     size_t pitch, size_t ysize, size_t depth,
                     size_t prefix, size_t start, size_t width,
                     size_t height, size_t fill_depth, const char *label)
{
    size_t slice = pitch * ysize;
    for (size_t index = 0; index < byte_count; ++index) {
        unsigned char expected = guard;
        if (index >= prefix && index < prefix + slice * depth) {
            size_t position = index - prefix;
            size_t z = position / slice;
            size_t in_slice = position % slice;
            size_t y = in_slice / pitch;
            size_t x = in_slice % pitch;
            if (z < fill_depth && y < height &&
                x >= start && x < start + width)
                expected = value;
        }
        if (bytes[index] != expected) {
            fprintf(stderr,
                    "%s mismatch at byte %zu: got 0x%02x, expected 0x%02x\n",
                    label, index, (unsigned)bytes[index], (unsigned)expected);
            return 0;
        }
    }
    return 1;
}

static int verify_host_rows(const unsigned char *bytes, size_t pitch,
                            size_t width, size_t height,
                            unsigned char value, unsigned char guard)
{
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < pitch; ++x) {
            unsigned char expected = x < width ? value : guard;
            if (bytes[y * pitch + x] != expected) {
                fprintf(stderr,
                        "ordered D2H row %zu byte %zu: got 0x%02x, expected 0x%02x\n",
                        y, x, (unsigned)bytes[y * pitch + x],
                        (unsigned)expected);
                return 0;
            }
        }
    }
    return 1;
}

static int verify_single_memset_graph(cudaGraph_t graph,
                                      cudaGraphNode_t *node_out)
{
    size_t count = 0;
    if (cudaGraphGetNodes(graph, NULL, &count) != cudaSuccess || count != 1) {
        fprintf(stderr, "captured pitched memset graph has %zu nodes, expected 1\n",
                count);
        return 0;
    }
    if (cudaGraphGetNodes(graph, node_out, &count) != cudaSuccess || count != 1) {
        fprintf(stderr, "could not read the single pitched memset graph node\n");
        return 0;
    }
    enum cudaGraphNodeType type;
    if (cudaGraphNodeGetType(*node_out, &type) != cudaSuccess ||
        type != cudaGraphNodeTypeMemset) {
        fprintf(stderr, "pitched memset capture did not produce one memset node\n");
        return 0;
    }
    return 1;
}

int main(void)
{
    unsigned char *device2d = NULL;
    unsigned char *device3d = NULL;
    unsigned char *dump2d = NULL;
    unsigned char *dump3d = NULL;
    unsigned char *ordered_host = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t graph_exec = NULL;
    cudaGraphNode_t graph_node = NULL;
    struct cudaPitchedPtr pitched3d;
    struct cudaExtent extent3d = { WIDTH3, HEIGHT3, DEPTH_FILL3 };
    CUcontext current_context = NULL;
    int capture_active = 0;
    int passed = 0;

    dump2d = malloc(BYTES2);
    dump3d = malloc(BYTES3);
    if (!dump2d || !dump3d) {
        fprintf(stderr, "host verification allocation failed\n");
        goto cleanup;
    }
    RT(cudaHostAlloc((void **)&ordered_host,
                     HOST_PITCH * HEIGHT2, cudaHostAllocDefault));
    DR(cuInit(0));
    RT(cudaMalloc((void **)&device2d, BYTES2));
    RT(cudaMalloc((void **)&device3d, BYTES3));
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DR(cuCtxGetCurrent(&current_context));
    if (!current_context) {
        fprintf(stderr, "CUDA Runtime allocation did not establish a Driver context\n");
        goto cleanup;
    }

    /* A non-aligned byte pointer, padded pitch, row padding and outer guards. */
    RT(cudaMemset(device2d, 0xc7, BYTES2));
    unsigned char *target2d = device2d + GUARD2 + Y2 * PITCH2 + X2;
    RT(cudaMemset2D(target2d, PITCH2, 0x35, WIDTH2, HEIGHT2));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!verify_2d(dump2d, BYTES2, 0xc7, 0x35, PITCH2, ROWS2,
                   GUARD2, X2, Y2, WIDTH2, HEIGHT2,
                   "synchronous Runtime 2D fill"))
        goto cleanup;

    /* Direct PTDS symbol linkage for synchronous Runtime pitched fills. */
    RT(cudaMemset(device2d, 0xc7, BYTES2));
    RT(cudaMemset2D_ptds(target2d, PITCH2, 0x49, WIDTH2, HEIGHT2));
    RT(cudaStreamSynchronize(cudaStreamPerThread));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!verify_2d(dump2d, BYTES2, 0xc7, 0x49, PITCH2, ROWS2,
                   GUARD2, X2, Y2, WIDTH2, HEIGHT2,
                   "PTDS Runtime 2D fill"))
        goto cleanup;

    /* Runtime fill -> D2H copy -> direct Driver fill on one explicit stream. */
    RT(cudaMemset(device2d, 0xc7, BYTES2));
    memset(ordered_host, 0x6d, HOST_PITCH * HEIGHT2);
    RT(cudaMemset2DAsync_ptsz(target2d, PITCH2, 0x52,
                              WIDTH2, HEIGHT2, stream));
    RT(cudaMemcpy2DAsync(ordered_host, HOST_PITCH, target2d, PITCH2,
                         WIDTH2, HEIGHT2, cudaMemcpyDeviceToHost, stream));
    DR(cuMemsetD2D8Async((CUdeviceptr)(uintptr_t)target2d, PITCH2,
                         0x73, WIDTH2, HEIGHT2, (CUstream)stream));
    RT(cudaStreamSynchronize(stream));
    if (!verify_host_rows(ordered_host, HOST_PITCH, WIDTH2, HEIGHT2,
                          0x52, 0x6d))
        goto cleanup;
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!verify_2d(dump2d, BYTES2, 0xc7, 0x73, PITCH2, ROWS2,
                   GUARD2, X2, Y2, WIDTH2, HEIGHT2,
                   "Driver fill after ordered Runtime/D2H work"))
        goto cleanup;

    /* The Driver PTDS ABI variant also accepts the Runtime stream handle. */
    RT(cudaMemset(device2d, 0xc7, BYTES2));
    DR(cuMemsetD2D8Async_ptsz((CUdeviceptr)(uintptr_t)target2d, PITCH2,
                              0x86, WIDTH2, HEIGHT2, (CUstream)stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!verify_2d(dump2d, BYTES2, 0xc7, 0x86, PITCH2, ROWS2,
                   GUARD2, X2, Y2, WIDTH2, HEIGHT2,
                   "Driver PTDS 2D fill"))
        goto cleanup;

    RT(cudaMemset(device2d, 0xc7, BYTES2));
    DR(cuMemsetD2D8((CUdeviceptr)(uintptr_t)target2d, 0, 0x67, WIDTH2, 1));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!verify_2d(dump2d, BYTES2, 0xc7, 0x67, PITCH2, ROWS2,
                   GUARD2, X2, Y2, WIDTH2, 1,
                   "single-row Driver fill ignores pitch"))
        goto cleanup;

    /* One Runtime 2D call must capture as one memset node and replay. */
    RT(cudaMemset(device2d, 0xc7, BYTES2));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    capture_active = 1;
    RT(cudaMemset2DAsync(target2d, PITCH2, 0x97,
                         WIDTH2, HEIGHT2, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    capture_active = 0;
    if (!verify_single_memset_graph(graph, &graph_node))
        goto cleanup;
    struct cudaMemsetParams runtime_params;
    memset(&runtime_params, 0xa5, sizeof(runtime_params));
    RT(cudaGraphMemsetNodeGetParams(graph_node, &runtime_params));
    CHECK(runtime_params.dst == target2d && runtime_params.pitch == PITCH2 &&
          runtime_params.value == 0x97 && runtime_params.elementSize == 1 &&
          runtime_params.width == WIDTH2 && runtime_params.height == HEIGHT2);
    CUDA_MEMSET_NODE_PARAMS driver_params;
    memset(&driver_params, 0xa5, sizeof(driver_params));
    DR(cuGraphMemsetNodeGetParams((CUgraphNode)graph_node, &driver_params));
    CHECK(driver_params.dst == (CUdeviceptr)(uintptr_t)target2d &&
          driver_params.pitch == PITCH2 && driver_params.value == 0x97 &&
          driver_params.elementSize == 1 && driver_params.width == WIDTH2 &&
          driver_params.height == HEIGHT2);
    cudaGraphNode_t empty_node = NULL;
    RT(cudaGraphAddEmptyNode(&empty_node, graph, &graph_node, 1));
    struct cudaMemsetParams runtime_before = runtime_params;
    CHECK(cudaGraphMemsetNodeGetParams(empty_node, &runtime_params) ==
          cudaErrorInvalidValue);
    CHECK(runtime_params.dst == runtime_before.dst &&
          runtime_params.pitch == runtime_before.pitch &&
          runtime_params.value == runtime_before.value &&
          runtime_params.elementSize == runtime_before.elementSize &&
          runtime_params.width == runtime_before.width &&
          runtime_params.height == runtime_before.height);
    (void)cudaGetLastError();
    CUDA_MEMSET_NODE_PARAMS driver_before = driver_params;
    CHECK(cuGraphMemsetNodeGetParams((CUgraphNode)empty_node, &driver_params) ==
          CUDA_ERROR_INVALID_VALUE);
    CHECK(driver_params.dst == driver_before.dst &&
          driver_params.pitch == driver_before.pitch &&
          driver_params.value == driver_before.value &&
          driver_params.elementSize == driver_before.elementSize &&
          driver_params.width == driver_before.width &&
          driver_params.height == driver_before.height);
    RT(cudaGraphInstantiate(&graph_exec, graph, 0));
    RT(cudaGraphLaunch(graph_exec, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!verify_2d(dump2d, BYTES2, 0xc7, 0x97, PITCH2, ROWS2,
                   GUARD2, X2, Y2, WIDTH2, HEIGHT2,
                   "replayed Runtime 2D memset graph"))
        goto cleanup;
    RT(cudaGraphExecDestroy(graph_exec));
    graph_exec = NULL;
    RT(cudaGraphDestroy(graph));
    graph = NULL;
    graph_node = NULL;

    /* Captured allocations are visible to fills through their owning graph. */
    void *captured_memory = NULL;
    const size_t captured_size = HOST_PITCH * HEIGHT2;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    capture_active = 1;
    RT(cudaMallocAsync(&captured_memory, captured_size, stream));
    RT(cudaMemsetAsync(captured_memory, 0x6d, captured_size, stream));
    RT(cudaMemset2DAsync(captured_memory, HOST_PITCH, 0x54, WIDTH2, HEIGHT2,
                         stream));
    RT(cudaMemcpyAsync(ordered_host, captured_memory, captured_size,
                        cudaMemcpyDeviceToHost, stream));
    RT(cudaFreeAsync(captured_memory, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    capture_active = 0;
    RT(cudaGraphInstantiate(&graph_exec, graph, 0));
    for (unsigned replay = 0; replay < 2; ++replay) {
        memset(ordered_host, 0xa9, captured_size);
        RT(cudaGraphLaunch(graph_exec, stream));
        RT(cudaStreamSynchronize(stream));
        if (!verify_host_rows(ordered_host, HOST_PITCH, WIDTH2, HEIGHT2,
                              0x54, 0x6d))
            goto cleanup;
    }
    RT(cudaGraphExecDestroy(graph_exec));
    graph_exec = NULL;
    RT(cudaGraphDestroy(graph));
    graph = NULL;

    /* A hand-described 3D allocation keeps slice padding visible as guards. */
    pitched3d = (struct cudaPitchedPtr){
        device3d + GUARD3 + START3, PITCH3, XSIZE3, YSIZE3
    };
    RT(cudaMemset(device3d, 0xd2, BYTES3));
    RT(cudaMemset3D(pitched3d, 0x2b, extent3d));
    RT(cudaMemcpy(dump3d, device3d, BYTES3, cudaMemcpyDeviceToHost));
    if (!verify_3d(dump3d, BYTES3, 0xd2, 0x2b, PITCH3, YSIZE3,
                   DEPTH3, GUARD3, START3, WIDTH3, HEIGHT3,
                   DEPTH_FILL3, "synchronous Runtime 3D fill"))
        goto cleanup;

    RT(cudaMemset(device3d, 0xd2, BYTES3));
    RT(cudaMemset3D_ptds(pitched3d, 0x3c, extent3d));
    RT(cudaStreamSynchronize(cudaStreamPerThread));
    RT(cudaMemcpy(dump3d, device3d, BYTES3, cudaMemcpyDeviceToHost));
    if (!verify_3d(dump3d, BYTES3, 0xd2, 0x3c, PITCH3, YSIZE3,
                   DEPTH3, GUARD3, START3, WIDTH3, HEIGHT3,
                   DEPTH_FILL3, "PTDS Runtime 3D fill"))
        goto cleanup;

    RT(cudaMemset(device3d, 0xd2, BYTES3));
    RT(cudaMemset3DAsync(pitched3d, 0x43, extent3d, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(dump3d, device3d, BYTES3, cudaMemcpyDeviceToHost));
    if (!verify_3d(dump3d, BYTES3, 0xd2, 0x43, PITCH3, YSIZE3,
                   DEPTH3, GUARD3, START3, WIDTH3, HEIGHT3,
                   DEPTH_FILL3, "asynchronous Runtime 3D fill"))
        goto cleanup;

    /* One Runtime 3D call must also be one memset node and replay correctly. */
    RT(cudaMemset(device3d, 0xd2, BYTES3));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    capture_active = 1;
    RT(cudaMemset3DAsync_ptsz(pitched3d, 0x4d, extent3d, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    capture_active = 0;
    if (!verify_single_memset_graph(graph, &graph_node))
        goto cleanup;
    runtime_params = (struct cudaMemsetParams){
        .dst = target2d, .pitch = PITCH2, .value = 0x97,
        .elementSize = 1, .width = WIDTH2, .height = HEIGHT2
    };
    struct cudaMemsetParams runtime_sentinel = runtime_params;
    CHECK(cudaGraphMemsetNodeGetParams(graph_node, &runtime_params) ==
          cudaErrorNotSupported);
    CHECK(runtime_params.dst == runtime_sentinel.dst &&
          runtime_params.pitch == runtime_sentinel.pitch &&
          runtime_params.value == runtime_sentinel.value &&
          runtime_params.elementSize == runtime_sentinel.elementSize &&
          runtime_params.width == runtime_sentinel.width &&
          runtime_params.height == runtime_sentinel.height);
    (void)cudaGetLastError();
    CUDA_MEMSET_NODE_PARAMS unsupported_params = {
        .dst = (CUdeviceptr)(uintptr_t)target2d,
        .pitch = PITCH2,
        .value = 0x97,
        .elementSize = 1,
        .width = WIDTH2,
        .height = HEIGHT2
    };
    CUDA_MEMSET_NODE_PARAMS unsupported_sentinel = unsupported_params;
    CHECK(cuGraphMemsetNodeGetParams((CUgraphNode)graph_node,
                                    &unsupported_params) ==
          CUDA_ERROR_NOT_SUPPORTED);
    CHECK(unsupported_params.dst == unsupported_sentinel.dst &&
          unsupported_params.pitch == unsupported_sentinel.pitch &&
          unsupported_params.value == unsupported_sentinel.value &&
          unsupported_params.elementSize == unsupported_sentinel.elementSize &&
          unsupported_params.width == unsupported_sentinel.width &&
          unsupported_params.height == unsupported_sentinel.height);
    RT(cudaGraphInstantiate(&graph_exec, graph, 0));
    RT(cudaGraphLaunch(graph_exec, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(dump3d, device3d, BYTES3, cudaMemcpyDeviceToHost));
    if (!verify_3d(dump3d, BYTES3, 0xd2, 0x4d, PITCH3, YSIZE3,
                   DEPTH3, GUARD3, START3, WIDTH3, HEIGHT3,
                   DEPTH_FILL3, "replayed Runtime 3D memset graph"))
        goto cleanup;
    RT(cudaGraphExecDestroy(graph_exec));
    graph_exec = NULL;
    RT(cudaGraphDestroy(graph));
    graph = NULL;
    graph_node = NULL;

    /* Reject a too-wide pitch and spans past the tracked allocation. */
    RT(cudaMemset(device2d, 0xc7, BYTES2));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    if (!invalid_status(cudaMemset2D(target2d, PITCH2, 0x11,
                                     PITCH2 + 1, 2),
                        "2D width greater than pitch"))
        goto cleanup;
    RT(cudaMemcpy(device2d, dump2d, BYTES2, cudaMemcpyHostToDevice));
    unsigned char *end2d = device2d + BYTES2 - 1;
    if (!invalid_status(cudaMemset2DAsync_ptsz(end2d, PITCH2, 0x11,
                                               2, 1, stream),
                        "2D allocation-span overrun"))
        goto cleanup;
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(dump2d, device2d, BYTES2, cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < BYTES2; ++index) {
        if (dump2d[index] != 0xc7) {
            fprintf(stderr, "rejected 2D extents changed byte %zu\n", index);
            goto cleanup;
        }
    }

    RT(cudaMemset(device3d, 0xd2, BYTES3));
    RT(cudaMemcpy(dump3d, device3d, BYTES3, cudaMemcpyDeviceToHost));
    struct cudaPitchedPtr too_wide3d = pitched3d;
    too_wide3d.pitch = WIDTH3 - 1;
    if (!invalid_status(cudaMemset3D(too_wide3d, 0x11, extent3d),
                        "3D width greater than pitch"))
        goto cleanup;
    struct cudaPitchedPtr too_short3d = pitched3d;
    too_short3d.ysize = HEIGHT3 - 1;
    if (!invalid_status(cudaMemset3D(too_short3d, 0x11, extent3d),
                        "3D height greater than slice height"))
        goto cleanup;
    RT(cudaMemcpy(device3d, dump3d, BYTES3, cudaMemcpyHostToDevice));
    struct cudaPitchedPtr end3d = pitched3d;
    end3d.ptr = device3d + BYTES3 - 1;
    if (!invalid_status(cudaMemset3DAsync(end3d, 0x11,
                                          (struct cudaExtent){ 2, 1, 1 }, stream),
                        "3D allocation-span overrun"))
        goto cleanup;
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(dump3d, device3d, BYTES3, cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < BYTES3; ++index) {
        if (dump3d[index] != 0xd2) {
            fprintf(stderr, "rejected 3D extents changed byte %zu\n", index);
            goto cleanup;
        }
    }

    puts("PASS pitched Runtime memset GPU fixture: 2D/3D sync, async, PTDS/PTSZ linkage, Driver D2D8 ordering, guards, graph node counts/replay, and rejected extents");
    passed = 1;

cleanup:
    if (capture_active && stream) {
        cudaGraph_t abandoned = NULL;
        (void)cudaStreamEndCapture(stream, &abandoned);
        if (abandoned)
            (void)cudaGraphDestroy(abandoned);
    }
    if (graph_exec)
        (void)cudaGraphExecDestroy(graph_exec);
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (device2d)
        (void)cudaFree(device2d);
    if (device3d)
        (void)cudaFree(device3d);
    if (ordered_host)
        (void)cudaFreeHost(ordered_host);
    free(dump2d);
    free(dump3d);
    return passed ? 0 : 1;
}
