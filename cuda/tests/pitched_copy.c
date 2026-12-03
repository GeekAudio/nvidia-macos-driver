#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exercise the explicit per-thread default-stream ABI in both compile modes. */
extern cudaError_t CUDARTAPI cudaMemcpy2D_ptds(
    void *dst, size_t dpitch, const void *src, size_t spitch,
    size_t width, size_t height, enum cudaMemcpyKind kind);

enum {
    MATRIX_ROWS = 8,
    MATRIX_COLS = 31,
    VIEW_ROW = 2,
    VIEW_COL = 3,
    VIEW_HEIGHT = 5,
    VIEW_WIDTH = 19,
    GUARD_BYTES = 32,
    NEGATIVE_ROWS = 2,
    NEGATIVE_PITCH = VIEW_WIDTH + 5
};

static const unsigned char GUARD = 0xa7;

static int check(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

static unsigned char value_at(size_t row, size_t col)
{
    return (unsigned char)((row * 29u + col * 17u + 11u) & 0xffu);
}

static size_t matrix_bytes(size_t pitch)
{
    return 2u * GUARD_BYTES + pitch * MATRIX_ROWS;
}

static unsigned char *matrix_view(unsigned char *base, size_t pitch)
{
    return base + GUARD_BYTES + VIEW_ROW * pitch + VIEW_COL;
}

static void init_source(unsigned char *base, size_t bytes, size_t pitch)
{
    memset(base, GUARD, bytes);
    for (size_t row = 0; row < MATRIX_ROWS; row++)
        for (size_t col = 0; col < MATRIX_COLS; col++)
            base[GUARD_BYTES + row * pitch + col] = value_at(row, col);
}

static int verify_source(const unsigned char *base, size_t bytes, size_t pitch,
                         const char *name)
{
    for (size_t index = 0; index < bytes; index++) {
        unsigned char expected = GUARD;
        if (index >= GUARD_BYTES && index < GUARD_BYTES + pitch * MATRIX_ROWS) {
            size_t row = (index - GUARD_BYTES) / pitch;
            size_t col = (index - GUARD_BYTES) % pitch;
            if (col < MATRIX_COLS)
                expected = value_at(row, col);
        }
        if (base[index] != expected) {
            fprintf(stderr, "%s changed at byte %zu: expected 0x%02x got 0x%02x\n",
                    name, index, expected, base[index]);
            return 0;
        }
    }
    return 1;
}

static int verify_view(const unsigned char *base, size_t bytes, size_t pitch,
                       const char *name)
{
    for (size_t index = 0; index < bytes; index++) {
        unsigned char expected = GUARD;
        if (index >= GUARD_BYTES && index < GUARD_BYTES + pitch * MATRIX_ROWS) {
            size_t row = (index - GUARD_BYTES) / pitch;
            size_t col = (index - GUARD_BYTES) % pitch;
            if (row >= VIEW_ROW && row < VIEW_ROW + VIEW_HEIGHT &&
                col >= VIEW_COL && col < VIEW_COL + VIEW_WIDTH)
                expected = value_at(row, col);
        }
        if (base[index] != expected) {
            fprintf(stderr, "%s view/guard mismatch at byte %zu: expected 0x%02x got 0x%02x\n",
                    name, index, expected, base[index]);
            return 0;
        }
    }
    return 1;
}

static int verify_negative_target(const unsigned char *base, size_t bytes,
                                  const unsigned char *snapshot, const char *name)
{
    if (memcmp(base, snapshot, bytes) != 0) {
        fprintf(stderr, "%s changed after rejected 2D copy\n", name);
        return 0;
    }
    return 1;
}

static int check_invalid(cudaError_t status, const char *operation)
{
    if (status == cudaErrorInvalidValue)
        return 1;
    fprintf(stderr, "%s returned %s (%s), expected cudaErrorInvalidValue\n",
            operation, cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

int main(void)
{
    const size_t source_pitch = MATRIX_COLS + 7;
    const size_t h2h_pitch = MATRIX_COLS + 9;
    const size_t host_pitch = MATRIX_COLS + 13;
    const size_t async_h2h_pitch = MATRIX_COLS + 11;
    const size_t device_a_pitch = MATRIX_COLS + 15;
    const size_t device_b_pitch = MATRIX_COLS + 19;
    const size_t source_bytes = matrix_bytes(source_pitch);
    const size_t h2h_bytes = matrix_bytes(h2h_pitch);
    const size_t host_bytes = matrix_bytes(host_pitch);
    const size_t async_h2h_bytes = matrix_bytes(async_h2h_pitch);
    const size_t device_a_bytes = matrix_bytes(device_a_pitch);
    const size_t device_b_bytes = matrix_bytes(device_b_pitch);
    const size_t negative_bytes = 2u * GUARD_BYTES + NEGATIVE_PITCH * NEGATIVE_ROWS;
    const size_t bad_source_pitch = VIEW_WIDTH + 3;
    const size_t bad_source_span = bad_source_pitch + VIEW_WIDTH;
    unsigned char *source = NULL, *h2h = NULL, *host_destination = NULL;
    unsigned char *async_h2h = NULL, *negative_target = NULL;
    unsigned char *negative_snapshot = NULL;
    unsigned char *device_a = NULL, *device_b = NULL;
    unsigned char *device_dump_a = NULL, *device_dump_b = NULL;
    cudaStream_t upload_stream = NULL, copy_stream = NULL;
    cudaStream_t unrelated_capture = NULL;
    cudaEvent_t uploaded = NULL, copied = NULL, readback = NULL, h2h_done = NULL;
    cudaGraph_t ptds_graph = NULL, unrelated_graph = NULL;
    cudaGraphExec_t ptds_exec = NULL;
    cudaGraphNode_t graph_nodes[VIEW_HEIGHT] = {NULL};
    size_t graph_node_count = 0;
    enum cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    int ptds_capture_active = 0, unrelated_capture_active = 0;
    struct cudaDeviceProp properties;
    int device_count = 0;
    int passed = 0;

    if (!check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount") || device_count < 1) {
        fprintf(stderr, "no CUDA device is available for pitched-copy regression\n");
        goto cleanup;
    }
    if (!check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties"))
        goto cleanup;
    printf("Pitched-copy hardware scope: %s, compute capability %d.%d\n",
           properties.name, properties.major, properties.minor);
    if (strstr(properties.name, "RTX") == NULL) {
        fprintf(stderr, "expected a real NVIDIA RTX device; got '%s'\n", properties.name);
        goto cleanup;
    }

    if (!check(cudaHostAlloc((void **)&source, source_bytes, cudaHostAllocDefault), "pin source") ||
        !check(cudaHostAlloc((void **)&h2h, h2h_bytes, cudaHostAllocDefault), "pin H2H destination") ||
        !check(cudaHostAlloc((void **)&host_destination, host_bytes, cudaHostAllocDefault), "pin D2H destination") ||
        !check(cudaHostAlloc((void **)&async_h2h, async_h2h_bytes, cudaHostAllocDefault), "pin async H2H destination") ||
        !check(cudaHostAlloc((void **)&negative_target, negative_bytes, cudaHostAllocDefault), "pin negative target"))
        goto cleanup;
    negative_snapshot = malloc(negative_bytes);
    device_dump_a = malloc(device_a_bytes);
    device_dump_b = malloc(device_b_bytes);
    if (!negative_snapshot || !device_dump_a || !device_dump_b) {
        fprintf(stderr, "host verification allocation failed\n");
        goto cleanup;
    }
    init_source(source, source_bytes, source_pitch);
    memset(h2h, GUARD, h2h_bytes);
    memset(host_destination, GUARD, host_bytes);
    memset(async_h2h, GUARD, async_h2h_bytes);
    memset(negative_target, GUARD, negative_bytes);
    memcpy(negative_snapshot, negative_target, negative_bytes);

    if (!check(cudaMalloc((void **)&device_a, device_a_bytes), "allocate device A") ||
        !check(cudaMalloc((void **)&device_b, device_b_bytes), "allocate device B") ||
        !check(cudaMemset(device_a, GUARD, device_a_bytes), "initialize device A guards") ||
        !check(cudaMemset(device_b, GUARD, device_b_bytes), "initialize device B guards"))
        goto cleanup;

    /* Synchronous H2H, H2D, D2D and D2H with different pitches and a submatrix view. */
    if (!check(cudaMemcpy2D(matrix_view(h2h, h2h_pitch), h2h_pitch,
                            matrix_view(source, source_pitch), source_pitch,
                            VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyHostToHost), "2D H2H") ||
        !check(cudaMemcpy2D(matrix_view(device_a, device_a_pitch), device_a_pitch,
                            matrix_view(source, source_pitch), source_pitch,
                            VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyHostToDevice), "2D H2D") ||
        !check(cudaMemcpy2D(matrix_view(device_b, device_b_pitch), device_b_pitch,
                            matrix_view(device_a, device_a_pitch), device_a_pitch,
                            VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToDevice), "2D D2D") ||
        !check(cudaMemcpy2D(matrix_view(host_destination, host_pitch), host_pitch,
                            matrix_view(device_b, device_b_pitch), device_b_pitch,
                            VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToHost), "2D D2H") ||
        !check(cudaMemcpy2D(matrix_view(host_destination, host_pitch), host_pitch,
                            matrix_view(device_b, device_b_pitch), device_b_pitch,
                            VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDefault), "2D Default D2H"))
        goto cleanup;
    if (!verify_source(source, source_bytes, source_pitch, "pinned source") ||
        !verify_view(h2h, h2h_bytes, h2h_pitch, "sync H2H") ||
        !verify_view(host_destination, host_bytes, host_pitch, "sync D2H") ||
        !check(cudaMemcpy(device_dump_a, device_a, device_a_bytes, cudaMemcpyDeviceToHost), "read device A") ||
        !check(cudaMemcpy(device_dump_b, device_b, device_b_bytes, cudaMemcpyDeviceToHost), "read device B") ||
        !verify_view(device_dump_a, device_a_bytes, device_a_pitch, "sync H2D destination") ||
        !verify_view(device_dump_b, device_b_bytes, device_b_pitch, "sync D2D destination"))
        goto cleanup;

    if (!check(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking), "create upload stream") ||
        !check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "create copy stream") ||
        !check(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming), "create uploaded event") ||
        !check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming), "create copied event") ||
        !check(cudaEventCreateWithFlags(&readback, cudaEventDisableTiming), "create readback event") ||
        !check(cudaEventCreateWithFlags(&h2h_done, cudaEventDisableTiming), "create H2H event"))
        goto cleanup;

    /* Async H2D(Default) -> event handoff -> D2D -> event handoff -> D2H(Default).
     * Pinned H2H(Default) follows on the other stream. */
    memset(host_destination, GUARD, host_bytes);
    if (!check(cudaMemcpy2DAsync(matrix_view(device_a, device_a_pitch), device_a_pitch,
                                 matrix_view(source, source_pitch), source_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDefault, upload_stream), "async 2D H2D default") ||
        !check(cudaEventRecord(uploaded, upload_stream), "record uploaded") ||
        !check(cudaStreamWaitEvent(copy_stream, uploaded, 0), "wait for upload") ||
        !check(cudaMemcpy2DAsync(matrix_view(device_b, device_b_pitch), device_b_pitch,
                                 matrix_view(device_a, device_a_pitch), device_a_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToDevice, copy_stream), "async 2D D2D") ||
        !check(cudaEventRecord(copied, copy_stream), "record copied") ||
        !check(cudaStreamWaitEvent(upload_stream, copied, 0), "wait for D2D") ||
        !check(cudaMemcpy2DAsync(matrix_view(host_destination, host_pitch), host_pitch,
                                 matrix_view(device_b, device_b_pitch), device_b_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDefault, upload_stream), "async 2D D2H default") ||
        !check(cudaEventRecord(readback, upload_stream), "record readback") ||
        !check(cudaStreamWaitEvent(copy_stream, readback, 0), "wait for readback") ||
        !check(cudaMemcpy2DAsync(matrix_view(async_h2h, async_h2h_pitch), async_h2h_pitch,
                                 matrix_view(host_destination, host_pitch), host_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDefault, copy_stream), "async 2D Default H2H") ||
        !check(cudaEventRecord(h2h_done, copy_stream), "record H2H completion") ||
        !check(cudaEventSynchronize(h2h_done), "wait for async copies"))
        goto cleanup;
    if (!verify_source(source, source_bytes, source_pitch, "pinned async source") ||
        !verify_view(host_destination, host_bytes, host_pitch, "async D2H") ||
        !verify_view(async_h2h, async_h2h_bytes, async_h2h_pitch, "async H2H") ||
        !check(cudaMemcpy(device_dump_a, device_a, device_a_bytes, cudaMemcpyDeviceToHost), "read async device A") ||
        !check(cudaMemcpy(device_dump_b, device_b, device_b_bytes, cudaMemcpyDeviceToHost), "read async device B") ||
        !verify_view(device_dump_a, device_a_bytes, device_a_pitch, "async H2D destination") ||
        !verify_view(device_dump_b, device_b_bytes, device_b_pitch, "async D2D destination"))
        goto cleanup;

    /* The explicit PTDS synchronous entry points keep host-visible transfer
     * results and preserve guards around every pitched submatrix. */
    if (!check(cudaMemset(device_a, GUARD, device_a_bytes),
               "initialize PTDS 2D device A guards"))
        goto cleanup;
    memset(h2h, GUARD, h2h_bytes);
    memset(host_destination, GUARD, host_bytes);
    if (!check(cudaMemcpy2D_ptds(matrix_view(device_a, device_a_pitch), device_a_pitch,
                                 matrix_view(source, source_pitch), source_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyHostToDevice),
               "PTDS 2D pinned H2D") ||
        !check(cudaMemcpy2D_ptds(matrix_view(host_destination, host_pitch), host_pitch,
                                 matrix_view(device_a, device_a_pitch), device_a_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToHost),
               "PTDS 2D D2H") ||
        !check(cudaMemcpy2D_ptds(matrix_view(h2h, h2h_pitch), h2h_pitch,
                                 matrix_view(source, source_pitch), source_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyHostToHost),
               "PTDS 2D H2H"))
        goto cleanup;
    if (!verify_source(source, source_bytes, source_pitch, "PTDS pinned source") ||
        !verify_view(host_destination, host_bytes, host_pitch, "PTDS 2D D2H") ||
        !verify_view(h2h, h2h_bytes, h2h_pitch, "PTDS 2D H2H") ||
        !check(cudaMemcpy(device_dump_a, device_a, device_a_bytes,
                          cudaMemcpyDeviceToHost), "read PTDS 2D device A") ||
        !verify_view(device_dump_a, device_a_bytes, device_a_pitch,
                     "PTDS 2D H2D destination"))
        goto cleanup;

    /* Capture must attach to the PTDS stream: one captured D2D node should
     * survive graph launch with the full pitched matrix view intact. */
    if (!check(cudaMemset(device_b, GUARD, device_b_bytes),
               "initialize PTDS 2D graph target") ||
        !check(cudaStreamBeginCapture(cudaStreamPerThread,
                                      cudaStreamCaptureModeThreadLocal),
               "begin PTDS 2D capture"))
        goto cleanup;
    ptds_capture_active = 1;
    if (cudaStreamIsCapturing(cudaStreamLegacy, &capture_status) !=
        cudaErrorStreamCaptureImplicit) {
        fprintf(stderr,
                "legacy capture query did not report the PTDS implicit dependency\n");
        goto cleanup;
    }
    if (!check(cudaMemcpy2D_ptds(matrix_view(device_b, device_b_pitch), device_b_pitch,
                                 matrix_view(device_a, device_a_pitch), device_a_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToDevice),
               "capture PTDS 2D D2D") ||
        !check(cudaStreamEndCapture(cudaStreamPerThread, &ptds_graph),
               "end PTDS 2D capture"))
        goto cleanup;
    ptds_capture_active = 0;
    graph_node_count = 0;
    if (!check(cudaGraphGetNodes(ptds_graph, NULL, &graph_node_count),
               "count PTDS 2D graph nodes") || graph_node_count != VIEW_HEIGHT ||
        !check(cudaGraphGetNodes(ptds_graph, graph_nodes, &graph_node_count),
               "read PTDS 2D graph nodes")) {
        fprintf(stderr, "PTDS 2D capture should contain one D2D node per row\n");
        goto cleanup;
    }
    for (size_t index = 0; index < graph_node_count; ++index) {
        enum cudaGraphNodeType node_type;
        if (!check(cudaGraphNodeGetType(graph_nodes[index], &node_type),
                   "read PTDS 2D graph node type") ||
            node_type != cudaGraphNodeTypeMemcpy) {
            fprintf(stderr,
                    "PTDS 2D capture row %zu did not record a memcpy node\n",
                    index);
            goto cleanup;
        }
    }
    if (!check(cudaGraphInstantiate(&ptds_exec, ptds_graph, 0),
               "instantiate PTDS 2D graph") ||
        !check(cudaGraphLaunch(ptds_exec, cudaStreamPerThread),
               "launch PTDS 2D graph") ||
        !check(cudaStreamSynchronize(cudaStreamPerThread),
               "synchronize PTDS 2D graph") ||
        !check(cudaMemcpy(device_dump_b, device_b, device_b_bytes,
                          cudaMemcpyDeviceToHost), "read PTDS 2D graph target") ||
        !verify_view(device_dump_b, device_b_bytes, device_b_pitch,
                     "captured PTDS 2D D2D destination"))
        goto cleanup;

    /* PTDS operations also stay outside an unrelated blocking stream's graph.
     * The captured sentinel remains the sole node while D2D and D2H complete. */
    if (!check(cudaStreamCreate(&unrelated_capture),
               "create unrelated PTDS capture stream") ||
        !check(cudaStreamBeginCapture(unrelated_capture,
                                      cudaStreamCaptureModeThreadLocal),
               "begin unrelated 2D capture"))
        goto cleanup;
    unrelated_capture_active = 1;
    if (!check(cudaMemsetAsync(device_b, GUARD, device_b_bytes,
                               unrelated_capture),
               "capture unrelated 2D sentinel") ||
        !check(cudaMemcpy2D_ptds(matrix_view(device_b, device_b_pitch), device_b_pitch,
                                 matrix_view(device_a, device_a_pitch), device_a_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToDevice),
               "PTDS 2D D2D during unrelated capture") ||
        !check(cudaMemcpy2D_ptds(matrix_view(host_destination, host_pitch), host_pitch,
                                 matrix_view(device_b, device_b_pitch), device_b_pitch,
                                 VIEW_WIDTH, VIEW_HEIGHT, cudaMemcpyDeviceToHost),
               "PTDS 2D D2H during unrelated capture") ||
        !check(cudaStreamEndCapture(unrelated_capture, &unrelated_graph),
               "end unrelated 2D capture"))
        goto cleanup;
    unrelated_capture_active = 0;
    graph_node_count = 0;
    if (!check(cudaGraphGetNodes(unrelated_graph, NULL, &graph_node_count),
               "count unrelated 2D graph nodes") || graph_node_count != 1 ||
        !check(cudaGraphGetNodes(unrelated_graph, graph_nodes, &graph_node_count),
               "read unrelated 2D graph nodes")) {
        fprintf(stderr, "PTDS 2D calls changed unrelated capture node count\n");
        goto cleanup;
    }
    {
        enum cudaGraphNodeType node_type;
        if (!check(cudaGraphNodeGetType(graph_nodes[0], &node_type),
                   "read unrelated 2D graph node type") ||
            node_type != cudaGraphNodeTypeMemset) {
            fprintf(stderr, "unrelated PTDS 2D capture lost its sentinel node\n");
            goto cleanup;
        }
    }
    if (!verify_view(host_destination, host_bytes, host_pitch,
                     "PTDS 2D D2H during unrelated capture") ||
        !check(cudaMemcpy(device_dump_b, device_b, device_b_bytes,
                          cudaMemcpyDeviceToHost), "read unrelated PTDS 2D D2D") ||
        !verify_view(device_dump_b, device_b_bytes, device_b_pitch,
                     "PTDS 2D D2D during unrelated capture"))
        goto cleanup;

    /* The first source row is valid; the second crosses the device allocation
     * by one byte. Both APIs must reject the complete rectangle before writing. */
    {
        size_t bad_offset = device_b_bytes - bad_source_span + 1;
        const void *bad_source = (const unsigned char *)device_b + bad_offset;
        unsigned char *negative_view = negative_target + GUARD_BYTES;
        cudaError_t sync_status = cudaMemcpy2D(negative_view, NEGATIVE_PITCH,
                                                bad_source, bad_source_pitch,
                                                VIEW_WIDTH, NEGATIVE_ROWS,
                                                cudaMemcpyDeviceToHost);
        if (!check_invalid(sync_status, "2D source whole-range overrun") ||
            !verify_negative_target(negative_target, negative_bytes, negative_snapshot,
                                    "sync target"))
            goto cleanup;
        cudaError_t async_status = cudaMemcpy2DAsync(negative_view, NEGATIVE_PITCH,
                                                      bad_source, bad_source_pitch,
                                                      VIEW_WIDTH, NEGATIVE_ROWS,
                                                      cudaMemcpyDeviceToHost, copy_stream);
        if (!check_invalid(async_status, "async 2D source whole-range overrun") ||
            !check(cudaStreamSynchronize(copy_stream), "sync rejected async copy") ||
            !verify_negative_target(negative_target, negative_bytes, negative_snapshot,
                                    "async target"))
            goto cleanup;
        cudaError_t ptds_status = cudaMemcpy2D_ptds(negative_view, NEGATIVE_PITCH,
                                                     bad_source, bad_source_pitch,
                                                     VIEW_WIDTH, NEGATIVE_ROWS,
                                                     cudaMemcpyDeviceToHost);
        if (!check_invalid(ptds_status, "PTDS 2D source whole-range overrun") ||
            !verify_negative_target(negative_target, negative_bytes, negative_snapshot,
                                    "PTDS target"))
            goto cleanup;
    }

    puts("PASS cudaMemcpy2D/Async/PTDS directions, pitched matrix views, guards, pinned memory, capture isolation, stream/event ordering, and full-range rejection");
    passed = 1;

cleanup:
    if (ptds_capture_active) {
        cudaGraph_t abandoned = NULL;
        (void)cudaStreamEndCapture(cudaStreamPerThread, &abandoned);
        if (abandoned) (void)cudaGraphDestroy(abandoned);
    }
    if (unrelated_capture_active) {
        cudaGraph_t abandoned = NULL;
        (void)cudaStreamEndCapture(unrelated_capture, &abandoned);
        if (abandoned) (void)cudaGraphDestroy(abandoned);
    }
    (void)cudaStreamSynchronize(cudaStreamPerThread);
    if (unrelated_graph) (void)cudaGraphDestroy(unrelated_graph);
    if (ptds_exec) (void)cudaGraphExecDestroy(ptds_exec);
    if (ptds_graph) (void)cudaGraphDestroy(ptds_graph);
    if (unrelated_capture) (void)cudaStreamDestroy(unrelated_capture);
    if (upload_stream) (void)cudaStreamSynchronize(upload_stream);
    if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
    if (h2h_done) (void)cudaEventDestroy(h2h_done);
    if (readback) (void)cudaEventDestroy(readback);
    if (copied) (void)cudaEventDestroy(copied);
    if (uploaded) (void)cudaEventDestroy(uploaded);
    if (copy_stream) (void)cudaStreamDestroy(copy_stream);
    if (upload_stream) (void)cudaStreamDestroy(upload_stream);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    if (negative_target) (void)cudaFreeHost(negative_target);
    if (async_h2h) (void)cudaFreeHost(async_h2h);
    if (host_destination) (void)cudaFreeHost(host_destination);
    if (h2h) (void)cudaFreeHost(h2h);
    if (source) (void)cudaFreeHost(source);
    free(device_dump_b);
    free(device_dump_a);
    free(negative_snapshot);
    return passed ? 0 : 1;
}
