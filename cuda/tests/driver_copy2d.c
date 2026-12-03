#include <cuda.h>

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(CUDA_MEMCPY2D) == 128, "CUDA 12.9 CUDA_MEMCPY2D ABI size");
_Static_assert(_Alignof(CUDA_MEMCPY2D) == 8, "CUDA 12.9 CUDA_MEMCPY2D ABI alignment");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcMemoryType) == 16, "srcMemoryType ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcHost) == 24, "srcHost ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcPitch) == 48, "srcPitch ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstXInBytes) == 56, "dstXInBytes ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstMemoryType) == 72, "dstMemoryType ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstPitch) == 104, "dstPitch ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, WidthInBytes) == 112, "WidthInBytes ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, Height) == 120, "Height ABI offset");

enum {
    HOST_PITCH = 23,
    HOST_HEIGHT = 4,
    DEVICE_A_PITCH = 17,
    DEVICE_B_PITCH = 19,
    OUTPUT_PITCH = 29,
    DEVICE_HEIGHT = 4,
    COPY_WIDTH = 7,
    COPY_HEIGHT = 2
};

#define CHECK(call) do { \
    CUresult status_ = (call); \
    if (status_ != CUDA_SUCCESS) { \
        fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, \
                #call, (int)status_); \
        return 1; \
    } \
} while (0)

#define EXPECT(call, expected) do { \
    CUresult status_ = (call); \
    if (status_ != (expected)) { \
        fprintf(stderr, "%s:%d: %s returned %d, expected %d\n", \
                __FILE__, __LINE__, #call, (int)status_, (int)(expected)); \
        return 1; \
    } \
} while (0)

static unsigned char value_at(size_t y, size_t x)
{
    return (unsigned char)(y * 31 + x * 5 + 9);
}

static int check_entrypoint_route(const char *name)
{
    void *too_old = (void *)(uintptr_t)1;
    void *legacy_3020 = NULL;
    void *ptds_3020 = NULL;
    void *ptds_7000 = NULL;
    CUdriverProcAddressQueryResult old_status = CU_GET_PROC_ADDRESS_SUCCESS;
    CUdriverProcAddressQueryResult route_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    void *legacy = NULL;
    void *per_thread = NULL;
    CUdriverProcAddressQueryResult legacy_status =
        CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CUdriverProcAddressQueryResult per_thread_status =
        CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (cuGetProcAddress_v2(name, &too_old, 3010,
                            CU_GET_PROC_ADDRESS_DEFAULT, &old_status) != CUDA_SUCCESS ||
        too_old || old_status != CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT ||
        cuGetProcAddress_v2(name, &legacy_3020, 3020,
                            CU_GET_PROC_ADDRESS_LEGACY_STREAM,
                            &route_status) != CUDA_SUCCESS ||
        route_status != CU_GET_PROC_ADDRESS_SUCCESS || !legacy_3020 ||
        cuGetProcAddress_v2(name, &ptds_3020, 3020,
                            CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                            &route_status) != CUDA_SUCCESS ||
        route_status != CU_GET_PROC_ADDRESS_SUCCESS || !ptds_3020 ||
        ptds_3020 != legacy_3020 ||
        cuGetProcAddress_v2(name, &ptds_7000, 7000,
                            CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                            &route_status) != CUDA_SUCCESS ||
        route_status != CU_GET_PROC_ADDRESS_SUCCESS || !ptds_7000 ||
        ptds_7000 == legacy_3020 ||
        cuGetProcAddress_v2(name, &legacy, 12090,
                            CU_GET_PROC_ADDRESS_LEGACY_STREAM,
                            &legacy_status) != CUDA_SUCCESS ||
        legacy_status != CU_GET_PROC_ADDRESS_SUCCESS || !legacy ||
        cuGetProcAddress_v2(name, &per_thread, 12090,
                            CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                            &per_thread_status) != CUDA_SUCCESS ||
        per_thread_status != CU_GET_PROC_ADDRESS_SUCCESS || !per_thread ||
        legacy == per_thread) {
        fprintf(stderr, "legacy/PTDS Driver routes did not resolve for %s\n", name);
        return 0;
    }
    return 1;
}

static int verify(const unsigned char *source,
                  size_t source_pitch,
                  size_t source_x,
                  size_t source_y,
                  const unsigned char *destination,
                  size_t destination_pitch,
                  size_t destination_x,
                  size_t destination_y)
{
    for (size_t y = 0; y < COPY_HEIGHT; ++y) {
        for (size_t x = 0; x < COPY_WIDTH; ++x) {
            unsigned char expected = source[(source_y + y) * source_pitch +
                                            source_x + x];
            unsigned char actual = destination[(destination_y + y) *
                                                destination_pitch +
                                                destination_x + x];
            if (actual != expected) {
                fprintf(stderr,
                        "mismatch at (%zu,%zu): got 0x%02x, expected 0x%02x\n",
                        x, y, (unsigned)actual, (unsigned)expected);
                return 0;
            }
        }
    }
    return 1;
}

static int verify_guards(const unsigned char *bytes,
                         size_t pitch,
                         size_t height,
                         size_t x_start,
                         size_t y_start)
{
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < pitch; ++x) {
            bool copied = y >= y_start && y < y_start + COPY_HEIGHT &&
                          x >= x_start && x < x_start + COPY_WIDTH;
            if (!copied && bytes[y * pitch + x] != 0xCD) {
                fprintf(stderr, "guard changed at (%zu,%zu)\n", x, y);
                return 0;
            }
        }
    }
    return 1;
}

int main(void)
{
    unsigned char host_source[HOST_PITCH * HOST_HEIGHT];
    unsigned char host_output[OUTPUT_PITCH * HOST_HEIGHT];
    memset(host_source, 0xA5, sizeof(host_source));
    memset(host_output, 0xCD, sizeof(host_output));
    for (size_t y = 0; y < HOST_HEIGHT; ++y)
        for (size_t x = 0; x < HOST_PITCH; ++x)
            host_source[y * HOST_PITCH + x] = value_at(y, x);

    CHECK(cuInit(0));
    CUdevice device = 0;
    CHECK(cuDeviceGet(&device, 0));
    CUcontext context = NULL;
    CHECK(cuCtxCreate(&context, 0, device));
    if (!check_entrypoint_route("cuMemcpy2D") ||
        !check_entrypoint_route("cuMemcpy2DUnaligned") ||
        !check_entrypoint_route("cuMemcpy2DAsync"))
        return 1;

    CUdeviceptr device_a = 0;
    CUdeviceptr device_b = 0;
    CHECK(cuMemAlloc(&device_a, DEVICE_A_PITCH * DEVICE_HEIGHT));
    CHECK(cuMemAlloc(&device_b, DEVICE_B_PITCH * DEVICE_HEIGHT));
    CHECK(cuMemsetD8(device_a, 0xCD, DEVICE_A_PITCH * DEVICE_HEIGHT));
    CHECK(cuMemsetD8(device_b, 0xCD, DEVICE_B_PITCH * DEVICE_HEIGHT));

    CUstream stream = NULL;
    CHECK(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
    CUDA_MEMCPY2D copy = {0};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = host_source;
    copy.srcPitch = HOST_PITCH;
    copy.srcXInBytes = 4;
    copy.srcY = 1;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = device_a;
    copy.dstPitch = DEVICE_A_PITCH;
    copy.dstXInBytes = 3;
    copy.dstY = 1;
    copy.WidthInBytes = COPY_WIDTH;
    copy.Height = COPY_HEIGHT;
    CHECK(cuMemcpy2D(&copy));

    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcHost = NULL;
    copy.srcDevice = device_a;
    copy.srcPitch = DEVICE_A_PITCH;
    copy.srcXInBytes = 3;
    copy.srcY = 1;
    copy.dstDevice = device_b;
    copy.dstPitch = DEVICE_B_PITCH;
    copy.dstXInBytes = 2;
    copy.dstY = 0;
    CHECK(cuMemcpy2DAsync(&copy, stream));

    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = host_output;
    copy.dstDevice = 0;
    copy.dstPitch = OUTPUT_PITCH;
    copy.dstXInBytes = 5;
    copy.dstY = 1;
    copy.srcDevice = device_b;
    copy.srcPitch = DEVICE_B_PITCH;
    copy.srcXInBytes = 2;
    copy.srcY = 0;
    CHECK(cuMemcpy2DAsync(&copy, stream));
    CHECK(cuStreamSynchronize(stream));
    if (!verify(host_source, HOST_PITCH, 4, 1,
                host_output, OUTPUT_PITCH, 5, 1) ||
        !verify_guards(host_output, OUTPUT_PITCH, HOST_HEIGHT, 5, 1))
        return 1;

    copy.srcDevice = device_b;
    copy.srcPitch = DEVICE_B_PITCH;
    copy.srcXInBytes = 2;
    copy.srcY = 0;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstHost = NULL;
    copy.dstDevice = device_a;
    copy.dstPitch = DEVICE_A_PITCH;
    copy.dstXInBytes = 1;
    copy.dstY = 2;
    CHECK(cuMemcpy2DUnaligned(&copy));

    memset(host_output, 0xCD, sizeof(host_output));
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = device_a;
    copy.srcPitch = DEVICE_A_PITCH;
    copy.srcXInBytes = 1;
    copy.srcY = 2;
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstDevice = 0;
    copy.dstHost = host_output;
    copy.dstPitch = OUTPUT_PITCH;
    copy.dstXInBytes = 3;
    copy.dstY = 1;
    CHECK(cuMemcpy2DUnaligned(&copy));
    if (!verify(host_source, HOST_PITCH, 4, 1,
                host_output, OUTPUT_PITCH, 3, 1))
        return 1;

    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.srcHost = NULL;
    copy.srcDevice = 0;
    copy.srcArray = (CUarray)(uintptr_t)1;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstHost = NULL;
    copy.dstDevice = device_a;
    copy.dstXInBytes = 4;
    copy.dstY = 0;
    EXPECT(cuMemcpy2D(&copy), CUDA_ERROR_NOT_SUPPORTED);
    unsigned char sentinel = 0;
    CHECK(cuMemcpyDtoH(&sentinel, device_a + 4, 1));
    if (sentinel != 0xCD) {
        fprintf(stderr, "array rejection modified the destination before failing\n");
        return 1;
    }

    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcArray = NULL;
    copy.srcHost = host_source;
    copy.srcDevice = 0;
    copy.srcPitch = COPY_WIDTH - 1;
    EXPECT(cuMemcpy2D(&copy), CUDA_ERROR_INVALID_VALUE);

    CUDA_MEMCPY2D empty = {0};
    empty.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    empty.srcArray = (CUarray)(uintptr_t)1;
    EXPECT(cuMemcpy2D(&empty), CUDA_SUCCESS);

    int max_pitch = 0;
    CHECK(cuDeviceGetAttribute(&max_pitch, CU_DEVICE_ATTRIBUTE_MAX_PITCH, device));
    if (max_pitch > 0) {
        CUDA_MEMCPY2D too_wide_pitch = copy;
        too_wide_pitch.srcPitch = (size_t)max_pitch + 1;
        too_wide_pitch.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        too_wide_pitch.dstHost = NULL;
        too_wide_pitch.dstDevice = device_a;
        too_wide_pitch.dstPitch = DEVICE_A_PITCH;
        too_wide_pitch.dstXInBytes = 0;
        too_wide_pitch.dstY = 0;
        EXPECT(cuMemcpy2D(&too_wide_pitch), CUDA_ERROR_INVALID_VALUE);
    }

    CHECK(cuStreamDestroy(stream));
    CHECK(cuMemFree(device_b));
    CHECK(cuMemFree(device_a));
    CHECK(cuCtxDestroy(context));
    puts("PASS CUDA_MEMCPY2D v2 ABI, pitched copies, Unaligned route, PTDS symbols, and rejection guards");
    return 0;
}
