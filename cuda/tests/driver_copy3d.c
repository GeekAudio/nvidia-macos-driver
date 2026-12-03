#include <cuda.h>

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(CUDA_MEMCPY3D) == 200, "CUDA 12.9 CUDA_MEMCPY3D ABI size");
_Static_assert(_Alignof(CUDA_MEMCPY3D) == 8, "CUDA 12.9 CUDA_MEMCPY3D ABI alignment");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcMemoryType) == 32, "srcMemoryType ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcHost) == 40, "srcHost ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcPitch) == 72, "srcPitch ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcHeight) == 80, "srcHeight ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, dstXInBytes) == 88, "dstXInBytes ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, dstMemoryType) == 120, "dstMemoryType ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, dstPitch) == 160, "dstPitch ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, WidthInBytes) == 176, "WidthInBytes ABI offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, Depth) == 192, "Depth ABI offset");

enum {
    HOST_PITCH = 29,
    HOST_HEIGHT = 5,
    DEVICE_A_PITCH = 31,
    DEVICE_B_PITCH = 37,
    OUTPUT_PITCH = 41,
    DEVICE_HEIGHT = 5,
    COPY_WIDTH = 9,
    COPY_HEIGHT = 3,
    COPY_DEPTH = 2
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

static size_t offset(size_t pitch, size_t height,
                     size_t z, size_t y, size_t x)
{
    return z * pitch * height + y * pitch + x;
}

static unsigned char pattern(size_t z, size_t y, size_t x)
{
    return (unsigned char)(z * 61 + y * 19 + x * 7 + 3);
}

static int verify_copy(const unsigned char *source,
                       size_t source_pitch,
                       size_t source_height,
                       size_t source_x,
                       size_t source_y,
                       size_t source_z,
                       const unsigned char *destination,
                       size_t destination_pitch,
                       size_t destination_height,
                       size_t destination_x,
                       size_t destination_y,
                       size_t destination_z)
{
    for (size_t z = 0; z < COPY_DEPTH; ++z) {
        for (size_t y = 0; y < COPY_HEIGHT; ++y) {
            for (size_t x = 0; x < COPY_WIDTH; ++x) {
                unsigned char expected = source[offset(
                    source_pitch, source_height,
                    source_z + z, source_y + y, source_x + x)];
                unsigned char actual = destination[offset(
                    destination_pitch, destination_height,
                    destination_z + z, destination_y + y,
                    destination_x + x)];
                if (actual != expected) {
                    fprintf(stderr,
                            "mismatch at (%zu,%zu,%zu): got 0x%02x, expected 0x%02x\n",
                            x, y, z, (unsigned)actual, (unsigned)expected);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int verify_guards(const unsigned char *bytes,
                         size_t pitch,
                         size_t height,
                         size_t depth,
                         size_t x_start,
                         size_t y_start,
                         size_t z_start)
{
    for (size_t z = 0; z < depth; ++z) {
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < pitch; ++x) {
                bool copied = z >= z_start && z < z_start + COPY_DEPTH &&
                    y >= y_start && y < y_start + COPY_HEIGHT &&
                    x >= x_start && x < x_start + COPY_WIDTH;
                if (!copied && bytes[offset(pitch, height, z, y, x)] != 0xCD) {
                    fprintf(stderr, "guard changed at (%zu,%zu,%zu)\n", x, y, z);
                    return 0;
                }
            }
        }
    }
    return 1;
}

int main(void)
{
    unsigned char host_source[HOST_PITCH * HOST_HEIGHT * 3];
    unsigned char host_output[OUTPUT_PITCH * HOST_HEIGHT * 3];
    unsigned char host_second_output[OUTPUT_PITCH * HOST_HEIGHT * 3];
    memset(host_source, 0xA5, sizeof(host_source));
    memset(host_output, 0xCD, sizeof(host_output));
    memset(host_second_output, 0xCD, sizeof(host_second_output));
    for (size_t z = 0; z < 3; ++z) {
        for (size_t y = 0; y < HOST_HEIGHT; ++y) {
            for (size_t x = 0; x < HOST_PITCH; ++x)
                host_source[offset(HOST_PITCH, HOST_HEIGHT, z, y, x)] =
                    pattern(z, y, x);
        }
    }

    CHECK(cuInit(0));
    CUdevice device = 0;
    CHECK(cuDeviceGet(&device, 0));
    CUcontext context = NULL;
    CHECK(cuCtxCreate(&context, 0, device));

    const size_t device_a_bytes = DEVICE_A_PITCH * DEVICE_HEIGHT * 3;
    const size_t device_b_bytes = DEVICE_B_PITCH * DEVICE_HEIGHT * 3;
    CUdeviceptr device_a = 0;
    CUdeviceptr device_b = 0;
    CHECK(cuMemAlloc(&device_a, device_a_bytes));
    CHECK(cuMemAlloc(&device_b, device_b_bytes));
    CHECK(cuMemsetD8(device_a, 0xCD, device_a_bytes));
    CHECK(cuMemsetD8(device_b, 0xCD, device_b_bytes));

    CUstream stream = NULL;
    CHECK(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
    CUDA_MEMCPY3D copy = {0};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = host_source;
    copy.srcPitch = HOST_PITCH;
    copy.srcHeight = HOST_HEIGHT;
    copy.srcXInBytes = 4;
    copy.srcY = 1;
    copy.srcZ = 1;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = device_a;
    copy.dstPitch = DEVICE_A_PITCH;
    copy.dstHeight = DEVICE_HEIGHT;
    copy.dstXInBytes = 3;
    copy.dstY = 1;
    copy.dstZ = 1;
    copy.WidthInBytes = COPY_WIDTH;
    copy.Height = COPY_HEIGHT;
    copy.Depth = COPY_DEPTH;
    CHECK(cuMemcpy3D(&copy));

    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcHost = NULL;
    copy.srcDevice = device_a;
    copy.srcXInBytes = 3;
    copy.srcY = 1;
    copy.srcZ = 1;
    copy.srcPitch = DEVICE_A_PITCH;
    copy.srcHeight = DEVICE_HEIGHT;
    copy.dstDevice = device_b;
    copy.dstPitch = DEVICE_B_PITCH;
    copy.dstXInBytes = 2;
    copy.dstY = 0;
    copy.dstZ = 0;
    CHECK(cuMemcpy3DAsync(&copy, stream));

    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = host_output;
    copy.dstDevice = 0;
    copy.dstPitch = OUTPUT_PITCH;
    copy.dstHeight = HOST_HEIGHT;
    copy.dstXInBytes = 5;
    copy.dstY = 2;
    copy.dstZ = 1;
    CHECK(cuMemcpy3DAsync(&copy, stream));
    CHECK(cuStreamSynchronize(stream));
    if (!verify_copy(host_source, HOST_PITCH, HOST_HEIGHT, 4, 1, 1,
                     host_output, OUTPUT_PITCH, HOST_HEIGHT, 5, 2, 1) ||
        !verify_guards(host_output, OUTPUT_PITCH, HOST_HEIGHT, 3, 5, 2, 1))
        return 1;

    copy.srcDevice = device_b;
    copy.srcPitch = DEVICE_B_PITCH;
    copy.srcHeight = DEVICE_HEIGHT;
    copy.srcXInBytes = 2;
    copy.srcY = 0;
    copy.srcZ = 0;
    copy.dstHost = host_second_output;
    copy.dstPitch = OUTPUT_PITCH;
    copy.dstHeight = HOST_HEIGHT;
    copy.dstXInBytes = 7;
    copy.dstY = 1;
    copy.dstZ = 0;
    CHECK(cuMemcpy3D(&copy));
    if (!verify_copy(host_source, HOST_PITCH, HOST_HEIGHT, 4, 1, 1,
                     host_second_output, OUTPUT_PITCH, HOST_HEIGHT, 7, 1, 0) ||
        !verify_guards(host_second_output, OUTPUT_PITCH, HOST_HEIGHT, 3, 7, 1, 0))
        return 1;

    CUDA_MEMCPY3D invalid = copy;
    invalid.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    invalid.srcDevice = 0;
    invalid.srcArray = (CUarray)(uintptr_t)1;
    invalid.srcHost = NULL;
    invalid.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    invalid.dstHost = NULL;
    invalid.dstDevice = device_a;
    invalid.dstPitch = DEVICE_A_PITCH;
    invalid.dstHeight = DEVICE_HEIGHT;
    EXPECT(cuMemcpy3D(&invalid), CUDA_ERROR_NOT_SUPPORTED);
    unsigned char array_reject_sentinel = 0;
    CHECK(cuMemcpyDtoH(&array_reject_sentinel,
                       device_a + DEVICE_A_PITCH + invalid.dstXInBytes, 1));
    if (array_reject_sentinel != 0xCD) {
        fprintf(stderr, "array rejection modified the destination before failing\n");
        return 1;
    }

    invalid = copy;
    invalid.srcPitch = COPY_WIDTH - 1;
    EXPECT(cuMemcpy3D(&invalid), CUDA_ERROR_INVALID_VALUE);

    memset(&invalid, 0, sizeof(invalid));
    invalid.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    invalid.srcArray = (CUarray)(uintptr_t)1;
    invalid.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    invalid.dstArray = (CUarray)(uintptr_t)1;
    invalid.WidthInBytes = 0;
    EXPECT(cuMemcpy3D(&invalid), CUDA_SUCCESS);

    CUmemAllocationProp properties = {0};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = device;
    size_t granularity = 0;
    CHECK(cuMemGetAllocationGranularity(&granularity, &properties,
                                        CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (granularity == 0 || granularity > SIZE_MAX / 2) {
        fprintf(stderr, "invalid VMM allocation granularity %zu\n", granularity);
        return 1;
    }
    CUdeviceptr virtual_address = 0;
    CUmemGenericAllocationHandle allocation = 0;
    CHECK(cuMemAddressReserve(&virtual_address, 2 * granularity,
                              granularity, 0, 0));
    CHECK(cuMemCreate(&allocation, granularity, &properties, 0));
    CHECK(cuMemMap(virtual_address, granularity, 0, allocation, 0));
    CUmemAccessDesc access = {
        .location = properties.location,
        .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    };
    CHECK(cuMemSetAccess(virtual_address, granularity, &access, 1));
    CHECK(cuMemsetD8(virtual_address, 0x6B, granularity));

    unsigned char two_rows[2] = {0x11, 0x22};
    CUDA_MEMCPY3D hole_copy = {0};
    hole_copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    hole_copy.srcHost = two_rows;
    hole_copy.srcPitch = 1;
    hole_copy.srcHeight = 2;
    hole_copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    hole_copy.dstDevice = virtual_address;
    hole_copy.dstPitch = granularity;
    hole_copy.dstHeight = 2;
    hole_copy.WidthInBytes = 1;
    hole_copy.Height = 2;
    hole_copy.Depth = 1;
    EXPECT(cuMemcpy3D(&hole_copy), CUDA_ERROR_INVALID_VALUE);
    unsigned char first_vmm_byte = 0;
    CHECK(cuMemcpyDtoH(&first_vmm_byte, virtual_address, 1));
    if (first_vmm_byte != 0x6B) {
        fprintf(stderr, "3D preflight wrote before rejecting a VMM gap\n");
        return 1;
    }

    CHECK(cuMemUnmap(virtual_address, granularity));
    CHECK(cuMemRelease(allocation));
    CHECK(cuMemAddressFree(virtual_address, 2 * granularity));
    CHECK(cuStreamDestroy(stream));
    CHECK(cuMemFree(device_b));
    CHECK(cuMemFree(device_a));
    CHECK(cuCtxDestroy(context));
    puts("PASS CUDA_MEMCPY3D v2 ABI, pitched host/device directions, PTDS symbols, and preflight rejection");
    return 0;
}
