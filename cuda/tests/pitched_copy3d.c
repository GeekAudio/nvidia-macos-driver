#include "cuda_runtime_api.h"

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(struct cudaPitchedPtr) == 32,
               "cudaPitchedPtr ABI size");
_Static_assert(sizeof(struct cudaExtent) == 24, "cudaExtent ABI size");
_Static_assert(sizeof(struct cudaPos) == 24, "cudaPos ABI size");
_Static_assert(offsetof(struct cudaMemcpy3DParms, srcPtr) == 32,
               "cudaMemcpy3DParms srcPtr ABI offset");
_Static_assert(offsetof(struct cudaMemcpy3DParms, dstPtr) == 96,
               "cudaMemcpy3DParms dstPtr ABI offset");
_Static_assert(offsetof(struct cudaMemcpy3DParms, extent) == 128,
               "cudaMemcpy3DParms extent ABI offset");
_Static_assert(sizeof(struct cudaMemcpy3DParms) == 160,
               "cudaMemcpy3DParms ABI size");

enum {
    HOST_PITCH = 37,
    HOST_XSIZE = 31,
    HOST_YSIZE = 6,
    HOST_DEPTH = 4,
    OUTPUT_PITCH = 41,
    OUTPUT_XSIZE = 35,
    OUTPUT_YSIZE = 6,
    COPY_WIDTH = 9,
    COPY_HEIGHT = 3,
    COPY_DEPTH = 2
};

#define CHECK(call) do { \
    cudaError_t check_status = (call); \
    if (check_status != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, \
                #call, (int)check_status); \
        return 1; \
    } \
} while (0)

#define EXPECT(call, expected) do { \
    cudaError_t check_status = (call); \
    if (check_status != (expected)) { \
        fprintf(stderr, "%s:%d: %s returned %d, expected %d\n", \
                __FILE__, __LINE__, #call, (int)check_status, \
                (int)(expected)); \
        return 1; \
    } \
} while (0)

static size_t offset(size_t pitch, size_t ysize,
                     size_t z, size_t y, size_t x)
{
    return z * pitch * ysize + y * pitch + x;
}

static unsigned char pattern(size_t z, size_t y, size_t x)
{
    return (unsigned char)(z * 53 + y * 17 + x * 3 + 11);
}

static int verify_region(const unsigned char *source,
                         size_t source_pitch,
                         size_t source_ysize,
                         size_t source_x,
                         size_t source_y,
                         size_t source_z,
                         const unsigned char *destination,
                         size_t destination_pitch,
                         size_t destination_ysize,
                         size_t destination_x,
                         size_t destination_y,
                         size_t destination_z)
{
    for (size_t z = 0; z < COPY_DEPTH; ++z) {
        for (size_t y = 0; y < COPY_HEIGHT; ++y) {
            for (size_t x = 0; x < COPY_WIDTH; ++x) {
                unsigned char expected = source[
                    offset(source_pitch, source_ysize,
                           source_z + z, source_y + y, source_x + x)];
                unsigned char actual = destination[
                    offset(destination_pitch, destination_ysize,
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

static int verify_guards(const unsigned char *destination,
                         size_t destination_pitch,
                         size_t destination_ysize,
                         size_t destination_x,
                         size_t destination_y,
                         size_t destination_z)
{
    for (size_t z = 0; z < HOST_DEPTH; ++z) {
        for (size_t y = 0; y < destination_ysize; ++y) {
            for (size_t x = 0; x < destination_pitch; ++x) {
                bool copied = z >= destination_z &&
                    z < destination_z + COPY_DEPTH &&
                    y >= destination_y && y < destination_y + COPY_HEIGHT &&
                    x >= destination_x && x < destination_x + COPY_WIDTH;
                if (!copied && destination[
                        offset(destination_pitch, destination_ysize,
                               z, y, x)] != 0xCD) {
                    fprintf(stderr,
                            "guard changed at (%zu,%zu,%zu)\n", x, y, z);
                    return 0;
                }
            }
        }
    }
    return 1;
}

int main(void)
{
    unsigned char host_source[HOST_DEPTH * HOST_PITCH * HOST_YSIZE];
    unsigned char host_output[HOST_DEPTH * OUTPUT_PITCH * OUTPUT_YSIZE];
    unsigned char second_output[HOST_DEPTH * OUTPUT_PITCH * OUTPUT_YSIZE];
    memset(host_source, 0xA5, sizeof(host_source));
    memset(host_output, 0xCD, sizeof(host_output));
    memset(second_output, 0xCD, sizeof(second_output));
    for (size_t z = 0; z < HOST_DEPTH; ++z) {
        for (size_t y = 0; y < HOST_YSIZE; ++y) {
            for (size_t x = 0; x < HOST_XSIZE; ++x)
                host_source[offset(HOST_PITCH, HOST_YSIZE, z, y, x)] =
                    pattern(z, y, x);
        }
    }

    struct cudaPitchedPtr device_a = { .ptr = NULL };
    struct cudaPitchedPtr device_b = { .ptr = NULL };
    CHECK(cudaMalloc3D(&device_a, make_cudaExtent(24, 5, 4)));
    CHECK(cudaMalloc3D(&device_b, make_cudaExtent(24, 5, 4)));
    if (!device_a.ptr || device_a.pitch < device_a.xsize ||
        device_a.xsize != 24 || device_a.ysize != 5) {
        fprintf(stderr, "cudaMalloc3D returned inconsistent pitched metadata\n");
        return 1;
    }

    cudaStream_t stream = NULL;
    CHECK(cudaStreamCreate(&stream));

    struct cudaMemcpy3DParms copy = { .srcArray = NULL };
    copy.srcPtr = make_cudaPitchedPtr(host_source, HOST_PITCH,
                                      HOST_XSIZE, HOST_YSIZE);
    copy.srcPos = make_cudaPos(3, 2, 1);
    copy.dstPtr = device_a;
    copy.dstPos = make_cudaPos(5, 1, 1);
    copy.extent = make_cudaExtent(COPY_WIDTH, COPY_HEIGHT, COPY_DEPTH);
    copy.kind = cudaMemcpyHostToDevice;
    CHECK(cudaMemcpy3DAsync(&copy, stream));
    CHECK(cudaStreamSynchronize(stream));

    copy.srcPtr = device_a;
    copy.srcPos = make_cudaPos(5, 1, 1);
    copy.dstPtr = make_cudaPitchedPtr(host_output, OUTPUT_PITCH,
                                      OUTPUT_XSIZE, OUTPUT_YSIZE);
    copy.dstPos = make_cudaPos(2, 2, 0);
    copy.kind = cudaMemcpyDeviceToHost;
    CHECK(cudaMemcpy3D(&copy));
    if (!verify_region(host_source, HOST_PITCH, HOST_YSIZE, 3, 2, 1,
                       host_output, OUTPUT_PITCH, OUTPUT_YSIZE, 2, 2, 0))
        return 1;
    if (!verify_guards(host_output, OUTPUT_PITCH, OUTPUT_YSIZE, 2, 2, 0))
        return 1;

    copy.srcPtr = device_a;
    copy.srcPos = make_cudaPos(5, 1, 1);
    copy.dstPtr = device_b;
    copy.dstPos = make_cudaPos(1, 2, 0);
    copy.kind = cudaMemcpyDeviceToDevice;
    CHECK(cudaMemcpy3DAsync_ptsz(&copy, NULL));
    CHECK(cudaStreamSynchronize_ptsz(cudaStreamPerThread));

    copy.srcPtr = device_b;
    copy.srcPos = make_cudaPos(1, 2, 0);
    copy.dstPtr = make_cudaPitchedPtr(second_output, OUTPUT_PITCH,
                                      OUTPUT_XSIZE, OUTPUT_YSIZE);
    copy.dstPos = make_cudaPos(4, 1, 1);
    copy.kind = cudaMemcpyDeviceToHost;
    CHECK(cudaMemcpy3D_ptds(&copy));
    if (!verify_region(host_source, HOST_PITCH, HOST_YSIZE, 3, 2, 1,
                       second_output, OUTPUT_PITCH, OUTPUT_YSIZE, 4, 1, 1))
        return 1;
    if (!verify_guards(second_output, OUTPUT_PITCH, OUTPUT_YSIZE, 4, 1, 1))
        return 1;

    struct cudaMemcpy3DParms invalid = copy;
    invalid.srcPtr = make_cudaPitchedPtr(NULL, 0, 0, 0);
    invalid.srcArray = (cudaArray_t)(uintptr_t)1;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorNotSupported);
    invalid.srcArray = NULL;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorInvalidValue);

    invalid = copy;
    invalid.srcPos.x = invalid.srcPtr.xsize;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorInvalidValue);
    invalid = copy;
    invalid.srcPtr.pitch = 1;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorInvalidPitchValue);

    struct cudaPitchedPtr invalid_allocation = { .ptr = NULL };
    EXPECT(cudaMalloc3D(&invalid_allocation,
                        make_cudaExtent(1, 2, SIZE_MAX)),
           cudaErrorInvalidValue);
    EXPECT(cudaMalloc3D(&invalid_allocation, make_cudaExtent(1, 0, 1)),
           cudaErrorInvalidValue);

    struct cudaMemcpy3DParms empty = { .srcArray = NULL };
    empty.kind = cudaMemcpyDefault;
    EXPECT(cudaMemcpy3D(&empty), cudaSuccess);

    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(device_b.ptr));
    CHECK(cudaFree(device_a.ptr));
    puts("PASS cudaMalloc3D, pitched linear cudaMemcpy3D sync/async, PTDS symbols, offsets, bounds, and array rejection");
    return 0;
}
