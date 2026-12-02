#ifndef NVK_NVJITLINK_WIRE_H
#define NVK_NVJITLINK_WIRE_H

#include <stdint.h>
#include <unistd.h>

#define NVK_NVJITLINK_WIRE_VERSION 1u
#define NVK_NVJITLINK_WIRE_REQUEST_MAGIC "NVJLREQ1"
#define NVK_NVJITLINK_WIRE_RESPONSE_MAGIC "NVJLRES1"
#define NVK_NVJITLINK_WIRE_HEADER_SIZE 24u
#define NVK_NVJITLINK_WIRE_RESPONSE_SIZE 32u

#include <errno.h>
#include <stddef.h>

enum nvk_nvjitlink_wire_operation {
    NVK_NVJITLINK_WIRE_OPEN = 1,
    NVK_NVJITLINK_WIRE_ADD_DATA = 2,
    NVK_NVJITLINK_WIRE_ADD_FILE = 3,
    NVK_NVJITLINK_WIRE_COMPLETE = 4,
    NVK_NVJITLINK_WIRE_GET_SIZE = 5,
    NVK_NVJITLINK_WIRE_GET_BLOB = 6,
    NVK_NVJITLINK_WIRE_DESTROY = 7,
    NVK_NVJITLINK_WIRE_QUERY_VERSION = 8,
    NVK_NVJITLINK_WIRE_QUIT = 9
};

enum nvk_nvjitlink_wire_transport_result {
    NVK_NVJITLINK_WIRE_SUCCESS = 0,
    NVK_NVJITLINK_WIRE_ERROR = 1,
    NVK_NVJITLINK_WIRE_OUT_OF_MEMORY = 2,
    NVK_NVJITLINK_WIRE_UNAVAILABLE = 3
};

/* Small endian-coded fields are written explicitly; native structs/pointers
 * never cross the worker pipe. These helpers retry short/interrupted I/O. */
static inline int nvk_nvjitlink_wire_read_full(int fd, void *buffer, size_t size)
{
    unsigned char *bytes = buffer;
    while (size) {
        ssize_t count = read(fd, bytes, size);
        if (count < 0) {
            if (errno == EINTR)
                continue;
            return 0;
        }
        if (count == 0)
            return 0;
        bytes += (size_t)count;
        size -= (size_t)count;
    }
    return 1;
}

static inline int nvk_nvjitlink_wire_write_full(int fd,
                                               const void *buffer,
                                               size_t size)
{
    const unsigned char *bytes = buffer;
    while (size) {
        ssize_t count = write(fd, bytes, size);
        if (count < 0) {
            if (errno == EINTR)
                continue;
            return 0;
        }
        if (count == 0)
            return 0;
        bytes += (size_t)count;
        size -= (size_t)count;
    }
    return 1;
}

static inline int nvk_nvjitlink_wire_read_u32(int fd, uint32_t *value)
{
    unsigned char b[4];
    if (!value || !nvk_nvjitlink_wire_read_full(fd, b, sizeof(b)))
        return 0;
    *value = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
             ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}

static inline int nvk_nvjitlink_wire_write_u32(int fd, uint32_t value)
{
    const unsigned char b[4] = {
        (unsigned char)value, (unsigned char)(value >> 8),
        (unsigned char)(value >> 16), (unsigned char)(value >> 24),
    };
    return nvk_nvjitlink_wire_write_full(fd, b, sizeof(b));
}

static inline int nvk_nvjitlink_wire_read_u64(int fd, uint64_t *value)
{
    unsigned char b[8];
    if (!value || !nvk_nvjitlink_wire_read_full(fd, b, sizeof(b)))
        return 0;
    *value = (uint64_t)b[0] | ((uint64_t)b[1] << 8) |
             ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) |
             ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40) |
             ((uint64_t)b[6] << 48) | ((uint64_t)b[7] << 56);
    return 1;
}

static inline int nvk_nvjitlink_wire_write_u64(int fd, uint64_t value)
{
    const unsigned char b[8] = {
        (unsigned char)value, (unsigned char)(value >> 8),
        (unsigned char)(value >> 16), (unsigned char)(value >> 24),
        (unsigned char)(value >> 32), (unsigned char)(value >> 40),
        (unsigned char)(value >> 48), (unsigned char)(value >> 56),
    };
    return nvk_nvjitlink_wire_write_full(fd, b, sizeof(b));
}

static inline int nvk_nvjitlink_wire_read_i32(int fd, int32_t *value)
{
    uint32_t raw;
    if (!value || !nvk_nvjitlink_wire_read_u32(fd, &raw))
        return 0;
    *value = (int32_t)raw;
    return 1;
}

static inline int nvk_nvjitlink_wire_write_i32(int fd, int32_t value)
{
    return nvk_nvjitlink_wire_write_u32(fd, (uint32_t)value);
}

#endif
