#ifndef NVK_NVVM_WIRE_H
#define NVK_NVVM_WIRE_H

#include <stdint.h>
#include <stdio.h>

/* Private file protocol shared by the NVVM frontend and nvvm_compile.
 * All integers are little-endian; do not write native structs or pointers.
 *
 * Request file: magic[8], u32 version, u32 operation, u64 total file size.
 * QUERY_VERSIONS has no payload. VERIFY and COMPILE append u32 module_count,
 * u32 option_count, then ordered module records (u64 data_size, u32 name_size,
 * u32 lazy, name bytes, IR bytes), then ordered option records (u32 size,
 * option bytes). A module name size of UINT32_MAX denotes a NULL name; zero
 * denotes an empty name. Options must be non-NULL strings; zero denotes an
 * empty option. String lengths exclude NUL.
 *
 * Response file: magic[8], u32 version, u32 operation, i32 nvvmResult,
 * u64 total file size. QUERY_VERSIONS appends six i32 values: NVVM major/minor,
 * IR major/minor, and debug metadata major/minor. VERIFY and COMPILE append
 * u64 result_size, u64 log_size, result bytes, and log bytes. String sizes
 * include the trailing NUL; VERIFY has result_size zero and an empty log is a
 * single NUL byte. File size includes the fixed header. */
#define NVK_NVVM_WIRE_VERSION 1u
#define NVK_NVVM_WIRE_REQUEST_MAGIC "NVKVMRQ1"
#define NVK_NVVM_WIRE_RESPONSE_MAGIC "NVKVMRS1"
#define NVK_NVVM_WIRE_MAGIC_SIZE 8u
#define NVK_NVVM_WIRE_REQUEST_HEADER_SIZE 24u
#define NVK_NVVM_WIRE_RESPONSE_HEADER_SIZE 28u

enum nvk_nvvm_wire_operation {
    NVK_NVVM_WIRE_QUERY_VERSIONS = 0,
    NVK_NVVM_WIRE_VERIFY = 1,
    NVK_NVVM_WIRE_COMPILE = 2
};

static inline int nvk_nvvm_wire_read_bytes(FILE *file, void *bytes, size_t size)
{
    return file && (!size || (bytes && fread(bytes, 1, size, file) == size));
}

static inline int nvk_nvvm_wire_write_bytes(FILE *file,
                                            const void *bytes,
                                            size_t size)
{
    return file && (!size || (bytes && fwrite(bytes, 1, size, file) == size));
}

static inline int nvk_nvvm_wire_read_u32(FILE *file, uint32_t *value)
{
    uint8_t bytes[4];
    if (!file || !value || fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes))
        return 0;
    *value = (uint32_t)bytes[0] |
             ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) |
             ((uint32_t)bytes[3] << 24);
    return 1;
}

static inline int nvk_nvvm_wire_read_u64(FILE *file, uint64_t *value)
{
    uint8_t bytes[8];
    if (!file || !value || fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes))
        return 0;
    *value = (uint64_t)bytes[0] |
             ((uint64_t)bytes[1] << 8) |
             ((uint64_t)bytes[2] << 16) |
             ((uint64_t)bytes[3] << 24) |
             ((uint64_t)bytes[4] << 32) |
             ((uint64_t)bytes[5] << 40) |
             ((uint64_t)bytes[6] << 48) |
             ((uint64_t)bytes[7] << 56);
    return 1;
}

static inline int nvk_nvvm_wire_write_u32(FILE *file, uint32_t value)
{
    const uint8_t bytes[4] = {
        (uint8_t)value,
        (uint8_t)(value >> 8),
        (uint8_t)(value >> 16),
        (uint8_t)(value >> 24),
    };
    return file && fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes);
}

static inline int nvk_nvvm_wire_write_u64(FILE *file, uint64_t value)
{
    const uint8_t bytes[8] = {
        (uint8_t)value,
        (uint8_t)(value >> 8),
        (uint8_t)(value >> 16),
        (uint8_t)(value >> 24),
        (uint8_t)(value >> 32),
        (uint8_t)(value >> 40),
        (uint8_t)(value >> 48),
        (uint8_t)(value >> 56),
    };
    return file && fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes);
}

#endif
