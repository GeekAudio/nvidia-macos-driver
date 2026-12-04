#ifndef NVK_NVRTC_WIRE_H
#define NVK_NVRTC_WIRE_H

#include <stdint.h>
#include <stdio.h>

/* Private nvrtc_compile request/response protocol v5. Integers are little-endian;
 * no native structs, pointers, or enum storage is written to the files.
 *
 * Request: magic[8], u32 version, u32 operation, u64 total_size. Version,
 * supported-architecture, and PCH-size queries have no payload.
 * A PCH-size setter carries one u64 desired size. A compile or add-expression
 * request then has u32 header_count,
 * u32 option_count, u32 expression_count, u32 program_name_is_null,
 * u64 source_size, u32 program_name_size, u32 flow_callback_enabled,
 * u64 PCH heap policy,
 * source bytes,
 * program-name bytes, ordered headers, options, and name expressions.
 * Each header is u32 name_size, u64 source_size, name bytes, source bytes.
 * Each option/expression is u32 size followed by its bytes. Sizes exclude NUL.
 * A null program name is distinguished from an empty name.
 *
 * Response: magic[8], u32 version, u32 operation, i32 nvrtcResult,
 * u64 total_size. A version query appends i32 major/minor. An architecture
 * query appends i32 count status, i32 list status, i32 reported count,
 * u32 stored count, then stored_count i32 architecture values. Its top-level
 * status mirrors GetNumSupportedArchs; the list status is independent. An
 * add-expression response has no payload. PCH-size responses append u64
 * actual size on success and no payload on failure. A compile response appends ten i32
 * per-artifact size/get nvrtcResults (PTX, CUBIN, log, LTO IR, deprecated
 * NVVM IR, OptiX IR), i32 PCH create status, i32 PCH required-size status,
 * u32 lowered_name_count, u32 reserved, and thirteen u64 values (size and
 * data-size for those six artifacts plus the required PCH heap size), then
 * output bytes in the same order. PTX and log sizes include NUL;
 * cubin/LTO/NVVM/OptiX IR payloads are opaque bytes.
 * Each lowered-name record is i32 AddNameExpression result, i32 GetLoweredName
 * result, u32 size, and name bytes (including NUL on success). The signed
 * status -1 means the vendor call was not reached. The record count equals
 * the requested expression count, preserving order.
 */
#define NVK_NVRTC_WIRE_VERSION 5u
#define NVK_NVRTC_WIRE_REQUEST_MAGIC "NVRTCRQ5"
#define NVK_NVRTC_WIRE_RESPONSE_MAGIC "NVRTCRS5"
#define NVK_NVRTC_WIRE_MAGIC_SIZE 8u
#define NVK_NVRTC_WIRE_REQUEST_HEADER_SIZE 24u
#define NVK_NVRTC_WIRE_RESPONSE_HEADER_SIZE 28u
#define NVK_NVRTC_WIRE_COMPILE_REQUEST_FIXED_SIZE 40u
#define NVK_NVRTC_WIRE_QUERY_ARCHS_RESPONSE_FIXED_SIZE 16u
#define NVK_NVRTC_WIRE_COMPILE_RESPONSE_FIXED_SIZE 168u

/* Private control channel used only by the PCH-capable long-lived worker. */
#define NVK_NVRTC_CONTROL_REQUEST_MAGIC "NVRTCCT1"
#define NVK_NVRTC_CONTROL_RESPONSE_MAGIC "NVRTCCR1"
#define NVK_NVRTC_CONTROL_VERSION 1u
#define NVK_NVRTC_CONTROL_MESSAGE_SIZE 16u

enum nvk_nvrtc_control_command {
    NVK_NVRTC_CONTROL_REQUEST = 1,
    NVK_NVRTC_CONTROL_STOP = 2,
    NVK_NVRTC_CONTROL_FLOW_CONTINUE = 3,
    NVK_NVRTC_CONTROL_FLOW_CANCEL = 4
};

/* Sent by the worker while NVRTC is inside nvrtcCompileProgram. */
#define NVK_NVRTC_CONTROL_FLOW_CALLBACK UINT32_C(0xfffffff0)

enum nvk_nvrtc_wire_operation {
    NVK_NVRTC_WIRE_QUERY_VERSION = 0,
    NVK_NVRTC_WIRE_COMPILE = 1,
    NVK_NVRTC_WIRE_ADD_NAME_EXPRESSION = 2,
    NVK_NVRTC_WIRE_QUERY_SUPPORTED_ARCHS = 3,
    NVK_NVRTC_WIRE_QUERY_PCH_HEAP_SIZE = 4,
    NVK_NVRTC_WIRE_SET_PCH_HEAP_SIZE = 5
};

static inline int nvk_nvrtc_wire_read_bytes(FILE *file,
                                            void *bytes,
                                            size_t size)
{
    return file && (!size || (bytes && fread(bytes, 1, size, file) == size));
}

static inline int nvk_nvrtc_wire_write_bytes(FILE *file,
                                             const void *bytes,
                                             size_t size)
{
    return file && (!size || (bytes && fwrite(bytes, 1, size, file) == size));
}

static inline int nvk_nvrtc_wire_read_u32(FILE *file, uint32_t *value)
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

static inline int nvk_nvrtc_wire_read_u64(FILE *file, uint64_t *value)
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

static inline int nvk_nvrtc_wire_read_i32(FILE *file, int32_t *value)
{
    uint32_t raw;
    if (!value || !nvk_nvrtc_wire_read_u32(file, &raw))
        return 0;
    *value = (int32_t)raw;
    return 1;
}

static inline int nvk_nvrtc_wire_write_u32(FILE *file, uint32_t value)
{
    const uint8_t bytes[4] = {
        (uint8_t)value,
        (uint8_t)(value >> 8),
        (uint8_t)(value >> 16),
        (uint8_t)(value >> 24),
    };
    return file && fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes);
}

static inline int nvk_nvrtc_wire_write_u64(FILE *file, uint64_t value)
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

static inline int nvk_nvrtc_wire_write_i32(FILE *file, int32_t value)
{
    return nvk_nvrtc_wire_write_u32(file, (uint32_t)value);
}

#endif
