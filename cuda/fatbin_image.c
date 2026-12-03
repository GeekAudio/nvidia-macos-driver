#include "fatbin_image.h"
#include "cubin_elf.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_FATBIN_MAGIC UINT32_C(0xba55ed50)
#define CUDA_FATBIN_VERSION 1
#define CUDA_FATBIN_HEADER_SIZE 16
#define CUDA_FATBIN_OBJECT_HEADER_MIN 64
#define CUDA_FATBIN_KIND_PTX 1
#define CUDA_FATBIN_KIND_ELF 2
#define CUDA_FATBIN_SM86 86
#define CUDA_FATBIN_64_BIT UINT64_C(1)
#define CUDA_FATBIN_COMPRESSED_FLAGS UINT64_C(0x000000000000b000)
#define CUDA_FATBIN_LZ4_FLAG UINT64_C(0x2000)
#define CUDA_FATBIN_ZSTD_MAGIC UINT32_C(0xfd2fb528)
#define CUDA_FATBIN_MAX_SIZE (256u * 1024u * 1024u)
#define CUDA_FATBIN_MAX_PTX_SIZE (64u * 1024u * 1024u)
#define CUDA_FATBIN_MAX_OBJECTS 4096

struct fatbin_cursor {
    const uint8_t *next;
    size_t remaining;
    unsigned int object_count;
};

struct fatbin_entry {
    const uint8_t *header;
    const uint8_t *data;
    size_t size;
    uint16_t kind;
    uint32_t sm;
    uint32_t ptx_version;
    uint64_t flags;
    uint32_t compressed_size;
    uint64_t decompressed_size;
};

static uint16_t read_u16_le(const uint8_t *bytes)
{
    return (uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] |
           ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) |
           ((uint32_t)bytes[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *bytes)
{
    return (uint64_t)read_u32_le(bytes) |
           ((uint64_t)read_u32_le(bytes + 4) << 32);
}

static bool begin_fatbin(const uint8_t *fatbin, size_t fatbin_size,
                          struct fatbin_cursor *cursor)
{
    if (!fatbin || fatbin_size < CUDA_FATBIN_HEADER_SIZE ||
        read_u32_le(fatbin) != CUDA_FATBIN_MAGIC ||
        read_u16_le(fatbin + 4) != CUDA_FATBIN_VERSION)
        return false;

    uint16_t header_size = read_u16_le(fatbin + 6);
    uint64_t payload_size = read_u64_le(fatbin + 8);
    /* Reject trailing data outside the region declared by the container. */
    if (header_size < CUDA_FATBIN_HEADER_SIZE || header_size > 4096 ||
        header_size > fatbin_size || payload_size != fatbin_size - header_size ||
        payload_size == 0 || payload_size > CUDA_FATBIN_MAX_SIZE)
        return false;
    *cursor = (struct fatbin_cursor){fatbin + header_size, (size_t)payload_size, 0};
    return true;
}

/* Return 1 for an object, 0 at the end, or a negative format error. */
static int next_fatbin_entry(struct fatbin_cursor *cursor, struct fatbin_entry *entry)
{
    const uint8_t *header = cursor->next;
    size_t remaining = cursor->remaining;
    if (remaining < CUDA_FATBIN_OBJECT_HEADER_MIN) {
        /* Some producers pad the final object to 8-byte alignment. */
        if (remaining > 7)
            return NVK_FATBIN_IMAGE_INVALID;
        for (size_t index = 0; index < remaining; ++index)
            if (header[index] != 0)
                return NVK_FATBIN_IMAGE_INVALID;
        return 0;
    }

    uint32_t header_size = read_u32_le(header + 4);
    uint64_t size = read_u64_le(header + 8);
    if (++cursor->object_count > CUDA_FATBIN_MAX_OBJECTS ||
        header_size < CUDA_FATBIN_OBJECT_HEADER_MIN || header_size > remaining ||
        size > remaining - header_size)
        return NVK_FATBIN_IMAGE_INVALID;

    *entry = (struct fatbin_entry){
        .header = header,
        .data = header + header_size,
        .size = (size_t)size,
        .kind = read_u16_le(header),
        .sm = read_u32_le(header + 28),
        .ptx_version = read_u32_le(header + 24),
        .flags = read_u64_le(header + 40),
        .compressed_size = read_u32_le(header + 16),
        .decompressed_size = read_u64_le(header + 56),
    };
    cursor->next += header_size + entry->size;
    cursor->remaining -= header_size + entry->size;
    return 1;
}

static bool is_uncompressed(const struct fatbin_entry *entry)
{
    return !(entry->flags & CUDA_FATBIN_COMPRESSED_FLAGS) &&
           entry->compressed_size == 0 && entry->decompressed_size == 0;
}

int nvk_fatbin_find_cubin(const uint8_t *fatbin,
                          size_t fatbin_size,
                          const uint8_t **cubin,
                          size_t *cubin_size)
{
    struct fatbin_cursor cursor;
    if (!cubin || !cubin_size || !begin_fatbin(fatbin, fatbin_size, &cursor))
        return NVK_FATBIN_IMAGE_INVALID;
    const uint8_t *selected = NULL;
    size_t selected_size = 0;
    bool unsupported_sm86_elf = false;
    struct fatbin_entry entry;
    int status;
    while ((status = next_fatbin_entry(&cursor, &entry)) > 0) {
        if (entry.kind != CUDA_FATBIN_KIND_ELF || entry.sm != CUDA_FATBIN_SM86)
            continue;
        if (!entry.size)
            return NVK_FATBIN_IMAGE_INVALID;
        if (!is_uncompressed(&entry) || !nvk_cubin_elf_is_sm86(entry.data, entry.size)) {
            unsupported_sm86_elf = true;
            continue;
        }
        if (selected)
            return NVK_FATBIN_IMAGE_INVALID;
        selected = entry.data;
        selected_size = entry.size;
    }
    if (status < 0)
        return status;
    if (unsupported_sm86_elf || !selected)
        return NVK_FATBIN_IMAGE_UNSUPPORTED;

    *cubin = selected;
    *cubin_size = selected_size;
    return NVK_FATBIN_IMAGE_SUCCESS;
}

/* Decode a single raw LZ4 block. The fatbin supplies both exact lengths.
 * Bound each length extension by the remaining output before adding it. */
static bool lz4_length(const uint8_t **next, const uint8_t *end,
                        size_t initial, size_t available, size_t *length)
{
    if (initial > available)
        return false;
    *length = initial;
    if (initial != 15)
        return true;

    unsigned int extension;
    do {
        if (*next == end)
            return false;
        extension = *(*next)++;
        if (extension > available - *length)
            return false;
        *length += extension;
    } while (extension == 255);
    return true;
}

static bool decode_lz4_block(const uint8_t *input, size_t input_size,
                              uint8_t *output, size_t output_size)
{
    const uint8_t *end = input + input_size;
    size_t written = 0;
    bool has_match = false;
    while (input < end) {
        unsigned int token = *input++;
        size_t literals;
        if (!lz4_length(&input, end, token >> 4, output_size - written, &literals) ||
            literals > (size_t)(end - input))
            return false;
        memcpy(output + written, input, literals);
        written += literals;
        input += literals;
        if (input == end)
            return written == output_size && (!has_match || literals >= 5);

        /* The block ends with literals, and the last match starts at least
         * twelve bytes before the end of the decoded block. */
        if (end - input < 2 || output_size - written < 12)
            return false;
        uint16_t distance = read_u16_le(input);
        input += 2;
        size_t match;
        if (!distance || distance > written ||
            !lz4_length(&input, end, token & 15, output_size - written - 4, &match))
            return false;
        match += 4;
        for (size_t i = 0; i < match; ++i)
            output[written + i] = output[written + i - distance];
        written += match;
        has_match = true;
    }
    return false;
}

enum fatbin_encoding {
    FATBIN_PLAIN,
    FATBIN_LZ4,
    FATBIN_UNSUPPORTED_ENCODING,
    FATBIN_INVALID_ENCODING,
};

static enum fatbin_encoding entry_encoding(const struct fatbin_entry *entry)
{
    if (!entry->size)
        return FATBIN_INVALID_ENCODING;
    if (is_uncompressed(entry))
        return FATBIN_PLAIN;
    /* NVIDIA nvFatbin 12.9 produces raw LZ4 under this flag. Other flag
     * combinations and Zstandard frames are outside the supported format. */
    if ((entry->flags & CUDA_FATBIN_COMPRESSED_FLAGS) != CUDA_FATBIN_LZ4_FLAG)
        return FATBIN_UNSUPPORTED_ENCODING;
    if (!entry->compressed_size || entry->compressed_size > entry->size ||
        entry->size - entry->compressed_size > 7 || !entry->decompressed_size ||
        entry->decompressed_size > CUDA_FATBIN_MAX_SIZE)
        return FATBIN_INVALID_ENCODING;
    if (entry->compressed_size >= 4 && read_u32_le(entry->data) == CUDA_FATBIN_ZSTD_MAGIC)
        return FATBIN_UNSUPPORTED_ENCODING;
    return FATBIN_LZ4;
}

static bool ptx_has_jit_options(const struct fatbin_entry *entry)
{
    /* The nvFatbin PTX header extension can put a PTXAS option string after
     * the aligned identifier. The sidecar has no per-object options API. */
    size_t header_size = (size_t)(entry->data - entry->header);
    uint32_t name_offset = read_u32_le(entry->header + 32);
    uint32_t name_size = read_u32_le(entry->header + 36);
    size_t descriptor = CUDA_FATBIN_OBJECT_HEADER_MIN;
    if (name_offset || name_size) {
        if (name_offset != CUDA_FATBIN_OBJECT_HEADER_MIN ||
            name_size >= header_size - name_offset ||
            entry->header[name_offset + name_size] != 0)
            return false;
        descriptor = ((size_t)name_offset + name_size + 8u) & ~(size_t)7u;
    }
    return descriptor <= header_size && header_size - descriptor >= 8 &&
           read_u32_le(entry->header + descriptor) == descriptor + 8 &&
           read_u32_le(entry->header + descriptor + 4) != 0;
}

static int materialize_module(const struct fatbin_entry *entry,
                               struct nvk_fatbin_module_image *image)
{
    if (entry_encoding(entry) == FATBIN_INVALID_ENCODING)
        return NVK_FATBIN_IMAGE_INVALID;
    bool ptx = entry->kind == CUDA_FATBIN_KIND_PTX;
    const uint8_t *data = entry->data;
    size_t size = entry->size;
    uint8_t *storage = NULL;
    if (entry->decompressed_size)
        size = (size_t)entry->decompressed_size;
    if (ptx && size > CUDA_FATBIN_MAX_PTX_SIZE + 8u)
        return NVK_FATBIN_IMAGE_INVALID;
    if (entry->decompressed_size) {
        storage = malloc(size);
        if (!storage)
            return NVK_FATBIN_IMAGE_NO_MEMORY;
        if (!decode_lz4_block(data, entry->compressed_size, storage, size)) {
            free(storage);
            return NVK_FATBIN_IMAGE_INVALID;
        }
        data = storage;
    }
    if (ptx) {
        /* The entry's stored size can include the PTX terminator and padding.
         * The compiler accepts a byte count excluding both. */
        while (size && data[size - 1] == 0)
            --size;
        if (!size || size > CUDA_FATBIN_MAX_PTX_SIZE) {
            free(storage);
            return NVK_FATBIN_IMAGE_INVALID;
        }
    } else if (storage && !nvk_cubin_elf_is_sm86(data, size)) {
        free(storage);
        return NVK_FATBIN_IMAGE_INVALID;
    }

    *image = (struct nvk_fatbin_module_image){
        .kind = ptx ? NVK_FATBIN_MODULE_PTX : NVK_FATBIN_MODULE_CUBIN,
        .data = data,
        .size = size,
        .storage = storage,
        .ptx_version = ptx ? entry->ptx_version : 0,
    };
    return NVK_FATBIN_IMAGE_SUCCESS;
}

int nvk_fatbin_select_module(const uint8_t *fatbin,
                             size_t fatbin_size,
                             struct nvk_fatbin_module_image *image)
{
    struct fatbin_cursor cursor;
    if (!image)
        return NVK_FATBIN_IMAGE_INVALID;
    *image = (struct nvk_fatbin_module_image){0};
    if (!begin_fatbin(fatbin, fatbin_size, &cursor))
        return NVK_FATBIN_IMAGE_INVALID;

    struct fatbin_entry native = {0};
    struct fatbin_entry ptx = {0};
    bool duplicate_ptx = false;
    struct fatbin_entry entry;
    int status;
    while ((status = next_fatbin_entry(&cursor, &entry)) > 0) {
        bool is_native = entry.kind == CUDA_FATBIN_KIND_ELF && entry.sm == CUDA_FATBIN_SM86;
        bool is_ptx = entry.kind == CUDA_FATBIN_KIND_PTX && entry.sm && entry.sm <= CUDA_FATBIN_SM86;
        if (!is_native && !is_ptx)
            continue;
        if (is_ptx && (!(entry.flags & CUDA_FATBIN_64_BIT) || ptx_has_jit_options(&entry)))
            continue;

        enum fatbin_encoding encoding = entry_encoding(&entry);
        if (encoding == FATBIN_UNSUPPORTED_ENCODING)
            continue;
        if (is_native) {
            if (encoding == FATBIN_INVALID_ENCODING)
                return NVK_FATBIN_IMAGE_INVALID;
            if (encoding == FATBIN_PLAIN && !nvk_cubin_elf_is_sm86(entry.data, entry.size))
                continue;
            if (native.data)
                return NVK_FATBIN_IMAGE_INVALID;
            native = entry;
        } else if (entry.sm > ptx.sm) {
            ptx = entry;
            duplicate_ptx = false;
        } else if (entry.sm == ptx.sm) {
            duplicate_ptx = true;
        }
    }
    if (status < 0)
        return status;
    if (native.data)
        return materialize_module(&native, image);
    if (duplicate_ptx)
        return NVK_FATBIN_IMAGE_INVALID;
    if (ptx.data)
        return materialize_module(&ptx, image);
    return NVK_FATBIN_IMAGE_UNSUPPORTED;
}
