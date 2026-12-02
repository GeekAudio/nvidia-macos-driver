#include "fatbin_image.h"
#include "cubin_elf.h"

#include <stdbool.h>

#define CUDA_FATBIN_MAGIC UINT32_C(0xba55ed50)
#define CUDA_FATBIN_VERSION 1
#define CUDA_FATBIN_HEADER_SIZE 16
#define CUDA_FATBIN_OBJECT_HEADER_MIN 64
#define CUDA_FATBIN_KIND_ELF 2
#define CUDA_FATBIN_SM86 86
#define CUDA_FATBIN_COMPRESSED_FLAGS UINT64_C(0x000000000000b000)
#define CUDA_FATBIN_MAX_SIZE (256u * 1024u * 1024u)
#define CUDA_FATBIN_MAX_OBJECTS 4096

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

int nvk_fatbin_find_cubin(const uint8_t *fatbin,
                          size_t fatbin_size,
                          const uint8_t **cubin,
                          size_t *cubin_size)
{
    uint16_t header_version;
    uint16_t header_size;
    uint64_t payload_size;
    uint64_t total_size;
    uint64_t cursor;
    uint64_t objects = 0;
    const uint8_t *selected = NULL;
    size_t selected_size = 0;
    bool unsupported_sm86_elf = false;

    if (!fatbin || !cubin || !cubin_size || fatbin_size < CUDA_FATBIN_HEADER_SIZE)
        return NVK_FATBIN_IMAGE_INVALID;

    if (read_u32_le(fatbin) != CUDA_FATBIN_MAGIC)
        return NVK_FATBIN_IMAGE_INVALID;

    header_version = read_u16_le(fatbin + 4);
    header_size = read_u16_le(fatbin + 6);
    payload_size = read_u64_le(fatbin + 8);
    if (header_version != CUDA_FATBIN_VERSION ||
        header_size < CUDA_FATBIN_HEADER_SIZE ||
        header_size > 4096 ||
        payload_size == 0 || payload_size > CUDA_FATBIN_MAX_SIZE ||
        payload_size > SIZE_MAX - header_size)
        return NVK_FATBIN_IMAGE_INVALID;

    total_size = (uint64_t)header_size + payload_size;
    if (total_size > fatbin_size)
        return NVK_FATBIN_IMAGE_INVALID;

    /* The declared fatbin region is authoritative. Reject unexpected trailing
     * data so callers cannot accidentally accept a truncated or concatenated
     * object by passing an overbroad buffer length. */
    if (total_size != fatbin_size)
        return NVK_FATBIN_IMAGE_INVALID;

    cursor = header_size;
    while (cursor < total_size) {
        const uint64_t remaining = total_size - cursor;
        const uint8_t *entry = fatbin + (size_t)cursor;
        uint16_t kind;
        uint32_t entry_header_size;
        uint64_t object_size;
        uint32_t sm;

        /* Some producers pad the final object to 8-byte alignment. */
        if (remaining < CUDA_FATBIN_OBJECT_HEADER_MIN) {
            if (remaining <= 7) {
                for (uint64_t index = 0; index < remaining; ++index)
                    if (entry[index] != 0)
                        return NVK_FATBIN_IMAGE_INVALID;
                break;
            }
            return NVK_FATBIN_IMAGE_INVALID;
        }

        if (++objects > CUDA_FATBIN_MAX_OBJECTS)
            return NVK_FATBIN_IMAGE_INVALID;

        kind = read_u16_le(entry);
        entry_header_size = read_u32_le(entry + 4);
        object_size = read_u64_le(entry + 8);
        sm = read_u32_le(entry + 28);
        if (entry_header_size < CUDA_FATBIN_OBJECT_HEADER_MIN ||
            entry_header_size > remaining ||
            object_size > remaining - entry_header_size)
            return NVK_FATBIN_IMAGE_INVALID;

        if (kind == CUDA_FATBIN_KIND_ELF && sm == CUDA_FATBIN_SM86) {
            const uint32_t compressed_size = read_u32_le(entry + 16);
            const uint32_t flags = read_u32_le(entry + 40);
            const uint32_t uncompressed_size = read_u32_le(entry + 56);

            if (object_size == 0 || object_size > CUDA_FATBIN_MAX_SIZE)
                return NVK_FATBIN_IMAGE_INVALID;

            if (!nvk_cubin_elf_is_sm86(entry + entry_header_size,
                                       (size_t)object_size) ||
                compressed_size != 0 || uncompressed_size != 0 ||
                (flags & CUDA_FATBIN_COMPRESSED_FLAGS) != 0) {
                unsupported_sm86_elf = true;
            } else {
                if (object_size == 0 || object_size > CUDA_FATBIN_MAX_SIZE ||
                    selected != NULL)
                    return NVK_FATBIN_IMAGE_INVALID;
                selected = entry + entry_header_size;
                selected_size = (size_t)object_size;
            }
        }

        cursor += (uint64_t)entry_header_size + object_size;
    }

    if (unsupported_sm86_elf)
        return NVK_FATBIN_IMAGE_UNSUPPORTED;
    if (!selected)
        return NVK_FATBIN_IMAGE_UNSUPPORTED;

    *cubin = selected;
    *cubin_size = selected_size;
    return NVK_FATBIN_IMAGE_SUCCESS;
}
