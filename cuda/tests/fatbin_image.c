#include "../fatbin_image.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    FATBIN_HEADER_SIZE = 16,
    FATBIN_ENTRY_HEADER_SIZE = 64,
    FATBIN_KIND_PTX = 1,
    FATBIN_KIND_ELF = 2,
    FATBIN_SM_86 = 86,
    FATBIN_LIMIT = 4096,
};

#define FATBIN_MAGIC UINT32_C(0xba55ed50)
#define FATBIN_VERSION 1
#define FATBIN_PTX_64BIT_FLAGS UINT64_C(0x15)
#define FATBIN_PTX_32BIT_FLAGS UINT64_C(0x14)
#define FATBIN_LZ4_FLAGS UINT64_C(0x2015)
#define FATBIN_UNKNOWN_COMPRESSION_FLAGS UINT64_C(0x1015)
#define FATBIN_PTX_VERSION_7_0 UINT32_C(0x00070000)

struct fatbin_builder {
    uint8_t bytes[FATBIN_LIMIT];
    size_t size;
};

static void write_u16(uint8_t *bytes, uint16_t value)
{
    bytes[0] = (uint8_t)value;
    bytes[1] = (uint8_t)(value >> 8);
}

static void write_u32(uint8_t *bytes, uint32_t value)
{
    for (unsigned int index = 0; index < 4; ++index)
        bytes[index] = (uint8_t)(value >> (8 * index));
}

static void write_u64(uint8_t *bytes, uint64_t value)
{
    for (unsigned int index = 0; index < 8; ++index)
        bytes[index] = (uint8_t)(value >> (8 * index));
}

static void builder_init(struct fatbin_builder *builder)
{
    memset(builder, 0, sizeof(*builder));
    builder->size = FATBIN_HEADER_SIZE;
    write_u32(builder->bytes, FATBIN_MAGIC);
    write_u16(builder->bytes + 4, FATBIN_VERSION);
    write_u16(builder->bytes + 6, FATBIN_HEADER_SIZE);
}

static bool builder_append(struct fatbin_builder *builder,
                           uint16_t kind,
                           uint32_t target,
                           uint64_t flags,
                           uint32_t compressed_size,
                           uint64_t decompressed_size,
                           const void *data,
                           size_t data_size)
{
    if (data_size > FATBIN_LIMIT - builder->size - FATBIN_ENTRY_HEADER_SIZE)
        return false;

    uint8_t *entry = builder->bytes + builder->size;
    memset(entry, 0, FATBIN_ENTRY_HEADER_SIZE);
    write_u16(entry, kind);
    write_u16(entry + 2, UINT16_C(0x0101));
    write_u32(entry + 4, FATBIN_ENTRY_HEADER_SIZE);
    write_u64(entry + 8, data_size);
    write_u32(entry + 16, compressed_size);
    if (kind == FATBIN_KIND_PTX)
        write_u32(entry + 24, FATBIN_PTX_VERSION_7_0);
    write_u32(entry + 28, target);
    write_u64(entry + 40, flags);
    write_u64(entry + 56, decompressed_size);
    if (data_size)
        memcpy(entry + FATBIN_ENTRY_HEADER_SIZE, data, data_size);
    builder->size += FATBIN_ENTRY_HEADER_SIZE + data_size;
    write_u64(builder->bytes + 8, builder->size - FATBIN_HEADER_SIZE);
    return true;
}

static bool builder_append_padding(struct fatbin_builder *builder,
                                   const uint8_t *padding,
                                   size_t padding_size)
{
    if (padding_size > 7 || padding_size > FATBIN_LIMIT - builder->size)
        return false;
    memcpy(builder->bytes + builder->size, padding, padding_size);
    builder->size += padding_size;
    write_u64(builder->bytes + 8, builder->size - FATBIN_HEADER_SIZE);
    return true;
}

static bool builder_add_nonempty_ptx_options(struct fatbin_builder *builder)
{
    if (builder->size < FATBIN_HEADER_SIZE + FATBIN_ENTRY_HEADER_SIZE)
        return false;

    uint8_t *entry = builder->bytes + FATBIN_HEADER_SIZE;
    size_t data_size = builder->size - FATBIN_HEADER_SIZE - FATBIN_ENTRY_HEADER_SIZE;
    if (data_size > FATBIN_LIMIT - builder->size - 16)
        return false;

    memmove(entry + 80, entry + FATBIN_ENTRY_HEADER_SIZE, data_size);
    memset(entry + FATBIN_ENTRY_HEADER_SIZE, 0, 16);
    write_u32(entry + 4, 80);
    write_u32(entry + 32, FATBIN_ENTRY_HEADER_SIZE);
    write_u32(entry + 36, 3);
    memcpy(entry + 64, "opt", 4);
    write_u32(entry + 72, 80);
    write_u32(entry + 76, 1);
    builder->size += 16;
    write_u64(builder->bytes + 8, builder->size - FATBIN_HEADER_SIZE);
    return true;
}

static void make_cubin(uint8_t image[64])
{
    memset(image, 0, 64);
    memcpy(image, "\x7f" "ELF", 4);
    image[4] = 2;
    image[5] = 1;
    image[6] = 1;
    image[8] = 7;
    write_u16(image + 0x10, 2);
    write_u16(image + 0x12, 190);
    write_u32(image + 0x30, UINT32_C(0x00340556));
}

static size_t make_lz4_literals(const uint8_t *source,
                               size_t source_size,
                               uint8_t *output,
                               size_t output_capacity)
{
    size_t extension_size = source_size < 15 ? 0 : (source_size - 15) / 255 + 1;
    size_t required = 1 + extension_size + source_size;
    if (required > output_capacity)
        return 0;

    output[0] = (uint8_t)((source_size < 15 ? source_size : 15) << 4);
    size_t cursor = 1;
    if (source_size >= 15) {
        size_t remaining = source_size - 15;
        while (remaining >= 255) {
            output[cursor++] = 255;
            remaining -= 255;
        }
        output[cursor++] = (uint8_t)remaining;
    }
    memcpy(output + cursor, source, source_size);
    return required;
}

static int fail(const char *message)
{
    fprintf(stderr, "FAIL fatbin image: %s\n", message);
    return EXIT_FAILURE;
}

static bool select_kind(const struct fatbin_builder *builder,
                        int expected_status,
                        enum nvk_fatbin_module_kind expected_kind,
                        const uint8_t *expected_data,
                        size_t expected_size,
                        bool expect_owned_storage)
{
    struct nvk_fatbin_module_image image = {0};
    int status = nvk_fatbin_select_module(builder->bytes, builder->size, &image);
    if (status != expected_status) {
        fprintf(stderr, "expected parser status %d, got %d\n", expected_status, status);
        free(image.storage);
        return false;
    }
    if (status != NVK_FATBIN_IMAGE_SUCCESS) {
        free(image.storage);
        return true;
    }
    bool matches = image.kind == expected_kind && image.data &&
                   image.size == expected_size &&
                   (!expected_size || memcmp(image.data, expected_data, expected_size) == 0) &&
                   ((image.storage != NULL) == expect_owned_storage) &&
                   (expected_kind != NVK_FATBIN_MODULE_PTX ||
                    image.ptx_version == FATBIN_PTX_VERSION_7_0);
    free(image.storage);
    return matches;
}

static bool test_plain_ptx_and_padding(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    static const uint8_t padded_ptx[] = ".version 7.0\0\0\0";
    struct fatbin_builder builder;
    builder_init(&builder);
    if (!builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                        FATBIN_PTX_64BIT_FLAGS, 0, 0,
                        padded_ptx, sizeof(padded_ptx) - 1))
        return false;
    return select_kind(&builder, NVK_FATBIN_IMAGE_SUCCESS, NVK_FATBIN_MODULE_PTX,
                       ptx, sizeof(ptx) - 1, false);
}

static bool test_native_cubin_priority(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    uint8_t cubin[64];
    struct fatbin_builder builder;
    make_cubin(cubin);
    builder_init(&builder);
    return builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                          FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx, sizeof(ptx) - 1) &&
           builder_append(&builder, FATBIN_KIND_ELF, FATBIN_SM_86, 0, 0, 0,
                          cubin, sizeof(cubin)) &&
           select_kind(&builder, NVK_FATBIN_IMAGE_SUCCESS, NVK_FATBIN_MODULE_CUBIN,
                       cubin, sizeof(cubin), false);
}

static bool test_runtime_cubin_api_compatibility(void)
{
    uint8_t cubin[64];
    struct fatbin_builder cubin_builder;
    make_cubin(cubin);
    builder_init(&cubin_builder);
    if (!builder_append(&cubin_builder, FATBIN_KIND_ELF, FATBIN_SM_86, 0, 0, 0,
                        cubin, sizeof(cubin)))
        return false;

    const uint8_t *selected = NULL;
    size_t selected_size = 0;
    int result = nvk_fatbin_find_cubin(cubin_builder.bytes, cubin_builder.size,
                                       &selected, &selected_size);
    if (result != NVK_FATBIN_IMAGE_SUCCESS || selected_size != sizeof(cubin) ||
        memcmp(selected, cubin, sizeof(cubin)) != 0)
        return false;

    static const uint8_t ptx[] = ".version 7.0";
    struct fatbin_builder ptx_builder;
    builder_init(&ptx_builder);
    if (!builder_append(&ptx_builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                        FATBIN_PTX_64BIT_FLAGS, 0, 0, ptx, sizeof(ptx) - 1))
        return false;
    return nvk_fatbin_find_cubin(ptx_builder.bytes, ptx_builder.size,
                                 &selected, &selected_size) ==
           NVK_FATBIN_IMAGE_UNSUPPORTED;
}

static bool test_highest_compatible_ptx(void)
{
    static const uint8_t ptx_52[] = ".version 5.2";
    static const uint8_t ptx_75[] = ".version 7.5";
    static const uint8_t ptx_86[] = ".version 8.6";
    static const uint8_t ptx_90[] = ".version 9.0";
    struct fatbin_builder builder;
    builder_init(&builder);
    return builder_append(&builder, FATBIN_KIND_PTX, 52, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_52, sizeof(ptx_52) - 1) &&
           builder_append(&builder, FATBIN_KIND_PTX, 75, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_75, sizeof(ptx_75) - 1) &&
           builder_append(&builder, FATBIN_KIND_PTX, 90, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_90, sizeof(ptx_90) - 1) &&
           builder_append(&builder, FATBIN_KIND_PTX, 86, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_86, sizeof(ptx_86) - 1) &&
           select_kind(&builder, NVK_FATBIN_IMAGE_SUCCESS, NVK_FATBIN_MODULE_PTX,
                       ptx_86, sizeof(ptx_86) - 1, false);
}

static bool test_duplicate_highest_ptx_is_invalid(void)
{
    static const uint8_t ptx_a[] = ".version 8.6";
    static const uint8_t ptx_b[] = ".version 8.6\n";
    static const uint8_t ptx_lower[] = ".version 7.5";
    struct fatbin_builder builder;
    builder_init(&builder);
    return builder_append(&builder, FATBIN_KIND_PTX, 75, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_lower, sizeof(ptx_lower) - 1) &&
           builder_append(&builder, FATBIN_KIND_PTX, 86, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_a, sizeof(ptx_a) - 1) &&
           builder_append(&builder, FATBIN_KIND_PTX, 86, FATBIN_PTX_64BIT_FLAGS, 0, 0,
                          ptx_b, sizeof(ptx_b) - 1) &&
           select_kind(&builder, NVK_FATBIN_IMAGE_INVALID, NVK_FATBIN_MODULE_PTX,
                       NULL, 0, false);
}

static bool test_unsupported_32bit_ptx(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    struct fatbin_builder builder;
    builder_init(&builder);
    return builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                          FATBIN_PTX_32BIT_FLAGS, 0, 0,
                          ptx, sizeof(ptx) - 1) &&
           select_kind(&builder, NVK_FATBIN_IMAGE_UNSUPPORTED,
                       NVK_FATBIN_MODULE_PTX, NULL, 0, false);
}

static bool test_nonempty_ptx_options_are_unsupported(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    struct fatbin_builder builder;
    builder_init(&builder);
    if (!builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                        FATBIN_PTX_64BIT_FLAGS, 0, 0,
                        ptx, sizeof(ptx) - 1) ||
        !builder_add_nonempty_ptx_options(&builder))
        return false;
    return select_kind(&builder, NVK_FATBIN_IMAGE_UNSUPPORTED,
                       NVK_FATBIN_MODULE_PTX, NULL, 0, false);
}

static bool test_lz4_ptx(void)
{
    static const uint8_t ptx[] = ".version 7.0\n// .version\n// end\n";
    static const uint8_t decoded_ptx[] = ".version 7.0\n// .version\n// end\n\0\0";
    uint8_t compressed[64];
    size_t cursor = 0;
    compressed[cursor++] = 0xf4; /* 16 literals followed by an 8-byte match. */
    compressed[cursor++] = 1;
    memcpy(compressed + cursor, decoded_ptx, 16);
    cursor += 16;
    compressed[cursor++] = 16;
    compressed[cursor++] = 0;
    compressed[cursor++] = 0xa0; /* Ten trailing literals, including two NUL bytes. */
    memcpy(compressed + cursor, decoded_ptx + 24, 10);
    cursor += 10;
    size_t compressed_size = cursor;
    struct fatbin_builder builder;
    builder_init(&builder);
    return compressed_size != 0 &&
           builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                          FATBIN_LZ4_FLAGS, (uint32_t)compressed_size,
                          sizeof(decoded_ptx) - 1, compressed, compressed_size) &&
           select_kind(&builder, NVK_FATBIN_IMAGE_SUCCESS, NVK_FATBIN_MODULE_PTX,
                       ptx, sizeof(ptx) - 1, true);
}

static bool test_unknown_codec_is_unsupported(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    uint8_t compressed[64];
    size_t compressed_size = make_lz4_literals(ptx, sizeof(ptx) - 1,
                                                compressed, sizeof(compressed));
    struct fatbin_builder builder;
    builder_init(&builder);
    return compressed_size != 0 &&
           builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                          FATBIN_UNKNOWN_COMPRESSION_FLAGS,
                          (uint32_t)compressed_size, sizeof(ptx) - 1,
                          compressed, compressed_size) &&
           select_kind(&builder, NVK_FATBIN_IMAGE_UNSUPPORTED,
                       NVK_FATBIN_MODULE_PTX, NULL, 0, false);
}

static bool test_malformed_lz4_lengths(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    uint8_t compressed[64];
    size_t compressed_size = make_lz4_literals(ptx, sizeof(ptx) - 1,
                                                compressed, sizeof(compressed));
    struct fatbin_builder builder;
    builder_init(&builder);
    if (!compressed_size ||
        !builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                        FATBIN_LZ4_FLAGS, (uint32_t)compressed_size + 1,
                        sizeof(ptx) - 1, compressed, compressed_size))
        return false;
    if (!select_kind(&builder, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    builder_init(&builder);
    if (!builder_append(&builder, FATBIN_KIND_PTX, FATBIN_SM_86,
                        FATBIN_LZ4_FLAGS, (uint32_t)compressed_size,
                        sizeof(ptx) - 2, compressed, compressed_size))
        return false;
    return select_kind(&builder, NVK_FATBIN_IMAGE_INVALID,
                       NVK_FATBIN_MODULE_PTX, NULL, 0, false);
}

static bool test_container_shapes(void)
{
    static const uint8_t ptx[] = ".version 7.0";
    struct fatbin_builder valid;
    builder_init(&valid);
    if (!builder_append(&valid, FATBIN_KIND_PTX, FATBIN_SM_86,
                        FATBIN_PTX_64BIT_FLAGS, 0, 0,
                       ptx, sizeof(ptx) - 1))
        return false;

    struct fatbin_builder malformed = valid;
    malformed.bytes[0] ^= 1;
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    write_u16(malformed.bytes + 4, 2);
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    write_u16(malformed.bytes + 6, FATBIN_HEADER_SIZE - 1);
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    ++malformed.size;
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    --malformed.size;
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    write_u32(malformed.bytes + FATBIN_HEADER_SIZE + 4,
              FATBIN_ENTRY_HEADER_SIZE - 1);
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    write_u64(malformed.bytes + FATBIN_HEADER_SIZE + 8, UINT64_MAX);
    if (!select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    static const uint8_t invalid_padding[] = {1};
    if (!builder_append_padding(&malformed, invalid_padding,
                                sizeof(invalid_padding)) ||
        !select_kind(&malformed, NVK_FATBIN_IMAGE_INVALID,
                     NVK_FATBIN_MODULE_PTX, NULL, 0, false))
        return false;

    malformed = valid;
    static const uint8_t zero_padding[] = {0, 0, 0};
    if (!builder_append_padding(&malformed, zero_padding,
                                sizeof(zero_padding)) ||
        !select_kind(&malformed, NVK_FATBIN_IMAGE_SUCCESS,
                     NVK_FATBIN_MODULE_PTX, ptx, sizeof(ptx) - 1, false))
        return false;

    if (!select_kind(&valid, NVK_FATBIN_IMAGE_SUCCESS, NVK_FATBIN_MODULE_PTX,
                     ptx, sizeof(ptx) - 1, false))
        return false;
    return true;
}

int main(void)
{
    if (!test_plain_ptx_and_padding())
        return fail("plain PTX and padding selection");
    if (!test_native_cubin_priority())
        return fail("native cubin priority");
    if (!test_runtime_cubin_api_compatibility())
        return fail("Runtime cubin extraction compatibility");
    if (!test_highest_compatible_ptx())
        return fail("highest compatible PTX selection");
    if (!test_duplicate_highest_ptx_is_invalid())
        return fail("duplicate highest PTX ambiguity");
    if (!test_unsupported_32bit_ptx())
        return fail("32-bit PTX target rejection");
    if (!test_nonempty_ptx_options_are_unsupported())
        return fail("nonempty PTXAS option rejection");
    if (!test_lz4_ptx())
        return fail("raw LZ4 PTX decode");
    if (!test_unknown_codec_is_unsupported())
        return fail("unknown compression codec");
    if (!test_malformed_lz4_lengths())
        return fail("malformed LZ4 lengths");
    if (!test_container_shapes())
        return fail("container shape validation");

    puts("PASS PTX, cubin, LZ4, selection, and fatbin shape cases");
    return EXIT_SUCCESS;
}
