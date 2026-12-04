#include "cubin_entries.h"

#include "cubin_elf.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

enum {
    NVK_CUBIN_ENTRY_ELF64_HEADER_SIZE = 64,
    NVK_CUBIN_ENTRY_ELF64_SECTION_SIZE = 64,
    NVK_CUBIN_ENTRY_ELF64_SYMBOL_SIZE = 24,
    NVK_CUBIN_ENTRY_MAX_IMAGE_SIZE = 256 * 1024 * 1024
};

enum {
    SHT_PROGBITS = 1,
    SHT_SYMTAB = 2,
    SHT_STRTAB = 3,
    SHT_RELA = 4,
    SHT_NOBITS = 8,
    SHT_REL = 9,
    SHT_DYNSYM = 11,
    SHF_ALLOC = 2,
    SHF_EXECINSTR = 4,
    STB_GLOBAL = 1,
    STB_WEAK = 2,
    STT_NOTYPE = 0,
    STT_OBJECT = 1,
    STT_FUNC = 2,
    STO_CUDA_ENTRY = 0x10,
    STV_MASK = 3
};

struct nvk_cubin_section_table {
    const uint8_t *image;
    size_t image_size;
    const uint8_t *headers;
    size_t stride;
    size_t count;
    const char *names;
    size_t names_size;
};

struct nvk_cubin_kernel_names {
    char **items;
    size_t count;
    size_t capacity;
    size_t *slots;
    size_t slot_capacity;
};

static uint16_t read_u16_le(const uint8_t *bytes)
{
    return (uint16_t)bytes[0] | (uint16_t)((uint16_t)bytes[1] << 8);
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
    uint64_t value = 0;
    for (unsigned int index = 0; index < 8; ++index)
        value |= (uint64_t)bytes[index] << (index * 8);
    return value;
}

static bool range_is_valid(uint64_t offset, uint64_t length, size_t capacity)
{
    return offset <= capacity && length <= (uint64_t)capacity - offset;
}

static bool bounded_string(const char *strings,
                           size_t strings_size,
                           uint32_t offset,
                           const char **value,
                           size_t *length)
{
    if (offset >= strings_size)
        return false;

    const size_t available = strings_size - (size_t)offset;
    const char *terminator = memchr(strings + offset, '\0', available);
    if (!terminator)
        return false;

    if (value)
        *value = strings + offset;
    if (length)
        *length = (size_t)(terminator - (strings + offset));
    return true;
}

static const uint8_t *section_header(const struct nvk_cubin_section_table *table,
                                     size_t index)
{
    return table->headers + index * table->stride;
}

static bool section_name(const struct nvk_cubin_section_table *table,
                         size_t index,
                         const char **name,
                         size_t *length)
{
    const uint32_t name_offset = read_u32_le(section_header(table, index));
    return bounded_string(table->names, table->names_size, name_offset,
                          name, length);
}

static bool section_table_init(const uint8_t *image,
                               size_t image_size,
                               struct nvk_cubin_section_table *table)
{
    if (!image || image_size < NVK_CUBIN_ENTRY_ELF64_HEADER_SIZE ||
        image_size > NVK_CUBIN_ENTRY_MAX_IMAGE_SIZE ||
        !nvk_cubin_elf_has_native_target(image, image_size))
        return false;

    const uint64_t section_offset = read_u64_le(image + 0x28);
    const uint16_t section_stride = read_u16_le(image + 0x3a);
    const uint16_t section_count = read_u16_le(image + 0x3c);
    const uint16_t string_index = read_u16_le(image + 0x3e);
    if (section_stride < NVK_CUBIN_ENTRY_ELF64_SECTION_SIZE ||
        section_count == 0 || string_index >= section_count ||
        section_offset > image_size ||
        section_count > (image_size - (size_t)section_offset) / section_stride)
        return false;

    table->image = image;
    table->image_size = image_size;
    table->headers = image + (size_t)section_offset;
    table->stride = section_stride;
    table->count = section_count;

    const uint8_t *strings_header = section_header(table, string_index);
    const uint32_t strings_type = read_u32_le(strings_header + 4);
    const uint64_t strings_offset = read_u64_le(strings_header + 0x18);
    const uint64_t strings_size = read_u64_le(strings_header + 0x20);
    if (strings_type != SHT_STRTAB || strings_size == 0 ||
        !range_is_valid(strings_offset, strings_size, image_size) ||
        image[strings_offset] != '\0')
        return false;

    table->names = (const char *)image + (size_t)strings_offset;
    table->names_size = (size_t)strings_size;

    for (size_t index = 0; index < table->count; ++index) {
        const uint8_t *header = section_header(table, index);
        const uint32_t type = read_u32_le(header + 4);
        const uint64_t offset = read_u64_le(header + 0x18);
        const uint64_t size = read_u64_le(header + 0x20);
        if (!section_name(table, index, NULL, NULL) ||
            (type != SHT_NOBITS && !range_is_valid(offset, size, image_size)))
            return false;
    }
    return true;
}

CUresult nvk_cuda_cubin_nvk_import_view(const uint8_t *image, size_t size,
                                        uint8_t **view)
{
    *view = NULL;
    struct nvk_cubin_section_table table;
    if (!section_table_init(image, size, &table))
        return CUDA_SUCCESS;

    for (size_t index = 0; index < table.count; ++index) {
        const uint8_t *header = section_header(&table, index);
        const uint32_t type = read_u32_le(header + 4);
        const uint32_t target_index = read_u32_le(header + 0x2c);
        if ((type != SHT_REL && type != SHT_RELA) ||
            !read_u64_le(header + 0x20) || target_index >= table.count)
            continue;
        const uint8_t *target = section_header(&table, target_index);
        const char *name;
        if (read_u32_le(target + 4) != SHT_PROGBITS ||
            (read_u64_le(target + 8) & (SHF_ALLOC | SHF_EXECINSTR)) ||
            !section_name(&table, target_index, &name, NULL) ||
            strcmp(name, ".nv_debug_line_sass") != 0)
            continue;

        if (!*view) {
            *view = malloc(size);
            if (!*view)
                return CUDA_ERROR_OUT_OF_MEMORY;
            memcpy(*view, image, size);
        }
        /* The bundled NVK linker rejects this non-loadable debug relocation.
         * Hide its relocation records only from NVK, keeping the original
         * image available to the Driver and later debugging consumers. */
        memset(*view + (size_t)(header - image) + 0x20, 0, 8);
    }
    return CUDA_SUCCESS;
}

static uint64_t hash_name(const char *name, size_t length)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t index = 0; index < length; ++index) {
        hash ^= (uint8_t)name[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static bool next_power_of_two(size_t value, size_t *result)
{
    size_t power = 1;
    while (power < value) {
        if (power > SIZE_MAX / 2)
            return false;
        power *= 2;
    }
    *result = power;
    return true;
}

static bool grow_name_list(struct nvk_cubin_kernel_names *list)
{
    size_t new_capacity;
    if (list->capacity == 0) {
        new_capacity = 8;
    } else if (list->capacity > (size_t)UINT_MAX / 2) {
        new_capacity = UINT_MAX;
    } else {
        new_capacity = list->capacity * 2;
    }
    if (new_capacity <= list->count || new_capacity > SIZE_MAX / sizeof(*list->items) ||
        new_capacity > SIZE_MAX / 2)
        return false;

    size_t new_slot_capacity;
    if (!next_power_of_two(new_capacity * 2, &new_slot_capacity) ||
        new_slot_capacity > SIZE_MAX / sizeof(*list->slots))
        return false;

    char **new_items = calloc(new_capacity, sizeof(*new_items));
    size_t *new_slots = calloc(new_slot_capacity, sizeof(*new_slots));
    if (!new_items || !new_slots) {
        free(new_items);
        free(new_slots);
        return false;
    }

    if (list->count)
        memcpy(new_items, list->items, list->count * sizeof(*new_items));
    for (size_t index = 0; index < list->count; ++index) {
        const char *name = list->items[index];
        const size_t length = strlen(name);
        size_t slot = (size_t)hash_name(name, length) & (new_slot_capacity - 1);
        while (new_slots[slot] != 0)
            slot = (slot + 1) & (new_slot_capacity - 1);
        new_slots[slot] = index + 1;
    }

    free(list->items);
    free(list->slots);
    list->items = new_items;
    list->capacity = new_capacity;
    list->slots = new_slots;
    list->slot_capacity = new_slot_capacity;
    return true;
}

static bool append_unique_name(struct nvk_cubin_kernel_names *list,
                               const char *name,
                               size_t length)
{
    if (list->slot_capacity == 0 && !grow_name_list(list))
        return false;

    const uint64_t hash = hash_name(name, length);
    size_t slot = (size_t)hash & (list->slot_capacity - 1);
    while (list->slots[slot] != 0) {
        const char *existing = list->items[list->slots[slot] - 1];
        if (strlen(existing) == length && memcmp(existing, name, length) == 0)
            return true;
        slot = (slot + 1) & (list->slot_capacity - 1);
    }

    if (list->count >= UINT_MAX ||
        (list->count == list->capacity && !grow_name_list(list)))
        return false;

    slot = (size_t)hash & (list->slot_capacity - 1);
    while (list->slots[slot] != 0)
        slot = (slot + 1) & (list->slot_capacity - 1);

    char *copy = malloc(length + 1);
    if (!copy)
        return false;
    memcpy(copy, name, length);
    copy[length] = '\0';
    list->items[list->count] = copy;
    list->slots[slot] = list->count + 1;
    ++list->count;
    return true;
}

static void free_name_list(struct nvk_cubin_kernel_names *list)
{
    for (size_t index = 0; index < list->count; ++index)
        free(list->items[index]);
    free(list->items);
    free(list->slots);
    memset(list, 0, sizeof(*list));
}

static bool is_named_text_section(const struct nvk_cubin_section_table *table,
                                  size_t index,
                                  const char *symbol_name,
                                  size_t symbol_name_length)
{
    const uint8_t *header = section_header(table, index);
    const uint32_t type = read_u32_le(header + 4);
    const uint64_t flags = read_u64_le(header + 8);
    const char *name;
    size_t name_length;
    if (type != SHT_PROGBITS || !(flags & SHF_EXECINSTR) ||
        !section_name(table, index, &name, &name_length) ||
        name_length < 6 || memcmp(name, ".text.", 6) != 0)
        return false;

    return name_length - 6 == symbol_name_length &&
           memcmp(name + 6, symbol_name, symbol_name_length) == 0;
}

static CUresult scan_symbol_table(const struct nvk_cubin_section_table *table,
                                  size_t index,
                                  uint64_t *total_symbols,
                                  struct nvk_cubin_kernel_names *names)
{
    const uint8_t *header = section_header(table, index);
    const uint64_t symbols_offset = read_u64_le(header + 0x18);
    const uint64_t symbols_size = read_u64_le(header + 0x20);
    const uint32_t strings_index = read_u32_le(header + 0x28);
    const uint64_t entry_size = read_u64_le(header + 0x38);
    if (strings_index >= table->count || entry_size != NVK_CUBIN_ENTRY_ELF64_SYMBOL_SIZE ||
        symbols_size < entry_size || symbols_size % entry_size != 0)
        return CUDA_ERROR_INVALID_IMAGE;

    const uint64_t symbol_count = symbols_size / entry_size;
    if (symbol_count > UINT64_MAX - *total_symbols)
        return CUDA_ERROR_INVALID_IMAGE;
    *total_symbols += symbol_count;

    const uint8_t *strings_header = section_header(table, strings_index);
    if (read_u32_le(strings_header + 4) != SHT_STRTAB)
        return CUDA_ERROR_INVALID_IMAGE;
    const uint64_t strings_offset = read_u64_le(strings_header + 0x18);
    const uint64_t strings_size = read_u64_le(strings_header + 0x20);
    if (strings_size == 0 || !range_is_valid(strings_offset, strings_size, table->image_size))
        return CUDA_ERROR_INVALID_IMAGE;
    const char *strings = (const char *)table->image + (size_t)strings_offset;
    if (strings[0] != '\0')
        return CUDA_ERROR_INVALID_IMAGE;

    const uint8_t *symbols = table->image + (size_t)symbols_offset;
    for (size_t symbol_index = 0; symbol_index < (size_t)symbol_count; ++symbol_index) {
        const uint8_t *symbol = symbols + symbol_index * NVK_CUBIN_ENTRY_ELF64_SYMBOL_SIZE;
        const uint32_t name_offset = read_u32_le(symbol);
        const uint8_t info = symbol[4];
        const uint8_t other = symbol[5];
        const uint16_t section_index = read_u16_le(symbol + 6);
        const char *name;
        size_t name_length;
        if (!bounded_string(strings, (size_t)strings_size, name_offset,
                            &name, &name_length))
            return CUDA_ERROR_INVALID_IMAGE;

        const uint8_t binding = info >> 4;
        const uint8_t type = info & 0x0f;
        if ((binding != STB_GLOBAL && binding != STB_WEAK) || type != STT_FUNC ||
            !(other & STO_CUDA_ENTRY) || (other & STV_MASK) != 0 ||
            section_index == 0 || section_index >= table->count || name_length == 0)
            continue;

        if (is_named_text_section(table, section_index, name, name_length) &&
            !append_unique_name(names, name, name_length))
            return names->count >= UINT_MAX
                       ? CUDA_ERROR_INVALID_IMAGE
                       : CUDA_ERROR_OUT_OF_MEMORY;
    }
    return CUDA_SUCCESS;
}

CUresult nvk_cuda_cubin_kernel_names(const uint8_t *bytes,
                                     size_t size,
                                     char ***names,
                                     unsigned int *count)
{
    if (names)
        *names = NULL;
    if (count)
        *count = 0;
    if (!names || !count || !bytes || size == 0 ||
        size > NVK_CUBIN_ENTRY_MAX_IMAGE_SIZE)
        return CUDA_ERROR_INVALID_VALUE;

    struct nvk_cubin_section_table table = {0};
    if (!section_table_init(bytes, size, &table))
        return CUDA_ERROR_INVALID_IMAGE;

    struct nvk_cubin_kernel_names parsed = {0};
    uint64_t total_symbols = 0;
    CUresult result = CUDA_SUCCESS;
    for (size_t index = 0; index < table.count; ++index) {
        const uint32_t type = read_u32_le(section_header(&table, index) + 4);
        if (type != SHT_SYMTAB && type != SHT_DYNSYM)
            continue;
        result = scan_symbol_table(&table, index, &total_symbols, &parsed);
        if (result != CUDA_SUCCESS)
            goto fail;
    }

    free(parsed.slots);
    *names = parsed.items;
    *count = (unsigned int)parsed.count;
    return CUDA_SUCCESS;

fail:
    free_name_list(&parsed);
    return result;
}

bool nvk_cuda_cubin_has_data_symbol(const uint8_t *bytes, size_t size, const char *name)
{
    struct nvk_cubin_section_table table = {0};
    if (!section_table_init(bytes, size, &table))
        return true;
    for (size_t index = 0; index < table.count; ++index) {
        const uint8_t *header = section_header(&table, index);
        const uint32_t type = read_u32_le(header + 4);
        if (type != SHT_SYMTAB && type != SHT_DYNSYM)
            continue;
        /* Library admission checked the symbol and string table ranges. */
        const uint8_t *symbols = bytes + read_u64_le(header + 0x18);
        const size_t count = read_u64_le(header + 0x20) / NVK_CUBIN_ENTRY_ELF64_SYMBOL_SIZE;
        const uint8_t *strings_header = section_header(&table, read_u32_le(header + 0x28));
        const char *strings = (const char *)bytes + read_u64_le(strings_header + 0x18);
        for (size_t symbol_index = 0; symbol_index < count; ++symbol_index) {
            const uint8_t *symbol = symbols + symbol_index * NVK_CUBIN_ENTRY_ELF64_SYMBOL_SIZE;
            const unsigned int kind = symbol[4] & 0x0f;
            const uint16_t section = read_u16_le(symbol + 6);
            if ((kind == STT_OBJECT || kind == STT_NOTYPE) &&
                section > 0 && section < table.count &&
                strcmp(strings + read_u32_le(symbol), name) == 0)
                return true;
        }
    }
    return false;
}
