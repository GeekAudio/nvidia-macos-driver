#include "cuda_subset.h"

#include "cubin_elf.h"
#include "fatbin_image.h"
#include "module_image_internal.h"
#include "ptx_loader.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_map.h>
#include <stdbool.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define NVK_CUBIN_MAX_SIZE (256u * 1024u * 1024u)
#define NVK_PTX_MAX_SIZE (64u * 1024u * 1024u)
#define NVK_FATBIN_WRAPPER_MAGIC UINT32_C(0x466243b1)
#define NVK_SHT_NOBITS 8u
#define NVK_PN_XNUM 0xffffu
#define NVK_SHN_XINDEX 0xffffu

struct FatbinWrapper64 {
    uint32_t magic;
    uint32_t version;
    uint64_t data;
    uint64_t filename;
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
    return (uint64_t)read_u32_le(bytes) |
           ((uint64_t)read_u32_le(bytes + 4) << 32);
}

static bool add_u64(uint64_t left, uint64_t right, uint64_t *result)
{
    if (right > UINT64_MAX - left)
        return false;
    *result = left + right;
    return true;
}

static bool multiply_u64(uint64_t left, uint64_t right, uint64_t *result)
{
    if (left != 0 && right > UINT64_MAX / left)
        return false;
    *result = left * right;
    return true;
}

static CUresult readable_region_end(const void *pointer, mach_vm_address_t *region_end)
{
    mach_vm_address_t address = (mach_vm_address_t)(uintptr_t)pointer;
    mach_vm_address_t region_address = address;
    mach_vm_size_t region_size = 0;
    vm_region_basic_info_data_64_t information = {0};
    mach_msg_type_number_t information_count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object_name = MACH_PORT_NULL;
    kern_return_t status;
    uint64_t end;

    if (!pointer || !region_end)
        return CUDA_ERROR_INVALID_VALUE;

    status = mach_vm_region(mach_task_self(), &region_address, &region_size,
                            VM_REGION_BASIC_INFO_64,
                            (vm_region_info_t)&information,
                            &information_count, &object_name);
    if (object_name != MACH_PORT_NULL)
        (void)mach_port_deallocate(mach_task_self(), object_name);
    if (status != KERN_SUCCESS || !(information.protection & VM_PROT_READ) ||
        region_address > address || region_size == 0 ||
        !add_u64(region_address, region_size, &end) || address >= end)
        return CUDA_ERROR_INVALID_VALUE;

    *region_end = end;
    return CUDA_SUCCESS;
}

static CUresult copy_from_vm(mach_vm_address_t source,
                             void *destination,
                             size_t size)
{
    mach_vm_size_t copied = 0;
    kern_return_t status;

    if ((!destination && size != 0) || size > UINT64_MAX - source)
        return CUDA_ERROR_INVALID_VALUE;
    if (size == 0)
        return CUDA_SUCCESS;

    status = mach_vm_read_overwrite(mach_task_self(), source, (mach_vm_size_t)size,
                                    (mach_vm_address_t)(uintptr_t)destination,
                                    &copied);
    if (status != KERN_SUCCESS || copied != size)
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

static CUresult copy_cubin_image_bytes(const uint8_t *bounded_bytes,
                                       mach_vm_address_t source,
                                       uint64_t available,
                                       uint64_t offset,
                                       void *destination,
                                       size_t size)
{
    uint64_t address;
    if (offset > available || size > available - offset)
        return CUDA_ERROR_INVALID_IMAGE;
    if (bounded_bytes) {
        memcpy(destination, bounded_bytes + (size_t)offset, size);
        return CUDA_SUCCESS;
    }
    if (!add_u64(source, offset, &address))
        return CUDA_ERROR_INVALID_IMAGE;
    return copy_from_vm(address, destination, size);
}

static CUresult derive_cubin_size(const uint8_t *bounded_bytes,
                                  mach_vm_address_t source,
                                  mach_vm_address_t region_end,
                                  uint8_t header[64],
                                  size_t *image_size)
{
    uint64_t available = region_end - source;
    uint64_t phoff;
    uint64_t shoff;
    uint64_t ph_table_size;
    uint64_t sh_table_size;
    uint64_t ph_table_end;
    uint64_t sh_table_end;
    uint64_t extent;
    uint16_t ehsize;
    uint16_t phentsize;
    uint16_t phnum;
    uint16_t shentsize;
    uint16_t shnum;
    uint16_t shstrndx;
    uint8_t entry[64];
    CUresult result;

    if (available < 64)
        return CUDA_ERROR_INVALID_IMAGE;
    result = copy_cubin_image_bytes(bounded_bytes, source, available, 0, header, 64);
    if (result != CUDA_SUCCESS)
        return result;
    if (memcmp(header, "\x7f" "ELF", 4) != 0 || header[4] != 2 ||
        header[5] != 1 || header[6] != 1 ||
        read_u16_le(header + 0x10) != 2 || read_u16_le(header + 0x12) != 190)
        return CUDA_ERROR_INVALID_IMAGE;

    ehsize = read_u16_le(header + 0x34);
    phoff = read_u64_le(header + 0x20);
    phentsize = read_u16_le(header + 0x36);
    phnum = read_u16_le(header + 0x38);
    shoff = read_u64_le(header + 0x28);
    shentsize = read_u16_le(header + 0x3a);
    shnum = read_u16_le(header + 0x3c);
    shstrndx = read_u16_le(header + 0x3e);

    if (ehsize < 64 || shnum == 0 ||
        shnum > 4096 || phnum > 4096 ||
        shstrndx == NVK_SHN_XINDEX || shstrndx >= shnum ||
        shentsize < 64 ||
        !multiply_u64(phentsize, phnum, &ph_table_size) ||
        !multiply_u64(shentsize, shnum, &sh_table_size) ||
        !add_u64(phoff, ph_table_size, &ph_table_end) ||
        !add_u64(shoff, sh_table_size, &sh_table_end))
        return CUDA_ERROR_INVALID_IMAGE;
    if ((phnum != 0 && (phoff == 0 || phentsize < 56 ||
                        ph_table_end > available || ph_table_end > NVK_CUBIN_MAX_SIZE)) ||
        (phnum == 0 && phentsize != 0 && phoff > available) ||
        shoff == 0 || sh_table_end > available || sh_table_end > NVK_CUBIN_MAX_SIZE)
        return CUDA_ERROR_INVALID_IMAGE;

    extent = ehsize > sh_table_end ? ehsize : sh_table_end;
    if (phnum != 0 && ph_table_end > extent)
        extent = ph_table_end;

    for (uint16_t index = 0; index < phnum; ++index) {
        uint64_t relative;
        uint64_t entry_offset;
        uint64_t file_end;
        uint64_t offset;
        uint64_t file_size;

        if (!multiply_u64(index, phentsize, &relative) ||
            !add_u64(phoff, relative, &entry_offset))
            return CUDA_ERROR_INVALID_IMAGE;
        result = copy_cubin_image_bytes(bounded_bytes, source, available,
                                        entry_offset, entry, 56);
        if (result != CUDA_SUCCESS)
            return CUDA_ERROR_INVALID_IMAGE;
        offset = read_u64_le(entry + 8);
        file_size = read_u64_le(entry + 32);
        if (!add_u64(offset, file_size, &file_end) || file_end > available ||
            file_end > NVK_CUBIN_MAX_SIZE)
            return CUDA_ERROR_INVALID_IMAGE;
        if (file_end > extent)
            extent = file_end;
    }

    for (uint16_t index = 0; index < shnum; ++index) {
        uint64_t relative;
        uint64_t entry_offset;
        uint64_t offset;
        uint64_t section_size;
        uint64_t section_end;
        uint32_t section_type;

        if (!multiply_u64(index, shentsize, &relative) ||
            !add_u64(shoff, relative, &entry_offset))
            return CUDA_ERROR_INVALID_IMAGE;
        result = copy_cubin_image_bytes(bounded_bytes, source, available,
                                        entry_offset, entry, 64);
        if (result != CUDA_SUCCESS)
            return CUDA_ERROR_INVALID_IMAGE;
        section_type = read_u32_le(entry + 4);
        offset = read_u64_le(entry + 24);
        section_size = read_u64_le(entry + 32);
        if (section_type == NVK_SHT_NOBITS)
            continue;
        if (!add_u64(offset, section_size, &section_end) ||
            section_end > available || section_end > NVK_CUBIN_MAX_SIZE)
            return CUDA_ERROR_INVALID_IMAGE;
        if (section_end > extent)
            extent = section_end;
    }

    if (extent < 64 || extent > NVK_CUBIN_MAX_SIZE || extent > available)
        return CUDA_ERROR_INVALID_IMAGE;
    *image_size = (size_t)extent;
    return CUDA_SUCCESS;
}

static CUresult compile_ptx_to_cubin(const uint8_t *source,
                                     size_t source_size,
                                     uint32_t ptx_version,
                                     const nvk_ptx_compile_options *options,
                                     char *error,
                                     size_t error_size,
                                     uint8_t **cubin_out,
                                     size_t *cubin_size_out)
{
    uint8_t *cubin = NULL;
    size_t cubin_size = 0;

    if (!cubin_out || !cubin_size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *cubin_out = NULL;
    *cubin_size_out = 0;

    int compile_result = nvk_ptx_compile_memory_with_options(
        (const char *)source, source_size, ptx_version, nvk_cuda_module_sm(), options,
        &cubin, &cubin_size, error, error_size);
    if (compile_result == NVK_PTX_INVALID_SOURCE) {
        free(cubin);
        return CUDA_ERROR_INVALID_PTX;
    }
    if (compile_result == NVK_PTX_COMPILER_NOT_FOUND) {
        free(cubin);
        return CUDA_ERROR_JIT_COMPILER_NOT_FOUND;
    }
    if (compile_result != NVK_PTX_SUCCESS) {
        free(cubin);
        return CUDA_ERROR_UNKNOWN;
    }

    if (!cubin || cubin_size == 0 || cubin_size > NVK_CUBIN_MAX_SIZE) {
        free(cubin);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    *cubin_out = cubin;
    *cubin_size_out = cubin_size;
    return CUDA_SUCCESS;
}

static CUresult compile_and_load_ptx(CUmodule *module, const uint8_t *source,
                                    size_t source_size, uint32_t ptx_version,
                                    char *error, size_t error_size)
{
    uint8_t *cubin = NULL;
    size_t cubin_size = 0;
    CUresult result = compile_ptx_to_cubin(source, source_size, ptx_version,
                                           NULL, error, error_size,
                                           &cubin, &cubin_size);
    if (result != CUDA_SUCCESS)
        return result;

    result = nvkCuModuleLoadCubin(module, cubin, cubin_size);
    free(cubin);
    return result;
}

static CUresult select_fatbin(const uint8_t *fatbin, size_t size,
                              struct nvk_fatbin_module_image *image)
{
    switch (nvk_fatbin_select_module(fatbin, size, nvk_cuda_module_sm(), image)) {
    case NVK_FATBIN_IMAGE_SUCCESS:
        return CUDA_SUCCESS;
    case NVK_FATBIN_IMAGE_UNSUPPORTED:
        return CUDA_ERROR_NOT_SUPPORTED;
    case NVK_FATBIN_IMAGE_NO_MEMORY:
        return CUDA_ERROR_OUT_OF_MEMORY;
    default:
        return CUDA_ERROR_INVALID_IMAGE;
    }
}

static CUresult load_fatbin_image(CUmodule *module,
                                  const struct nvk_fatbin_module_image *image,
                                  char *error, size_t error_size)
{
    if (image->kind == NVK_FATBIN_MODULE_PTX)
        return compile_and_load_ptx(module, image->data, image->size, image->ptx_version,
                                    error, error_size);
    return nvkCuModuleLoadCubin(module, image->data, image->size);
}

CUresult nvkCuModuleLoadFatbinImage(CUmodule *module,
                                    const struct nvk_fatbin_module_image *image)
{
    return load_fatbin_image(module, image, NULL, 0);
}

CUresult nvk_cu_module_load_fatbin_file_data(CUmodule *module, const void *data, size_t size)
{
    struct nvk_fatbin_module_image image = {0};
    *module = NULL;
    CUresult result = select_fatbin(data, size, &image);
    if (result == CUDA_SUCCESS)
        result = nvkCuModuleLoadFatbinImage(module, &image);
    free(image.storage);
    return result;
}

static CUresult select_fatbin_blob(mach_vm_address_t fatbin_address,
                                   struct nvk_fatbin_module_image *image,
                                   bool compact)
{
    uint8_t header[CUDA_FATBIN_HEADER_SIZE];
    uint8_t *fatbin;
    uint64_t fat_size;
    uint64_t total_size;
    uint16_t header_size;
    CUresult result = copy_from_vm(fatbin_address, header, sizeof(header));
    if (result != CUDA_SUCCESS)
        return CUDA_ERROR_INVALID_IMAGE;
    if (read_u32_le(header) != CUDA_FATBIN_MAGIC ||
        read_u16_le(header + 4) != CUDA_FATBIN_VERSION)
        return CUDA_ERROR_INVALID_IMAGE;
    header_size = read_u16_le(header + 6);
    fat_size = read_u64_le(header + 8);
    if (header_size < CUDA_FATBIN_HEADER_SIZE || header_size > CUDA_FATBIN_MAX_HEADER_SIZE ||
        fat_size == 0 || fat_size > CUDA_FATBIN_MAX_SIZE)
        return CUDA_ERROR_INVALID_IMAGE;
    total_size = header_size + fat_size;

    fatbin = malloc((size_t)total_size);
    if (!fatbin)
        return CUDA_ERROR_OUT_OF_MEMORY;
    /* A compiler's fatbin can span adjacent readable Mach VM regions. The
     * bounded kernel read verifies the entire span, including each boundary. */
    result = copy_from_vm(fatbin_address, fatbin, (size_t)total_size);
    if (result == CUDA_SUCCESS) {
        result = select_fatbin(fatbin, (size_t)total_size, image);
        if (result == CUDA_SUCCESS && !image->storage) {
            image->storage = fatbin;
            if (compact) {
                mach_vm_address_t base = (mach_vm_address_t)(uintptr_t)fatbin;
                mach_vm_address_t data = (mach_vm_address_t)(uintptr_t)image->data;
                uint64_t offset;
                if (data < base || (offset = data - base) > total_size ||
                    image->size > total_size - offset) {
                    image->storage = NULL;
                    result = CUDA_ERROR_INVALID_IMAGE;
                    goto done;
                }
                memmove(fatbin, image->data, image->size);
                image->data = fatbin;
            }
            return CUDA_SUCCESS;
        }
    } else {
        result = CUDA_ERROR_INVALID_IMAGE;
    }
done:
    free(fatbin);
    return result;
}

static CUresult select_fatbin_wrapper(mach_vm_address_t wrapper_address,
                                      struct nvk_fatbin_module_image *image,
                                      bool compact)
{
    struct FatbinWrapper64 wrapper;
    CUresult result;

    result = copy_from_vm(wrapper_address, &wrapper, sizeof(wrapper));
    if (result != CUDA_SUCCESS)
        return result;
    if (wrapper.magic != NVK_FATBIN_WRAPPER_MAGIC)
        return CUDA_ERROR_INVALID_IMAGE;
    if (wrapper.version != 1)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (wrapper.data == 0)
        return CUDA_ERROR_INVALID_IMAGE;

    return select_fatbin_blob((mach_vm_address_t)wrapper.data, image, compact);
}

CUresult nvkCuSelectFatbinImage(const void *wrapper, struct nvk_fatbin_module_image *image)
{
    *image = (struct nvk_fatbin_module_image){0};
    CUresult result = select_fatbin_wrapper((mach_vm_address_t)(uintptr_t)wrapper,
                                            image, false);
    if (result != CUDA_SUCCESS || image->data == image->storage)
        return result;

    /* Retain just the selected payload for Runtime registration. */
    uint8_t *payload = malloc(image->size);
    if (payload)
        memcpy(payload, image->data, image->size);
    free(image->storage);
    if (!payload) {
        *image = (struct nvk_fatbin_module_image){0};
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    image->data = payload;
    image->storage = payload;
    return CUDA_SUCCESS;
}

static CUresult copy_ptx_source(mach_vm_address_t address,
                                mach_vm_address_t region_end,
                                uint8_t **source_out,
                                size_t *source_size_out)
{
    const uint64_t available = region_end - address;
    const size_t maximum = available > NVK_PTX_MAX_SIZE + 1u
                               ? NVK_PTX_MAX_SIZE + 1u
                               : (size_t)available;
    uint8_t *source;
    size_t copied = 0;
    size_t source_size = 0;
    CUresult result = CUDA_ERROR_INVALID_IMAGE;

    if (!source_out || !source_size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *source_out = NULL;
    *source_size_out = 0;
    if (maximum == 0)
        return CUDA_ERROR_INVALID_IMAGE;
    source = malloc(maximum);
    if (!source)
        return CUDA_ERROR_OUT_OF_MEMORY;

    while (copied < maximum) {
        size_t chunk = maximum - copied;
        if (chunk > 4096)
            chunk = 4096;
        result = copy_from_vm(address + copied, source + copied, chunk);
        if (result != CUDA_SUCCESS) {
            result = CUDA_ERROR_INVALID_VALUE;
            goto done;
        }
        uint8_t *terminator = memchr(source + copied, 0, chunk);
        if (terminator) {
            source_size = (size_t)(terminator - source);
            if (source_size == 0 || source_size > NVK_PTX_MAX_SIZE) {
                result = CUDA_ERROR_INVALID_IMAGE;
                goto done;
            }
            break;
        }
        copied += chunk;
    }
    if (source_size == 0) {
        result = CUDA_ERROR_INVALID_IMAGE;
        goto done;
    }
    *source_out = source;
    *source_size_out = source_size;
    return CUDA_SUCCESS;

done:
    free(source);
    return result;
}

static CUresult copy_cubin_image(const uint8_t *bounded_bytes,
                                 mach_vm_address_t address,
                                 mach_vm_address_t region_end,
                                 uint8_t **cubin_out,
                                 size_t *cubin_size_out)
{
    uint8_t header[64];
    uint8_t *cubin;
    size_t cubin_size = 0;
    CUresult result;

    if (!cubin_out || !cubin_size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *cubin_out = NULL;
    *cubin_size_out = 0;
    result = derive_cubin_size(bounded_bytes, address, region_end, header, &cubin_size);
    if (result != CUDA_SUCCESS)
        return result;
    cubin = malloc(cubin_size);
    if (!cubin)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (bounded_bytes)
        memcpy(cubin, bounded_bytes, cubin_size);
    else {
        result = copy_from_vm(address, cubin, cubin_size);
        if (result != CUDA_SUCCESS) {
            free(cubin);
            return result;
        }
    }
    if (!nvk_cubin_elf_has_native_target(cubin, cubin_size)) {
        free(cubin);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    *cubin_out = cubin;
    *cubin_size_out = cubin_size;
    return CUDA_SUCCESS;
}

static CUresult copy_cubin_from_vm(mach_vm_address_t address,
                                   mach_vm_address_t region_end,
                                   uint8_t **cubin_out,
                                   size_t *cubin_size_out)
{
    return copy_cubin_image(NULL, address, region_end, cubin_out, cubin_size_out);
}

static CUresult cubin_size_from_bytes(const uint8_t *bytes,
                                      size_t bytes_size,
                                      size_t *cubin_size_out)
{
    mach_vm_address_t address = (mach_vm_address_t)(uintptr_t)bytes;
    mach_vm_address_t region_end;
    uint8_t header[64];
    size_t cubin_size = 0;
    CUresult result;

    if (!bytes || !cubin_size_out || bytes_size > UINT64_MAX - address)
        return CUDA_ERROR_INVALID_IMAGE;
    region_end = address + bytes_size;
    result = derive_cubin_size(bytes, address, region_end, header, &cubin_size);
    if (result != CUDA_SUCCESS)
        return result;
    if (!nvk_cubin_elf_has_native_target(bytes, cubin_size))
        return CUDA_ERROR_INVALID_IMAGE;
    *cubin_size_out = cubin_size;
    return CUDA_SUCCESS;
}

static CUresult copy_selected_cubin(struct nvk_fatbin_module_image *selected,
                                    const nvk_ptx_compile_options *options,
                                    char *error,
                                    size_t error_size,
                                    uint8_t **cubin_out,
                                    size_t *cubin_size_out)
{
    if (!selected || !selected->data || !cubin_out || !cubin_size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *cubin_out = NULL;
    *cubin_size_out = 0;

    if (selected->kind == NVK_FATBIN_MODULE_PTX)
        return compile_ptx_to_cubin(selected->data, selected->size,
                                    selected->ptx_version, options,
                                    error, error_size,
                                    cubin_out, cubin_size_out);
    if (selected->kind != NVK_FATBIN_MODULE_CUBIN || selected->size == 0 ||
        selected->size > NVK_CUBIN_MAX_SIZE)
        return CUDA_ERROR_INVALID_IMAGE;

    if (selected->storage && selected->data == selected->storage) {
        *cubin_out = selected->storage;
        *cubin_size_out = selected->size;
        selected->storage = NULL;
        return CUDA_SUCCESS;
    }

    uint8_t *cubin = malloc(selected->size);
    if (!cubin)
        return CUDA_ERROR_OUT_OF_MEMORY;
    memcpy(cubin, selected->data, selected->size);
    *cubin_out = cubin;
    *cubin_size_out = selected->size;
    return CUDA_SUCCESS;
}

static CUresult materialize_fatbin_at(mach_vm_address_t address,
                                      bool wrapper,
                                      const nvk_ptx_compile_options *options,
                                      char *error,
                                      size_t error_size,
                                      uint8_t **cubin_out,
                                      size_t *cubin_size_out)
{
    struct nvk_fatbin_module_image selected = {0};
    CUresult result = wrapper ? select_fatbin_wrapper(address, &selected, true)
                              : select_fatbin_blob(address, &selected, true);
    if (result == CUDA_SUCCESS)
        result = copy_selected_cubin(&selected, options, error, error_size,
                                     cubin_out, cubin_size_out);
    free(selected.storage);
    return result;
}

static CUresult materialize_ptx_at(mach_vm_address_t address,
                                   mach_vm_address_t region_end,
                                   const nvk_ptx_compile_options *options,
                                   char *error,
                                   size_t error_size,
                                   uint8_t **cubin_out,
                                   size_t *cubin_size_out)
{
    uint8_t *source = NULL;
    size_t source_size = 0;
    CUresult result = copy_ptx_source(address, region_end, &source, &source_size);
    if (result != CUDA_SUCCESS)
        return result;

    result = compile_ptx_to_cubin(source, source_size, 0, options,
                                  error, error_size,
                                  cubin_out, cubin_size_out);
    free(source);
    return result;
}

static CUresult materialize_module_image(const void *image,
                                         const nvk_ptx_compile_options *options,
                                         char *error,
                                         size_t error_size,
                                         uint8_t **cubin_out,
                                         size_t *cubin_size_out)
{
    mach_vm_address_t region_end;
    mach_vm_address_t image_address = (mach_vm_address_t)(uintptr_t)image;
    uint8_t magic[4];
    CUresult result;

    if (!cubin_out || !cubin_size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *cubin_out = NULL;
    *cubin_size_out = 0;
    if (!image)
        return CUDA_ERROR_INVALID_VALUE;
    result = readable_region_end(image, &region_end);
    if (result != CUDA_SUCCESS)
        return result;
    result = copy_from_vm(image_address, magic, sizeof(magic));
    if (result != CUDA_SUCCESS)
        return result;

    if (memcmp(magic, "\x7f" "ELF", sizeof(magic)) == 0)
        return copy_cubin_from_vm(image_address, region_end, cubin_out, cubin_size_out);

    const uint32_t image_magic = read_u32_le(magic);
    if (image_magic == NVK_FATBIN_WRAPPER_MAGIC)
        return materialize_fatbin_at(image_address, true, options,
                                     error, error_size,
                                     cubin_out, cubin_size_out);
    if (image_magic == CUDA_FATBIN_MAGIC)
        return materialize_fatbin_at(image_address, false, options,
                                     error, error_size,
                                     cubin_out, cubin_size_out);
    return materialize_ptx_at(image_address, region_end, options,
                              error, error_size,
                              cubin_out, cubin_size_out);
}

static CUresult load_module_data(CUmodule *module, const void *image,
                                 const nvk_ptx_compile_options *options,
                                 char *error, size_t error_size)
{
    CUcontext context = NULL;
    uint8_t *cubin = NULL;
    size_t cubin_size = 0;
    CUresult result;

    if (!module || !image)
        return CUDA_ERROR_INVALID_VALUE;
    *module = NULL;
    result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!context)
        return CUDA_ERROR_INVALID_CONTEXT;

    result = materialize_module_image(image, options, error, error_size,
                                      &cubin, &cubin_size);
    if (result == CUDA_SUCCESS)
        result = nvkCuModuleLoadCubin(module, cubin, cubin_size);
    free(cubin);
    if (result != CUDA_SUCCESS)
        *module = NULL;
    return result;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image)
{
    char error[512] = {0};
    return load_module_data(module, image, NULL, error, sizeof(error));
}

static void write_jit_log(const struct nvk_cuda_jit_log *log, const char *message)
{
    if (!log->size_slot)
        return;
    size_t length = strlen(message);
    size_t written = 0;
    if (log->capacity) {
        if (length >= log->capacity)
            length = log->capacity - 1;
        memcpy(log->buffer, message, length);
        log->buffer[length] = '\0';
        written = length ? length + 1 : 0;
    }
    *log->size_slot = (void *)(uintptr_t)written;
}

static CUresult parse_jit_options(unsigned count,
                                  CUjit_option *options,
                                  void **values,
                                  struct nvk_cuda_jit_log *info,
                                  struct nvk_cuda_jit_log *error,
                                  bool *verbose,
                                  nvk_ptx_compile_options *compile_options)
{
    unsigned int seen = 0;

    if (!info || !error || !verbose || !compile_options ||
        (count && (!options || !values)))
        return CUDA_ERROR_INVALID_VALUE;
    *info = (struct nvk_cuda_jit_log){0};
    *error = (struct nvk_cuda_jit_log){0};
    *verbose = false;
    *compile_options = (nvk_ptx_compile_options){0};

    for (unsigned int i = 0; i < count; ++i) {
        const CUjit_option option = options[i];
        uintptr_t value = (uintptr_t)values[i];
        switch (option) {
        case CU_JIT_INFO_LOG_BUFFER:
            info->buffer = values[i];
            break;
        case CU_JIT_ERROR_LOG_BUFFER:
            error->buffer = values[i];
            break;
        case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES:
        case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: {
            if (value > UINT_MAX)
                return CUDA_ERROR_INVALID_VALUE;
            struct nvk_cuda_jit_log *log = option == CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES
                                               ? info : error;
            log->size_slot = &values[i];
            log->capacity = value;
            break;
        }
        case CU_JIT_LOG_VERBOSE:
            *verbose = value != 0;
            break;
        case CU_JIT_GENERATE_DEBUG_INFO:
            compile_options->generate_debug_info = value != 0;
            break;
        case CU_JIT_GENERATE_LINE_INFO:
            compile_options->generate_line_info = value != 0;
            break;
        case CU_JIT_MAX_REGISTERS:
            if (value > UINT32_MAX)
                return CUDA_ERROR_INVALID_VALUE;
            compile_options->has_max_registers = true;
            compile_options->max_registers = (uint32_t)value;
            break;
        default:
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        unsigned int bit = 1u << option;
        if (seen & bit)
            return CUDA_ERROR_INVALID_VALUE;
        seen |= bit;
    }

    if ((info->buffer && !info->size_slot) || (info->capacity && !info->buffer) ||
        (error->buffer && !error->size_slot) || (error->capacity && !error->buffer))
        return CUDA_ERROR_INVALID_VALUE;
    compile_options->verbose = *verbose;
    compile_options->info_log = info->buffer;
    compile_options->info_log_capacity = info->capacity;
    if (info->buffer && info->capacity)
        info->buffer[0] = '\0';
    return CUDA_SUCCESS;
}

CUresult nvk_cuda_parse_jit_logs(unsigned count,
                                 CUjit_option *options,
                                 void **values,
                                 struct nvk_cuda_jit_logs *logs)
{
    if (!logs)
        return CUDA_ERROR_INVALID_VALUE;
    *logs = (struct nvk_cuda_jit_logs){0};
    return parse_jit_options(count, options, values, &logs->info, &logs->error,
                              &logs->verbose, &logs->compile_options);
}

void nvk_cuda_write_jit_logs(struct nvk_cuda_jit_logs *logs, CUresult result)
{
    if (!logs)
        return;
    const char *message = logs->diagnostic;
    if (result != CUDA_SUCCESS && !message[0])
        (void)cuGetErrorString(result, &message);
    write_jit_log(&logs->error, (result != CUDA_SUCCESS && message) ? message : "");
    /* The verbose PTX helper has already filled this bounded caller buffer. */
    if (logs->verbose && logs->info.size_slot && logs->info.capacity &&
        logs->info.buffer[0]) {
        size_t written = strnlen(logs->info.buffer, logs->info.capacity - 1) + 1;
        *logs->info.size_slot = (void *)(uintptr_t)written;
    } else {
        write_jit_log(&logs->info, (logs->verbose && result == CUDA_SUCCESS)
                                      ? "Loaded CUDA module." : "");
    }
}

CUresult cuModuleLoadDataEx(CUmodule *module,
                            const void *image,
                            unsigned int num_options,
                            CUjit_option *options,
                            void **option_values)
{
    if (!num_options)
        return cuModuleLoadData(module, image);
    if (!module || !image || !options || !option_values)
        return CUDA_ERROR_INVALID_VALUE;
    *module = NULL;
    struct nvk_cuda_jit_logs logs = {0};
    CUresult result = nvk_cuda_parse_jit_logs(num_options, options, option_values, &logs);
    if (result != CUDA_SUCCESS)
        return result;
    result = load_module_data(module, image, &logs.compile_options,
                              logs.diagnostic, sizeof(logs.diagnostic));
    nvk_cuda_write_jit_logs(&logs, result);
    return result;
}

CUresult nvk_cuda_library_cubin_from_data_with_options(
    const void *code, const nvk_ptx_compile_options *options,
    char *diagnostic, size_t diagnostic_size, uint8_t **cubin, size_t *size)
{
    CUresult result;

    if (diagnostic && diagnostic_size)
        diagnostic[0] = '\0';
    if (cubin)
        *cubin = NULL;
    if (size)
        *size = 0;
    if (!cubin || !size || !code || (!diagnostic && diagnostic_size))
        return CUDA_ERROR_INVALID_VALUE;

    result = materialize_module_image(code, options, diagnostic,
                                      diagnostic_size, cubin, size);
    if (result != CUDA_SUCCESS) {
        free(*cubin);
        *cubin = NULL;
        *size = 0;
    }
    return result;
}

static CUresult read_library_file(const char *path, uint8_t **bytes_out, size_t *size_out)
{
    struct stat file_status;
    int descriptor = -1;
    uint8_t *bytes = NULL;
    size_t file_size;
    size_t padded_size;
    size_t bytes_read = 0;
    CUresult result = CUDA_ERROR_INVALID_IMAGE;

    if (!path || !*path || !bytes_out || !size_out)
        return CUDA_ERROR_INVALID_VALUE;
    *bytes_out = NULL;
    *size_out = 0;

    do {
        descriptor = open(path, O_RDONLY | O_CLOEXEC);
    } while (descriptor < 0 && errno == EINTR);
    if (descriptor < 0)
        return errno == ENOENT ? CUDA_ERROR_FILE_NOT_FOUND : CUDA_ERROR_INVALID_VALUE;

    if (fstat(descriptor, &file_status) != 0 || !S_ISREG(file_status.st_mode) ||
        file_status.st_size < 1 ||
        (uint64_t)file_status.st_size > CUDA_FATBIN_MAX_SIZE + CUDA_FATBIN_MAX_HEADER_SIZE ||
        (uint64_t)file_status.st_size >= SIZE_MAX)
        goto done;
    file_size = (size_t)file_status.st_size;
    padded_size = (file_size < sizeof(uint32_t)) ? sizeof(uint32_t) : file_size;
    if (padded_size == SIZE_MAX)
        goto done;
    bytes = calloc(padded_size + 1, 1);
    if (!bytes) {
        result = CUDA_ERROR_OUT_OF_MEMORY;
        goto done;
    }

    while (bytes_read < file_size) {
        ssize_t amount = read(descriptor, bytes + bytes_read, file_size - bytes_read);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0)
            goto done;
        bytes_read += (size_t)amount;
    }

    *bytes_out = bytes;
    *size_out = file_size;
    bytes = NULL;
    result = CUDA_SUCCESS;

done:
    free(bytes);
    close(descriptor);
    return result;
}

static CUresult materialize_file_image(const uint8_t *bytes,
                                       size_t bytes_size,
                                       const nvk_ptx_compile_options *options,
                                       char *error,
                                       size_t error_size,
                                       uint8_t **cubin_out,
                                       size_t *cubin_size_out,
                                       uint8_t **file_bytes_inout)
{
    uint32_t image_magic;

    if (!bytes || !cubin_out || !cubin_size_out || !file_bytes_inout ||
        *file_bytes_inout != bytes)
        return CUDA_ERROR_INVALID_VALUE;
    *cubin_out = NULL;
    *cubin_size_out = 0;
    if (bytes_size < sizeof(uint32_t))
        return CUDA_ERROR_INVALID_IMAGE;

    image_magic = read_u32_le(bytes);
    if (image_magic == NVK_FATBIN_WRAPPER_MAGIC)
        return CUDA_ERROR_INVALID_IMAGE;
    if (image_magic == UINT32_C(0x464c457f)) {
        size_t cubin_size = 0;
        CUresult result = cubin_size_from_bytes(bytes, bytes_size, &cubin_size);
        if (result == CUDA_SUCCESS) {
            *cubin_out = *file_bytes_inout;
            *cubin_size_out = cubin_size;
            *file_bytes_inout = NULL;
        }
        return result;
    }
    if (image_magic == CUDA_FATBIN_MAGIC) {
        if (bytes_size < CUDA_FATBIN_HEADER_SIZE ||
            read_u16_le(bytes + 4) != CUDA_FATBIN_VERSION)
            return CUDA_ERROR_INVALID_IMAGE;
        uint16_t header_size = read_u16_le(bytes + 6);
        uint64_t payload_size = read_u64_le(bytes + 8);
        uint64_t total_size;
        if (header_size < CUDA_FATBIN_HEADER_SIZE ||
            header_size > CUDA_FATBIN_MAX_HEADER_SIZE || payload_size == 0 ||
            payload_size > CUDA_FATBIN_MAX_SIZE ||
            !add_u64(header_size, payload_size, &total_size) ||
            total_size > bytes_size)
            return CUDA_ERROR_INVALID_IMAGE;

        struct nvk_fatbin_module_image selected = {0};
        CUresult result = select_fatbin(bytes, (size_t)total_size, &selected);
        if (result == CUDA_SUCCESS && selected.kind == NVK_FATBIN_MODULE_CUBIN) {
            if (!selected.data || selected.size == 0 || selected.size > NVK_CUBIN_MAX_SIZE) {
                result = CUDA_ERROR_INVALID_IMAGE;
            } else if (selected.storage && selected.data == selected.storage) {
                *cubin_out = selected.storage;
                *cubin_size_out = selected.size;
                selected.storage = NULL;
            } else {
                uintptr_t base = (uintptr_t)bytes;
                uintptr_t data = (uintptr_t)selected.data;
                uint64_t offset;
                if (data >= base && (offset = data - base) <= bytes_size &&
                    selected.size <= bytes_size - offset) {
                    memmove(*file_bytes_inout, selected.data, selected.size);
                    *cubin_out = *file_bytes_inout;
                    *cubin_size_out = selected.size;
                    *file_bytes_inout = NULL;
                } else {
                    uint8_t *cubin = malloc(selected.size);
                    if (!cubin) {
                        result = CUDA_ERROR_OUT_OF_MEMORY;
                    } else {
                        memcpy(cubin, selected.data, selected.size);
                        *cubin_out = cubin;
                        *cubin_size_out = selected.size;
                    }
                }
            }
        } else if (result == CUDA_SUCCESS) {
            result = copy_selected_cubin(&selected, options, error, error_size,
                                         cubin_out, cubin_size_out);
        }
        free(selected.storage);
        return result;
    }

    size_t source_size = bytes_size;
    if (source_size && bytes[source_size - 1] == '\0')
        --source_size;
    if (source_size == 0 || source_size > NVK_PTX_MAX_SIZE)
        return CUDA_ERROR_INVALID_IMAGE;
    return compile_ptx_to_cubin(bytes, source_size, 0, options, error, error_size,
                                cubin_out, cubin_size_out);
}

CUresult nvk_cuda_library_cubin_from_file_with_options(
    const char *path, const nvk_ptx_compile_options *options,
    char *diagnostic, size_t diagnostic_size, uint8_t **cubin, size_t *size)
{
    uint8_t *bytes = NULL;
    size_t bytes_size = 0;
    CUresult result;

    if (diagnostic && diagnostic_size)
        diagnostic[0] = '\0';
    if (cubin)
        *cubin = NULL;
    if (size)
        *size = 0;
    if (!cubin || !size || !path || !*path || (!diagnostic && diagnostic_size))
        return CUDA_ERROR_INVALID_VALUE;

    result = read_library_file(path, &bytes, &bytes_size);
    if (result == CUDA_SUCCESS)
        result = materialize_file_image(bytes, bytes_size, options,
                                        diagnostic, diagnostic_size,
                                        cubin, size, &bytes);
    free(bytes);
    if (result != CUDA_SUCCESS) {
        free(*cubin);
        *cubin = NULL;
        *size = 0;
    }
    return result;
}
