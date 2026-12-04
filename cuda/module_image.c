#include "cuda_subset.h"

#include "fatbin_image.h"
#include "ptx_loader.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_map.h>
#include <stdbool.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

static CUresult derive_cubin_size(mach_vm_address_t source,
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
    result = copy_from_vm(source, header, 64);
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
        uint64_t entry_address;
        uint64_t file_end;
        uint64_t offset;
        uint64_t file_size;

        if (!multiply_u64(index, phentsize, &relative) ||
            !add_u64(phoff, relative, &entry_offset) ||
            !add_u64(source, entry_offset, &entry_address))
            return CUDA_ERROR_INVALID_IMAGE;
        result = copy_from_vm(entry_address, entry, 56);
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
        uint64_t entry_address;
        uint64_t offset;
        uint64_t section_size;
        uint64_t section_end;
        uint32_t section_type;

        if (!multiply_u64(index, shentsize, &relative) ||
            !add_u64(shoff, relative, &entry_address) ||
            !add_u64(source, entry_address, &entry_address))
            return CUDA_ERROR_INVALID_IMAGE;
        result = copy_from_vm(entry_address, entry, 64);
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

static CUresult load_elf_image(CUmodule *module,
                               mach_vm_address_t address,
                               mach_vm_address_t region_end)
{
    uint8_t header[64];
    uint8_t *image;
    size_t image_size = 0;
    CUresult result = derive_cubin_size(address, region_end, header, &image_size);
    if (result != CUDA_SUCCESS)
        return result;

    image = malloc(image_size);
    if (!image)
        return CUDA_ERROR_OUT_OF_MEMORY;
    result = copy_from_vm(address, image, image_size);
    if (result == CUDA_SUCCESS)
        result = nvkCuModuleLoadCubin(module, image, image_size);
    free(image);
    return result;
}

static CUresult compile_and_load_ptx(CUmodule *module, const uint8_t *source,
                                    size_t source_size, uint32_t ptx_version,
                                    char *error, size_t error_size)
{
    uint8_t *cubin = NULL;
    size_t cubin_size = 0;
    int compile_result = nvk_ptx_compile_memory((const char *)source, source_size, ptx_version,
                                                &cubin, &cubin_size, error, error_size);
    if (compile_result == NVK_PTX_INVALID_SOURCE)
        return CUDA_ERROR_INVALID_PTX;
    if (compile_result == NVK_PTX_COMPILER_NOT_FOUND)
        return CUDA_ERROR_JIT_COMPILER_NOT_FOUND;
    if (compile_result != NVK_PTX_SUCCESS)
        return CUDA_ERROR_UNKNOWN;

    CUresult result = nvkCuModuleLoadCubin(module, cubin, cubin_size);
    free(cubin);
    return result;
}

static CUresult select_fatbin(const uint8_t *fatbin, size_t size,
                              struct nvk_fatbin_module_image *image)
{
    switch (nvk_fatbin_select_module(fatbin, size, image)) {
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
                                   struct nvk_fatbin_module_image *image)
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
            return CUDA_SUCCESS;
        }
    } else {
        result = CUDA_ERROR_INVALID_IMAGE;
    }
    free(fatbin);
    return result;
}

static CUresult select_fatbin_wrapper(mach_vm_address_t wrapper_address,
                                      struct nvk_fatbin_module_image *image)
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

    return select_fatbin_blob((mach_vm_address_t)wrapper.data, image);
}

CUresult nvkCuSelectFatbinImage(const void *wrapper, struct nvk_fatbin_module_image *image)
{
    *image = (struct nvk_fatbin_module_image){0};
    CUresult result = select_fatbin_wrapper((mach_vm_address_t)(uintptr_t)wrapper, image);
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

static CUresult load_ptx_image(CUmodule *module,
                               mach_vm_address_t address,
                               mach_vm_address_t region_end,
                               char *error, size_t error_size)
{
    const uint64_t available = region_end - address;
    const size_t maximum = available > NVK_PTX_MAX_SIZE + 1u
                               ? NVK_PTX_MAX_SIZE + 1u
                               : (size_t)available;
    uint8_t *source;
    size_t copied = 0;
    size_t source_size = 0;
    CUresult result = CUDA_ERROR_INVALID_IMAGE;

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
    result = compile_and_load_ptx(module, source, source_size, 0, error, error_size);

done:
    free(source);
    return result;
}

static CUresult load_module_data(CUmodule *module, const void *image,
                                 char *error, size_t error_size)
{
    CUcontext context = NULL;
    mach_vm_address_t region_end;
    mach_vm_address_t image_address = (mach_vm_address_t)(uintptr_t)image;
    uint8_t magic[4];
    CUresult result;

    if (!module || !image)
        return CUDA_ERROR_INVALID_VALUE;
    *module = NULL;
    result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (!context)
        return CUDA_ERROR_INVALID_CONTEXT;
    result = readable_region_end(image, &region_end);
    if (result != CUDA_SUCCESS)
        return result;
    result = copy_from_vm(image_address, magic, sizeof(magic));
    if (result != CUDA_SUCCESS)
        return result;

    if (memcmp(magic, "\x7f" "ELF", sizeof(magic)) == 0)
        return load_elf_image(module, image_address, region_end);
    const uint32_t image_magic = read_u32_le(magic);
    if (image_magic != NVK_FATBIN_WRAPPER_MAGIC && image_magic != CUDA_FATBIN_MAGIC)
        return load_ptx_image(module, image_address, region_end, error, error_size);

    struct nvk_fatbin_module_image selected = {0};
    if (image_magic == NVK_FATBIN_WRAPPER_MAGIC)
        result = select_fatbin_wrapper(image_address, &selected);
    else
        result = select_fatbin_blob(image_address, &selected);
    if (result == CUDA_SUCCESS)
        result = load_fatbin_image(module, &selected, error, error_size);
    free(selected.storage);
    return result;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image)
{
    char error[512] = {0};
    return load_module_data(module, image, error, sizeof(error));
}

struct jit_log {
    char *buffer;
    size_t capacity;
    void **size_slot;
};

static void write_jit_log(const struct jit_log *log, const char *message)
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
    struct jit_log info = {0}, error = {0};
    unsigned int seen = 0;
    bool verbose = false;
    for (unsigned int i = 0; i < num_options; ++i) {
        const CUjit_option option = options[i];
        uintptr_t value = (uintptr_t)option_values[i];
        switch (option) {
        case CU_JIT_INFO_LOG_BUFFER:
            info.buffer = option_values[i];
            break;
        case CU_JIT_ERROR_LOG_BUFFER:
            error.buffer = option_values[i];
            break;
        case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES:
        case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: {
            if (value > UINT_MAX)
                return CUDA_ERROR_INVALID_VALUE;
            struct jit_log *log = option == CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES
                                      ? &info : &error;
            log->size_slot = &option_values[i];
            log->capacity = value;
            break;
        }
        case CU_JIT_LOG_VERBOSE:
            verbose = value != 0;
            break;
        default:
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        unsigned int bit = 1u << option;
        if (seen & bit)
            return CUDA_ERROR_INVALID_VALUE;
        seen |= bit;
    }
    if ((info.buffer && !info.size_slot) || (info.capacity && !info.buffer) ||
        (error.buffer && !error.size_slot) || (error.capacity && !error.buffer))
        return CUDA_ERROR_INVALID_VALUE;
    char diagnostic[512] = {0};
    CUresult result = load_module_data(module, image, diagnostic, sizeof(diagnostic));
    const char *message = diagnostic;
    if (result != CUDA_SUCCESS && !diagnostic[0])
        (void)cuGetErrorString(result, &message);
    write_jit_log(&error, (result != CUDA_SUCCESS && message) ? message : "");
    write_jit_log(&info, (verbose && result == CUDA_SUCCESS) ? "Loaded CUDA module." : "");
    return result;
}
