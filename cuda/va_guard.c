#define _DARWIN_C_SOURCE 1
#include "va_guard.h"

#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_error.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t g_guard_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_guard_base;
static uint64_t g_guard_size;
static size_t g_guard_references;

static int set_error(char *error, size_t capacity, const char *format, ...)
{
    if (error && capacity > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, capacity, format, args);
        va_end(args);
    }
    return -1;
}

static bool range_is_valid(uint64_t base, uint64_t size)
{
    if (base == 0 || size == 0 || size > UINT64_MAX - base ||
        base > UINTPTR_MAX || size > SIZE_MAX)
        return false;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        return false;
    uint64_t page = (uint64_t)page_size;
    return (base % page) == 0 && (size % page) == 0;
}

static bool parse_unsigned_token(const char *text, size_t length,
                                 uint64_t *value)
{
    if (!text || !value || length == 0 || length > 128 ||
        text[0] == '+' || text[0] == '-')
        return false;

    int base = 10;
    size_t first_digit = 0;
    if (length >= 2 && text[0] == '0' &&
        (text[1] == 'x' || text[1] == 'X')) {
        base = 16;
        first_digit = 2;
        if (first_digit == length)
            return false;
    }

    for (size_t index = first_digit; index < length; ++index) {
        unsigned char character = (unsigned char)text[index];
        bool decimal_digit = character >= '0' && character <= '9';
        bool hex_digit = (character >= 'a' && character <= 'f') ||
                         (character >= 'A' && character <= 'F');
        if (!decimal_digit && (base != 16 || !hex_digit))
            return false;
    }

    char token[129];
    memcpy(token, text, length);
    token[length] = '\0';
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(token, &end, base);
    if (errno == ERANGE || !end || end != token + length)
        return false;
    *value = (uint64_t)parsed;
    return (unsigned long long)*value == parsed;
}

int nvkCudaVaGuardParseRange(const char *text, uint64_t *base,
                             uint64_t *size, char *error,
                             size_t error_capacity)
{
    if (!text || !text[0] || !base || !size)
        return set_error(error, error_capacity,
                         "CUDA VA guard needs a nonempty base:size value");

    if (strnlen(text, 129) > 128)
        return set_error(error, error_capacity,
                         "CUDA VA guard value exceeds 128 characters");

    const char *separator = strchr(text, ':');
    if (!separator || separator == text || !separator[1] ||
        strchr(separator + 1, ':'))
        return set_error(error, error_capacity,
                         "invalid CUDA VA guard '%s' (expected base:size)",
                         text);

    uint64_t base_value = 0;
    uint64_t size_value = 0;
    size_t base_length = (size_t)(separator - text);
    size_t size_length = strlen(separator + 1);
    if (!parse_unsigned_token(text, base_length, &base_value))
        return set_error(error, error_capacity,
                         "invalid CUDA VA guard base in '%s'", text);
    if (!parse_unsigned_token(separator + 1, size_length, &size_value))
        return set_error(error, error_capacity,
                         "invalid CUDA VA guard size in '%s'", text);

    if (!range_is_valid(base_value, size_value))
        return set_error(error, error_capacity,
                         "CUDA VA guard range in '%s' is zero, unaligned, "
                         "or overflows the process address space", text);

    *base = base_value;
    *size = size_value;
    return 0;
}

static int verify_no_access(uint64_t base, uint64_t size,
                            char *error, size_t error_capacity)
{
    uint64_t end = base + size;
    uint64_t cursor = base;
    while (cursor < end) {
        mach_vm_address_t region_address = (mach_vm_address_t)cursor;
        mach_vm_size_t region_size = 0;
        vm_region_basic_info_data_64_t info = {0};
        mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object_name = MACH_PORT_NULL;
        kern_return_t result = mach_vm_region(
            mach_task_self(), &region_address, &region_size,
            VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info,
            &info_count, &object_name);
        if (object_name != MACH_PORT_NULL)
            (void)mach_port_deallocate(mach_task_self(), object_name);

        if (result != KERN_SUCCESS || region_address > cursor ||
            region_size == 0 || region_size > UINT64_MAX - region_address ||
            cursor >= (uint64_t)region_address + region_size ||
            info.protection != VM_PROT_NONE ||
            info.max_protection != VM_PROT_NONE)
            return set_error(error, error_capacity,
                             "CUDA VA guard verification failed at 0x%llx",
                             (unsigned long long)cursor);

        uint64_t next = (uint64_t)region_address + region_size;
        cursor = next < end ? next : end;
    }
    return 0;
}

int nvkCudaVaGuardReserve(nvkCudaVaGuard *guard, uint64_t base,
                          uint64_t size, char *error,
                          size_t error_capacity)
{
    if (!guard || guard->active || !range_is_valid(base, size))
        return set_error(error, error_capacity,
                         "invalid or already active CUDA VA guard");

    (void)pthread_mutex_lock(&g_guard_lock);
    if (g_guard_references != 0) {
        if (base != g_guard_base || size != g_guard_size ||
            g_guard_references == SIZE_MAX) {
            (void)pthread_mutex_unlock(&g_guard_lock);
            return set_error(error, error_capacity,
                             "a different CUDA VA guard is already active");
        }
        g_guard_references++;
        guard->base = base;
        guard->size = size;
        guard->active = true;
        (void)pthread_mutex_unlock(&g_guard_lock);
        return 0;
    }

    mach_vm_address_t address = (mach_vm_address_t)base;
    /* VM_FLAGS_FIXED without VM_FLAGS_OVERWRITE makes this atomic and leaves
     * any pre-existing host mapping untouched. MEMORY_OBJECT_NULL reserves
     * virtual address space only; no backing pages or physical VRAM are used. */
    kern_return_t result = mach_vm_map(
        mach_task_self(), &address, (mach_vm_size_t)size, 0, VM_FLAGS_FIXED,
        MACH_PORT_NULL, 0, FALSE, VM_PROT_NONE, VM_PROT_NONE,
        VM_INHERIT_NONE);
    if (result != KERN_SUCCESS) {
        (void)pthread_mutex_unlock(&g_guard_lock);
        return set_error(error, error_capacity,
                         "could not reserve CUDA VA range [0x%llx,0x%llx): %s",
                         (unsigned long long)base,
                         (unsigned long long)(base + size),
                         mach_error_string(result));
    }
    if (address != (mach_vm_address_t)base) {
        (void)mach_vm_deallocate(mach_task_self(), address,
                                 (mach_vm_size_t)size);
        (void)pthread_mutex_unlock(&g_guard_lock);
        return set_error(error, error_capacity,
                         "Mach returned unexpected CUDA VA reservation base");
    }

    if (verify_no_access(base, size, error, error_capacity) != 0) {
        (void)mach_vm_deallocate(mach_task_self(), address,
                                 (mach_vm_size_t)size);
        (void)pthread_mutex_unlock(&g_guard_lock);
        return -1;
    }

    g_guard_base = base;
    g_guard_size = size;
    g_guard_references = 1;
    guard->base = base;
    guard->size = size;
    guard->active = true;
    (void)pthread_mutex_unlock(&g_guard_lock);
    return 0;
}

int nvkCudaVaGuardRelease(nvkCudaVaGuard *guard, char *error,
                          size_t error_capacity)
{
    if (!guard)
        return set_error(error, error_capacity, "CUDA VA guard is null");
    if (!guard->active)
        return 0;

    (void)pthread_mutex_lock(&g_guard_lock);
    if (g_guard_references == 0 || guard->base != g_guard_base ||
        guard->size != g_guard_size) {
        (void)pthread_mutex_unlock(&g_guard_lock);
        return set_error(error, error_capacity,
                         "CUDA VA guard reference is inconsistent");
    }
    if (g_guard_references > 1) {
        g_guard_references--;
        memset(guard, 0, sizeof(*guard));
        (void)pthread_mutex_unlock(&g_guard_lock);
        return 0;
    }

    kern_return_t result = mach_vm_deallocate(
        mach_task_self(), (mach_vm_address_t)guard->base,
        (mach_vm_size_t)guard->size);
    if (result != KERN_SUCCESS) {
        (void)pthread_mutex_unlock(&g_guard_lock);
        return set_error(error, error_capacity,
                         "could not release CUDA VA range [0x%llx,0x%llx): %s",
                         (unsigned long long)guard->base,
                         (unsigned long long)(guard->base + guard->size),
                         mach_error_string(result));
    }

    g_guard_base = 0;
    g_guard_size = 0;
    g_guard_references = 0;
    memset(guard, 0, sizeof(*guard));
    (void)pthread_mutex_unlock(&g_guard_lock);
    return 0;
}

bool nvkCudaVaGuardContains(const nvkCudaVaGuard *guard,
                            uint64_t address, uint64_t size)
{
    if (!guard || !guard->active || size == 0 ||
        address < guard->base || address - guard->base >= guard->size)
        return false;
    return size <= guard->size - (address - guard->base);
}
