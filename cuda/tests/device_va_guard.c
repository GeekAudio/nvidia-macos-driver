#define _DARWIN_C_SOURCE 1
#include "../va_guard.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(const char *message)
{
    fprintf(stderr, "device_va_guard: %s\n", message);
    return 1;
}

static int expect_no_access(uint64_t address)
{
    mach_vm_address_t region_address = address;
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
    if (result != KERN_SUCCESS || region_address > address ||
        region_size == 0 || address >= region_address + region_size ||
        info.protection != VM_PROT_NONE ||
        info.max_protection != VM_PROT_NONE)
        return fail("reserved VA is not current/max no-access");
    return 0;
}

static int test_parser(void)
{
    char error[256] = {0};
    uint64_t base = 0;
    uint64_t size = 0;
    if (nvkCudaVaGuardParseRange("0x200000000:0x1000000000",
                                 &base, &size, error, sizeof(error)) != 0 ||
        base != UINT64_C(0x200000000) ||
        size != UINT64_C(0x1000000000))
        return fail("hex base:size parsing failed");

    static const char *invalid_values[] = {
        "-1:4096", "+4096:4096", " 4096:4096", "4096:4096 ",
        "4096:-1", "4096:+1", "0xfffffffffffff000:0x2000",
        "18446744073709551616:4096", "4096:0", "4096", "4096:4096:4096"
    };
    for (size_t index = 0;
         index < sizeof(invalid_values) / sizeof(invalid_values[0]);
         ++index) {
        memset(error, 0, sizeof(error));
        if (nvkCudaVaGuardParseRange(invalid_values[index], &base, &size,
                                     error, sizeof(error)) == 0)
            return fail("invalid range value was accepted");
    }

    char too_long[130];
    memset(too_long, '1', sizeof(too_long) - 1);
    too_long[sizeof(too_long) - 1] = '\0';
    if (nvkCudaVaGuardParseRange(too_long, &base, &size,
                                 error, sizeof(error)) == 0)
        return fail("oversized range value was accepted");
    return 0;
}

static int allocate_anywhere(mach_vm_address_t *address,
                             mach_vm_size_t size)
{
    *address = 0;
    kern_return_t result = mach_vm_allocate(
        mach_task_self(), address, size, VM_FLAGS_ANYWHERE);
    if (result != KERN_SUCCESS) {
        fprintf(stderr, "device_va_guard: temporary VM allocation failed: %s\n",
                mach_error_string(result));
        return -1;
    }
    return 0;
}

static int read_byte(mach_vm_address_t address, uint8_t *value)
{
    mach_vm_size_t copied = 0;
    kern_return_t result = mach_vm_read_overwrite(
        mach_task_self(), address, sizeof(*value),
        (mach_vm_address_t)(uintptr_t)value, &copied);
    return result == KERN_SUCCESS && copied == sizeof(*value);
}

static int test_no_overwrite(mach_vm_size_t size)
{
    mach_vm_address_t address = 0;
    if (allocate_anywhere(&address, size) != 0)
        return 1;

    uint8_t *bytes = (uint8_t *)(uintptr_t)address;
    bytes[0] = 0xa5;
    bytes[size - 1] = 0x5a;

    nvkCudaVaGuard guard = {0};
    char error[256] = {0};
    if (nvkCudaVaGuardReserve(&guard, address, size,
                              error, sizeof(error)) == 0) {
        uint8_t first = 0;
        uint8_t last = 0;
        int released = nvkCudaVaGuardRelease(&guard, NULL, 0) == 0;
        if (!released || !read_byte(address, &first) ||
            !read_byte(address + size - 1, &last) ||
            first != 0xa5 || last != 0x5a) {
            (void)mach_vm_deallocate(mach_task_self(), address, size);
            return fail("fixed reservation changed an existing mapping");
        }
        (void)mach_vm_deallocate(mach_task_self(), address, size);
        return fail("fixed reservation unexpectedly succeeded on an existing mapping");
    }
    uint8_t first = 0;
    uint8_t last = 0;
    if (!guard.active && read_byte(address, &first) &&
        read_byte(address + size - 1, &last) &&
        first == 0xa5 && last == 0x5a &&
        mach_vm_deallocate(mach_task_self(), address, size) == KERN_SUCCESS)
        return 0;
    return fail("failed no-overwrite reservation changed the old mapping");
}

static int test_reservation_lifetime(mach_vm_size_t size)
{
    mach_vm_address_t address = 0;
    if (allocate_anywhere(&address, size) != 0)
        return 1;
    if (mach_vm_deallocate(mach_task_self(), address, size) != KERN_SUCCESS)
        return fail("could not release temporary address selection");

    nvkCudaVaGuard first = {0};
    nvkCudaVaGuard second = {0};
    nvkCudaVaGuard different = {0};
    char error[256] = {0};
    uint64_t base = address;
    uint64_t length = size;
    if (nvkCudaVaGuardReserve(&first, base, length,
                              error, sizeof(error)) != 0)
        return fail("could not reserve free fixed VA range");
    if (expect_no_access(base) ||
        expect_no_access(base + length / 2) ||
        expect_no_access(base + length - 1)) {
        (void)nvkCudaVaGuardRelease(&first, NULL, 0);
        return 1;
    }
    if (!nvkCudaVaGuardContains(&first, base, length) ||
        !nvkCudaVaGuardContains(&first, base + length - 1, 1) ||
        nvkCudaVaGuardContains(&first, base + length - 1, 2) ||
        nvkCudaVaGuardContains(&first, base - 1, 1) ||
        nvkCudaVaGuardContains(&first, base, 0)) {
        (void)nvkCudaVaGuardRelease(&first, NULL, 0);
        return fail("complete-address-range guard check is incorrect");
    }

    if (nvkCudaVaGuardReserve(&second, base, length,
                              error, sizeof(error)) != 0)
        return fail("same-process guard did not share its reservation");
    if (nvkCudaVaGuardReserve(&different, base + length, length,
                              error, sizeof(error)) == 0) {
        (void)nvkCudaVaGuardRelease(&different, NULL, 0);
        (void)nvkCudaVaGuardRelease(&second, NULL, 0);
        (void)nvkCudaVaGuardRelease(&first, NULL, 0);
        return fail("a different simultaneous guard was accepted");
    }

    if (nvkCudaVaGuardRelease(&first, error, sizeof(error)) != 0 ||
        !nvkCudaVaGuardContains(&second, base, length) ||
        expect_no_access(base)) {
        (void)nvkCudaVaGuardRelease(&second, NULL, 0);
        return fail("first context release removed a shared reservation");
    }
    if (nvkCudaVaGuardRelease(&second, error, sizeof(error)) != 0)
        return fail("final context release failed");

    mach_vm_address_t reclaimed = base;
    kern_return_t result = mach_vm_allocate(
        mach_task_self(), &reclaimed, (mach_vm_size_t)length,
        VM_FLAGS_FIXED);
    if (result != KERN_SUCCESS || reclaimed != base) {
        if (result == KERN_SUCCESS)
            (void)mach_vm_deallocate(mach_task_self(), reclaimed,
                                     (mach_vm_size_t)length);
        return fail("final release did not return the VM range");
    }
    if (mach_vm_deallocate(mach_task_self(), reclaimed,
                           (mach_vm_size_t)length) != KERN_SUCCESS)
        return fail("could not clean up reclaimed test range");
    return 0;
}

int main(void)
{
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        return fail("invalid host page size");
    const mach_vm_size_t guard_size = (mach_vm_size_t)page_size * 4;
    if (test_parser() || test_no_overwrite(guard_size) ||
        test_reservation_lifetime(guard_size))
        return 1;
    puts("PASS: CUDA VA guard parse, no-overwrite, no-access, range, and shared lifetime");
    return 0;
}
