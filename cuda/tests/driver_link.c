#define _POSIX_C_SOURCE 200809L

#include <cuda.h>

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    kElementCount = 67,
    kGuardElements = 2,
    kBlockSize = 64,
    kLogCapacity = 4096
};

static const uint32_t kGuard = 0x6badc0deu;
static const uint32_t kOutputSentinel = 0xfedcba98u;

typedef enum ExternalCallMode {
    kExternalCallLinkOnly,
    kExternalCallDiagnostic,
    kExternalCallRequired
} ExternalCallMode;

static char kAddKernelPtx[] =
    ".version 8.7\n"
    ".target sm_86\n"
    ".address_size 64\n"
    ".visible .entry driver_link_add(\n"
    "    .param .u64 .ptr .global .align 4 driver_link_a,\n"
    "    .param .u64 .ptr .global .align 4 driver_link_b,\n"
    "    .param .u64 .ptr .global .align 4 driver_link_output,\n"
    "    .param .u32 driver_link_count\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<8>;\n"
    "\n"
    "    ld.param.u64 %rd1, [driver_link_a];\n"
    "    ld.param.u64 %rd2, [driver_link_b];\n"
    "    ld.param.u64 %rd3, [driver_link_output];\n"
    "    ld.param.u32 %r1, [driver_link_count];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    mul.wide.u32 %rd4, %r5, 4;\n"
    "    add.s64 %rd5, %rd1, %rd4;\n"
    "    add.s64 %rd6, %rd2, %rd4;\n"
    "    add.s64 %rd7, %rd3, %rd4;\n"
    "    ld.global.u32 %r6, [%rd5];\n"
    "    ld.global.u32 %r7, [%rd6];\n"
    "    add.u32 %r6, %r6, %r7;\n"
    "    add.u32 %r6, %r6, 17;\n"
    "    st.global.u32 [%rd7], %r6;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static char kXorKernelPtx[] =
    ".version 8.7\n"
    ".target sm_86\n"
    ".address_size 64\n"
    ".visible .entry driver_link_xor(\n"
    "    .param .u64 .ptr .global .align 4 driver_link_a,\n"
    "    .param .u64 .ptr .global .align 4 driver_link_b,\n"
    "    .param .u64 .ptr .global .align 4 driver_link_output,\n"
    "    .param .u32 driver_link_count\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [driver_link_a];\n"
    "    ld.param.u64 %rd2, [driver_link_b];\n"
    "    ld.param.u64 %rd3, [driver_link_output];\n"
    "    ld.param.u32 %r1, [driver_link_count];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    mul.wide.u32 %rd4, %r5, 4;\n"
    "    add.s64 %rd5, %rd1, %rd4;\n"
    "    add.s64 %rd6, %rd2, %rd4;\n"
    "    add.s64 %rd7, %rd3, %rd4;\n"
    "    ld.global.u32 %r6, [%rd5];\n"
    "    ld.global.u32 %r7, [%rd6];\n"
    "    xor.b32 %r6, %r6, %r7;\n"
    "    st.global.u32 [%rd7], %r6;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static char kExternalCallerPtx[] =
    ".version 8.7\n"
    ".target sm_86\n"
    ".address_size 64\n"
    ".extern .func (.param .b32 helper_result) combine_u32(\n"
    "    .param .b32 helper_left, .param .b32 helper_right);\n"
    ".visible .entry driver_link_external(\n"
    "    .param .u64 .ptr .global .align 4 driver_link_a,\n"
    "    .param .u64 .ptr .global .align 4 driver_link_b,\n"
    "    .param .u64 .ptr .global .align 4 driver_link_output,\n"
    "    .param .u32 driver_link_count\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<9>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    .param .b32 call_arg_left;\n"
    "    .param .b32 call_arg_right;\n"
    "    .param .b32 call_result;\n"
    "    ld.param.u64 %rd1, [driver_link_a];\n"
    "    ld.param.u64 %rd2, [driver_link_b];\n"
    "    ld.param.u64 %rd3, [driver_link_output];\n"
    "    ld.param.u32 %r1, [driver_link_count];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    mul.wide.u32 %rd4, %r5, 4;\n"
    "    add.s64 %rd5, %rd1, %rd4;\n"
    "    add.s64 %rd6, %rd2, %rd4;\n"
    "    add.s64 %rd7, %rd3, %rd4;\n"
    "    ld.global.u32 %r6, [%rd5];\n"
    "    ld.global.u32 %r7, [%rd6];\n"
    "    st.param.b32 [call_arg_left], %r6;\n"
    "    st.param.b32 [call_arg_right], %r7;\n"
    "    call.uni (call_result), combine_u32,\n"
    "        (call_arg_left, call_arg_right);\n"
    "    ld.param.b32 %r8, [call_result];\n"
    "    st.global.u32 [%rd7], %r8;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static char kHelperPtx[] =
    ".version 8.7\n"
    ".target sm_86\n"
    ".address_size 64\n"
    "\n"
    ".visible .func (.param .b32 helper_result) combine_u32(\n"
    "    .param .b32 helper_left, .param .b32 helper_right)\n"
    "{\n"
    "    .reg .b32 %r<4>;\n"
    "    ld.param.b32 %r1, [helper_left];\n"
    "    ld.param.b32 %r2, [helper_right];\n"
    "    xor.b32 %r3, %r1, %r2;\n"
    "    add.u32 %r3, %r3, 17;\n"
    "    st.param.b32 [helper_result], %r3;\n"
    "    ret;\n"
    "}\n";

typedef struct LinkLogs {
    char info[kLogCapacity];
    char error[kLogCapacity];
    CUjit_option options[5];
    void *values[5];
} LinkLogs;

static int report_cuda_error(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed: %s (%s), status=%d\n", operation,
            name ? name : "unknown CUDA error",
            description ? description : "no description", (int)result);
    return 0;
}

static int require_cuda(CUresult result, const char *operation)
{
    return report_cuda_error(result, operation);
}

static void initialize_link_logs(LinkLogs *logs)
{
    memset(logs, 0, sizeof(*logs));
    logs->options[0] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
    logs->options[1] = CU_JIT_ERROR_LOG_BUFFER;
    logs->options[2] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
    logs->options[3] = CU_JIT_INFO_LOG_BUFFER;
    logs->options[4] = CU_JIT_LOG_VERBOSE;
    logs->values[0] = (void *)(uintptr_t)sizeof(logs->error);
    logs->values[1] = logs->error;
    logs->values[2] = (void *)(uintptr_t)sizeof(logs->info);
    logs->values[3] = logs->info;
    logs->values[4] = (void *)(uintptr_t)1;
}

static int link_logs_are_bounded(const LinkLogs *logs)
{
    uintptr_t error_bytes = (uintptr_t)logs->values[0];
    uintptr_t info_bytes = (uintptr_t)logs->values[2];
    return error_bytes <= sizeof(logs->error) &&
           info_bytes <= sizeof(logs->info) &&
           memchr(logs->error, '\0', sizeof(logs->error)) != NULL &&
           memchr(logs->info, '\0', sizeof(logs->info)) != NULL;
}

static void print_link_diagnostics(const LinkLogs *logs)
{
    if (logs->error[0])
        fprintf(stderr, "link error log: %s\n", logs->error);
    if (logs->info[0])
        fprintf(stderr, "link info log: %s\n", logs->info);
}

static CUresult begin_link(LinkLogs *logs, CUlinkState *link_state)
{
    initialize_link_logs(logs);
    return cuLinkCreate(
        5, logs->options, logs->values, link_state);
}

static int create_link(LinkLogs *logs, CUlinkState *link_state)
{
    CUresult result = begin_link(logs, link_state);
    if (!require_cuda(result, "cuLinkCreate")) {
        print_link_diagnostics(logs);
        return 0;
    }
    if (!*link_state) {
        fprintf(stderr, "cuLinkCreate returned success with a null state\n");
        return 0;
    }
    return 1;
}

static int write_ptx_file(char *path, size_t path_capacity,
                          const char *ptx, size_t ptx_length)
{
    static const char pattern[] = "/tmp/nvk-driver-link-helper.XXXXXX";
    if (sizeof(pattern) > path_capacity) {
        fprintf(stderr, "temporary PTX path buffer is too small\n");
        return 0;
    }
    memcpy(path, pattern, sizeof(pattern));
    int descriptor = mkstemp(path);
    if (descriptor < 0) {
        fprintf(stderr, "mkstemp failed: %s\n", strerror(errno));
        return 0;
    }

    size_t written = 0;
    int passed = 1;
    while (written < ptx_length) {
        ssize_t amount = write(descriptor, ptx + written, ptx_length - written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            fprintf(stderr, "writing helper PTX failed: %s\n",
                    amount < 0 ? strerror(errno) : "short write");
            passed = 0;
            break;
        }
        written += (size_t)amount;
    }
    if (close(descriptor) != 0) {
        fprintf(stderr, "closing helper PTX failed: %s\n", strerror(errno));
        passed = 0;
    }
    if (!passed)
        (void)unlink(path);
    return passed;
}

static int add_ptx_data_and_file(CUlinkState link_state,
                                char *data_ptx, size_t data_size,
                                const char *data_name,
                                const char *file_path,
                                LinkLogs *logs)
{
    CUresult result = cuLinkAddData(
        link_state, CU_JIT_INPUT_PTX, data_ptx, data_size,
        data_name, 0, NULL, NULL);
    if (!require_cuda(result, "cuLinkAddData(PTX)")) {
        print_link_diagnostics(logs);
        return 0;
    }
    result = cuLinkAddFile(link_state, CU_JIT_INPUT_PTX, file_path,
                           0, NULL, NULL);
    if (!require_cuda(result, "cuLinkAddFile(PTX)")) {
        print_link_diagnostics(logs);
        return 0;
    }
    return 1;
}

static uint16_t read_u16_le(const uint8_t *bytes)
{
    return (uint16_t)bytes[0] | (uint16_t)((uint16_t)bytes[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *bytes)
{
    return (uint64_t)read_u32_le(bytes) |
           ((uint64_t)read_u32_le(bytes + 4) << 32);
}

static bool file_range_valid(size_t offset, size_t length, size_t image_size)
{
    return offset <= image_size && length <= image_size - offset;
}

static bool elf_string_matches(const uint8_t *image, size_t image_size,
                               const uint8_t *string_section,
                               const uint8_t *string,
                               const char *expected,
                               bool prefix)
{
    uint64_t string_offset = read_u64_le(string_section + 0x18);
    uint64_t string_size = read_u64_le(string_section + 0x20);
    uint32_t name_offset = read_u32_le(string);
    size_t expected_size = strlen(expected);
    if (string_offset > SIZE_MAX || string_size > SIZE_MAX ||
        name_offset >= string_size ||
        !file_range_valid((size_t)string_offset, (size_t)string_size,
                          image_size))
        return false;
    const char *name = (const char *)image + (size_t)string_offset + name_offset;
    size_t available = (size_t)string_size - name_offset;
    const char *terminator = memchr(name, '\0', available);
    if (!terminator)
        return false;
    size_t name_size = (size_t)(terminator - name);
    return prefix ? name_size >= expected_size &&
                        memcmp(name, expected, expected_size) == 0
                  : name_size == expected_size &&
                        memcmp(name, expected, expected_size) == 0;
}

static bool cubin_has_rel58_for_combine(const void *image_pointer,
                                        size_t image_size)
{
    const uint8_t *image = image_pointer;
    if (!image || image_size < 64 || memcmp(image, "\x7f" "ELF", 4) != 0 ||
        image[4] != 2 || image[5] != 1 || image[6] != 1 ||
        read_u16_le(image + 0x12) != 190)
        return false;

    uint64_t section_offset = read_u64_le(image + 0x28);
    uint16_t section_entry_size = read_u16_le(image + 0x3a);
    uint16_t section_count = read_u16_le(image + 0x3c);
    uint16_t section_names_index = read_u16_le(image + 0x3e);
    if (section_offset > SIZE_MAX || section_entry_size < 64 ||
        section_count == 0 || section_names_index >= section_count ||
        section_count > SIZE_MAX / section_entry_size)
        return false;
    size_t section_table_size = (size_t)section_count * section_entry_size;
    if (!file_range_valid((size_t)section_offset, section_table_size,
                          image_size))
        return false;
    const uint8_t *sections = image + (size_t)section_offset;
    const uint8_t *section_names =
        sections + (size_t)section_names_index * section_entry_size;

    for (uint16_t index = 0; index < section_count; ++index) {
        const uint8_t *relocations =
            sections + (size_t)index * section_entry_size;
        uint32_t relocation_type = read_u32_le(relocations + 4);
        if (relocation_type != 4 && relocation_type != 9)
            continue;
        uint64_t relocation_offset = read_u64_le(relocations + 0x18);
        uint64_t relocation_size = read_u64_le(relocations + 0x20);
        uint32_t symbol_table_index = read_u32_le(relocations + 0x28);
        uint32_t target_section_index = read_u32_le(relocations + 0x2c);
        uint64_t relocation_entry_size = read_u64_le(relocations + 0x38);
        const size_t minimum_entry_size = relocation_type == 9 ? 16u : 24u;
        if (target_section_index >= section_count ||
            symbol_table_index >= section_count ||
            relocation_offset > SIZE_MAX || relocation_size > SIZE_MAX ||
            relocation_entry_size < minimum_entry_size ||
            relocation_entry_size > SIZE_MAX ||
            relocation_size % relocation_entry_size != 0 ||
            !file_range_valid((size_t)relocation_offset,
                              (size_t)relocation_size, image_size))
            continue;

        const uint8_t *target =
            sections + (size_t)target_section_index * section_entry_size;
        if (!elf_string_matches(image, image_size, section_names, target,
                                ".text", true))
            continue;

        const uint8_t *symbols =
            sections + (size_t)symbol_table_index * section_entry_size;
        uint32_t symbol_type = read_u32_le(symbols + 4);
        uint64_t symbol_offset = read_u64_le(symbols + 0x18);
        uint64_t symbol_size = read_u64_le(symbols + 0x20);
        uint32_t symbol_strings_index = read_u32_le(symbols + 0x28);
        uint64_t symbol_entry_size = read_u64_le(symbols + 0x38);
        if ((symbol_type != 2 && symbol_type != 11) ||
            symbol_strings_index >= section_count || symbol_offset > SIZE_MAX ||
            symbol_size > SIZE_MAX || symbol_entry_size < 24 ||
            symbol_entry_size > SIZE_MAX || symbol_size % symbol_entry_size != 0 ||
            !file_range_valid((size_t)symbol_offset, (size_t)symbol_size,
                              image_size))
            continue;
        const uint8_t *symbol_strings =
            sections + (size_t)symbol_strings_index * section_entry_size;
        uint64_t symbol_count = symbol_size / symbol_entry_size;

        uint64_t relocation_count = relocation_size / relocation_entry_size;
        for (uint64_t item = 0; item < relocation_count; ++item) {
            size_t entry_offset =
                (size_t)relocation_offset +
                (size_t)item * (size_t)relocation_entry_size;
            uint64_t info = read_u64_le(image + entry_offset + 8);
            uint32_t type = (uint32_t)info;
            uint64_t symbol_index = info >> 32;
            if (type != 58 || symbol_index >= symbol_count ||
                symbol_index > SIZE_MAX / (size_t)symbol_entry_size)
                continue;
            size_t symbol_record_offset =
                (size_t)symbol_offset +
                (size_t)symbol_index * (size_t)symbol_entry_size;
            const uint8_t *symbol_record = image + symbol_record_offset;
            if (elf_string_matches(image, image_size, symbol_strings,
                                   symbol_record, "combine_u32", false))
                return true;
        }
    }
    return false;
}

typedef enum KernelReference {
    kReferenceAddBias,
    kReferenceXor,
    kReferenceExternalCombine
} KernelReference;

static uint32_t kernel_reference(KernelReference operation,
                                 uint32_t left, uint32_t right)
{
    switch (operation) {
    case kReferenceAddBias:
        return left + right + 17u;
    case kReferenceXor:
        return left ^ right;
    case kReferenceExternalCombine:
        return (left ^ right) + 17u;
    }
    return 0;
}

static void initialize_test_inputs(uint32_t *host_a, uint32_t *host_b)
{
    const size_t total_elements = kElementCount + 2u * kGuardElements;
    for (size_t index = 0; index < total_elements; ++index) {
        host_a[index] = kGuard;
        host_b[index] = kGuard;
    }
    for (uint32_t index = 0; index < kElementCount; ++index) {
        host_a[kGuardElements + index] =
            0x13579bdfu + index * 0x9e3779b9u;
        host_b[kGuardElements + index] =
            (index ^ 0xa5a55a5au) * 0x45d9f3bu;
    }
}

static int verify_test_inputs(const uint32_t *host_a, const uint32_t *host_b)
{
    for (size_t index = 0; index < kGuardElements; ++index) {
        size_t right_guard = kGuardElements + kElementCount + index;
        if (host_a[index] != kGuard || host_a[right_guard] != kGuard ||
            host_b[index] != kGuard || host_b[right_guard] != kGuard) {
            fprintf(stderr, "Driver linker input guard changed at %zu\n", index);
            return 0;
        }
    }
    for (uint32_t index = 0; index < kElementCount; ++index) {
        uint32_t expected_a = 0x13579bdfu + index * 0x9e3779b9u;
        uint32_t expected_b = (index ^ 0xa5a55a5au) * 0x45d9f3bu;
        if (host_a[kGuardElements + index] != expected_a ||
            host_b[kGuardElements + index] != expected_b) {
            fprintf(stderr, "Driver linker kernel changed input at %u\n", index);
            return 0;
        }
    }
    return 1;
}

static int upload_test_inputs(CUdeviceptr device_a_storage,
                              CUdeviceptr device_b_storage,
                              const uint32_t *host_a,
                              const uint32_t *host_b)
{
    const size_t bytes =
        (kElementCount + 2u * kGuardElements) * sizeof(uint32_t);
    return require_cuda(cuMemcpyHtoD_v2(device_a_storage, host_a, bytes),
                        "cuMemcpyHtoD(A)") &&
           require_cuda(cuMemcpyHtoD_v2(device_b_storage, host_b, bytes),
                        "cuMemcpyHtoD(B)");
}

static int launch_and_check(CUfunction kernel, CUstream stream,
                            CUdeviceptr device_a_storage,
                            CUdeviceptr device_b_storage,
                            KernelReference operation,
                            const char *label)
{
    const size_t total_elements = kElementCount + 2u * kGuardElements;
    const size_t storage_bytes = total_elements * sizeof(uint32_t);
    uint32_t host_output[kElementCount + 2 * kGuardElements];
    for (size_t index = 0; index < total_elements; ++index)
        host_output[index] = kOutputSentinel;

    CUdeviceptr device_output_storage = 0;
    int passed = 0;
    if (!require_cuda(cuMemAlloc_v2(&device_output_storage, storage_bytes),
                      "cuMemAlloc(output)"))
        goto cleanup;
    if (!require_cuda(cuMemcpyHtoD_v2(device_output_storage, host_output,
                                      storage_bytes),
                      "cuMemcpyHtoD(output sentinel)"))
        goto cleanup;

    CUdeviceptr device_a = device_a_storage +
                           kGuardElements * sizeof(uint32_t);
    CUdeviceptr device_b = device_b_storage +
                           kGuardElements * sizeof(uint32_t);
    CUdeviceptr device_output = device_output_storage +
                                kGuardElements * sizeof(uint32_t);
    unsigned int count = kElementCount;
    void *kernel_parameters[] = {
        &device_a, &device_b, &device_output, &count
    };
    unsigned int grid_x =
        (kElementCount + kBlockSize - 1u) / kBlockSize;
    if (!require_cuda(cuLaunchKernel(kernel, grid_x, 1, 1,
                                    kBlockSize, 1, 1, 0, stream,
                                    kernel_parameters, NULL),
                      "cuLaunchKernel(linked kernel)") ||
        !require_cuda(cuStreamSynchronize(stream),
                      "cuStreamSynchronize(linked kernel)") ||
        !require_cuda(cuMemcpyDtoH_v2(host_output, device_output_storage,
                                      storage_bytes),
                      "cuMemcpyDtoH(output)"))
        goto cleanup;

    for (size_t index = 0; index < kGuardElements; ++index) {
        size_t right_guard = kGuardElements + kElementCount + index;
        if (host_output[index] != kOutputSentinel ||
            host_output[right_guard] != kOutputSentinel) {
            fprintf(stderr, "%s output guard changed at %zu\n", label, index);
            goto cleanup;
        }
    }
    for (uint32_t index = 0; index < kElementCount; ++index) {
        uint32_t left = 0x13579bdfu + index * 0x9e3779b9u;
        uint32_t right = (index ^ 0xa5a55a5au) * 0x45d9f3bu;
        uint32_t expected = kernel_reference(operation, left, right);
        uint32_t actual = host_output[kGuardElements + index];
        if (actual != expected) {
            fprintf(stderr,
                    "%s mismatch at %u: expected %08x, got %08x\n",
                    label, index, expected, actual);
            goto cleanup;
        }
    }
    printf("PASS %s (%u CPU-reference values and guards)\n",
           label, (unsigned)kElementCount);
    passed = 1;

cleanup:
    if (device_output_storage &&
        !report_cuda_error(cuMemFree_v2(device_output_storage),
                           "cuMemFree(output)"))
        passed = 0;
    return passed;
}

static int run_malformed_ptx_case(void)
{
    static char malformed_ptx[] =
        ".version 8.7\n"
        ".target sm_86\n"
        ".address_size 64\n"
        ".visible .entry malformed( { this is not PTX }\n";
    LinkLogs logs;
    CUlinkState link_state = NULL;
    void *cubin = NULL;
    size_t cubin_size = 0;
    int passed = 0;

    if (!create_link(&logs, &link_state))
        goto cleanup;
    CUresult status = cuLinkAddData(
        link_state, CU_JIT_INPUT_PTX, malformed_ptx,
        sizeof(malformed_ptx), "malformed.ptx", 0, NULL, NULL);
    if (status == CUDA_SUCCESS)
        status = cuLinkComplete(link_state, &cubin, &cubin_size);
    if (status != CUDA_ERROR_INVALID_PTX &&
        status != CUDA_ERROR_INVALID_IMAGE &&
        status != CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
        fprintf(stderr, "malformed PTX returned unexpected status %d\n",
                (int)status);
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    if (cubin || cubin_size != 0 || logs.error[0] == '\0' ||
        !link_logs_are_bounded(&logs)) {
        fprintf(stderr,
                "malformed PTX did not leave a bounded error log and no cubin\n");
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    printf("PASS cuLink reports malformed PTX (status %d) with bounded logs\n",
           (int)status);
    passed = 1;

cleanup:
    if (link_state &&
        !report_cuda_error(cuLinkDestroy(link_state), "cuLinkDestroy(malformed)"))
        passed = 0;
    return passed;
}

static int run_expected_missing_compiler_case(void)
{
    LinkLogs logs;
    CUlinkState link_state = NULL;
    void *cubin = NULL;
    size_t cubin_size = 0;
    int passed = 0;
    if (unsetenv("NVK_CUDA_NVJITLINK") != 0) {
        fprintf(stderr, "could not clear NVK_CUDA_NVJITLINK: %s\n",
                strerror(errno));
        goto cleanup;
    }
    CUresult create_status = begin_link(&logs, &link_state);
    if (create_status == CUDA_ERROR_JIT_COMPILER_NOT_FOUND) {
        passed = 1;
        puts("PASS cuLink reports a missing PTX compiler at create time");
        goto cleanup;
    }
    if (create_status != CUDA_SUCCESS || !link_state) {
        report_cuda_error(create_status, "cuLinkCreate(no compiler)");
        goto cleanup;
    }
    CUresult status = cuLinkAddData(
        link_state, CU_JIT_INPUT_PTX, kAddKernelPtx,
        sizeof(kAddKernelPtx), "driver_link_add.ptx", 0, NULL, NULL);
    if (status == CUDA_SUCCESS)
        status = cuLinkComplete(link_state, &cubin, &cubin_size);
    if (status != CUDA_ERROR_JIT_COMPILER_NOT_FOUND || cubin || cubin_size != 0 ||
        !link_logs_are_bounded(&logs)) {
        fprintf(stderr,
                "missing PTX compiler returned status %d, cubin=%p size=%zu\n",
                (int)status, cubin, cubin_size);
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    printf("PASS cuLink reports missing PTX compiler with bounded logs\n");
    passed = 1;

cleanup:
    if (link_state &&
        !report_cuda_error(cuLinkDestroy(link_state), "cuLinkDestroy(no compiler)"))
        passed = 0;
    return passed;
}

static int run_independent_ptx_link_and_launch(void)
{
    LinkLogs logs;
    CUlinkState link_state = NULL;
    CUstream stream = NULL;
    CUmodule module = NULL;
    CUfunction add_kernel = NULL;
    CUfunction xor_kernel = NULL;
    CUdeviceptr device_a_storage = 0;
    CUdeviceptr device_b_storage = 0;
    char input_path[sizeof("/tmp/nvk-driver-link-helper.XXXXXX")];
    int input_file_created = 0;
    void *cubin = NULL;
    size_t cubin_size = 0;
    uint32_t host_a[kElementCount + 2 * kGuardElements];
    uint32_t host_b[kElementCount + 2 * kGuardElements];
    int passed = 0;

    initialize_test_inputs(host_a, host_b);

    if (!require_cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
                      "cuStreamCreate"))
        goto cleanup;
    if (!create_link(&logs, &link_state))
        goto cleanup;
    if (!write_ptx_file(input_path, sizeof(input_path), kXorKernelPtx,
                        sizeof(kXorKernelPtx) - 1))
        goto cleanup;
    input_file_created = 1;
    if (!add_ptx_data_and_file(link_state,
                               kAddKernelPtx, sizeof(kAddKernelPtx),
                               "driver_link_add.ptx", input_path, &logs))
        goto cleanup;
    if (unlink(input_path) != 0) {
        fprintf(stderr, "unlinking accepted second PTX input failed: %s\n",
                strerror(errno));
        goto cleanup;
    }
    input_file_created = 0;

    CUresult status = cuLinkComplete(link_state, &cubin, &cubin_size);
    if (!require_cuda(status, "cuLinkComplete")) {
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    if (!cubin || cubin_size == 0 || !link_logs_are_bounded(&logs)) {
        fprintf(stderr,
                "cuLinkComplete returned invalid cubin or unbounded logs "
                "(image=%p size=%zu)\n",
                cubin, cubin_size);
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    if (!require_cuda(cuModuleLoadDataEx(&module, cubin, 0, NULL, NULL),
                      "cuModuleLoadDataEx(two-entry cubin)"))
        goto cleanup;
    if (!require_cuda(cuLinkDestroy(link_state),
                      "cuLinkDestroy(after two-entry load)"))
        goto cleanup;
    link_state = NULL;
    cubin = NULL;

    if (!require_cuda(cuModuleGetFunction(&add_kernel, module,
                                          "driver_link_add"),
                      "cuModuleGetFunction(driver_link_add)") ||
        !require_cuda(cuModuleGetFunction(&xor_kernel, module,
                                          "driver_link_xor"),
                      "cuModuleGetFunction(driver_link_xor)"))
        goto cleanup;

    size_t storage_bytes = sizeof(host_a);
    if (!require_cuda(cuMemAlloc_v2(&device_a_storage, storage_bytes),
                      "cuMemAlloc(A)") ||
        !require_cuda(cuMemAlloc_v2(&device_b_storage, storage_bytes),
                      "cuMemAlloc(B)"))
        goto cleanup;
    if (!upload_test_inputs(device_a_storage, device_b_storage,
                            host_a, host_b))
        goto cleanup;
    if (!launch_and_check(add_kernel, stream, device_a_storage,
                          device_b_storage, kReferenceAddBias,
                          "linked driver_link_add") ||
        !launch_and_check(xor_kernel, stream, device_a_storage,
                          device_b_storage, kReferenceXor,
                          "linked driver_link_xor") ||
        !require_cuda(cuMemcpyDtoH_v2(host_a, device_a_storage,
                                      storage_bytes),
                      "cuMemcpyDtoH(A after launch)") ||
        !require_cuda(cuMemcpyDtoH_v2(host_b, device_b_storage,
                                      storage_bytes),
                      "cuMemcpyDtoH(B after launch)"))
        goto cleanup;
    if (!verify_test_inputs(host_a, host_b))
        goto cleanup;
    if (logs.info[0] == '\0' || !link_logs_are_bounded(&logs)) {
        fprintf(stderr, "two-entry cuLink did not produce bounded verbose logs\n");
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    puts("PASS same-state cuLinkAddData+AddFile, two independent entrypoints, "
         "load-before-destroy lifetime, and bounded verbose logs");
    passed = 1;

cleanup:
    if (input_file_created && unlink(input_path) != 0) {
        fprintf(stderr, "cleanup unlink second PTX input failed: %s\n",
                strerror(errno));
        passed = 0;
    }
    if (device_b_storage &&
        !report_cuda_error(cuMemFree_v2(device_b_storage), "cuMemFree(B)"))
        passed = 0;
    if (device_a_storage &&
        !report_cuda_error(cuMemFree_v2(device_a_storage), "cuMemFree(A)"))
        passed = 0;
    if (module &&
        !report_cuda_error(cuModuleUnload(module), "cuModuleUnload"))
        passed = 0;
    if (link_state &&
        !report_cuda_error(cuLinkDestroy(link_state), "cuLinkDestroy"))
        passed = 0;
    if (stream &&
        !report_cuda_error(cuStreamDestroy_v2(stream), "cuStreamDestroy"))
        passed = 0;
    return passed;
}

static int run_cross_module_external_call(ExternalCallMode mode)
{
    LinkLogs logs;
    CUlinkState link_state = NULL;
    CUstream stream = NULL;
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    CUdeviceptr device_a_storage = 0;
    CUdeviceptr device_b_storage = 0;
    char helper_path[sizeof("/tmp/nvk-driver-link-helper.XXXXXX")];
    int helper_file_created = 0;
    void *cubin = NULL;
    size_t cubin_size = 0;
    uint32_t host_a[kElementCount + 2 * kGuardElements];
    uint32_t host_b[kElementCount + 2 * kGuardElements];
    int has_rel58 = 0;
    int passed = 0;

    if (!create_link(&logs, &link_state))
        goto cleanup;
    if (!write_ptx_file(helper_path, sizeof(helper_path), kHelperPtx,
                        sizeof(kHelperPtx) - 1))
        goto cleanup;
    helper_file_created = 1;
    if (!add_ptx_data_and_file(link_state,
                               kExternalCallerPtx, sizeof(kExternalCallerPtx),
                               "driver_link_external.ptx", helper_path,
                               &logs))
        goto cleanup;
    if (unlink(helper_path) != 0) {
        fprintf(stderr, "unlinking accepted external helper PTX failed: %s\n",
                strerror(errno));
        goto cleanup;
    }
    helper_file_created = 0;

    CUresult status = cuLinkComplete(link_state, &cubin, &cubin_size);
    if (!require_cuda(status, "cuLinkComplete(cross-module function)")) {
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    if (!cubin || cubin_size == 0 || !link_logs_are_bounded(&logs)) {
        fprintf(stderr,
                "cross-module link returned invalid cubin or unbounded logs "
                "(image=%p size=%zu)\n",
                cubin, cubin_size);
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    has_rel58 = cubin_has_rel58_for_combine(cubin, cubin_size);
    if (mode == kExternalCallLinkOnly) {
        printf("PASS cross-module PTX link completed (%zu-byte cubin); "
               "combine_u32 REL58=%s; launch probe is opt-in via "
               "--external-call or --require-external-call\n",
               cubin_size, has_rel58 ? "verified" : "not present");
        passed = 1;
        goto cleanup;
    }
    if (mode == kExternalCallRequired && !has_rel58) {
        fprintf(stderr,
                "required external-call proof failed: linked cubin has no "
                "type-58 .text relocation against combine_u32\n");
        print_link_diagnostics(&logs);
        goto cleanup;
    }

    status = cuModuleLoadDataEx(&module, cubin, 0, NULL, NULL);
    if (status != CUDA_SUCCESS) {
        if (status == CUDA_ERROR_INVALID_IMAGE && has_rel58) {
            if (mode == kExternalCallDiagnostic) {
                puts("LINKED; device function calls require NVK relocation 58 "
                     "(R_CUDA_ABS47_34): cubin contains a type-58 .text "
                     "relocation against combine_u32, and module import "
                     "returned CUDA_ERROR_INVALID_IMAGE.");
                passed = 1;
            } else {
                fprintf(stderr,
                        "required external device-function call was rejected: "
                        "module import returned CUDA_ERROR_INVALID_IMAGE "
                        "with combine_u32 REL58 present\n");
                print_link_diagnostics(&logs);
            }
            goto cleanup;
        }
        report_cuda_error(status, "cuModuleLoadDataEx(cross-module cubin)");
        fprintf(stderr,
                "external-call import failure is not the verified REL58 "
                "boundary (combine_u32 REL58=%s)\n",
                has_rel58 ? "present" : "absent");
        print_link_diagnostics(&logs);
        goto cleanup;
    }
    if (!module) {
        fprintf(stderr, "cuModuleLoadDataEx succeeded with a null module\n");
        goto cleanup;
    }
    if (!require_cuda(cuLinkDestroy(link_state),
                      "cuLinkDestroy(after external load)"))
        goto cleanup;
    link_state = NULL;
    cubin = NULL;
    if (!require_cuda(cuModuleGetFunction(&kernel, module,
                                          "driver_link_external"),
                      "cuModuleGetFunction(driver_link_external)") ||
        !require_cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
                      "cuStreamCreate(external kernel)"))
        goto cleanup;

    initialize_test_inputs(host_a, host_b);
    size_t storage_bytes = sizeof(host_a);
    if (!require_cuda(cuMemAlloc_v2(&device_a_storage, storage_bytes),
                      "cuMemAlloc(A, external kernel)") ||
        !require_cuda(cuMemAlloc_v2(&device_b_storage, storage_bytes),
                      "cuMemAlloc(B, external kernel)") ||
        !upload_test_inputs(device_a_storage, device_b_storage,
                            host_a, host_b) ||
        !launch_and_check(kernel, stream, device_a_storage,
                          device_b_storage, kReferenceExternalCombine,
                          "cross-module driver_link_external") ||
        !require_cuda(cuMemcpyDtoH_v2(host_a, device_a_storage,
                                      storage_bytes),
                      "cuMemcpyDtoH(A, external kernel)") ||
        !require_cuda(cuMemcpyDtoH_v2(host_b, device_b_storage,
                                      storage_bytes),
                      "cuMemcpyDtoH(B, external kernel)"))
        goto cleanup;
    if (!verify_test_inputs(host_a, host_b))
        goto cleanup;
    puts("PASS external device-function call executed from the linked module");
    passed = 1;

cleanup:
    if (helper_file_created && unlink(helper_path) != 0) {
        fprintf(stderr, "cleanup unlink helper PTX failed: %s\n",
                strerror(errno));
        passed = 0;
    }
    if (device_b_storage &&
        !report_cuda_error(cuMemFree_v2(device_b_storage),
                           "cuMemFree(B, external kernel)"))
        passed = 0;
    if (device_a_storage &&
        !report_cuda_error(cuMemFree_v2(device_a_storage),
                           "cuMemFree(A, external kernel)"))
        passed = 0;
    if (module &&
        !report_cuda_error(cuModuleUnload(module),
                           "cuModuleUnload(external kernel)"))
        passed = 0;
    if (link_state &&
        !report_cuda_error(cuLinkDestroy(link_state),
                           "cuLinkDestroy(external function)"))
        passed = 0;
    if (stream &&
        !report_cuda_error(cuStreamDestroy_v2(stream),
                           "cuStreamDestroy(external kernel)"))
        passed = 0;
    return passed;
}

int main(int argc, char **argv)
{
    int missing_compiler_mode = argc == 2 &&
                                strcmp(argv[1], "--expect-no-compiler") == 0;
    int external_call_mode = argc == 2 &&
                             strcmp(argv[1], "--external-call") == 0;
    int require_external_call_mode = argc == 2 &&
                                    strcmp(argv[1], "--require-external-call") == 0;
    if (argc > 2 || (argc == 2 && !missing_compiler_mode &&
                     !external_call_mode && !require_external_call_mode)) {
        fprintf(stderr,
                "usage: %s [--external-call | --require-external-call | "
                "--expect-no-compiler]\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    if (!require_cuda(cuInit(0), "cuInit"))
        return EXIT_FAILURE;

    CUdevice device = 0;
    CUcontext context = NULL;
    if (!require_cuda(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !require_cuda(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate"))
        return EXIT_FAILURE;

    int passed = 0;
    if (missing_compiler_mode) {
        passed = run_expected_missing_compiler_case();
    } else {
        ExternalCallMode external_call_test_mode =
            require_external_call_mode ? kExternalCallRequired :
            external_call_mode ? kExternalCallDiagnostic :
                                 kExternalCallLinkOnly;
        passed = run_malformed_ptx_case() &&
                 run_independent_ptx_link_and_launch() &&
                 run_cross_module_external_call(external_call_test_mode);
    }
    if (!report_cuda_error(cuCtxDestroy_v2(context), "cuCtxDestroy"))
        passed = 0;
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
