#define _POSIX_C_SOURCE 200809L

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    INPUT_COUNT = 64,
    OUTPUT_VALUE = INPUT_COUNT * (INPUT_COUNT + 1) / 2,
    MAX_PTX_BYTES = 8192,
    REGISTER_LIMIT = 32,
};

static char fixture_path[] = "/tmp/nvk-cuda-register-pressure-XXXXXX";

static void unlink_fixture(void)
{
    (void)unlink(fixture_path);
}

static void check_cuda(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed with %d (%s): %s\n",
            operation, (int)result, name ? name : "unknown",
            description ? description : "no description");
    exit(EXIT_FAILURE);
}

static void check_runtime(cudaError_t result, const char *operation)
{
    if (result == cudaSuccess)
        return;
    fprintf(stderr, "%s failed with CUDA Runtime error %d: %s\n",
            operation, (int)result, cudaGetErrorString(result));
    exit(EXIT_FAILURE);
}

static void append_ptx(char *ptx, size_t capacity, size_t *length,
                       const char *format, unsigned int index,
                       unsigned int byte_offset)
{
    if (*length >= capacity) {
        fputs("PTX buffer is full\n", stderr);
        exit(EXIT_FAILURE);
    }
    int written = snprintf(ptx + *length, capacity - *length,
                           format, index, byte_offset);
    if (written < 0 || (size_t)written >= capacity - *length) {
        fputs("PTX formatting failed\n", stderr);
        exit(EXIT_FAILURE);
    }
    *length += (size_t)written;
}

static void make_register_pressure_ptx(char *ptx, size_t capacity)
{
    static const char header[] =
        ".version 7.0\n"
        ".target sm_52\n"
        ".address_size 64\n"
        ".visible .entry register_pressure(\n"
        "    .param .u64 input,\n"
        "    .param .u64 output\n"
        ") {\n"
        "    .reg .b32 %r<65>;\n"
        "    .reg .b64 %rd<3>;\n"
        "    ld.param.u64 %rd0, [input];\n"
        "    ld.param.u64 %rd1, [output];\n";
    size_t length = sizeof(header) - 1u;
    if (length >= capacity) {
        fputs("PTX buffer is too small\n", stderr);
        exit(EXIT_FAILURE);
    }
    memcpy(ptx, header, length);

    for (unsigned int index = 0; index < INPUT_COUNT; ++index)
        append_ptx(ptx, capacity, &length,
                   "    ld.global.u32 %%r%u, [%%rd0+%u];\n",
                   index, index * 4u);

    static const char reduction[] =
        "    mov.u32 %r64, 0;\n";
    if (sizeof(reduction) - 1u >= capacity - length) {
        fputs("PTX buffer is too small for the reduction\n", stderr);
        exit(EXIT_FAILURE);
    }
    memcpy(ptx + length, reduction, sizeof(reduction) - 1u);
    length += sizeof(reduction) - 1u;

    for (unsigned int index = 0; index < INPUT_COUNT; ++index) {
        char instruction[64];
        int written = snprintf(instruction, sizeof(instruction),
                               "    add.u32 %%r64, %%r64, %%r%u;\n", index);
        if (written < 0 || (size_t)written >= sizeof(instruction) ||
            (size_t)written >= capacity - length) {
            fputs("PTX reduction formatting failed\n", stderr);
            exit(EXIT_FAILURE);
        }
        memcpy(ptx + length, instruction, (size_t)written);
        length += (size_t)written;
    }

    static const char footer[] =
        "    st.global.u32 [%rd1], %r64;\n"
        "    ret;\n"
        "}\n";
    if (sizeof(footer) > capacity - length) {
        fputs("PTX buffer is too small for the footer\n", stderr);
        exit(EXIT_FAILURE);
    }
    memcpy(ptx + length, footer, sizeof(footer));
}

static CUmodule link_ptx(const char *ptx, size_t ptx_size,
                         bool set_register_limit, unsigned int max_registers,
                         int *register_count_out)
{
    CUjit_option option = CU_JIT_MAX_REGISTERS;
    void *option_value = (void *)(uintptr_t)max_registers;
    CUlinkState state = NULL;
    check_cuda(cuLinkCreate(set_register_limit ? 1u : 0u,
                            set_register_limit ? &option : NULL,
                            set_register_limit ? &option_value : NULL,
                            &state),
               "cuLinkCreate");

    check_cuda(cuLinkAddData(state, CU_JIT_INPUT_PTX, (void *)ptx,
                             ptx_size, "register_pressure.ptx",
                             0, NULL, NULL),
               "cuLinkAddData");

    void *cubin = NULL;
    size_t cubin_size = 0;
    check_cuda(cuLinkComplete(state, &cubin, &cubin_size),
               "cuLinkComplete");
    if (!cubin || cubin_size < 64) {
        fprintf(stderr, "cuLinkComplete returned an invalid CUBIN (%zu bytes)\n",
                cubin_size);
        exit(EXIT_FAILURE);
    }

    CUmodule module = NULL;
    check_cuda(cuModuleLoadData(&module, cubin), "cuModuleLoadData");
    check_cuda(cuLinkDestroy(state), "cuLinkDestroy");

    CUfunction function = NULL;
    check_cuda(cuModuleGetFunction(&function, module, "register_pressure"),
               "cuModuleGetFunction");
    check_cuda(cuFuncGetAttribute(register_count_out,
                                  CU_FUNC_ATTRIBUTE_NUM_REGS, function),
               "cuFuncGetAttribute(NUM_REGS)");
    return module;
}

static void run_function(CUfunction function, CUdeviceptr input,
                         CUdeviceptr output,
                         const unsigned int values[INPUT_COUNT])
{
    check_cuda(cuMemcpyHtoD(input, values, sizeof(unsigned int) * INPUT_COUNT),
               "cuMemcpyHtoD(input)");
    unsigned int zero = 0;
    check_cuda(cuMemcpyHtoD(output, &zero, sizeof(zero)),
               "cuMemcpyHtoD(output)");

    void *parameters[] = {&input, &output};
    check_cuda(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, NULL,
                              parameters, NULL),
               "cuLaunchKernel");
    check_cuda(cuCtxSynchronize(), "cuCtxSynchronize");

    unsigned int result = 0;
    check_cuda(cuMemcpyDtoH(&result, output, sizeof(result)),
               "cuMemcpyDtoH");
    if (result != OUTPUT_VALUE) {
        fprintf(stderr, "GPU sum mismatch: expected %u, got %u\n",
                OUTPUT_VALUE, result);
        exit(EXIT_FAILURE);
    }
}

static CUfunction module_function(CUmodule module)
{
    CUfunction function = NULL;
    check_cuda(cuModuleGetFunction(&function, module, "register_pressure"),
               "cuModuleGetFunction");
    return function;
}

static void check_capped_function(CUfunction function, CUdeviceptr input,
                                  CUdeviceptr output,
                                  const unsigned int values[INPUT_COUNT],
                                  const char *label)
{
    int registers = 0;
    check_cuda(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS,
                                   function), "cuFuncGetAttribute(NUM_REGS)");
    if (registers <= 0 || registers > REGISTER_LIMIT) {
        fprintf(stderr, "%s produced %d registers, expected 1 through %d\n",
                label, registers, REGISTER_LIMIT);
        exit(EXIT_FAILURE);
    }
    run_function(function, input, output, values);
    printf("PASS %s: %d registers, exact output %u\n",
           label, registers, OUTPUT_VALUE);
}

static void write_ptx_file(char *path, const char *ptx, size_t size)
{
    int descriptor = mkstemp(path);
    if (descriptor < 0) {
        perror("mkstemp");
        exit(EXIT_FAILURE);
    }
    size_t written = 0;
    while (written < size) {
        ssize_t amount = write(descriptor, ptx + written, size - written);
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount <= 0) {
            perror("write PTX file");
            close(descriptor);
            unlink(path);
            exit(EXIT_FAILURE);
        }
        written += (size_t)amount;
    }
    if (close(descriptor) != 0) {
        perror("close PTX file");
        unlink(path);
        exit(EXIT_FAILURE);
    }
    if (atexit(unlink_fixture) != 0) {
        (void)unlink(path);
        fputs("could not register PTX fixture cleanup\n", stderr);
        exit(EXIT_FAILURE);
    }
}

static CUfunction driver_library_function(CUlibrary library)
{
    CUkernel kernel = NULL;
    check_cuda(cuLibraryGetKernel(&kernel, library, "register_pressure"),
               "cuLibraryGetKernel");
    CUfunction function = NULL;
    check_cuda(cuKernelGetFunction(&function, kernel), "cuKernelGetFunction");
    return function;
}

static CUfunction runtime_library_function(cudaLibrary_t library)
{
    cudaKernel_t runtime_kernel = NULL;
    check_runtime(cudaLibraryGetKernel(&runtime_kernel, library,
                                       "register_pressure"),
                  "cudaLibraryGetKernel");
    CUfunction function = NULL;
    check_cuda(cuKernelGetFunction(&function, (CUkernel)runtime_kernel),
               "cuKernelGetFunction(runtime library kernel)");
    return function;
}

static void test_module_load_data_ex(const char *ptx,
                                     CUdeviceptr input, CUdeviceptr output,
                                     const unsigned int values[INPUT_COUNT])
{
    CUjit_option option = CU_JIT_MAX_REGISTERS;
    void *option_value = (void *)(uintptr_t)REGISTER_LIMIT;
    CUmodule module = NULL;
    check_cuda(cuModuleLoadDataEx(&module, ptx, 1, &option, &option_value),
               "cuModuleLoadDataEx(CU_JIT_MAX_REGISTERS)");
    check_capped_function(module_function(module), input, output, values,
                          "cuModuleLoadDataEx cap 32");
    check_cuda(cuModuleUnload(module), "cuModuleUnload");
}

static void test_driver_library_data(const char *ptx,
                                     CUdeviceptr input, CUdeviceptr output,
                                     const unsigned int values[INPUT_COUNT])
{
    CUjit_option option = CU_JIT_MAX_REGISTERS;
    void *option_value = (void *)(uintptr_t)REGISTER_LIMIT;
    CUlibrary library = NULL;
    check_cuda(cuLibraryLoadData(&library, ptx, &option, &option_value, 1,
                                 NULL, NULL, 0),
               "cuLibraryLoadData(CU_JIT_MAX_REGISTERS)");
    check_capped_function(driver_library_function(library), input, output, values,
                 "cuLibraryLoadData cap 32");
    check_cuda(cuLibraryUnload(library), "cuLibraryUnload(data)");
}

static void test_driver_library_file(const char *path,
                                     CUdeviceptr input, CUdeviceptr output,
                                     const unsigned int values[INPUT_COUNT])
{
    CUjit_option option = CU_JIT_MAX_REGISTERS;
    void *option_value = (void *)(uintptr_t)REGISTER_LIMIT;
    CUlibrary library = NULL;
    check_cuda(cuLibraryLoadFromFile(&library, path, &option, &option_value, 1,
                                     NULL, NULL, 0),
               "cuLibraryLoadFromFile(CU_JIT_MAX_REGISTERS)");
    check_capped_function(driver_library_function(library), input, output, values,
                 "cuLibraryLoadFromFile cap 32");
    check_cuda(cuLibraryUnload(library), "cuLibraryUnload(file)");
}

static void test_runtime_library_data(const char *ptx,
                                      CUdeviceptr input, CUdeviceptr output,
                                      const unsigned int values[INPUT_COUNT])
{
    enum cudaJitOption option = cudaJitMaxRegisters;
    void *option_value = (void *)(uintptr_t)REGISTER_LIMIT;
    cudaLibrary_t library = NULL;
    check_runtime(cudaLibraryLoadData(&library, ptx, &option, &option_value, 1,
                                     NULL, NULL, 0),
                  "cudaLibraryLoadData(cudaJitMaxRegisters)");
    check_capped_function(runtime_library_function(library), input, output, values,
                 "cudaLibraryLoadData cap 32");
    check_runtime(cudaLibraryUnload(library), "cudaLibraryUnload(data)");
}

static void test_runtime_library_file(const char *path,
                                      CUdeviceptr input, CUdeviceptr output,
                                      const unsigned int values[INPUT_COUNT])
{
    enum cudaJitOption option = cudaJitMaxRegisters;
    void *option_value = (void *)(uintptr_t)REGISTER_LIMIT;
    cudaLibrary_t library = NULL;
    check_runtime(cudaLibraryLoadFromFile(&library, path, &option, &option_value,
                                         1, NULL, NULL, 0),
                  "cudaLibraryLoadFromFile(cudaJitMaxRegisters)");
    check_capped_function(runtime_library_function(library), input, output, values,
                 "cudaLibraryLoadFromFile cap 32");
    check_runtime(cudaLibraryUnload(library), "cudaLibraryUnload(file)");
}

int main(void)
{
    check_cuda(cuInit(0), "cuInit");
    CUdevice device = 0;
    check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
    char device_name[128] = {0};
    check_cuda(cuDeviceGetName(device_name, sizeof(device_name), device),
               "cuDeviceGetName");

    CUcontext context = NULL;
    check_cuda(cuCtxCreate(&context, 0, device), "cuCtxCreate");

    unsigned int input_values[INPUT_COUNT];
    for (unsigned int index = 0; index < INPUT_COUNT; ++index)
        input_values[index] = index + 1u;

    CUdeviceptr device_input = 0;
    CUdeviceptr device_output = 0;
    check_cuda(cuMemAlloc(&device_input, sizeof(input_values)),
               "cuMemAlloc(input)");
    check_cuda(cuMemAlloc(&device_output, sizeof(unsigned int)),
               "cuMemAlloc(output)");

    char ptx[MAX_PTX_BYTES] = {0};
    make_register_pressure_ptx(ptx, sizeof(ptx));
    size_t ptx_size = strlen(ptx) + 1u;

    int uncapped_registers = 0;
    CUmodule uncapped = link_ptx(ptx, ptx_size, false, 0,
                                 &uncapped_registers);
    if (uncapped_registers <= 32) {
        fprintf(stderr, "register-pressure kernel used only %d registers uncapped\n",
                uncapped_registers);
        exit(EXIT_FAILURE);
    }
    run_function(module_function(uncapped), device_input, device_output, input_values);
    printf("PASS cuLinkCreate without register cap: %d registers, "
           "%u exact output\n", uncapped_registers, OUTPUT_VALUE);
    check_cuda(cuModuleUnload(uncapped), "cuModuleUnload(uncapped)");

    int capped_registers = 0;
    CUmodule capped = link_ptx(ptx, ptx_size, true, 32, &capped_registers);
    if (capped_registers <= 0 || capped_registers > 32) {
        fprintf(stderr, "32-register cap produced %d registers\n",
                capped_registers);
        exit(EXIT_FAILURE);
    }
    run_function(module_function(capped), device_input, device_output, input_values);
    printf("PASS cuLinkCreate CU_JIT_MAX_REGISTERS=32: %d registers, "
           "%u exact output\n", capped_registers, OUTPUT_VALUE);
    check_cuda(cuModuleUnload(capped), "cuModuleUnload(capped)");

    int zero_cap_registers = 0;
    CUmodule zero_cap = link_ptx(ptx, ptx_size, true, 0,
                                 &zero_cap_registers);
    if (zero_cap_registers <= 0 || zero_cap_registers > 32) {
        fprintf(stderr, "zero register request produced %d registers\n",
                zero_cap_registers);
        exit(EXIT_FAILURE);
    }
    run_function(module_function(zero_cap), device_input, device_output, input_values);
    printf("PASS cuLinkCreate CU_JIT_MAX_REGISTERS=0: %d registers, "
           "%u exact output\n", zero_cap_registers, OUTPUT_VALUE);
    check_cuda(cuModuleUnload(zero_cap), "cuModuleUnload(zero cap)");

    test_module_load_data_ex(ptx, device_input, device_output, input_values);
    test_driver_library_data(ptx, device_input, device_output, input_values);
    test_runtime_library_data(ptx, device_input, device_output, input_values);
    write_ptx_file(fixture_path, ptx, ptx_size);
    test_driver_library_file(fixture_path, device_input, device_output, input_values);
    test_runtime_library_file(fixture_path, device_input, device_output, input_values);

    check_cuda(cuMemFree(device_output), "cuMemFree(output)");
    check_cuda(cuMemFree(device_input), "cuMemFree(input)");
    check_cuda(cuCtxDestroy(context), "cuCtxDestroy");
    printf("PASS Driver and Runtime PTX JIT register caps on %s\n", device_name);
    return 0;
}
