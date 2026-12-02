/*
 * NVVM public-ABI smoke/regression test. It is intentionally not part of the
 * default Makefile targets because the macOS SDK does not bundle NVVM.
 *
 * Manual CUDA 12.9 header compile (set NVVM_INCLUDE to the directory that
 * contains NVIDIA's nvvm.h):
 *   clang -std=c11 -Wall -Wextra -Werror -I"$NVVM_INCLUDE" \
 *     tests/nvvm_compile.c -L"$NVVM_LIBRARY_DIR" -lnvvm_nvk \
 *     -Wl,-rpath,"$NVVM_LIBRARY_DIR" -o /tmp/nvvm_compile
 *
 * The matching nvvm_compile frontend worker must sit beside libnvvm_nvk.dylib.
 *
 * Optional libdevice path:
 *   /tmp/nvvm_compile --libdevice /path/to/nvvm/libdevice/libdevice.10.bc
 *
 * The library option on the link line is the implementation under test. The
 * official CUDA 12.9 libnvvm.so is ELF and must be exercised via the separate
 * Linux/ELF reference harness rather than linked into this Mach-O test.
 */

#include <nvvm.h>

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MAX_LIBDEVICE_BYTES = 256 * 1024 * 1024,
    RESULT_GUARD_BYTES = 32
};

static const char module_kernel[] =
    "target triple = \"nvptx64-nvidia-cuda\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64\"\n"
    "declare float @nvvm_test_helper(float)\n"
    "define void @nvvm_multi_module_kernel(float addrspace(1)* %out, float %input) {\n"
    "entry:\n"
    "  %value = call float @nvvm_test_helper(float %input)\n"
    "  store float %value, float addrspace(1)* %out, align 4\n"
    "  ret void\n"
    "}\n"
    "!nvvm.annotations = !{!0}\n"
    "!0 = !{void (float addrspace(1)*, float)* @nvvm_multi_module_kernel, !\"kernel\", i32 1}\n"
    "!nvvmir.version = !{!1}\n"
    "!1 = !{i32 2, i32 0, i32 3, i32 1}\n";

static const char module_helper[] =
    "target triple = \"nvptx64-nvidia-cuda\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64\"\n"
    "define float @nvvm_test_helper(float %input) {\n"
    "entry:\n"
    "  %value = fadd float %input, 3.500000e+00\n"
    "  ret float %value\n"
    "}\n"
    "!nvvmir.version = !{!0}\n"
    "!0 = !{i32 2, i32 0, i32 3, i32 1}\n";

static const char module_control[] =
    "target triple = \"nvptx64-nvidia-cuda\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64\"\n"
    "define void @nvvm_independent_kernel(float addrspace(1)* %out) {\n"
    "entry:\n"
    "  store float 7.000000e+00, float addrspace(1)* %out, align 4\n"
    "  ret void\n"
    "}\n"
    "!nvvm.annotations = !{!0}\n"
    "!0 = !{void (float addrspace(1)*)* @nvvm_independent_kernel, !\"kernel\", i32 1}\n"
    "!nvvmir.version = !{!1}\n"
    "!1 = !{i32 2, i32 0, i32 3, i32 1}\n";

static const char module_lazy_libdevice[] =
    "target triple = \"nvptx64-nvidia-cuda\"\n"
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64\"\n"
    "declare float @__nv_sinf(float)\n"
    "define void @nvvm_lazy_libdevice_kernel(float addrspace(1)* %out, float %input) {\n"
    "entry:\n"
    "  %value = call float @__nv_sinf(float %input)\n"
    "  store float %value, float addrspace(1)* %out, align 4\n"
    "  ret void\n"
    "}\n"
    "!nvvm.annotations = !{!0}\n"
    "!0 = !{void (float addrspace(1)*, float)* @nvvm_lazy_libdevice_kernel, !\"kernel\", i32 1}\n"
    "!nvvmir.version = !{!1}\n"
    "!1 = !{i32 2, i32 0, i32 3, i32 1}\n";

static const char *compile_options[] = {
    "-arch=compute_86",
    "-opt=0"
};

static const char *invalid_options[] = {
    "-nvvm-abi-regression-option-that-does-not-exist"
};

static void print_nvvm_result(const char *operation, nvvmResult result)
{
    const char *description = nvvmGetErrorString(result);
    fprintf(stderr, "%s: %s (%d)\n", operation,
            description ? description : "<no error string>", (int)result);
}

static int expect_result(const char *operation,
                         nvvmResult actual,
                         nvvmResult expected)
{
    if (actual == expected)
        return 1;
    const char *actual_message = nvvmGetErrorString(actual);
    const char *expected_message = nvvmGetErrorString(expected);
    fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n",
            operation,
            actual_message ? actual_message : "<no error string>",
            (int)actual,
            expected_message ? expected_message : "<no error string>",
            (int)expected);
    return 0;
}

static int check_success(const char *operation, nvvmResult result)
{
    if (result == NVVM_SUCCESS)
        return 1;
    print_nvvm_result(operation, result);
    return 0;
}

static int expect_current_error_string(nvvmResult result)
{
    const char *message = nvvmGetErrorString(result);
    if (message && message[0] != '\0')
        return 1;
    fprintf(stderr, "nvvmGetErrorString(%d) returned no diagnostic\n", (int)result);
    return 0;
}

static int add_text_module(nvvmProgram program,
                           const char *module,
                           size_t module_size,
                           const char *name)
{
    return check_success(name,
                         nvvmAddModuleToProgram(program, module, module_size, name));
}

static int print_program_log(nvvmProgram program,
                             const char *label,
                             int require_diagnostic)
{
    size_t log_size = 0;
    char *log = NULL;
    int passed = 0;

    if (!check_success("nvvmGetProgramLogSize",
                       nvvmGetProgramLogSize(program, &log_size)))
        goto cleanup;
    if (log_size == 0) {
        fprintf(stderr, "%s log size omitted its required NUL byte\n", label);
        goto cleanup;
    }
    log = malloc(log_size);
    if (!log) {
        fprintf(stderr, "%s log allocation failed: %s\n", label, strerror(errno));
        goto cleanup;
    }
    memset(log, 0xa5, log_size);
    if (!check_success("nvvmGetProgramLog", nvvmGetProgramLog(program, log)))
        goto cleanup;
    if (log[log_size - 1] != '\0' || memchr(log, '\0', log_size) == NULL) {
        fprintf(stderr, "%s log is not NUL terminated within its reported size\n", label);
        goto cleanup;
    }
    if (require_diagnostic && log[0] == '\0') {
        fprintf(stderr, "%s returned an empty log for an error condition\n", label);
        goto cleanup;
    }
    printf("%s log (%zu bytes): %s\n", label, log_size,
           log[0] ? log : "<empty>");
    passed = 1;

cleanup:
    free(log);
    return passed;
}

static int destroy_program(nvvmProgram *program, const char *operation)
{
    nvvmResult result = nvvmDestroyProgram(program);
    if (result != NVVM_SUCCESS) {
        print_nvvm_result(operation, result);
        return 0;
    }
    /* The official CUDA 12.9 library clears the handle after destruction. */
    if (*program != NULL) {
        fprintf(stderr, "%s succeeded without clearing the program handle\n",
                operation);
        *program = NULL;
        return 0;
    }
    return 1;
}

static int read_libdevice(const char *path, unsigned char **data, size_t *size)
{
    FILE *file = NULL;
    long end;
    unsigned char *buffer = NULL;
    int passed = 0;

    *data = NULL;
    *size = 0;
    file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "cannot open libdevice '%s': %s\n", path, strerror(errno));
        goto cleanup;
    }
    if (fseek(file, 0, SEEK_END) != 0 || (end = ftell(file)) <= 0 ||
        (unsigned long)end > MAX_LIBDEVICE_BYTES ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "libdevice '%s' has an invalid size\n", path);
        goto cleanup;
    }
    buffer = malloc((size_t)end);
    if (!buffer) {
        fprintf(stderr, "libdevice allocation failed: %s\n", strerror(errno));
        goto cleanup;
    }
    if (fread(buffer, 1, (size_t)end, file) != (size_t)end) {
        fprintf(stderr, "could not read complete libdevice '%s'\n", path);
        goto cleanup;
    }
    *data = buffer;
    *size = (size_t)end;
    buffer = NULL;
    passed = 1;

cleanup:
    free(buffer);
    if (file)
        fclose(file);
    return passed;
}

static char *get_compiled_result(nvvmProgram program, size_t *result_size)
{
    char *result = NULL;
    size_t size = 0;

    if (!check_success("nvvmGetCompiledResultSize",
                       nvvmGetCompiledResultSize(program, &size)))
        return NULL;
    if (size < 2 || size > 64 * 1024 * 1024) {
        fprintf(stderr, "compiled result has unreasonable size %zu\n", size);
        return NULL;
    }
    result = malloc(size + RESULT_GUARD_BYTES);
    if (!result) {
        fprintf(stderr, "compiled-result allocation failed: %s\n", strerror(errno));
        return NULL;
    }
    memset(result, 0xa5, size + RESULT_GUARD_BYTES);
    if (!check_success("nvvmGetCompiledResult",
                       nvvmGetCompiledResult(program, result))) {
        free(result);
        return NULL;
    }
    if (result[size - 1] != '\0') {
        fprintf(stderr, "compiled result is not NUL terminated at its reported size\n");
        free(result);
        return NULL;
    }
    for (size_t i = size; i < size + RESULT_GUARD_BYTES; i++) {
        if ((unsigned char)result[i] != 0xa5) {
            fprintf(stderr, "compiled result overran its reported size\n");
            free(result);
            return NULL;
        }
    }
    *result_size = size;
    return result;
}

static int validate_ptx(nvvmProgram program,
                        const char *kernel_name,
                        const char *label)
{
    size_t first_size = 0;
    size_t second_size = 0;
    char *first = get_compiled_result(program, &first_size);
    char *second = NULL;
    int passed = 0;

    if (!first)
        goto cleanup;
    second = get_compiled_result(program, &second_size);
    if (!second)
        goto cleanup;
    if (first_size != second_size || memcmp(first, second, first_size) != 0) {
        fprintf(stderr, "%s repeated result query changed PTX or its length\n", label);
        goto cleanup;
    }
    if (!strstr(first, ".version") || !strstr(first, ".target sm_86") ||
        !strstr(first, kernel_name)) {
        fprintf(stderr, "%s PTX lacks version, sm_86 target, or kernel %s\n",
                label, kernel_name);
        fprintf(stderr, "PTX prefix: %.512s\n", first);
        goto cleanup;
    }
    printf("PASS %s PTX (%zu bytes, entry %s, sm_86)\n",
           label, first_size, kernel_name);
    passed = 1;

cleanup:
    free(second);
    free(first);
    return passed;
}

static int compile_program(nvvmProgram program,
                           const char *kernel_name,
                           const char *label)
{
    nvvmResult result;

    if (!check_success("nvvmVerifyProgram",
                       nvvmVerifyProgram(program,
                                         (int)(sizeof(compile_options) /
                                               sizeof(compile_options[0])),
                                         compile_options)))
        return 0;
    if (!print_program_log(program, label, 0))
        return 0;
    result = nvvmCompileProgram(program,
                                (int)(sizeof(compile_options) /
                                      sizeof(compile_options[0])),
                                compile_options);
    if (result != NVVM_SUCCESS) {
        print_nvvm_result("nvvmCompileProgram", result);
        (void)print_program_log(program, label, 1);
        return 0;
    }
    if (!print_program_log(program, label, 0))
        return 0;
    return validate_ptx(program, kernel_name, label);
}

static int test_invalid_program_and_options(void)
{
    nvvmProgram empty_program = NULL;
    nvvmProgram option_program = NULL;
    nvvmProgram invalid_handle = NULL;
    nvvmResult result;
    int passed = 0;

    /* The API reference lists INVALID_PROGRAM for these null-handle calls. */
    if (!expect_result("compile null program",
                       nvvmCompileProgram(NULL, 0, NULL),
                       NVVM_ERROR_INVALID_PROGRAM) ||
        !expect_result("verify null program",
                       nvvmVerifyProgram(NULL, 0, NULL),
                       NVVM_ERROR_INVALID_PROGRAM) ||
        !expect_result("add module to null program",
                       nvvmAddModuleToProgram(NULL, module_control,
                                              sizeof(module_control) - 1,
                                              "null-program.ll"),
                       NVVM_ERROR_INVALID_PROGRAM) ||
        !expect_result("query null program log size",
                       nvvmGetProgramLogSize(NULL, &(size_t){0}),
                       NVVM_ERROR_INVALID_PROGRAM) ||
        !expect_result("destroy null handle value",
                       nvvmDestroyProgram(&invalid_handle),
                       NVVM_ERROR_INVALID_PROGRAM))
        goto cleanup;

    if (!check_success("nvvmCreateProgram(empty)",
                       nvvmCreateProgram(&empty_program)) ||
        !expect_result("verify empty program",
                       nvvmVerifyProgram(empty_program, 0, NULL),
                       NVVM_ERROR_NO_MODULE_IN_PROGRAM) ||
        !expect_result("compile empty program",
                       nvvmCompileProgram(empty_program, 0, NULL),
                       NVVM_ERROR_NO_MODULE_IN_PROGRAM) ||
        !print_program_log(empty_program, "empty program", 0))
        goto cleanup;
    if (!destroy_program(&empty_program, "nvvmDestroyProgram(empty)"))
        goto cleanup;
    if (!expect_result("destroy already-cleared program handle",
                       nvvmDestroyProgram(&empty_program),
                       NVVM_ERROR_INVALID_PROGRAM) ||
        empty_program != NULL)
        goto cleanup;

    if (!check_success("nvvmCreateProgram(invalid option)",
                       nvvmCreateProgram(&option_program)) ||
        !add_text_module(option_program, module_control,
                         sizeof(module_control) - 1, "nvvm-control.ll"))
        goto cleanup;
    result = nvvmCompileProgram(option_program, 1, invalid_options);
    if (!expect_result("compile with unsupported option", result,
                       NVVM_ERROR_INVALID_OPTION) ||
        !expect_current_error_string(result) ||
        !print_program_log(option_program, "invalid option", 1))
        goto cleanup;
    if (!destroy_program(&option_program, "nvvmDestroyProgram(option)"))
        goto cleanup;
    passed = 1;

cleanup:
    if (option_program)
        (void)destroy_program(&option_program, "cleanup destroy option program");
    if (empty_program)
        (void)destroy_program(&empty_program, "cleanup destroy empty program");
    return passed;
}

static int test_independent_programs_and_multiple_modules(void)
{
    nvvmProgram multi_program = NULL;
    nvvmProgram independent_program = NULL;
    int passed = 0;

    if (!check_success("nvvmCreateProgram(multi-module)",
                       nvvmCreateProgram(&multi_program)) ||
        !check_success("nvvmCreateProgram(independent)",
                       nvvmCreateProgram(&independent_program)) ||
        !add_text_module(multi_program, module_kernel,
                         sizeof(module_kernel) - 1, "nvvm-kernel.ll") ||
        !add_text_module(multi_program, module_helper,
                         sizeof(module_helper) - 1, "nvvm-helper.ll") ||
        !add_text_module(independent_program, module_control,
                         sizeof(module_control) - 1, "nvvm-independent.ll"))
        goto cleanup;

    if (!compile_program(multi_program, "nvvm_multi_module_kernel",
                         "multi-module program") ||
        !compile_program(independent_program, "nvvm_independent_kernel",
                         "independent program"))
        goto cleanup;
    passed = 1;

cleanup:
    if (independent_program &&
        !destroy_program(&independent_program,
                         "nvvmDestroyProgram(independent)"))
        passed = 0;
    if (multi_program &&
        !destroy_program(&multi_program,
                         "nvvmDestroyProgram(multi-module)"))
        passed = 0;
    return passed;
}

static int test_lazy_libdevice(const char *path)
{
    unsigned char *libdevice = NULL;
    size_t libdevice_size = 0;
    nvvmProgram program = NULL;
    int passed = 0;

    if (!read_libdevice(path, &libdevice, &libdevice_size))
        goto cleanup;
    if (!check_success("nvvmCreateProgram(lazy libdevice)",
                       nvvmCreateProgram(&program)) ||
        !check_success("nvvmLazyAddModuleToProgram(libdevice)",
                       nvvmLazyAddModuleToProgram(program,
                                                  (const char *)libdevice,
                                                  libdevice_size,
                                                  "libdevice.10.bc")) ||
        !add_text_module(program, module_lazy_libdevice,
                         sizeof(module_lazy_libdevice) - 1,
                         "nvvm-lazy-libdevice.ll") ||
        !compile_program(program, "nvvm_lazy_libdevice_kernel",
                         "lazy libdevice program"))
        goto cleanup;
    passed = 1;

cleanup:
    if (program &&
        !destroy_program(&program,
                         "nvvmDestroyProgram(lazy libdevice)"))
        passed = 0;
    free(libdevice);
    return passed;
}

static int parse_arguments(int argc, char **argv, const char **libdevice_path)
{
    *libdevice_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--libdevice") == 0) {
            if (i + 1 >= argc || (*libdevice_path != NULL)) {
                fprintf(stderr, "usage: %s [--libdevice PATH]\n", argv[0]);
                return 0;
            }
            *libdevice_path = argv[++i];
        } else {
            fprintf(stderr, "unknown argument: %s\nusage: %s [--libdevice PATH]\n",
                    argv[i], argv[0]);
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    const char *libdevice_path = NULL;
    int nvvm_major = -1, nvvm_minor = -1;
    int ir_major = -1, ir_minor = -1, debug_major = -1, debug_minor = -1;
    int nvvm_major_again = -1, nvvm_minor_again = -1;
    int passed = 1;

    if (!parse_arguments(argc, argv, &libdevice_path))
        return EXIT_FAILURE;
    if (!expect_current_error_string(NVVM_SUCCESS) ||
        !check_success("nvvmVersion", nvvmVersion(&nvvm_major, &nvvm_minor)) ||
        !check_success("nvvmIRVersion",
                       nvvmIRVersion(&ir_major, &ir_minor,
                                     &debug_major, &debug_minor)) ||
        !check_success("nvvmVersion(repeated)",
                       nvvmVersion(&nvvm_major_again, &nvvm_minor_again)))
        return EXIT_FAILURE;
    if (nvvm_major < 0 || nvvm_minor < 0 ||
        nvvm_major != nvvm_major_again || nvvm_minor != nvvm_minor_again ||
        ir_major < 0 || ir_minor < 0 || debug_major < 0 || debug_minor < 0) {
        fprintf(stderr, "NVVM version query returned invalid or unstable values\n");
        return EXIT_FAILURE;
    }
    printf("NVVM %d.%d; NVVM IR %d.%d; debug metadata %d.%d\n",
           nvvm_major, nvvm_minor, ir_major, ir_minor,
           debug_major, debug_minor);

    if (!test_invalid_program_and_options())
        passed = 0;
    if (!test_independent_programs_and_multiple_modules())
        passed = 0;
    if (libdevice_path && !test_lazy_libdevice(libdevice_path))
        passed = 0;
    if (passed)
        puts("PASS NVVM public ABI compilation regression");
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
