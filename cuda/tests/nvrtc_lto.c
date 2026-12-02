/*
 * NVRTC LTO acceptance client.
 *
 * This test checks the public architecture queries, LTOIR/NVVM alias
 * lifecycle and byte contract, failed/non-LTO compile behavior, and the
 * separately compiled caller/callee IR pair consumed by the public
 * nvJitLink integration test.
 */

#include <nvrtc.h>

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

_Static_assert(NVRTC_SUCCESS == 0, "NVRTC result ABI");
_Static_assert(NVRTC_ERROR_INVALID_INPUT == 3, "NVRTC result ABI");
_Static_assert(NVRTC_ERROR_INVALID_PROGRAM == 4, "NVRTC result ABI");
_Static_assert(NVRTC_ERROR_INVALID_OPTION == 5, "NVRTC result ABI");
_Static_assert(NVRTC_ERROR_COMPILATION == 6, "NVRTC result ABI");

enum {
  kMaximumSupportedArchitectures = 4096,
  kMaximumLtoBytes = 64 * 1024 * 1024,
  kCanaryBytes = 32
};

static const unsigned char kCanary = 0xa5;

static const char kCallerSource[] =
    "extern \"C\" __device__ __noinline__ unsigned int "
    "nvk_lto_transform(unsigned int value);\n"
    "extern \"C\" __global__ void nvk_lto_caller(\n"
    "    const unsigned int *input, unsigned int *output, unsigned int count) {\n"
    "  unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "  if (index < count) output[index] = nvk_lto_transform(input[index]);\n"
    "}\n";

static const char kCalleeSource[] =
    "extern \"C\" __device__ __noinline__ unsigned int "
    "nvk_lto_transform(unsigned int value) {\n"
    "  return value * 3u + 7u;\n"
    "}\n";

static const char kInvalidSource[] =
    "extern \"C\" __global__ void nvk_lto_broken_kernel( {\n"
    "  this is intentionally invalid CUDA C++;\n"
    "}\n";

static const char *const kLtoOptions[] = {
    "--gpu-architecture=compute_86", "-dlto"};
static const char *const kArchOptions[] = {"--gpu-architecture=compute_86"};
static const char *const kInvalidOptions[] = {
    "--nvk-nvrtc-lto-option-does-not-exist", "-dlto"};

static void report_nvrtc(const char *operation, nvrtcResult result) {
  const char *description = nvrtcGetErrorString(result);
  fprintf(stderr, "%s: %s (%d)\n", operation,
          description ? description : "<no NVRTC error string>",
          (int)result);
}

static int expect_nvrtc(const char *operation, nvrtcResult actual,
                        nvrtcResult expected) {
  if (actual == expected)
    return 1;
  fprintf(stderr, "%s returned unexpected status\n", operation);
  report_nvrtc("actual", actual);
  fprintf(stderr, "expected: ");
  report_nvrtc(operation, expected);
  return 0;
}

static int all_bytes_equal(const unsigned char *bytes, size_t size,
                           unsigned char value) {
  for (size_t index = 0; index < size; ++index) {
    if (bytes[index] != value)
      return 0;
  }
  return 1;
}

static int create_program(nvrtcProgram *program, const char *source,
                          const char *name) {
  *program = NULL;
  return expect_nvrtc("nvrtcCreateProgram",
                      nvrtcCreateProgram(program, source, name, 0, NULL, NULL),
                      NVRTC_SUCCESS);
}

static int compile_program(nvrtcProgram program, int option_count,
                           const char *const *options,
                           nvrtcResult expected_result,
                           const char *label) {
  nvrtcResult result = nvrtcCompileProgram(program, option_count, options);
  if (!expect_nvrtc(label, result, expected_result))
    return 0;
  return 1;
}

static int get_compile_log(nvrtcProgram program, const char *label,
                           const char *required_substring) {
  size_t size = 0;
  if (!expect_nvrtc("nvrtcGetProgramLogSize",
                    nvrtcGetProgramLogSize(program, &size), NVRTC_SUCCESS))
    return 0;
  if (size <= 1 || size > 4u * 1024u * 1024u) {
    fprintf(stderr, "%s: unexpected compile log size %zu\n", label, size);
    return 0;
  }
  unsigned char *buffer = malloc(size + kCanaryBytes);
  if (!buffer)
    return 0;
  memset(buffer, kCanary, size + kCanaryBytes);
  int passed = expect_nvrtc("nvrtcGetProgramLog",
                            nvrtcGetProgramLog(program, (char *)buffer),
                            NVRTC_SUCCESS);
  if (passed && (!memchr(buffer, '\0', size) || buffer[0] == '\0' ||
                 !all_bytes_equal(buffer + size, kCanaryBytes, kCanary))) {
    fprintf(stderr, "%s: compile log is empty, unterminated or overwrote its guard\n",
            label);
    passed = 0;
  }
  if (passed && required_substring &&
      !strstr((const char *)buffer, required_substring)) {
    fprintf(stderr, "%s: compile diagnostic omitted '%s'\n", label,
            required_substring);
    passed = 0;
  }
  if (passed)
    printf("PASS %s diagnostic bytes=%zu\n", label, size);
  free(buffer);
  return passed;
}

static int test_architecture_query(int *has_sm86) {
  int count = -1;
  int passed = 0;
  int *buffer = NULL;
  if (!expect_nvrtc("nvrtcGetNumSupportedArchs(NULL)",
                    nvrtcGetNumSupportedArchs(NULL),
                    NVRTC_ERROR_INVALID_INPUT) ||
      !expect_nvrtc("nvrtcGetSupportedArchs(NULL)",
                    nvrtcGetSupportedArchs(NULL),
                    NVRTC_ERROR_INVALID_INPUT) ||
      !expect_nvrtc("nvrtcGetNumSupportedArchs",
                    nvrtcGetNumSupportedArchs(&count), NVRTC_SUCCESS))
    goto cleanup;
  if (count <= 0 || count > kMaximumSupportedArchitectures) {
    fprintf(stderr, "NVRTC returned invalid architecture count %d\n", count);
    goto cleanup;
  }
  buffer = malloc(((size_t)count + 2u) * sizeof(*buffer));
  if (!buffer)
    goto cleanup;
  buffer[0] = INT_MIN;
  buffer[count + 1] = INT_MAX;
  for (int index = 0; index < count; ++index)
    buffer[index + 1] = INT_MIN;
  if (!expect_nvrtc("nvrtcGetSupportedArchs",
                    nvrtcGetSupportedArchs(buffer + 1), NVRTC_SUCCESS))
    goto cleanup;
  if (buffer[0] != INT_MIN || buffer[count + 1] != INT_MAX) {
    fprintf(stderr, "NVRTC architecture query overwrote an array guard\n");
    goto cleanup;
  }
  *has_sm86 = 0;
  for (int index = 0; index < count; ++index) {
    const int arch = buffer[index + 1];
    if (arch <= 0 || (index && arch <= buffer[index])) {
      fprintf(stderr, "NVRTC architecture list is not positive and sorted\n");
      goto cleanup;
    }
    if (arch == 86)
      *has_sm86 = 1;
  }
  if (!*has_sm86) {
    fprintf(stderr, "NVRTC supported architecture list omits sm_86\n");
    goto cleanup;
  }
  printf("PASS supported architectures count=%d includes=compute_86\n", count);
  passed = 1;

cleanup:
  free(buffer);
  return passed;
}

static int check_empty_lto_state(nvrtcProgram program, const char *label) {
  size_t lto_size = SIZE_MAX;
  size_t nvvm_size = SIZE_MAX;
  unsigned char lto_buffer[kCanaryBytes];
  unsigned char nvvm_buffer[kCanaryBytes];
  memset(lto_buffer, kCanary, sizeof(lto_buffer));
  memset(nvvm_buffer, kCanary, sizeof(nvvm_buffer));

  if (!expect_nvrtc("nvrtcGetLTOIRSize(empty)",
                    nvrtcGetLTOIRSize(program, &lto_size), NVRTC_SUCCESS) ||
      !expect_nvrtc("nvrtcGetLTOIR(empty)",
                    nvrtcGetLTOIR(program, (char *)lto_buffer),
                    NVRTC_SUCCESS) ||
      !expect_nvrtc("nvrtcGetNVVMSize(empty)",
                    nvrtcGetNVVMSize(program, &nvvm_size), NVRTC_SUCCESS) ||
      !expect_nvrtc("nvrtcGetNVVM(empty)",
                    nvrtcGetNVVM(program, (char *)nvvm_buffer),
                    NVRTC_SUCCESS))
    return 0;
  if (lto_size != 0 || nvvm_size != 0 ||
      !all_bytes_equal(lto_buffer, sizeof(lto_buffer), kCanary) ||
      !all_bytes_equal(nvvm_buffer, sizeof(nvvm_buffer), kCanary)) {
    fprintf(stderr, "%s: no-LTO getters expected zero sizes and no writes; got %zu/%zu\n",
            label, lto_size, nvvm_size);
    return 0;
  }
  return 1;
}

static int get_lto_blob(nvrtcProgram program, const char *label,
                        nvrtcResult (*get_size)(nvrtcProgram, size_t *),
                        nvrtcResult (*get_data)(nvrtcProgram, char *),
                        unsigned char **bytes_out, size_t *size_out) {
  size_t size = 0;
  unsigned char *buffer = NULL;
  int passed = 0;
  if (!expect_nvrtc(label, get_size(program, &size), NVRTC_SUCCESS))
    goto cleanup;
  if (size == 0 || size > kMaximumLtoBytes) {
    fprintf(stderr, "%s: generated LTO size %zu is out of range\n", label,
            size);
    goto cleanup;
  }
  if (size > SIZE_MAX - kCanaryBytes) {
    fprintf(stderr, "%s: LTO size overflows buffer allocation\n", label);
    goto cleanup;
  }
  buffer = malloc(size + kCanaryBytes);
  if (!buffer)
    goto cleanup;
  memset(buffer, 0, size);
  memset(buffer + size, kCanary, kCanaryBytes);
  if (!expect_nvrtc(label, get_data(program, (char *)buffer), NVRTC_SUCCESS))
    goto cleanup;
  if (all_bytes_equal(buffer, size, 0) ||
      !all_bytes_equal(buffer + size, kCanaryBytes, kCanary)) {
    fprintf(stderr, "%s: IR was empty or exceeded its reported size\n", label);
    goto cleanup;
  }
  *bytes_out = buffer;
  *size_out = size;
  buffer = NULL;
  passed = 1;

cleanup:
  free(buffer);
  return passed;
}

static int compare_lto_and_nvvm_alias(nvrtcProgram program,
                                      const unsigned char *lto_bytes,
                                      size_t lto_size) {
  unsigned char *nvvm_bytes = NULL;
  size_t nvvm_size = 0;
  int passed = 0;
  if (!get_lto_blob(program, "NVVM alias size/get",
                    nvrtcGetNVVMSize, nvrtcGetNVVM,
                    &nvvm_bytes, &nvvm_size))
    goto cleanup;
  if (nvvm_size != lto_size || memcmp(nvvm_bytes, lto_bytes, lto_size) != 0) {
    fprintf(stderr, "deprecated NVVM alias bytes differ from LTOIR\n");
    goto cleanup;
  }
  passed = 1;

cleanup:
  free(nvvm_bytes);
  return passed;
}

static int check_nonempty_lto_state(nvrtcProgram program, const char *label) {
  unsigned char *lto_bytes = NULL;
  size_t lto_size = 0;
  int passed = 0;
  if (!get_lto_blob(program, label, nvrtcGetLTOIRSize, nvrtcGetLTOIR,
                    &lto_bytes, &lto_size) ||
      !compare_lto_and_nvvm_alias(program, lto_bytes, lto_size))
    goto cleanup;
  printf("PASS %s nonzero LTO IR bytes=%zu\n", label, lto_size);
  passed = 1;

cleanup:
  free(lto_bytes);
  return passed;
}

static int emit_lto_blob(const char *directory, const char *filename,
                         const unsigned char *bytes, size_t size) {
  size_t directory_size = strlen(directory);
  size_t filename_size = strlen(filename);
  if (directory_size > SIZE_MAX - filename_size - 2u)
    return 0;
  char *path = malloc(directory_size + filename_size + 2u);
  if (!path)
    return 0;
  (void)snprintf(path, directory_size + filename_size + 2u, "%s/%s",
                 directory, filename);
  FILE *file = fopen(path, "wb");
  if (!file) {
    fprintf(stderr, "could not open LTO output '%s': %s\n", path,
            strerror(errno));
    free(path);
    return 0;
  }
  size_t written = fwrite(bytes, 1, size, file);
  int close_result = fclose(file);
  int passed = written == size && close_result == 0;
  if (!passed)
    fprintf(stderr, "could not write complete LTO output '%s'\n", path);
  else
    printf("WROTE %s bytes=%zu\n", path, size);
  free(path);
  return passed;
}

static int prepare_emit_directory(const char *directory) {
  struct stat info;
  if (mkdir(directory, 0777) == 0)
    return 1;
  if (errno == EEXIST && stat(directory, &info) == 0 && S_ISDIR(info.st_mode))
    return 1;
  fprintf(stderr, "could not create LTO output directory '%s': %s\n",
          directory, strerror(errno));
  return 0;
}

static int compile_lto_unit(const char *source, const char *program_name,
                            const char *output_name, const char *emit_dir,
                            unsigned char **bytes_out, size_t *size_out) {
  nvrtcProgram program = NULL;
  unsigned char *bytes = NULL;
  size_t size = 0;
  int passed = 0;
  if (!create_program(&program, source, program_name))
    goto cleanup;
  if (!check_empty_lto_state(program, "before compile") ||
      !compile_program(program, (int)(sizeof(kLtoOptions) / sizeof(kLtoOptions[0])),
                       kLtoOptions, NVRTC_SUCCESS, program_name) ||
      !get_lto_blob(program, "nvrtcGetLTOIR size/get",
                    nvrtcGetLTOIRSize, nvrtcGetLTOIR, &bytes, &size) ||
      !compare_lto_and_nvvm_alias(program, bytes, size))
    goto cleanup;
  if (!expect_nvrtc("nvrtcGetLTOIRSize(NULL output)",
                    nvrtcGetLTOIRSize(program, NULL), NVRTC_ERROR_INVALID_INPUT) ||
      !expect_nvrtc("nvrtcGetLTOIR(NULL output)",
                    nvrtcGetLTOIR(program, NULL), NVRTC_ERROR_INVALID_INPUT))
    goto cleanup;
  if (emit_dir && !emit_lto_blob(emit_dir, output_name, bytes, size))
    goto cleanup;
  *bytes_out = bytes;
  *size_out = size;
  bytes = NULL;
  passed = 1;

cleanup:
  free(bytes);
  if (program)
    (void)nvrtcDestroyProgram(&program);
  return passed;
}

static int test_empty_and_failed_states(void) {
  nvrtcProgram regular = NULL;
  nvrtcProgram broken = NULL;
  nvrtcProgram bad_option = NULL;
  const char *const bad_option_name = kInvalidOptions[0];
  int passed = 0;

  if (!create_program(&regular, kCalleeSource, "nvrtc_lto_without_dlto.cu") ||
      !check_empty_lto_state(regular, "before ordinary compile") ||
      !compile_program(regular,
                       (int)(sizeof(kArchOptions) / sizeof(kArchOptions[0])),
                       kArchOptions, NVRTC_SUCCESS,
                       "ordinary NVRTC compile without -dlto") ||
      !check_empty_lto_state(regular, "ordinary compile without -dlto"))
    goto cleanup;

  if (!create_program(&broken, kInvalidSource, "nvrtc_lto_invalid_source.cu") ||
      !compile_program(broken,
                       (int)(sizeof(kLtoOptions) / sizeof(kLtoOptions[0])),
                       kLtoOptions, NVRTC_ERROR_COMPILATION,
                       "invalid LTO source compilation") ||
      !get_compile_log(broken, "invalid LTO source compilation", NULL) ||
      !check_empty_lto_state(broken, "failed source compile"))
    goto cleanup;

  if (!create_program(&bad_option, kCalleeSource,
                      "nvrtc_lto_invalid_option.cu") ||
      !compile_program(bad_option,
                       (int)(sizeof(kInvalidOptions) /
                             sizeof(kInvalidOptions[0])),
                       kInvalidOptions, NVRTC_ERROR_INVALID_OPTION,
                       "invalid LTO option compilation") ||
      !get_compile_log(bad_option, "invalid LTO option compilation",
                       bad_option_name) ||
      !check_empty_lto_state(bad_option, "invalid option compile"))
    goto cleanup;

  passed = 1;

cleanup:
  if (bad_option)
    (void)nvrtcDestroyProgram(&bad_option);
  if (broken)
    (void)nvrtcDestroyProgram(&broken);
  if (regular)
    (void)nvrtcDestroyProgram(&regular);
  return passed;
}

static int test_same_program_lto_recompile_states(void) {
  nvrtcProgram program = NULL;
  const int lto_option_count =
      (int)(sizeof(kLtoOptions) / sizeof(kLtoOptions[0]));
  const int invalid_option_count =
      (int)(sizeof(kInvalidOptions) / sizeof(kInvalidOptions[0]));
  const int ordinary_option_count =
      (int)(sizeof(kArchOptions) / sizeof(kArchOptions[0]));
  const char *const bad_option_name = kInvalidOptions[0];
  int passed = 0;

  if (!create_program(&program, kCalleeSource,
                      "nvrtc_lto_recompile_states.cu") ||
      !check_empty_lto_state(program, "same handle before first compile") ||
      !compile_program(program, lto_option_count, kLtoOptions, NVRTC_SUCCESS,
                       "same handle initial -dlto compile") ||
      !check_nonempty_lto_state(program, "same handle initial -dlto"))
    goto cleanup;

  if (!compile_program(program, invalid_option_count, kInvalidOptions,
                       NVRTC_ERROR_INVALID_OPTION,
                       "same handle invalid-option recompile") ||
      !get_compile_log(program, "same handle invalid-option recompile",
                       bad_option_name) ||
      !check_empty_lto_state(program, "same handle after invalid option"))
    goto cleanup;

  if (!compile_program(program, lto_option_count, kLtoOptions, NVRTC_SUCCESS,
                       "same handle recovered -dlto compile") ||
      !check_nonempty_lto_state(program, "same handle recovered -dlto"))
    goto cleanup;

  if (!compile_program(program, ordinary_option_count, kArchOptions,
                       NVRTC_SUCCESS,
                       "same handle successful compile without -dlto") ||
      !check_empty_lto_state(program,
                             "same handle after successful non-LTO compile"))
    goto cleanup;

  puts("PASS same-program LTO failure clears stale IR, recovers on -dlto, "
       "and clears again after non-LTO compile");
  passed = 1;

cleanup:
  if (program)
    (void)nvrtcDestroyProgram(&program);
  return passed;
}

static int parse_emit_directory(int argc, char **argv, const char **directory) {
  *directory = NULL;
  if (argc == 1)
    return 1;
  if (argc == 3 && strcmp(argv[1], "--emit-dir") == 0 && argv[2][0] != '\0') {
    *directory = argv[2];
    return 1;
  }
  fprintf(stderr, "usage: %s [--emit-dir DIR]\n", argv[0]);
  return 0;
}

int main(int argc, char **argv) {
  const char *emit_directory = NULL;
  unsigned char *caller = NULL, *callee = NULL;
  size_t caller_size = 0, callee_size = 0;
  int has_sm86 = 0;
  int passed = 0;
  int major = 0, minor = 0;

  if (!parse_emit_directory(argc, argv, &emit_directory))
    return EXIT_FAILURE;
  if (emit_directory && !prepare_emit_directory(emit_directory))
    return EXIT_FAILURE;
  if (!expect_nvrtc("nvrtcVersion",
                    nvrtcVersion(&major, &minor), NVRTC_SUCCESS))
    goto cleanup;
  printf("NVRTC version %d.%d\n", major, minor);
  if (!test_architecture_query(&has_sm86) || !has_sm86 ||
      !test_empty_and_failed_states() ||
      !test_same_program_lto_recompile_states() ||
      !compile_lto_unit(kCallerSource, "nvrtc_lto_caller.cu", "caller.ltoir",
                        emit_directory, &caller, &caller_size) ||
      !compile_lto_unit(kCalleeSource, "nvrtc_lto_callee.cu", "callee.ltoir",
                        emit_directory, &callee, &callee_size))
    goto cleanup;
  if (caller_size == callee_size &&
      memcmp(caller, callee, caller_size) == 0) {
    fprintf(stderr, "separate caller and callee sources produced identical LTO IR\n");
    goto cleanup;
  }
  printf("PASS NVRTC LTO units: caller=%zu bytes callee=%zu bytes; "
         "NVVM aliases match, compile failure/non-LTO states checked\n",
         caller_size, callee_size);
  passed = 1;

cleanup:
  free(callee);
  free(caller);
  if (!passed)
    return EXIT_FAILURE;
  puts("PASS NVRTC architecture queries and LTO IR acceptance");
  return EXIT_SUCCESS;
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
