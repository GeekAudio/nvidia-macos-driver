/*
 * CPU-only NVRTC acceptance test for explicit PCH artifacts. The native
 * Mach-O client asks one isolated ELF worker session to create a PCH, then
 * submits a second request to that same session to use the file. No CUDA
 * device is required.
 */

#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#include <nvrtc.h>

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <pthread.h>
#include <unistd.h>

enum {
    kMaxLogBytes = 8 * 1024 * 1024,
    kMaxPchBytes = 512 * 1024 * 1024,
    kTestPchHeapBytes = 32 * 1024 * 1024,
};

static const char kHeader[] =
    "#pragma once\n"
    "template<class T> __device__ __forceinline__ T nvrtc_pch_add(T a, T b) {\n"
    "  return a + b;\n"
    "}\n";

static const char kCreateSource[] =
    "#include \"nvrtc_pch_header.hpp\"\n";

static const char kUseSource[] =
    "#include \"nvrtc_pch_header.hpp\"\n"
    "extern \"C\" __global__ void nvrtc_pch_consumer(unsigned int *out) {\n"
    "  out[0] = nvrtc_pch_add(19u, 23u);\n"
    "}\n";

struct pch_snapshot {
    dev_t device;
    ino_t inode;
    off_t size;
    uint64_t hash;
};

static bool check_result(const char *operation, nvrtcResult actual,
                         nvrtcResult expected)
{
    if (actual == expected)
        return true;
    fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n",
            operation, nvrtcGetErrorString(actual), (int)actual,
            nvrtcGetErrorString(expected), (int)expected);
    return false;
}

static bool read_log(nvrtcProgram program, char **log_out)
{
    size_t size = 0;
    if (!check_result("nvrtcGetProgramLogSize",
                      nvrtcGetProgramLogSize(program, &size), NVRTC_SUCCESS))
        return false;
    if (size == 0 || size > kMaxLogBytes) {
        fprintf(stderr, "NVRTC returned an invalid log size: %zu\n", size);
        return false;
    }
    char *log = calloc(size, 1u);
    if (!log)
        return false;
    if (!check_result("nvrtcGetProgramLog",
                      nvrtcGetProgramLog(program, log), NVRTC_SUCCESS) ||
        log[size - 1u] != '\0') {
        free(log);
        return false;
    }
    *log_out = log;
    return true;
}

static bool snapshot_pch(const char *path, struct pch_snapshot *snapshot)
{
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (descriptor < 0) {
        fprintf(stderr, "could not open PCH artifact: %s\n", strerror(errno));
        return false;
    }

    struct stat info;
    if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_uid != geteuid() || info.st_nlink != 1 || info.st_size <= 0 ||
        (uintmax_t)info.st_size > kMaxPchBytes) {
        fprintf(stderr, "PCH artifact has unsafe or invalid file metadata\n");
        close(descriptor);
        return false;
    }

    uint64_t hash = UINT64_C(14695981039346656037);
    unsigned char bytes[16 * 1024];
    for (;;) {
        ssize_t amount = read(descriptor, bytes, sizeof(bytes));
        if (amount < 0 && errno == EINTR)
            continue;
        if (amount < 0) {
            fprintf(stderr, "could not read PCH artifact: %s\n",
                    strerror(errno));
            close(descriptor);
            return false;
        }
        if (amount == 0)
            break;
        for (ssize_t index = 0; index < amount; ++index) {
            hash ^= bytes[index];
            hash *= UINT64_C(1099511628211);
        }
    }
    if (close(descriptor) != 0) {
        fprintf(stderr, "could not close PCH artifact: %s\n", strerror(errno));
        return false;
    }

    snapshot->device = info.st_dev;
    snapshot->inode = info.st_ino;
    snapshot->size = info.st_size;
    snapshot->hash = hash;
    return true;
}

static bool compile_program(const char *source, const char *name,
                            const char *pch_option, nvrtcProgram *program_out,
                            char **log_out)
{
    const char *headers[] = {kHeader};
    const char *header_names[] = {"nvrtc_pch_header.hpp"};
    nvrtcProgram program = NULL;
    if (!check_result("nvrtcCreateProgram",
                      nvrtcCreateProgram(&program, source, name, 1,
                                         headers, header_names),
                      NVRTC_SUCCESS))
        return false;

    const char *options[] = {
        "--gpu-architecture=compute_86",
        "--std=c++14",
        "--pch-messages=true",
        pch_option,
    };
    nvrtcResult result = nvrtcCompileProgram(
        program, (int)(sizeof(options) / sizeof(options[0])), options);
    if (!read_log(program, log_out)) {
        (void)nvrtcDestroyProgram(&program);
        return false;
    }
    if (!check_result("nvrtcCompileProgram", result, NVRTC_SUCCESS)) {
        fprintf(stderr, "%s\n", *log_out);
        free(*log_out);
        *log_out = NULL;
        (void)nvrtcDestroyProgram(&program);
        return false;
    }
    *program_out = program;
    return true;
}

static bool check_creation_status(nvrtcProgram program)
{
    nvrtcResult status = nvrtcGetPCHCreateStatus(program);
    size_t required_size = 0;
    nvrtcResult size_status =
        nvrtcGetPCHHeapSizeRequired(program, &required_size);
    if (status != NVRTC_SUCCESS || size_status != NVRTC_SUCCESS ||
        required_size == 0) {
        fprintf(stderr,
                "explicit PCH creation did not succeed (status=%d, "
                "required-size status=%d, required=%zu)\n",
                (int)status, (int)size_status, required_size);
        return false;
    }
    return true;
}

static bool make_artifact_path(char directory[64], char path[128])
{
    const char prefix[] = "/tmp/nvrtc-pch-XXXXXX";
    memcpy(directory, prefix, sizeof(prefix));
    if (!mkdtemp(directory)) {
        fprintf(stderr, "could not create private PCH test directory: %s\n",
                strerror(errno));
        return false;
    }
    int length = snprintf(path, 128, "%s/header.pch", directory);
    if (length < 0 || length >= 128) {
        (void)rmdir(directory);
        return false;
    }
    return true;
}

static int run_single_pch_artifact_test(void)
{
    char directory[64];
    char pch_path[128];
    char create_option[160];
    char use_option[160];
    nvrtcProgram create_program_handle = NULL;
    nvrtcProgram use_program_handle = NULL;
    char *create_log = NULL;
    char *use_log = NULL;
    bool passed = false;

    if (!make_artifact_path(directory, pch_path))
        return 1;
    int create_length = snprintf(create_option, sizeof(create_option),
                                 "--create-pch=%s", pch_path);
    int use_length = snprintf(use_option, sizeof(use_option),
                              "--use-pch=%s", pch_path);
    if (create_length < 0 || (size_t)create_length >= sizeof(create_option) ||
        use_length < 0 || (size_t)use_length >= sizeof(use_option))
        goto cleanup;

    if (!compile_program(kCreateSource, "nvrtc_pch_create.cu", create_option,
                         &create_program_handle, &create_log) ||
        !check_creation_status(create_program_handle))
        goto cleanup;
    if (!strstr(create_log, "creating precompiled header file") ||
        !strstr(create_log, pch_path)) {
        fputs("NVRTC did not confirm creation of the requested PCH file\n",
              stderr);
        goto cleanup;
    }
    struct pch_snapshot before;
    if (!snapshot_pch(pch_path, &before))
        goto cleanup;

    if (!compile_program(kUseSource, "nvrtc_pch_consumer.cu", use_option,
                         &use_program_handle, &use_log))
        goto cleanup;
    if (!check_result("PCH use create-status query",
                      nvrtcGetPCHCreateStatus(use_program_handle),
                      NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED))
        goto cleanup;
    if (!strstr(use_log, "using precompiled header file") ||
        !strstr(use_log, pch_path) ||
        strstr(use_log, "incompatible precompiled header")) {
        fputs("NVRTC did not confirm actual reuse of the requested PCH file\n",
              stderr);
        goto cleanup;
    }

    struct pch_snapshot after;
    if (!snapshot_pch(pch_path, &after))
        goto cleanup;
    if (before.device != after.device || before.inode != after.inode ||
        before.size != after.size || before.hash != after.hash) {
        fputs("PCH artifact changed while a reuse request used it\n", stderr);
        goto cleanup;
    }

    printf("PCH artifact created and reused across requests in one isolated "
           "worker session: "
           "%jd bytes, FNV-1a=%016" PRIx64 "\n",
           (intmax_t)after.size, after.hash);
    printf("PCH creation log:\n%s\nPCH reuse log:\n%s\n",
           create_log, use_log);
    passed = true;

cleanup:
    free(create_log);
    free(use_log);
    if (create_program_handle)
        (void)nvrtcDestroyProgram(&create_program_handle);
    if (use_program_handle)
        (void)nvrtcDestroyProgram(&use_program_handle);
    (void)unlink(pch_path);
    (void)rmdir(directory);
    return passed ? 0 : 1;
}

static void *run_pch_artifact_thread(void *unused)
{
    (void)unused;
    return (void *)(intptr_t)run_single_pch_artifact_test();
}

int main(void)
{
    size_t original_heap_size = 0;
    size_t configured_heap_size = 0;
    bool passed = false;
    if (!check_result("nvrtcGetPCHHeapSize",
                      nvrtcGetPCHHeapSize(&original_heap_size),
                      NVRTC_SUCCESS))
        return 1;
    if (!check_result("nvrtcSetPCHHeapSize",
                      nvrtcSetPCHHeapSize(kTestPchHeapBytes),
                      NVRTC_SUCCESS))
        return 1;
    if (!check_result("nvrtcGetPCHHeapSize",
                      nvrtcGetPCHHeapSize(&configured_heap_size),
                      NVRTC_SUCCESS) ||
        configured_heap_size < kTestPchHeapBytes) {
        fputs("could not configure the PCH heap for the reuse test\n", stderr);
        (void)nvrtcSetPCHHeapSize(original_heap_size);
        return 1;
    }

    pthread_t threads[2];
    size_t started = 0;
    for (; started < sizeof(threads) / sizeof(threads[0]); ++started) {
        int error = pthread_create(&threads[started], NULL,
                                   run_pch_artifact_thread, NULL);
        if (error != 0) {
            fprintf(stderr, "could not start concurrent PCH test: %s\n",
                    strerror(error));
            break;
        }
    }
    passed = started == sizeof(threads) / sizeof(threads[0]);
    for (size_t index = 0; index < started; ++index) {
        void *thread_result = NULL;
        int error = pthread_join(threads[index], &thread_result);
        if (error != 0 || thread_result != NULL)
            passed = false;
    }
    if (!passed) {
        fputs("concurrent PCH creation/reuse failed\n", stderr);
        goto restore_heap;
    }

    (void)fflush(NULL);
    pid_t child = fork();
    if (child < 0) {
        fprintf(stderr, "could not fork PCH worker lifecycle test: %s\n",
                strerror(errno));
        goto restore_heap;
    }
    if (child == 0) {
        int child_result = run_single_pch_artifact_test();
        (void)fflush(NULL);
        exit(child_result);
    }
    int child_status = 0;
    while (waitpid(child, &child_status, 0) < 0) {
        if (errno != EINTR) {
            fprintf(stderr, "could not reap PCH worker child: %s\n",
                    strerror(errno));
            goto restore_heap;
        }
    }
    if (!WIFEXITED(child_status) || WEXITSTATUS(child_status) != 0) {
        fputs("forked client could not create/reuse a private PCH session\n",
              stderr);
        goto restore_heap;
    }

    if (run_single_pch_artifact_test() != 0) {
        fputs("parent PCH session did not survive a child fork\n", stderr);
        goto restore_heap;
    }
    puts("PASS concurrent PCH calls, fork reset, and session cleanup");
    passed = true;

restore_heap:
    if (!check_result("nvrtcSetPCHHeapSize restore",
                      nvrtcSetPCHHeapSize(original_heap_size),
                      NVRTC_SUCCESS))
        passed = false;
    return passed ? 0 : 1;
}
