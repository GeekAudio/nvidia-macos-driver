#include <cuda.h>

#include <stdio.h>

typedef CUresult (*UserObjectCreateFn)(CUuserObject *, void *, CUhostFn,
                                       unsigned int, unsigned int);
typedef CUresult (*UserObjectRefFn)(CUuserObject, unsigned int);
typedef CUresult (*GraphRetainUserObjectFn)(CUgraph, CUuserObject,
                                            unsigned int, unsigned int);
typedef CUresult (*GraphReleaseUserObjectFn)(CUgraph, CUuserObject,
                                             unsigned int);

static int check(int condition, const char *name)
{
    if (condition)
        return 1;
    fprintf(stderr, "FAIL CUDA user-object ABI: %s\n", name);
    return 0;
}

static int check_entry(const char *name, int since, void *expected)
{
    int passed = 1;
    void *function = (void *)(uintptr_t)1;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SUCCESS;
    passed &= check(cuGetProcAddress_v2(name, &function, since - 10,
                                        CU_GET_PROC_ADDRESS_DEFAULT, &status) ==
                        CUDA_SUCCESS && function == NULL &&
                        status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT,
                    "not exported before CUDA 11.3");
    function = NULL;
    status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    passed &= check(cuGetProcAddress_v2(name, &function, since,
                                        CU_GET_PROC_ADDRESS_DEFAULT, &status) ==
                        CUDA_SUCCESS && function == expected &&
                        status == CU_GET_PROC_ADDRESS_SUCCESS,
                    name);
    function = NULL;
    status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    passed &= check(cuGetProcAddress_v2(name, &function, 12090,
                                        CU_GET_PROC_ADDRESS_DEFAULT, &status) ==
                        CUDA_SUCCESS && function == expected &&
                        status == CU_GET_PROC_ADDRESS_SUCCESS,
                    "CUDA 12.9 resolves CUDA 11.3 ABI");
    return passed;
}

int main(void)
{
    /* Assignments enforce the CUDA 11.3 public function-pointer signatures at
     * compile time; the 11.3 Driver API uses these exact five declarations. */
    UserObjectCreateFn create = cuUserObjectCreate;
    UserObjectRefFn retain = cuUserObjectRetain;
    UserObjectRefFn release = cuUserObjectRelease;
    GraphRetainUserObjectFn graph_retain = cuGraphRetainUserObject;
    GraphReleaseUserObjectFn graph_release = cuGraphReleaseUserObject;
    int passed = 1;
    passed &= check(create != NULL, "cuUserObjectCreate signature");
    passed &= check(retain != NULL, "cuUserObjectRetain signature");
    passed &= check(release != NULL, "cuUserObjectRelease signature");
    passed &= check(graph_retain != NULL, "cuGraphRetainUserObject signature");
    passed &= check(graph_release != NULL, "cuGraphReleaseUserObject signature");

    passed &= check_entry("cuUserObjectCreate", 11030,
                          (void *)cuUserObjectCreate);
    passed &= check_entry("cuUserObjectRetain", 11030,
                          (void *)cuUserObjectRetain);
    passed &= check_entry("cuUserObjectRelease", 11030,
                          (void *)cuUserObjectRelease);
    passed &= check_entry("cuGraphRetainUserObject", 11030,
                          (void *)cuGraphRetainUserObject);
    passed &= check_entry("cuGraphReleaseUserObject", 11030,
                          (void *)cuGraphReleaseUserObject);
    if (!passed)
        return 1;
    puts("PASS CUDA 11.3 user-object ABI and versioned proc-address resolution");
    return 0;
}
