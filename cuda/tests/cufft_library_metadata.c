#include <cufft.h>

#include <stdio.h>

static int check_property(libraryPropertyType property, int expected,
                          const char *name)
{
    int value = -1;
    cufftResult result = cufftGetProperty(property, &value);
    if (result != CUFFT_SUCCESS || value != expected) {
        fprintf(stderr, "%s returned result=%d value=%d, expected %d\n",
                name, (int)result, value, expected);
        return 0;
    }
    return 1;
}

int main(void)
{
    int version = -1;
    if (cufftGetVersion(&version) != CUFFT_SUCCESS || version != 11401 ||
        !check_property(MAJOR_VERSION, 11, "MAJOR_VERSION") ||
        !check_property(MINOR_VERSION, 4, "MINOR_VERSION") ||
        !check_property(PATCH_LEVEL, 1, "PATCH_LEVEL"))
        return 1;

    int untouched = 0x12345678;
    if (cufftGetProperty((libraryPropertyType)99, &untouched) !=
            CUFFT_INVALID_TYPE || untouched != 0x12345678 ||
        cufftGetProperty(MAJOR_VERSION, NULL) != CUFFT_INVALID_VALUE) {
        fputs("cuFFT metadata error results differ from the CUDA 12.9 ABI\n",
              stderr);
        return 1;
    }
    printf("PASS cuFFT 11.4.1 GetVersion/GetProperty and invalid argument ABI\n");
    return 0;
}
