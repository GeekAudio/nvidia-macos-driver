#include <cuda.h>
#include <cuda_runtime_api.h>

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static int
check_driver(CUresult result, CUresult expected, const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s: expected Driver status %d, got %d\n",
            operation, expected, result);
    return 0;
}

static int
check_runtime(cudaError_t result, cudaError_t expected, const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s: expected Runtime status %d, got %d\n",
            operation, expected, result);
    return 0;
}

static int
valid_canonical_bdf(const char *pci_bus_id)
{
    if (!pci_bus_id || strlen(pci_bus_id) != 12 ||
        pci_bus_id[4] != ':' || pci_bus_id[7] != ':' || pci_bus_id[10] != '.')
        return 0;
    for (size_t index = 0; index < 12; ++index) {
        if (index == 4 || index == 7 || index == 10)
            continue;
        if (!isxdigit((unsigned char)pci_bus_id[index]))
            return 0;
    }
    return 1;
}

int
main(void)
{
    int device_count = 0;
    CUdevice driver_device = -1;
    if (!check_driver(cuInit(0), CUDA_SUCCESS, "cuInit") ||
        !check_driver(cuDeviceGetCount(&device_count), CUDA_SUCCESS,
                      "cuDeviceGetCount") ||
        device_count != 1 ||
        !check_driver(cuDeviceGet(&driver_device, 0), CUDA_SUCCESS,
                      "cuDeviceGet")) {
        if (device_count != 1)
            fprintf(stderr, "expected one enumerated NVIDIA device, got %d\n",
                    device_count);
        return 1;
    }

    char driver_bus_id[13] = {0};
    CUresult driver_status = cuDeviceGetPCIBusId(
        driver_bus_id, (int)sizeof(driver_bus_id), driver_device);
    if (driver_status == CUDA_ERROR_NOT_SUPPORTED) {
        if (!check_runtime(cudaDeviceGetPCIBusId(driver_bus_id,
                                                 (int)sizeof(driver_bus_id), 0),
                           cudaErrorNotSupported,
                           "Runtime no-data mapping"))
            return 1;
        puts("PASS PCI query reports unsupported when the backend has no verified BDF");
        return 0;
    }
    if (!check_driver(driver_status, CUDA_SUCCESS, "cuDeviceGetPCIBusId") ||
        !valid_canonical_bdf(driver_bus_id)) {
        fprintf(stderr, "invalid canonical PCI bus ID: '%s'\n", driver_bus_id);
        return 1;
    }

    char runtime_bus_id[13] = {0};
    if (!check_runtime(cudaDeviceGetPCIBusId(runtime_bus_id,
                                              (int)sizeof(runtime_bus_id), 0),
                       cudaSuccess, "cudaDeviceGetPCIBusId") ||
        strcmp(driver_bus_id, runtime_bus_id) != 0) {
        fprintf(stderr, "Driver/Runtime BDF mismatch: '%s' vs '%s'\n",
                driver_bus_id, runtime_bus_id);
        return 1;
    }

    CUdevice driver_lookup = -1;
    int runtime_lookup = -1;
    if (!check_driver(cuDeviceGetByPCIBusId(&driver_lookup, driver_bus_id),
                      CUDA_SUCCESS, "cuDeviceGetByPCIBusId") ||
        driver_lookup != driver_device ||
        !check_runtime(cudaDeviceGetByPCIBusId(&runtime_lookup, runtime_bus_id),
                       cudaSuccess, "cudaDeviceGetByPCIBusId") ||
        runtime_lookup != driver_device) {
        fprintf(stderr, "PCI bus ID lookup returned Driver=%d Runtime=%d, expected %d\n",
                driver_lookup, runtime_lookup, driver_device);
        return 1;
    }

    /* CUDA also accepts these documented abbreviated forms. The queried
     * device has domain 0000 and function 0 on this machine, so omitting
     * either field must still identify the same physical device. */
    char without_function[11];
    memcpy(without_function, driver_bus_id, 10);
    without_function[10] = '\0';
    char without_domain[8];
    memcpy(without_domain, driver_bus_id + 5, 7);
    without_domain[7] = '\0';
    const char *abbreviated_ids[] = {without_function, without_domain};
    for (size_t index = 0;
         index < sizeof(abbreviated_ids) / sizeof(abbreviated_ids[0]);
         ++index) {
        driver_lookup = -1;
        runtime_lookup = -1;
        if (!check_driver(cuDeviceGetByPCIBusId(&driver_lookup,
                                                abbreviated_ids[index]),
                          CUDA_SUCCESS, "abbreviated Driver BDF") ||
            driver_lookup != driver_device ||
            !check_runtime(cudaDeviceGetByPCIBusId(&runtime_lookup,
                                                    abbreviated_ids[index]),
                           cudaSuccess, "abbreviated Runtime BDF") ||
            runtime_lookup != driver_device) {
            fprintf(stderr, "abbreviated BDF '%s' resolved Driver=%d Runtime=%d, expected %d\n",
                    abbreviated_ids[index], driver_lookup, runtime_lookup,
                    driver_device);
            return 1;
        }
    }

    char too_short[12];
    memset(too_short, 0xa5, sizeof(too_short));
    if (!check_driver(cuDeviceGetPCIBusId(too_short, (int)sizeof(too_short),
                                          driver_device),
                      CUDA_ERROR_INVALID_VALUE, "short Driver BDF buffer") ||
        !check_runtime(cudaDeviceGetPCIBusId(too_short,
                                             (int)sizeof(too_short), 0),
                       cudaErrorInvalidValue, "short Runtime BDF buffer"))
        return 1;
    for (size_t index = 0; index < sizeof(too_short); ++index) {
        if ((unsigned char)too_short[index] != 0xa5) {
            fprintf(stderr, "short BDF buffer was modified\n");
            return 1;
        }
    }

    char invalid_ordinal_buffer[sizeof(driver_bus_id)];
    memset(invalid_ordinal_buffer, 0xa5, sizeof(invalid_ordinal_buffer));
    if (!check_driver(cuDeviceGetPCIBusId(invalid_ordinal_buffer,
                                          (int)sizeof(invalid_ordinal_buffer),
                                          (CUdevice)device_count),
                      CUDA_ERROR_INVALID_DEVICE,
                      "invalid Driver device ordinal") ||
        !check_runtime(cudaDeviceGetPCIBusId(invalid_ordinal_buffer,
                                             (int)sizeof(invalid_ordinal_buffer),
                                             device_count),
                       cudaErrorInvalidDevice,
                       "invalid Runtime device ordinal"))
        return 1;
    for (size_t index = 0; index < sizeof(invalid_ordinal_buffer); ++index) {
        if ((unsigned char)invalid_ordinal_buffer[index] != 0xa5) {
            fprintf(stderr, "invalid ordinal modified BDF buffer\n");
            return 1;
        }
    }

    CUdevice invalid_driver_lookup = -1;
    int invalid_runtime_lookup = -1;
    if (!check_driver(cuDeviceGetByPCIBusId(&invalid_driver_lookup, "invalid"),
                      CUDA_ERROR_INVALID_VALUE, "malformed Driver BDF") ||
        !check_runtime(cudaDeviceGetByPCIBusId(&invalid_runtime_lookup, "invalid"),
                       cudaErrorInvalidValue, "malformed Runtime BDF") ||
        invalid_driver_lookup != -1 || invalid_runtime_lookup != -1)
        return 1;

    char missing_bus_id[sizeof(driver_bus_id)];
    memcpy(missing_bus_id, driver_bus_id, sizeof(missing_bus_id));
    missing_bus_id[0] = missing_bus_id[0] == 'f' || missing_bus_id[0] == 'F'
                            ? 'e' : 'f';
    invalid_driver_lookup = -1;
    invalid_runtime_lookup = -1;
    if (!check_driver(cuDeviceGetByPCIBusId(&invalid_driver_lookup,
                                            missing_bus_id),
                      CUDA_ERROR_INVALID_DEVICE, "unmatched Driver BDF") ||
        !check_runtime(cudaDeviceGetByPCIBusId(&invalid_runtime_lookup,
                                               missing_bus_id),
                       cudaErrorInvalidDevice, "unmatched Runtime BDF") ||
        invalid_driver_lookup != -1 || invalid_runtime_lookup != -1)
        return 1;

    printf("PASS Driver/Runtime PCI BDF round-trip: %s\n", driver_bus_id);
    return 0;
}
