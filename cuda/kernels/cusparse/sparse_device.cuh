#ifndef NVK_CUSPARSE_SPARSE_DEVICE_CUH
#define NVK_CUSPARSE_SPARSE_DEVICE_CUH

#include <stdint.h>

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE int64_t read_index(uint64_t address, uint64_t position, bool wide) {
    if (wide)
        return ((const int64_t *)address)[position];
    return ((const int32_t *)address)[position];
}

DEVICE void accumulate(float *address, float value) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(address), "f"(value) : "memory");
}

DEVICE void accumulate(double *address, double value) {
    asm volatile("red.global.add.f64 [%0], %1;" :: "l"(address), "d"(value) : "memory");
}

DEVICE float scalar(uint64_t address, float value) {
    if (address)
        asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
    return value;
}

DEVICE double scalar(uint64_t address, double value) {
    if (address)
        asm volatile("ld.global.f64 %0, [%1];" : "=d"(value) : "l"(address) : "memory");
    return value;
}

template <typename T>
DEVICE void add_term(T product, T &sum, T &compensation) {
    const T term = product - compensation;
    const T total = sum + term;
    compensation = __builtin_isfinite(total) ? (total - sum) - term : T(0);
    sum = total;
}

#endif
