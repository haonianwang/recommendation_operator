// Host oracle: execute the original NVIDIA cuRAND inline implementation.
// Build with the licensed CUDA include directory; no cuRAND implementation is
// copied into this file. Host normal math is not a CUDA-device normal oracle.
#include <curand_kernel.h>
#include <cstdint>
#include <cstddef>
#define HELIOS_RNG_ORACLE(name, Type) \
extern "C" size_t helios_reference_##name##_size() { return sizeof(Type); } \
extern "C" void helios_reference_##name##_init(uint64_t seed, uint64_t sequence, \
                                             uint64_t offset, void* state) { \
    curand_init(seed, sequence, offset, static_cast<Type*>(state)); \
} \
extern "C" uint32_t helios_reference_##name##_next(void* state) { \
    return curand(static_cast<Type*>(state)); \
} \
extern "C" float helios_reference_##name##_uniform(void* state) { \
    return curand_uniform(static_cast<Type*>(state)); \
} \
extern "C" float helios_reference_##name##_normal(void* state) { \
    return curand_normal(static_cast<Type*>(state)); \
}
HELIOS_RNG_ORACLE(xorwow, curandState)
HELIOS_RNG_ORACLE(philox, curandStatePhilox4_32_10_t)
#undef HELIOS_RNG_ORACLE
