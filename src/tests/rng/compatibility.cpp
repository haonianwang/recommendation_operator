#define HELIOS_CURAND_HOST_TEST
#include "helios/curand_compat.h"
#include <cstdint>
#include <cstddef>
#define HELIOS_RNG_COMPAT(name, Type) \
extern "C" size_t helios_compat_##name##_size() { return sizeof(Type); } \
extern "C" void helios_compat_##name##_init(uint64_t seed, uint64_t sequence, \
                                          uint64_t offset, void* state) { \
    curand_init(seed, sequence, offset, static_cast<Type*>(state)); \
} \
extern "C" uint32_t helios_compat_##name##_next(void* state) { \
    return curand(static_cast<Type*>(state)); \
} \
extern "C" float helios_compat_##name##_uniform(void* state) { \
    return curand_uniform(static_cast<Type*>(state)); \
} \
extern "C" float helios_compat_##name##_normal(void* state) { \
    return curand_normal(static_cast<Type*>(state)); \
}
HELIOS_RNG_COMPAT(xorwow, curandState)
HELIOS_RNG_COMPAT(philox, curandStatePhilox4_32_10_t)
#undef HELIOS_RNG_COMPAT
