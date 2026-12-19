#pragma once

// Storage remains the original double ABI. Computation uses IEEE754 binary64
// bits and integer-only Berkeley SoftFloat; DAV_3510 has no native FP64 ALU.
// Define HELIOS_FP64_HOST_ONLY for portable arithmetic validation with g++.
#if defined(HELIOS_FP64_HOST_ONLY)
#include <cstdint>
#include <type_traits>
#include <cmath>
#define HELIOS_FP64_HD
#else
#include "helios/compat.h"
#define HELIOS_FP64_HD __host__ __aicore__
#endif
#include "../../third_party/softfloat/softfloat_inline.h"

namespace helios {

struct SoftDouble {
    uint64_t bits;

    HELIOS_FP64_HD SoftDouble() : bits(0) {}
    HELIOS_FP64_HD SoftDouble(float value) {
        union { float f; uint32_t u; } v;
        v.f = value;
        bits = softfloat_detail::f32_to_f64({v.u}).v;
    }
    // This constructor copies bits; it never evaluates double arithmetic.
    HELIOS_FP64_HD SoftDouble(double value) {
        union { double f; uint64_t u; } v;
        v.f = value;
        bits = v.u;
    }
    template <class I, typename std::enable_if<
        std::is_integral<I>::value && std::is_signed<I>::value, int>::type = 0>
    HELIOS_FP64_HD SoftDouble(I value)
        : bits(softfloat_detail::i64_to_f64(static_cast<int64_t>(value)).v) {}
    template <class I, typename std::enable_if<
        std::is_integral<I>::value && !std::is_signed<I>::value, int>::type = 0>
    HELIOS_FP64_HD SoftDouble(I value)
        : bits(softfloat_detail::ui64_to_f64(static_cast<uint64_t>(value)).v) {}

    HELIOS_FP64_HD static SoftDouble from_bits(uint64_t value) {
        SoftDouble result;
        result.bits = value;
        return result;
    }
    HELIOS_FP64_HD double to_double() const {
        union { double f; uint64_t u; } v;
        v.u = bits;
        return v.f;
    }
    HELIOS_FP64_HD explicit operator float() const {
        union { float f; uint32_t u; } v;
        v.u = softfloat_detail::f64_to_f32({bits}).v;
        return v.f;
    }
    HELIOS_FP64_HD SoftDouble& operator+=(SoftDouble b) {
        bits = softfloat_detail::f64_add({bits}, {b.bits}).v;
        return *this;
    }
    HELIOS_FP64_HD SoftDouble& operator-=(SoftDouble b) {
        bits = softfloat_detail::f64_sub({bits}, {b.bits}).v;
        return *this;
    }
    HELIOS_FP64_HD SoftDouble& operator*=(SoftDouble b) {
        bits = softfloat_detail::f64_mul({bits}, {b.bits}).v;
        return *this;
    }
    HELIOS_FP64_HD SoftDouble& operator/=(SoftDouble b) {
        bits = softfloat_detail::f64_div({bits}, {b.bits}).v;
        return *this;
    }
    HELIOS_FP64_HD SoftDouble operator-() const {
        return from_bits(bits ^ UINT64_C(0x8000000000000000));
    }
    HELIOS_FP64_HD SoftDouble operator+() const { return *this; }
};

HELIOS_FP64_HD inline SoftDouble operator+(SoftDouble a, SoftDouble b) {
    return SoftDouble::from_bits(softfloat_detail::f64_add({a.bits}, {b.bits}).v);
}
HELIOS_FP64_HD inline SoftDouble operator-(SoftDouble a, SoftDouble b) {
    return SoftDouble::from_bits(softfloat_detail::f64_sub({a.bits}, {b.bits}).v);
}
HELIOS_FP64_HD inline SoftDouble operator*(SoftDouble a, SoftDouble b) {
    return SoftDouble::from_bits(softfloat_detail::f64_mul({a.bits}, {b.bits}).v);
}
HELIOS_FP64_HD inline SoftDouble operator/(SoftDouble a, SoftDouble b) {
    return SoftDouble::from_bits(softfloat_detail::f64_div({a.bits}, {b.bits}).v);
}
HELIOS_FP64_HD inline bool isnan(SoftDouble a) {
    return (a.bits & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000);
}
HELIOS_FP64_HD inline bool isfinite(SoftDouble a) {
    return (a.bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}
HELIOS_FP64_HD inline bool operator==(SoftDouble a, SoftDouble b) {
    if (isnan(a) || isnan(b)) return false;
    return a.bits == b.bits || ((a.bits | b.bits) << 1) == 0;
}
HELIOS_FP64_HD inline bool operator!=(SoftDouble a, SoftDouble b) {
    return !(a == b);
}
HELIOS_FP64_HD inline bool operator<(SoftDouble a, SoftDouble b) {
    if (isnan(a) || isnan(b) || a == b) return false;
    const bool negative_a = (a.bits >> 63) != 0;
    const bool negative_b = (b.bits >> 63) != 0;
    if (negative_a != negative_b) return negative_a;
    return negative_a ? a.bits > b.bits : a.bits < b.bits;
}
HELIOS_FP64_HD inline bool operator>(SoftDouble a, SoftDouble b) { return b < a; }
HELIOS_FP64_HD inline bool operator<=(SoftDouble a, SoftDouble b) {
    return a < b || a == b;
}
HELIOS_FP64_HD inline bool operator>=(SoftDouble a, SoftDouble b) {
    return b < a || a == b;
}
HELIOS_FP64_HD inline SoftDouble sqrt(SoftDouble a) {
    return SoftDouble::from_bits(softfloat_detail::f64_sqrt({a.bits}).v);
}
HELIOS_FP64_HD inline SoftDouble abs(SoftDouble a) {
    return SoftDouble::from_bits(a.bits & UINT64_C(0x7fffffffffffffff));
}
// std::max/std::min comparison semantics, including their NaN behavior.
HELIOS_FP64_HD inline SoftDouble max(SoftDouble a, SoftDouble b) {
    return a < b ? b : a;
}
HELIOS_FP64_HD inline SoftDouble min(SoftDouble a, SoftDouble b) {
    return b < a ? b : a;
}

HELIOS_FP64_HD inline float sqrt(float a) { return std::sqrt(a); }
HELIOS_FP64_HD inline bool isfinite(float a) {
    union { float f; uint32_t u; } v;
    v.f = a;
    return (v.u & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}
HELIOS_FP64_HD inline bool isnan(float a) {
    union { float f; uint32_t u; } v;
    v.f = a;
    return (v.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000);
}
HELIOS_FP64_HD inline float abs(float a) {
    union { float f; uint32_t u; } v;
    v.f = a;
    v.u &= UINT32_C(0x7fffffff);
    return v.f;
}
HELIOS_FP64_HD inline float max(float a, float b) { return a < b ? b : a; }
HELIOS_FP64_HD inline float min(float a, float b) { return b < a ? b : a; }

template <class T> struct ComputeType { using type = float; };
template <> struct ComputeType<double> { using type = SoftDouble; };
template <> struct ComputeType<SoftDouble> { using type = SoftDouble; };

template <class T>
HELIOS_FP64_HD inline typename ComputeType<T>::type to_compute(T value) {
    return static_cast<typename ComputeType<T>::type>(value);
}
template <class T, class C>
HELIOS_FP64_HD inline T storage_value(C value) {
    if constexpr (std::is_same<T, double>::value) {
        return SoftDouble(value).to_double();
    } else if constexpr (std::is_same<C, SoftDouble>::value) {
        return static_cast<T>(static_cast<float>(value));
    } else {
        return static_cast<T>(value);
    }
}
template <class T>
HELIOS_FP64_HD inline typename ComputeType<T>::type load_value(const T* address) {
    if constexpr (std::is_same<T, double>::value) {
        uint64_t bits;
        __builtin_memcpy(&bits, address, sizeof(bits));
        return SoftDouble::from_bits(bits);
    } else {
        return to_compute(*address);
    }
}
template <class T, class C>
HELIOS_FP64_HD inline void store_value(T* address, C value) {
    if constexpr (std::is_same<T, double>::value) {
        const uint64_t bits = SoftDouble(value).bits;
        __builtin_memcpy(address, &bits, sizeof(bits));
    } else {
        *address = storage_value<T>(value);
    }
}

#if !defined(HELIOS_FP64_HOST_ONLY)
__aicore__ inline SoftDouble shfl_down(SoftDouble value, int delta, int width = 32) {
    const uint32_t low = asc_shfl_down(static_cast<uint32_t>(value.bits), delta, width);
    const uint32_t high = asc_shfl_down(static_cast<uint32_t>(value.bits >> 32), delta, width);
    return SoftDouble::from_bits((static_cast<uint64_t>(high) << 32) | low);
}
__aicore__ inline float shfl_down(float value, int delta, int width = 32) {
    return asc_shfl_down(value, delta, width);
}
// Compare integer representations so NaNs do not make the CAS loop spin.
__aicore__ inline SoftDouble atomic_add(double* address, SoftDouble value) {
    auto* bits_address = reinterpret_cast<uint64_t*>(address);
    uint64_t old = asc_atomic_cas(bits_address, uint64_t(0), uint64_t(0));
    uint64_t assumed;
    do {
        assumed = old;
        const auto next = SoftDouble::from_bits(assumed) + value;
        old = asc_atomic_cas(bits_address, assumed, next.bits);
    } while (old != assumed);
    return SoftDouble::from_bits(old);
}
#endif

} // namespace helios

#undef HELIOS_FP64_HD
