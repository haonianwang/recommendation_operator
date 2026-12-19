#define HELIOS_FP64_HOST_ONLY 1
#include "helios/fp64.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using helios::SoftDouble;
static uint64_t checks = 0, failures = 0;
static uint64_t bits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
static double native(uint64_t u) {
    double x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}
static uint32_t bits32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
static bool nan64(uint64_t u) {
    return (u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000);
}
static bool nan32(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }
static void check(const char* op, uint64_t a, uint64_t b, uint64_t actual, uint64_t expected) {
    ++checks;
    // IEEE754 does not require matching platform-specific NaN payload selection.
    const bool good = nan64(expected)
        ? nan64(actual) && (actual & UINT64_C(0x0008000000000000))
        : actual == expected;
    if (!good) {
        if (++failures <= 12)
            std::printf("FAIL %s a=%016llx b=%016llx soft=%016llx native=%016llx\n", op,
                (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)actual, (unsigned long long)expected);
    }
}
static void check_bool(const char* op, uint64_t a, uint64_t b, bool actual, bool expected) {
    ++checks;
    if (actual != expected && ++failures <= 12)
        std::printf("FAIL %s a=%016llx b=%016llx soft=%d native=%d\n", op,
            (unsigned long long)a, (unsigned long long)b, actual, expected);
}
static void pair(uint64_t a, uint64_t b) {
    const SoftDouble sa = SoftDouble::from_bits(a), sb = SoftDouble::from_bits(b);
    volatile double da = native(a), db = native(b);
    check("add", a, b, (sa + sb).bits, bits(da + db));
    check("sub", a, b, (sa - sb).bits, bits(da - db));
    check("mul", a, b, (sa * sb).bits, bits(da * db));
    check("div", a, b, (sa / sb).bits, bits(da / db));
    check_bool("eq", a, b, sa == sb, da == db);
    check_bool("ne", a, b, sa != sb, da != db);
    check_bool("lt", a, b, sa < sb, da < db);
    check_bool("le", a, b, sa <= sb, da <= db);
    check_bool("gt", a, b, sa > sb, da > db);
    check_bool("ge", a, b, sa >= sb, da >= db);
    ++checks;
    if (helios::max(sa, sb).bits != (da < db ? b : a) && ++failures <= 12)
        std::printf("FAIL max\n");
    SoftDouble accum = sa;
    accum += sb;
    check("compound_add", a, b, accum.bits, bits(da + db));
}
static void unary(uint64_t a) {
    const SoftDouble sa = SoftDouble::from_bits(a);
    volatile double da = native(a);
    check("sqrt", a, 0, helios::sqrt(sa).bits, bits(std::sqrt(da)));
    check_bool("finite", a, 0, helios::isfinite(sa), std::isfinite(da));
    check_bool("nan", a, 0, helios::isnan(sa), std::isnan(da));
    ++checks;
    if (helios::abs(sa).bits != (a & UINT64_C(0x7fffffffffffffff))) ++failures;
    const uint32_t expected = bits32(static_cast<float>(da));
    const uint32_t actual = bits32(static_cast<float>(sa));
    ++checks;
    if (nan32(expected) ? !(nan32(actual) && (actual & 0x00400000u)) : actual != expected) {
        if (++failures <= 12) std::printf("FAIL f64_to_f32 a=%016llx soft=%08x native=%08x\n",
            (unsigned long long)a, actual, expected);
    }
    double storage;
    helios::store_value(&storage, sa);
    ++checks;
    if (bits(storage) != a || helios::load_value(&storage).bits != a
        || SoftDouble(helios::storage_value<double>(sa)).bits != a) ++failures;
}
int main() {
    static_assert(sizeof(SoftDouble) == sizeof(double), "FP64 bit storage must remain 64 bits");
    static_assert(std::is_trivially_copyable<SoftDouble>::value, "Shared/reduced values must be POD");
    const std::vector<uint64_t> positive = {
        0, 1, 2, 3, UINT64_C(0x0007ffffffffffff), UINT64_C(0x000fffffffffffff),
        UINT64_C(0x0010000000000000), UINT64_C(0x0010000000000001),
        UINT64_C(0x3c90000000000000), UINT64_C(0x3ca0000000000000),
        UINT64_C(0x3fd5555555555555), UINT64_C(0x3fe0000000000000),
        UINT64_C(0x3fefffffffffffff), UINT64_C(0x3ff0000000000000),
        UINT64_C(0x3ff0000000000001), UINT64_C(0x4000000000000000),
        UINT64_C(0x4008000000000000), UINT64_C(0x4340000000000000),
        UINT64_C(0x7fdfffffffffffff), UINT64_C(0x7fefffffffffffff),
        UINT64_C(0x7ff0000000000000), UINT64_C(0x7ff0000000000001),
        UINT64_C(0x7ff8000000000000), UINT64_C(0x7ff8123456789abc)
    };
    std::vector<uint64_t> edges;
    for (auto a : positive) { edges.push_back(a); edges.push_back(a | UINT64_C(0x8000000000000000)); }
    for (auto a : edges) { unary(a); for (auto b : edges) pair(a, b); }
    std::mt19937_64 generator(UINT64_C(0x48454c494f535f64));
    for (unsigned i = 0; i < 250000; ++i) {
        const uint64_t a = generator(), b = generator();
        pair(a, b);
        unary(a);
        const uint32_t u = static_cast<uint32_t>(generator());
        float f;
        std::memcpy(&f, &u, sizeof(f));
        volatile float vf = f;
        check("f32_to_f64", u, 0, SoftDouble(f).bits, bits(static_cast<double>(vf)));
        const uint64_t integer = generator();
        check("ui64_to_f64", integer, 0, SoftDouble(integer).bits, bits(static_cast<double>(integer)));
        int64_t signed_integer;
        std::memcpy(&signed_integer, &integer, sizeof(integer));
        check("i64_to_f64", integer, 0, SoftDouble(signed_integer).bits, bits(static_cast<double>(signed_integer)));
    }
    // Exact tie and precision witnesses that fail if FP64 is demoted to FP32.
    check("53bit_add", 0, 0, (SoftDouble(1.0) + SoftDouble(0x1p-52)).bits, bits(1.0 + 0x1p-52));
    check("tie_even", 0, 0, (SoftDouble(1.0) + SoftDouble(0x1p-53)).bits, bits(1.0));
    check("tie_odd", 0, 0, (SoftDouble(0x1.0000000000001p0) + SoftDouble(0x1p-53)).bits,
        bits(0x1.0000000000002p0));
    std::printf("IEEE754 binary64 checks=%llu failures=%llu\n",
        (unsigned long long)checks, (unsigned long long)failures);
    std::printf("Corpus: 48 signed edge values, 250000 deterministic random pairs, native FP64 oracle.\n");
    std::printf("Checks: +/-/*//sqrt, comparisons, finite/NaN/abs/max, compounds, FP32/FP64 and int64 conversions, bitcopy ABI.\n");
    std::printf("NaNs: quiet NaN classification checked; payload choice follows SoftFloat 8086-SSE policy.\n");
    return failures ? 1 : 0;
}
