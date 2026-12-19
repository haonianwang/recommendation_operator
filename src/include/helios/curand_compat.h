#pragma once

// CUDA cuRAND device API compatibility for Helios' Ascend SIMT kernels.
// The state ABI, seed constants and stream spacing follow NVIDIA cuRAND.
// XORWOW jump polynomials are independently derived from Marsaglia's linear
// recurrence, rather than copied from NVIDIA's precomputed matrix tables.
// Reference: NVIDIA curand_kernel.h SHA256
// 4a37c07a1d77c9b5c8c627a4720733cee6b4da4200a844e8a49291858bc26adf.
// The Philox round follows the published Random123 Philox4x32 algorithm.
//
// Copyright 2010-2011, D. E. Shaw Research. All rights reserved.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions, and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions, and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of D. E. Shaw Research nor the names of its contributors
//   may be used to endorse or promote products derived from this software
//   without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include <cstdint>
#include <cstddef>
#ifdef HELIOS_CURAND_HOST_TEST
#include <cmath>
struct alignas(8) uint2 { unsigned int x, y; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
#define HELIOS_CURAND_FN inline
#else
#include "helios/compat.h"
#define HELIOS_CURAND_FN __host__ __aicore__ inline
#endif

struct curandStateXORWOW {
    unsigned int d, v[5];
    int boxmuller_flag;
    int boxmuller_flag_double;
    float boxmuller_extra;
    double boxmuller_extra_double;
};
using curandStateXORWOW_t = curandStateXORWOW;
using curandState = curandStateXORWOW;
using curandState_t = curandStateXORWOW;

struct curandStatePhilox4_32_10 {
    uint4 ctr;
    uint4 output;
    uint2 key;
    unsigned int STATE;
    int boxmuller_flag;
    int boxmuller_flag_double;
    float boxmuller_extra;
    double boxmuller_extra_double;
};
using curandStatePhilox4_32_10_t = curandStatePhilox4_32_10;

static_assert(sizeof(curandState) == 48 && alignof(curandState) == 8,
              "cuRAND XORWOW state ABI");
static_assert(offsetof(curandState, boxmuller_extra_double) == 40,
              "cuRAND XORWOW double cache offset");
static_assert(sizeof(curandStatePhilox4_32_10_t) == 64 &&
              alignof(curandStatePhilox4_32_10_t) == 16,
              "cuRAND Philox state ABI");
static_assert(offsetof(curandStatePhilox4_32_10_t, STATE) == 40 &&
              offsetof(curandStatePhilox4_32_10_t, boxmuller_extra_double) == 56,
              "cuRAND Philox counter/cache offsets");

namespace helios_curand_detail {
HELIOS_CURAND_FN void xorwow_step(unsigned int* v) {
    // Keep state fields in memory across SIMT integer/uniform/normal phases.
    // Volatile suppresses scalarization; the state ABI and recurrence remain
    // unchanged. The exact backend cause of the native failure is unconfirmed.
    volatile unsigned int* visible = v;
    const unsigned int a = visible[0], b = visible[1], c = visible[2];
    const unsigned int d = visible[3], e = visible[4];
    const unsigned int t = a ^ (a >> 2);
    visible[0] = b; visible[1] = c; visible[2] = d; visible[3] = e;
    visible[4] = e ^ (e << 4) ^ t ^ (t << 1);
}

// Returns x^(2^power) modulo the degree-160 XORWOW characteristic polynomial
// x^160 + 0xf0e0f3c0035000621210861003000060001. Each coefficient bit
// selects one application of the linear recurrence. Switch constants remain
// local to the SIMT lane, so no host pointer or device-side table is required.
HELIOS_CURAND_FN void jump_polynomial(unsigned int power, unsigned int* p) {
    switch (power) {
    case 0: p[0] = 0x00000002u; p[1] = 0x00000000u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 1: p[0] = 0x00000004u; p[1] = 0x00000000u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 2: p[0] = 0x00000010u; p[1] = 0x00000000u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 3: p[0] = 0x00000100u; p[1] = 0x00000000u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 4: p[0] = 0x00010000u; p[1] = 0x00000000u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 5: p[0] = 0x00000000u; p[1] = 0x00000001u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 6: p[0] = 0x00000000u; p[1] = 0x00000000u; p[2] = 0x00000001u; p[3] = 0x00000000u; p[4] = 0x00000000u; return;
    case 7: p[0] = 0x00000000u; p[1] = 0x00000000u; p[2] = 0x00000000u; p[3] = 0x00000000u; p[4] = 0x00000001u; return;
    case 8: p[0] = 0xbebd3534u; p[1] = 0x7064f5bcu; p[2] = 0x20be29ebu; p[3] = 0x536d5b32u; p[4] = 0x063a0069u; return;
    case 9: p[0] = 0x9df022beu; p[1] = 0x4c2ee09fu; p[2] = 0x0939c7c8u; p[3] = 0xe711c2f8u; p[4] = 0xc6f135aeu; return;
    case 10: p[0] = 0xed64ec08u; p[1] = 0xafc48684u; p[2] = 0xd81c59eeu; p[3] = 0x1640314fu; p[4] = 0x2bf0ccefu; return;
    case 11: p[0] = 0x16ade0a0u; p[1] = 0x3ff6a2d3u; p[2] = 0x4746bd83u; p[3] = 0x2e65a497u; p[4] = 0x263e40a4u; return;
    case 12: p[0] = 0x9d10e028u; p[1] = 0xee56d79cu; p[2] = 0xfb1b3286u; p[3] = 0x0f747418u; p[4] = 0x26f9476du; return;
    case 13: p[0] = 0x284e9f80u; p[1] = 0x95328d41u; p[2] = 0x97ec0360u; p[3] = 0x1e655d95u; p[4] = 0x60a9306fu; return;
    case 14: p[0] = 0x3f490634u; p[1] = 0x9ae593fcu; p[2] = 0x1a95bb6bu; p[3] = 0xda10a3fcu; p[4] = 0xa3abaf54u; return;
    case 15: p[0] = 0xa80ecea0u; p[1] = 0x392ca981u; p[2] = 0x191e801eu; p[3] = 0xceb66042u; p[4] = 0x2f4edc3fu; return;
    case 16: p[0] = 0xfb9680e9u; p[1] = 0xbdaba0b2u; p[2] = 0x3986540fu; p[3] = 0x23fe6cccu; p[4] = 0x0994e82fu; return;
    case 17: p[0] = 0x4d53badbu; p[1] = 0x3e30e97du; p[2] = 0x19abbaf6u; p[3] = 0x5cd52f87u; p[4] = 0x98663641u; return;
    case 18: p[0] = 0x32da6db4u; p[1] = 0x80135829u; p[2] = 0x3abd4734u; p[3] = 0x2060c3f9u; p[4] = 0x38b2dd97u; return;
    case 19: p[0] = 0xbd3a57bdu; p[1] = 0x066101a8u; p[2] = 0x0b4f188eu; p[3] = 0x16890623u; p[4] = 0x8bf58771u; return;
    case 20: p[0] = 0x0c5b636fu; p[1] = 0x4407a814u; p[2] = 0x60204515u; p[3] = 0x5bd4dbd2u; p[4] = 0x2509eeb5u; return;
    case 21: p[0] = 0xa87f2bfeu; p[1] = 0x0143dfcbu; p[2] = 0x4b5142bau; p[3] = 0xfd21a24bu; p[4] = 0x3dac4527u; return;
    case 22: p[0] = 0x21e9179du; p[1] = 0x2b57aa94u; p[2] = 0x5f06e1fcu; p[3] = 0x6735dc98u; p[4] = 0x9aa0181fu; return;
    case 23: p[0] = 0x4a85a684u; p[1] = 0x2ff777f0u; p[2] = 0x8e58b0edu; p[3] = 0xd4e84a39u; p[4] = 0x6d37f6a0u; return;
    case 24: p[0] = 0x793adf2bu; p[1] = 0x3d3e75c8u; p[2] = 0x0b091758u; p[3] = 0x9deb3f50u; p[4] = 0xbcd116ecu; return;
    case 25: p[0] = 0x89c7a15du; p[1] = 0x43629d41u; p[2] = 0x8a870ba5u; p[3] = 0xa7916f56u; p[4] = 0x9db15489u; return;
    case 26: p[0] = 0xfa8fc346u; p[1] = 0x694921b1u; p[2] = 0xf2bd4c48u; p[3] = 0x8b05ae1bu; p[4] = 0x2de7aee2u; return;
    case 27: p[0] = 0xbc1bc6b9u; p[1] = 0xd73ea395u; p[2] = 0xfbdd753du; p[3] = 0xe45dbacdu; p[4] = 0x7b16eae0u; return;
    case 28: p[0] = 0xf144e1f3u; p[1] = 0xb9b4b3c4u; p[2] = 0x8222f622u; p[3] = 0x9072105au; p[4] = 0x66083550u; return;
    case 29: p[0] = 0xd88a6c5eu; p[1] = 0x9ac20a72u; p[2] = 0x209ef9a8u; p[3] = 0xe8e4fd8au; p[4] = 0x1ec855a5u; return;
    case 30: p[0] = 0xbd734cf1u; p[1] = 0x9254a905u; p[2] = 0xfb38236du; p[3] = 0x11e62fd3u; p[4] = 0xf9e7d21eu; return;
    case 31: p[0] = 0x8d333839u; p[1] = 0x69fed6dfu; p[2] = 0x79338fdeu; p[3] = 0xa38a8714u; p[4] = 0x0e538bcau; return;
    case 32: p[0] = 0x943999e4u; p[1] = 0xc05db913u; p[2] = 0x4e4010f3u; p[3] = 0x9b865d3du; p[4] = 0x0fd64174u; return;
    case 33: p[0] = 0x13da6451u; p[1] = 0x4f1636fau; p[2] = 0x6e523e62u; p[3] = 0xac374f44u; p[4] = 0x69a2e37fu; return;
    case 34: p[0] = 0x19eb1bbbu; p[1] = 0xbaea3750u; p[2] = 0x0fa8f206u; p[3] = 0xd49dd019u; p[4] = 0x9b3bccafu; return;
    case 35: p[0] = 0x013e4fc6u; p[1] = 0x8fb0b988u; p[2] = 0xbad0233bu; p[3] = 0x63941ad7u; p[4] = 0xf5f02d75u; return;
    case 36: p[0] = 0xc97b5642u; p[1] = 0x2ebac13du; p[2] = 0xbfe04058u; p[3] = 0x2c6a7132u; p[4] = 0x576780a5u; return;
    case 37: p[0] = 0x4add1023u; p[1] = 0x5f64e54eu; p[2] = 0xb0c250a8u; p[3] = 0xcf4bd212u; p[4] = 0x9a873149u; return;
    case 38: p[0] = 0x0ac5eea9u; p[1] = 0xa37bfcd3u; p[2] = 0x790ec91du; p[3] = 0xba339dbcu; p[4] = 0xc83db5cdu; return;
    case 39: p[0] = 0x67dd06cbu; p[1] = 0xcbfe08ecu; p[2] = 0xf64e2fa5u; p[3] = 0x75fe23cfu; p[4] = 0x0fc09983u; return;
    case 40: p[0] = 0xa33b53ffu; p[1] = 0x1ce9360du; p[2] = 0x4727f89bu; p[3] = 0x05eacbcdu; p[4] = 0x01632278u; return;
    case 41: p[0] = 0x9aee97cbu; p[1] = 0x0de7db52u; p[2] = 0x74719fdau; p[3] = 0x51b8e04bu; p[4] = 0x959e9904u; return;
    case 42: p[0] = 0x22b4f98cu; p[1] = 0xd23a7f5au; p[2] = 0x8d420eddu; p[3] = 0xeadda806u; p[4] = 0xcfd2a002u; return;
    case 43: p[0] = 0x817ef0ebu; p[1] = 0xd19e838eu; p[2] = 0xb26e9dc8u; p[3] = 0xf5ba04fbu; p[4] = 0x8adf73e9u; return;
    case 44: p[0] = 0xf66ad52bu; p[1] = 0x3ab8e3d7u; p[2] = 0x1e8352a4u; p[3] = 0xe44a8605u; p[4] = 0x6c106869u; return;
    case 45: p[0] = 0x480973c1u; p[1] = 0xb4f4959eu; p[2] = 0x173d230au; p[3] = 0x6f15e08eu; p[4] = 0xf07c940eu; return;
    case 46: p[0] = 0x79a31c08u; p[1] = 0xc28d5d18u; p[2] = 0x91649708u; p[3] = 0x8b1bb8f8u; p[4] = 0xf9158a86u; return;
    case 47: p[0] = 0x8e346bedu; p[1] = 0x85425fb6u; p[2] = 0xbcd60f3au; p[3] = 0x4d16f104u; p[4] = 0xff233c77u; return;
    case 48: p[0] = 0x670f870eu; p[1] = 0xa7bb9766u; p[2] = 0xef013c78u; p[3] = 0xeb4a1373u; p[4] = 0x256f3323u; return;
    case 49: p[0] = 0x9d89e990u; p[1] = 0x682dbe05u; p[2] = 0xc85ca267u; p[3] = 0x2cbf3ed6u; p[4] = 0xfd2d1a54u; return;
    case 50: p[0] = 0xf333af18u; p[1] = 0x3b4e266bu; p[2] = 0xa872663eu; p[3] = 0x3888cd82u; p[4] = 0x4daf13ecu; return;
    case 51: p[0] = 0x304ad7f4u; p[1] = 0x3728f391u; p[2] = 0xbf3ca967u; p[3] = 0xc7b1330du; p[4] = 0x264c2cbdu; return;
    case 52: p[0] = 0x75689dc9u; p[1] = 0x036bf3a9u; p[2] = 0x64ce979cu; p[3] = 0x3bdff14fu; p[4] = 0x51e43048u; return;
    case 53: p[0] = 0x42defd6du; p[1] = 0xde992014u; p[2] = 0x478a54ffu; p[3] = 0x7802d9cbu; p[4] = 0xb6d27a79u; return;
    case 54: p[0] = 0xef06fe75u; p[1] = 0xefd6d1d8u; p[2] = 0x09319075u; p[3] = 0x69d568f5u; p[4] = 0x5b2bd898u; return;
    case 55: p[0] = 0x51c810c4u; p[1] = 0xfacd06d9u; p[2] = 0xe3a66475u; p[3] = 0x81ae21e0u; p[4] = 0x6418d45cu; return;
    case 56: p[0] = 0xf05ae255u; p[1] = 0xc4df4ca0u; p[2] = 0xf032420cu; p[3] = 0xf44ae9f0u; p[4] = 0xe0298de2u; return;
    case 57: p[0] = 0xf9b9947bu; p[1] = 0x7326e30au; p[2] = 0x3366c775u; p[3] = 0x91d00e4cu; p[4] = 0x86c178ccu; return;
    case 58: p[0] = 0x02308bc9u; p[1] = 0xdbe74deeu; p[2] = 0xf4c5fe7du; p[3] = 0xaac571a1u; p[4] = 0xaa1f5f8bu; return;
    case 59: p[0] = 0x32d9c79bu; p[1] = 0x0d1bae44u; p[2] = 0x2bb4e02cu; p[3] = 0xc92178dfu; p[4] = 0x6632236du; return;
    case 60: p[0] = 0x6e8043cau; p[1] = 0x0ed24ff6u; p[2] = 0x1e668b6au; p[3] = 0x538fc45fu; p[4] = 0x4bfb509du; return;
    case 61: p[0] = 0x9319804du; p[1] = 0x48c2c289u; p[2] = 0xe00641cbu; p[3] = 0x49929826u; p[4] = 0x35e4c368u; return;
    case 62: p[0] = 0x9f564f7bu; p[1] = 0x543973e4u; p[2] = 0x9b33ee2cu; p[3] = 0x149df73au; p[4] = 0x58f31585u; return;
    case 63: p[0] = 0xbfe990f7u; p[1] = 0xb6e2abc8u; p[2] = 0x011498fau; p[3] = 0x240651edu; p[4] = 0x88cb16b1u; return;
    case 67: p[0] = 0x26294934u; p[1] = 0x77bbc248u; p[2] = 0x1a87dad0u; p[3] = 0x930052d4u; p[4] = 0x947e6dd2u; return;
    case 68: p[0] = 0x5f39c379u; p[1] = 0x95e20ba6u; p[2] = 0x20e9ff72u; p[3] = 0x1244ce5eu; p[4] = 0xe8fd228fu; return;
    case 69: p[0] = 0xa7474d19u; p[1] = 0x37c549e0u; p[2] = 0x140877d2u; p[3] = 0x24c43924u; p[4] = 0xcd52ebecu; return;
    case 70: p[0] = 0xe0360ec5u; p[1] = 0xb1c96c24u; p[2] = 0xdbb91766u; p[3] = 0x666ff5dcu; p[4] = 0xf19a7e52u; return;
    case 71: p[0] = 0xfcc8f692u; p[1] = 0x35aa698au; p[2] = 0x04ebbf85u; p[3] = 0x448304b0u; p[4] = 0x082f3fd5u; return;
    case 72: p[0] = 0x48c289bdu; p[1] = 0xe851cf98u; p[2] = 0x845ad581u; p[3] = 0xfd70752au; p[4] = 0x2c3e63f6u; return;
    case 73: p[0] = 0xe502f5b3u; p[1] = 0x77859d31u; p[2] = 0x97e1cbb3u; p[3] = 0xea09047au; p[4] = 0x61d5f37eu; return;
    case 74: p[0] = 0xb89326d0u; p[1] = 0x5a8655a9u; p[2] = 0xfb6e98f5u; p[3] = 0x02102162u; p[4] = 0x7e6fcf6fu; return;
    case 75: p[0] = 0xb3a15db4u; p[1] = 0xc6df3330u; p[2] = 0x1a8be751u; p[3] = 0xf1e4b221u; p[4] = 0x6bb61c05u; return;
    case 76: p[0] = 0x133de1d0u; p[1] = 0x361e4422u; p[2] = 0xc6131fcfu; p[3] = 0xd9719f45u; p[4] = 0x9658a164u; return;
    case 77: p[0] = 0x19e2bee8u; p[1] = 0xf8974218u; p[2] = 0x4e65536au; p[3] = 0xa2570336u; p[4] = 0xe9b88082u; return;
    case 78: p[0] = 0x7863644bu; p[1] = 0x2a21ce84u; p[2] = 0x112e86f1u; p[3] = 0xed01ce0eu; p[4] = 0xba143e84u; return;
    case 79: p[0] = 0x0e2cae2eu; p[1] = 0xd1011279u; p[2] = 0x58923768u; p[3] = 0x2bf650bau; p[4] = 0xc985bcdau; return;
    case 80: p[0] = 0x213a286au; p[1] = 0x6596b510u; p[2] = 0x6fc10eaeu; p[3] = 0x38a13547u; p[4] = 0x11c7749eu; return;
    case 81: p[0] = 0x146281e7u; p[1] = 0xa45b4452u; p[2] = 0xafa8c695u; p[3] = 0x74a0ac94u; p[4] = 0x4b250e0au; return;
    case 82: p[0] = 0x2306bc52u; p[1] = 0x790f3b4cu; p[2] = 0x2fe473b9u; p[3] = 0xbc81d7c0u; p[4] = 0x093efe98u; return;
    case 83: p[0] = 0x89658c8bu; p[1] = 0xf3914315u; p[2] = 0xa73fe84bu; p[3] = 0x3c5fadb6u; p[4] = 0xadba8dd6u; return;
    case 84: p[0] = 0x09e49814u; p[1] = 0x09caf5edu; p[2] = 0x6b2460d9u; p[3] = 0x1b9981c1u; p[4] = 0x2d1fefc3u; return;
    case 85: p[0] = 0x82161afcu; p[1] = 0x9bb13c55u; p[2] = 0xfd20d7fbu; p[3] = 0x306d90b9u; p[4] = 0x92bf386fu; return;
    case 86: p[0] = 0x96d32350u; p[1] = 0x0e081864u; p[2] = 0x69faa798u; p[3] = 0xe7faecf5u; p[4] = 0xf1f951beu; return;
    case 87: p[0] = 0x3e9058c1u; p[1] = 0x71da9705u; p[2] = 0xe2cb1f2bu; p[3] = 0x73456536u; p[4] = 0xbd6501b6u; return;
    case 88: p[0] = 0x990ffc6eu; p[1] = 0xbfdd1b5du; p[2] = 0xc83e520bu; p[3] = 0xe972936au; p[4] = 0xac79abb9u; return;
    case 89: p[0] = 0xb1321eb5u; p[1] = 0xb06d01a2u; p[2] = 0x51532012u; p[3] = 0x8fb59962u; p[4] = 0x141d3b0bu; return;
    case 90: p[0] = 0x3257dfe1u; p[1] = 0xd8a3d601u; p[2] = 0x3a58c735u; p[3] = 0x845f36e4u; p[4] = 0x0112c611u; return;
    case 91: p[0] = 0xa0ffe9a4u; p[1] = 0xf57be00eu; p[2] = 0xe706880cu; p[3] = 0x191211efu; p[4] = 0xee5664fbu; return;
    case 92: p[0] = 0x9a3385b8u; p[1] = 0xc540c30au; p[2] = 0xb241d1e0u; p[3] = 0x00626569u; p[4] = 0x6b355fe9u; return;
    case 93: p[0] = 0xe129d45du; p[1] = 0xac3e698bu; p[2] = 0xd61f79fdu; p[3] = 0x7a72a28bu; p[4] = 0x7f4942beu; return;
    case 94: p[0] = 0x612501bbu; p[1] = 0xae7b767du; p[2] = 0xaa66c165u; p[3] = 0x09bfaf8eu; p[4] = 0x3e55c16du; return;
    case 95: p[0] = 0x874e26a7u; p[1] = 0x33bc5a47u; p[2] = 0xad95cba5u; p[3] = 0x67651c39u; p[4] = 0xf1f07dcau; return;
    case 96: p[0] = 0xb5ed0732u; p[1] = 0x30e7a573u; p[2] = 0x5c056714u; p[3] = 0x2304f8fau; p[4] = 0xebc584e1u; return;
    case 97: p[0] = 0x4b324c2eu; p[1] = 0x2bdcc5a0u; p[2] = 0x53eb4240u; p[3] = 0xcac4fbc1u; p[4] = 0x13e529e7u; return;
    case 98: p[0] = 0xe1683e38u; p[1] = 0xa2339994u; p[2] = 0x7308a647u; p[3] = 0xc7c3f0b1u; p[4] = 0x4a3dcd33u; return;
    case 99: p[0] = 0x5fe4b704u; p[1] = 0xd77445c3u; p[2] = 0xb80eeb3cu; p[3] = 0x6720fc6du; p[4] = 0x7da33f71u; return;
    case 100: p[0] = 0xea0715d2u; p[1] = 0x435bf5e0u; p[2] = 0x8b125b82u; p[3] = 0x2bf15174u; p[4] = 0x451636c0u; return;
    case 101: p[0] = 0x27786b0du; p[1] = 0x55a8b8bbu; p[2] = 0xad73d087u; p[3] = 0x548172a6u; p[4] = 0xb8dcb607u; return;
    case 102: p[0] = 0xedbc74acu; p[1] = 0x9333668eu; p[2] = 0x5330ec7eu; p[3] = 0x139bc173u; p[4] = 0x8df22694u; return;
    case 103: p[0] = 0x1e9372ddu; p[1] = 0xe081adccu; p[2] = 0xf9650df2u; p[3] = 0x0ad599e4u; p[4] = 0x21aeba83u; return;
    case 104: p[0] = 0x81e94b95u; p[1] = 0x02bd032fu; p[2] = 0x4241ada2u; p[3] = 0x7cf446d1u; p[4] = 0x585759bbu; return;
    case 105: p[0] = 0x552ec26fu; p[1] = 0x2663dad8u; p[2] = 0x25bf8d5eu; p[3] = 0x538f9e9bu; p[4] = 0x804bfd4cu; return;
    case 106: p[0] = 0xaed86880u; p[1] = 0x7cc53d77u; p[2] = 0x2379080du; p[3] = 0x66b5ba47u; p[4] = 0x271e9c90u; return;
    case 107: p[0] = 0xab750c90u; p[1] = 0x454415efu; p[2] = 0xd94a347cu; p[3] = 0xd23c81beu; p[4] = 0x551c7096u; return;
    case 108: p[0] = 0x3024c55fu; p[1] = 0x9b3a9b08u; p[2] = 0xcef11c55u; p[3] = 0x3019557du; p[4] = 0x08303d6du; return;
    case 109: p[0] = 0xbc6d2665u; p[1] = 0xc1fd8153u; p[2] = 0xd43c38c9u; p[3] = 0xd70344ccu; p[4] = 0x279357c0u; return;
    case 110: p[0] = 0x685d57dfu; p[1] = 0xda26a2f1u; p[2] = 0x5174006au; p[3] = 0xe55bf1f1u; p[4] = 0x5f20a739u; return;
    case 111: p[0] = 0x88aced61u; p[1] = 0x3925e5e8u; p[2] = 0xc8af3caau; p[3] = 0xefa299b1u; p[4] = 0xbc1538f8u; return;
    case 112: p[0] = 0x2b0ca967u; p[1] = 0xf25d1abau; p[2] = 0x4062850bu; p[3] = 0x683d0590u; p[4] = 0xabd1b043u; return;
    case 113: p[0] = 0xc3051a0au; p[1] = 0x11a68894u; p[2] = 0x0ec32c75u; p[3] = 0xb9e1af76u; p[4] = 0x45d20f13u; return;
    case 114: p[0] = 0xbd2198a4u; p[1] = 0xc68fea4bu; p[2] = 0x09de877eu; p[3] = 0x2b15c9cfu; p[4] = 0x7b2e8734u; return;
    case 115: p[0] = 0x54f062f0u; p[1] = 0xcf7989d8u; p[2] = 0x443e496bu; p[3] = 0x17d83e81u; p[4] = 0xa2be8639u; return;
    case 116: p[0] = 0x6cb408dbu; p[1] = 0x56912973u; p[2] = 0xebc71d0fu; p[3] = 0x21fbfabcu; p[4] = 0xf266d5dcu; return;
    case 117: p[0] = 0x267af43cu; p[1] = 0x14dfd913u; p[2] = 0x2dbb25b6u; p[3] = 0x227b1a06u; p[4] = 0x24402bc6u; return;
    case 118: p[0] = 0xac63df96u; p[1] = 0x4e3cf79bu; p[2] = 0xe20e3c11u; p[3] = 0x1a5771cfu; p[4] = 0xc0e37c49u; return;
    case 119: p[0] = 0xad66cdfeu; p[1] = 0x7cfa6a50u; p[2] = 0x8fca746au; p[3] = 0x7b18f04bu; p[4] = 0x28eeb28fu; return;
    case 120: p[0] = 0xef049d6fu; p[1] = 0xf7192531u; p[2] = 0xabc5f1deu; p[3] = 0x1ea75f09u; p[4] = 0x3be64a78u; return;
    case 121: p[0] = 0x37abb017u; p[1] = 0x7735fb03u; p[2] = 0x557fb7cdu; p[3] = 0x520ea993u; p[4] = 0x69e4a18du; return;
    case 122: p[0] = 0xc83c8e40u; p[1] = 0x9fb2f16fu; p[2] = 0xf95170a2u; p[3] = 0x401ffac4u; p[4] = 0x6b70bfebu; return;
    case 123: p[0] = 0x53140fddu; p[1] = 0x0dfb37a9u; p[2] = 0x88772b05u; p[3] = 0x20be07e3u; p[4] = 0x128c07bdu; return;
    case 124: p[0] = 0x5df0aeb5u; p[1] = 0x9f52cccdu; p[2] = 0x0e8b1551u; p[3] = 0x06935a9cu; p[4] = 0x648b1463u; return;
    case 125: p[0] = 0x1e72e926u; p[1] = 0x829ca1d2u; p[2] = 0x084c2bd7u; p[3] = 0xcea065e7u; p[4] = 0xd2b401bfu; return;
    case 126: p[0] = 0x0b97fcd4u; p[1] = 0xd9a6c1c6u; p[2] = 0x705a959au; p[3] = 0x0cc8d909u; p[4] = 0xe38aca23u; return;
    case 127: p[0] = 0x93d21898u; p[1] = 0x97c7960eu; p[2] = 0xb2899f9du; p[3] = 0xd528a53du; p[4] = 0x04f33fcau; return;
    case 128: p[0] = 0x0942240eu; p[1] = 0xc18f6e56u; p[2] = 0x9551c4ddu; p[3] = 0x61c8179bu; p[4] = 0xead20f15u; return;
    case 129: p[0] = 0x06e1a24fu; p[1] = 0x4a7295afu; p[2] = 0x5534bfe6u; p[3] = 0x452ec8f1u; p[4] = 0x79685920u; return;
    case 130: p[0] = 0xa0bcccfeu; p[1] = 0x2de5181cu; p[2] = 0x33c9d258u; p[3] = 0xaf27908du; p[4] = 0xcfd04995u; return;
    default: // Only powers 0..63 and 67..130 are requested by the API.
        p[0] = p[1] = p[2] = p[3] = p[4] = 0; return;
    }
}

HELIOS_CURAND_FN void xorwow_jump(unsigned int* v, unsigned int power) {
    unsigned int p[5];
    jump_polynomial(power, p);
    unsigned int result[5] = {0, 0, 0, 0, 0};
    for (unsigned int word = 0; word != 5; ++word) {
        unsigned int coefficients = p[word];
        for (unsigned int bit = 0; bit != 32; ++bit) {
            if (coefficients & 1u) {
                for (unsigned int k = 0; k != 5; ++k) result[k] ^= v[k];
            }
            coefficients >>= 1;
            xorwow_step(v);
        }
    }
    for (unsigned int k = 0; k != 5; ++k) v[k] = result[k];
}

HELIOS_CURAND_FN void xorwow_skip(unsigned long long n, unsigned int first_power,
                                 unsigned int* v) {
    for (unsigned int power = first_power; n; ++power, n >>= 1) {
        if (n & 1ull) xorwow_jump(v, power);
    }
}

HELIOS_CURAND_FN uint4 philox(uint4 counter, uint2 key) {
    for (unsigned int round = 0; round != 10; ++round) {
        const unsigned long long a = 0xd2511f53ull * counter.x;
        const unsigned long long b = 0xcd9e8d57ull * counter.z;
        uint4 next;
        next.x = static_cast<unsigned int>(b >> 32) ^ counter.y ^ key.x;
        next.y = static_cast<unsigned int>(b);
        next.z = static_cast<unsigned int>(a >> 32) ^ counter.w ^ key.y;
        next.w = static_cast<unsigned int>(a);
        counter = next;
        key.x += 0x9e3779b9u;
        key.y += 0xbb67ae85u;
    }
    return counter;
}

HELIOS_CURAND_FN void increment_counter(uint4* c, unsigned long long n) {
    const unsigned long long x = static_cast<unsigned long long>(c->x) +
                                 static_cast<unsigned int>(n);
    c->x = static_cast<unsigned int>(x);
    const unsigned long long y = static_cast<unsigned long long>(c->y) +
                                 (n >> 32) + (x >> 32);
    c->y = static_cast<unsigned int>(y);
    const unsigned long long z = static_cast<unsigned long long>(c->z) + (y >> 32);
    c->z = static_cast<unsigned int>(z);
    c->w += static_cast<unsigned int>(z >> 32);
}

HELIOS_CURAND_FN float uniform(unsigned int value) {
    return static_cast<float>(value) * 2.3283064e-10f + 1.1641532e-10f;
}
} // namespace helios_curand_detail

HELIOS_CURAND_FN void skipahead(unsigned long long n, curandState* state) {
    helios_curand_detail::xorwow_skip(n, 0, state->v);
    state->d += 362437u * static_cast<unsigned int>(n);
}
HELIOS_CURAND_FN void skipahead_sequence(unsigned long long n, curandState* state) {
    helios_curand_detail::xorwow_skip(n, 67, state->v);
}
HELIOS_CURAND_FN void curand_init(unsigned long long seed,
                                unsigned long long subsequence,
                                unsigned long long offset, curandState* state) {
    const unsigned int low = static_cast<unsigned int>(seed) ^ 0xaad26b49u;
    const unsigned int high = static_cast<unsigned int>(seed >> 32) ^ 0xf7dcefddu;
    const unsigned int a = 1099087573u * low;
    const unsigned int b = 2591861531u * high;
    state->d = 6615241u + a + b;
    state->v[0] = 123456789u + a;
    state->v[1] = 362436069u ^ a;
    state->v[2] = 521288629u + b;
    state->v[3] = 88675123u ^ b;
    state->v[4] = 5783321u + a;
    skipahead_sequence(subsequence, state);
    skipahead(offset, state);
    state->boxmuller_flag = state->boxmuller_flag_double = 0;
    state->boxmuller_extra = 0.0f;
    state->boxmuller_extra_double = 0.0;
}
HELIOS_CURAND_FN unsigned int curand(curandState* state) {
    helios_curand_detail::xorwow_step(state->v);
    volatile curandState* visible = state;
    visible->d = visible->d + 362437u;
    return visible->v[4] + visible->d;
}

HELIOS_CURAND_FN void skipahead(unsigned long long n,
                                curandStatePhilox4_32_10_t* state) {
    unsigned int index = state->STATE + static_cast<unsigned int>(n & 3ull);
    unsigned long long blocks = n >> 2;
    if (index > 3) { ++blocks; index -= 4; }
    state->STATE = index;
    helios_curand_detail::increment_counter(&state->ctr, blocks);
    state->output = helios_curand_detail::philox(state->ctr, state->key);
}
HELIOS_CURAND_FN void skipahead_sequence(unsigned long long n,
                                        curandStatePhilox4_32_10_t* state) {
    const unsigned long long low = static_cast<unsigned long long>(state->ctr.z) +
                                   static_cast<unsigned int>(n);
    state->ctr.z = static_cast<unsigned int>(low);
    state->ctr.w += static_cast<unsigned int>(n >> 32) +
                    static_cast<unsigned int>(low >> 32);
    state->output = helios_curand_detail::philox(state->ctr, state->key);
}
HELIOS_CURAND_FN void curand_init(unsigned long long seed,
                                unsigned long long subsequence,
                                unsigned long long offset,
                                curandStatePhilox4_32_10_t* state) {
    state->ctr.x = state->ctr.y = 0;
    state->ctr.z = static_cast<unsigned int>(subsequence);
    state->ctr.w = static_cast<unsigned int>(subsequence >> 32);
    state->key.x = static_cast<unsigned int>(seed);
    state->key.y = static_cast<unsigned int>(seed >> 32);
    state->STATE = 0;
    state->boxmuller_flag = state->boxmuller_flag_double = 0;
    state->boxmuller_extra = 0.0f;
    state->boxmuller_extra_double = 0.0;
    skipahead(offset, state);
}
HELIOS_CURAND_FN unsigned int curand(curandStatePhilox4_32_10_t* state) {
    unsigned int value;
    switch (state->STATE) {
    case 1: value = state->output.y; break;
    case 2: value = state->output.z; break;
    case 3: value = state->output.w; break;
    default: value = state->output.x; break;
    }
    if (++state->STATE == 4) {
        helios_curand_detail::increment_counter(&state->ctr, 1);
        state->output = helios_curand_detail::philox(state->ctr, state->key);
        state->STATE = 0;
    }
    return value;
}
HELIOS_CURAND_FN float curand_uniform(curandState* state) {
    return helios_curand_detail::uniform(curand(state));
}
HELIOS_CURAND_FN float curand_uniform(curandStatePhilox4_32_10_t* state) {
    return helios_curand_detail::uniform(curand(state));
}

namespace helios_curand_detail {
template<class State>
HELIOS_CURAND_FN float normal(State* state) {
    // EXTRA_FLAG_NORMAL is 1 in cuRAND. A cached second result consumes no
    // new integers, even when uniform calls were interleaved with normal.
    if (state->boxmuller_flag == 1) {
        state->boxmuller_flag = 0;
        return state->boxmuller_extra;
    }
    const unsigned int x = curand(state);
    const unsigned int y = curand(state);
    const float u = uniform(x);
    const float angle_scale = 2.3283064e-10f * 6.2831855f;
    const float angle = static_cast<float>(y) * angle_scale + angle_scale * 0.5f;
    const float radius = sqrtf(-2.0f * logf(u));
    float sine, cosine;
#ifdef HELIOS_CURAND_HOST_TEST
    sine = sinf(angle); cosine = cosf(angle);
#else
    sincosf(angle, &sine, &cosine);
#endif
    state->boxmuller_extra = cosine * radius;
    state->boxmuller_flag = 1;
    // Native CUDA __sincosf and Ascend sincosf may differ in their last bits;
    // exact integer/uniform streams do not imply cross-device normal equality.
    return sine * radius;
}
} // namespace helios_curand_detail
HELIOS_CURAND_FN float curand_normal(curandState* state) {
    return helios_curand_detail::normal(state);
}
HELIOS_CURAND_FN float curand_normal(curandStatePhilox4_32_10_t* state) {
    return helios_curand_detail::normal(state);
}
#undef HELIOS_CURAND_FN
