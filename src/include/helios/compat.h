#pragma once

// Compile .asc files with BiSheng -cce-enable-puresimt on DAV_3510.
// CUDA-facing names below preserve source-level device interfaces while all
// execution and memory operations are provided by the Ascend C runtime.
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>
#include <type_traits>

#ifndef HELIOS_WITH_ERDOS
#define HELIOS_WITH_ERDOS 0
#endif
#ifndef HELIOS_WITH_TENSORFLOW
#define HELIOS_WITH_TENSORFLOW 0
#endif

#ifndef __device__
#define __device__ __aicore__
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __shared__
#define __shared__ __ubuf__
#endif
#ifndef DEVICE_QUALIFIER
#define DEVICE_QUALIFIER __aicore__ inline
#endif
#ifndef HOST_DEVICE_QUALIFIER
#define HOST_DEVICE_QUALIFIER __host__ __aicore__ inline
#endif
#ifndef HOST_QUALIFIER
#define HOST_QUALIFIER inline
#endif

using __half = half;
using __half2 = half2;
using __nv_bfloat16 = bfloat16_t;
using __nv_bfloat162 = bfloat16x2_t;

#define __syncthreads asc_syncthreads
#define __threadfence asc_threadfence
#define __threadfence_block asc_threadfence_block
#define __activemask asc_activemask
// Original Erdos reductions operate on CUDA's 32-lane subgroups.
#define __shfl_down_sync(mask, ...) helios::shfl_down_sync(mask, __VA_ARGS__)
#define __shfl_sync(mask, ...) helios::shfl_sync(mask, __VA_ARGS__)
#define __shfl_xor_sync(mask, ...) helios::shfl_xor_sync(mask, __VA_ARGS__)
#define __shfl_up_sync(mask, ...) helios::shfl_up_sync(mask, __VA_ARGS__)
#define __ballot_sync(mask, predicate) (asc_ballot(predicate) & (mask))
#define __any_sync(mask, predicate) ((__ballot_sync(mask, predicate)) != 0)
#define __all_sync(mask, predicate) ((__ballot_sync(mask, predicate)) == (mask))
#define __ldg(pointer) (*(pointer))
// DAV_3510 executes a SIMT warp in lockstep. The SDK's coalesced_group::sync
// uses this same fence; a block-wide barrier here would deadlock partial tiles.
#define __syncwarp(mask) asc_threadfence_block()

template <class T>
__aicore__ inline T atomicAdd(T* address, T value) {
    return asc_atomic_add(address, value);
}
template <class T>
__aicore__ inline T atomicCAS(T* address, T compare, T value) {
    return asc_atomic_cas(address, compare, value);
}
template <class T>
__aicore__ inline T atomicExch(T* address, T value) {
    return asc_atomic_exch(address, value);
}

namespace helios {
template <class T>
__aicore__ inline T shfl_down_sync(uint32_t, T value, uint32_t delta, int width=32) {
    return asc_shfl_down(value, delta, width);
}
template <class T>
__aicore__ inline T shfl_sync(uint32_t, T value, int lane, int width=32) {
    return asc_shfl(value, lane, width);
}
template <class T>
__aicore__ inline T shfl_up_sync(uint32_t, T value, uint32_t delta, int width=32) {
    return asc_shfl_up(value, delta, width);
}
template <class T>
__aicore__ inline T shfl_xor_sync(uint32_t, T value, int lane, int width=32) {
    return asc_shfl_xor(value, lane, width);
}
__host__ __aicore__ inline uint32_t float_bits(float value) {
    union { float f; uint32_t u; } v;
    v.f = value;
    return v.u;
}
__host__ __aicore__ inline float bits_float(uint32_t value) {
    union { float f; uint32_t u; } v;
    v.u = value;
    return v.f;
}
}

#ifndef __float_as_uint
#define __float_as_uint(value) helios::float_bits(value)
#endif
#ifndef __uint_as_float
#define __uint_as_float(value) helios::bits_float(value)
#endif

