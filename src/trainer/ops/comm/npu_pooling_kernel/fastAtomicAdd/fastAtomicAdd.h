#pragma once
#include "helios/compat.h"
#include <cstdint>
namespace lagrange {
// The compatibility atomic performs a rounded add in the element's own type.
// It preserves neighbouring 16-bit words while atomically updating one lane.
template <typename DATA_TYPE,
          typename std::enable_if_t<std::is_same<__half, DATA_TYPE>::value>* = nullptr>
__device__ __forceinline__ void fastSpecializedAtomicAdd(
    DATA_TYPE* base, int64_t offset, const int64_t length, DATA_TYPE value) {
  (void)length;
  atomicAdd(base + offset, value);
}
template <typename DATA_TYPE,
          typename std::enable_if_t<std::is_same<__nv_bfloat16, DATA_TYPE>::value>* = nullptr>
__device__ __forceinline__ void fastSpecializedAtomicAdd(
    DATA_TYPE* base, int64_t offset, const int64_t length, DATA_TYPE value) {
  (void)length;
  atomicAdd(base + offset, value);
}
template <typename DATA_TYPE,
          typename std::enable_if_t<!std::is_same<__half, DATA_TYPE>::value &&
              !std::is_same<__nv_bfloat16, DATA_TYPE>::value>* = nullptr>
__device__ __forceinline__ void fastSpecializedAtomicAdd(
    DATA_TYPE* base, int64_t offset, const int64_t length, DATA_TYPE value) {
  (void)length;
  atomicAdd(base + offset, value);
}
template <class DATA_TYPE>
__device__ __forceinline__ void fastAtomicAdd(
    DATA_TYPE* base, int64_t offset, const int64_t length, DATA_TYPE value) {
  fastSpecializedAtomicAdd(base, offset, length, value);
}
}  // namespace lagrange
