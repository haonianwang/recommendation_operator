#pragma once
#include "helios/compat.h"
#include "../cuda_optimizer_impl/device_math.h"
#include "../cuda_optimizer_impl/device_access.h"
#include <cmath>
#include <cstddef>


namespace optimizer {

constexpr int kWarpSize = 32;

template <typename T>
__inline__ __device__ T WarpReduce(T val) {
  for (int mask = 16; mask > 0; mask /= 2) {
    val += __shfl_down_sync(__activemask(), val, mask);
  }
  return val;
}

template <typename T>
__inline__ __device__ T WarpAllReduce(T val) {
  T sum = WarpReduce(val);
  sum = __shfl_sync(__activemask(), sum, 0);
  return sum;
}

template <typename T>
__inline__ __device__ T BlockAllReduceImpl(T val) {
  __shared__ T sum_shared[kWarpSize];
  const int lid = threadIdx.x % kWarpSize;
  const int wid = threadIdx.x / kWarpSize;
  T warp_sum = WarpReduce(val);
  __syncthreads();
  if (lid == 0) {
    sum_shared[wid] = warp_sum;
  }
  __syncthreads();
  T block_sum = 0;
  for (int i = 0; i < (blockDim.x + kWarpSize - 1) / kWarpSize; ++i) {
    block_sum += sum_shared[i];
  }
  return block_sum;
}

template <typename T>
__inline__ __device__ T BlockAllReduce(T val) {
  if (blockDim.x <= kWarpSize) {
    return WarpAllReduce<T>(val);
  } else {
    return BlockAllReduceImpl<T>(val);
  }
}

// Reproduce the original CUDA 32-lane tree and sequential warp accumulation
// independently in each lane. Multiple inlined function-local shared reductions
// trigger a DAV_3510 instruction-selection compiler crash. This fallback keeps
// the summation order and removes that compiler pattern; it costs extra reads.
template <typename T, bool Square>
__inline__ __device__ T OrderedArrayReduce(const T* data, size_t count) {
  T block_sum = 0;
  for (int warp = 0; warp < (blockDim.x + kWarpSize - 1) / kWarpSize; ++warp) {
    T lanes[kWarpSize];
    for (int lane = 0; lane < kWarpSize; ++lane) {
      T sum = 0;
      for (size_t i = warp*kWarpSize+lane; i < count; i += blockDim.x) {
        T val = device_access::load(data, i);
        if constexpr (Square) sum += val*val; else sum += val;
      }
      lanes[lane] = sum;
    }
    for (int delta = 16; delta > 0; delta /= 2)
      for (int lane = 0; lane + delta < kWarpSize; ++lane)
        lanes[lane] += lanes[lane + delta];
    block_sum += lanes[0];
  }
  return block_sum;
}
template <typename T>
__inline__ __device__ T reduce_sum(const T* data, size_t count) {
  return OrderedArrayReduce<T, false>(data, count);
}
template <typename T>
__inline__ __device__ T reduce_l2norm(const T* data, size_t count) {
  return device_math::abs(device_math::sqrt(OrderedArrayReduce<T, true>(data, count)));
}

template <typename T>
__inline__ __device__ T sum_functor(const T* data, size_t count, size_t i) {
  // here we assume that blocksize = size(data)
  extern __shared__ float sum_array[];
  // TODO: maybe input shared mem from outside? we should let the outside
  // framework to manage the mem
  float current_shared_mem_val = sum_array[i];
  sum_array[i] = device_access::load(data, i);
  __syncthreads();
  if (i == 0) {
    for (int j = 1; j < count; j++) {
      sum_array[0] += sum_array[j];
    }
  }
  __syncthreads();
  T result = sum_array[0];
  // recover the previous shared mem value
  __syncthreads();
  sum_array[i] = current_shared_mem_val;
  __syncthreads();
  return result;
}

template <typename T>
__inline__ __device__ T norm_functor(const T* data, size_t count, float ord,
                                     size_t i) {
  // here we assume that blocksize = size(data)
  extern __shared__ float sum_array[];
  // TODO: maybe input shared mem from outside? we should let the outside
  // framework to manage the mem
  T element;
  if (ord == 2)
    element = device_access::load(data, i) * device_access::load(data, i);
  else
    element = device_math::pow(device_math::abs(device_access::load(data, i)), ord);
  float current_shared_mem_val = sum_array[i];
  sum_array[i] = element;
  __syncthreads();
  T result;
  if (i == 0) {
    for (int j = 1; j < count; j++) {
      sum_array[0] += sum_array[j];
    }
    if (ord == 2) {
      result = device_math::sqrt(sum_array[0]);
    } else {
      result = device_math::pow(sum_array[0], 1.f / ord);
    }
  }
  __syncthreads();
  sum_array[i] = current_shared_mem_val;
  __syncthreads();
  return result;
}

template <typename T>
__inline__ __device__ T l2norm_functor(const T* data, size_t count, size_t i) {
  // here we assume that blocksize = size(data)
  extern __shared__ float sum_array[];
  // TODO: maybe input shared mem from outside? we should let the outside
  // framework to manage the mem
  T element;
  element = device_access::load(data, i) * device_access::load(data, i);
  float current_shared_mem_val = sum_array[i];
  sum_array[i] = element;
  __syncthreads();
  if (i == 0) {
    for (int j = 1; j < count; j++) {
      sum_array[0] += sum_array[j];
    }
    sum_array[0] = device_math::abs(device_math::sqrt(sum_array[0]));
  }
  __syncthreads();
  T result = sum_array[0];
  // recover the previous shared mem value
  __syncthreads();
  sum_array[i] = current_shared_mem_val;
  __syncthreads();
  return result;
}

}  // namespace optimizer
