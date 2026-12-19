#pragma once
#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/base.h"
#endif

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

namespace byted_optimizer { namespace common {

// Preserve CUDA's 32-lane shuffle tree even when the physical SIMT warp is 64.
template <typename T>
__device__ __forceinline__ static T warpReduceSum(T val_storage) {
  auto val = helios::to_compute(val_storage);
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    val += helios::shfl_down(val, offset, WARP_SIZE);
  return helios::storage_value<T>(val);
}

template <typename T>
__device__ __forceinline__ static T blockReduceSum(T val_storage) {
  static __shared__ T shared[WARP_SIZE];
  int lane = threadIdx.x % WARP_SIZE;
  int wid = threadIdx.x / WARP_SIZE;
  auto val = helios::to_compute(warpReduceSum(val_storage));
  if (lane == 0) helios::store_value(shared + wid, val);
  __syncthreads();
  val = (threadIdx.x < blockDim.x / WARP_SIZE || threadIdx.x == 0)
            ? helios::load_value(shared + lane)
            : typename helios::ComputeType<T>::type(0);
  if (wid == 0) val = helios::to_compute(warpReduceSum(helios::storage_value<T>(val)));
  // The next reduction reuses shared[]. Preserve each caller's value before
  // another 32-lane subgroup can overwrite its first reduction's input.
  __syncthreads();
  return helios::storage_value<T>(val);
}

template <typename T, Device device,
          typename std::enable_if<device == NPU, void>::type* = nullptr>
__device__ __forceinline__ static void lamb_pre_functor(T* in, T* out, int count) {
  typename helios::ComputeType<T>::type sum = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    auto input = helios::load_value(in + i);
    sum += input * input;
  }
  sum = helios::to_compute(blockReduceSum(helios::storage_value<T>(sum)));
  if (threadIdx.x == 0) helios::store_value(out + blockIdx.x, sum);
}

template <typename T, Device device,
          typename std::enable_if<device == NPU, void>::type* = nullptr>
__device__ __forceinline__ static void lamb_post_functor(
    T* ratio_output, T* w_norm_outputs, T* u_norm_outputs, int count,
    float lr, float epsilon, float max_ratio) {
  typename helios::ComputeType<T>::type w_square_partial_sum = 0;
  typename helios::ComputeType<T>::type u_square_partial_sum = 0;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    w_square_partial_sum += helios::load_value(w_norm_outputs + i);
    u_square_partial_sum += helios::load_value(u_norm_outputs + i);
  }
  auto w_norm = helios::to_compute(blockReduceSum(helios::storage_value<T>(w_square_partial_sum)));
  auto u_norm = helios::to_compute(blockReduceSum(helios::storage_value<T>(u_square_partial_sum)));
  if (threadIdx.x == 0) {
    w_norm = helios::sqrt(w_norm);
    u_norm = helios::sqrt(u_norm);
    float ratio = static_cast<float>(w_norm / (u_norm + epsilon));
    if (max_ratio > 0) ratio = max_ratio < ratio ? max_ratio : ratio;
    if (!helios::isfinite(ratio)) ratio = 1;
    helios::store_value(ratio_output, ratio * lr);
  }
}

}}  // namespace byted_optimizer::common
