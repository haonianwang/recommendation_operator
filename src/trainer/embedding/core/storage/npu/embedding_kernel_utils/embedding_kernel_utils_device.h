#pragma once
#include "helios/compat.h"
#include "helios/curand_compat.h"

#include "helios/compat.h"
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "helios/compat.h"
#include "helios/curand_compat.h"
#if HELIOS_WITH_ERDOS
#include "erdos/trainer/embedding/core/framework/allocator.h"
#include "erdos/trainer/embedding/core/framework/stream_manager.h"
#include "erdos/trainer/embedding/core/storage/npu/embedding_kernel_utils.h"
#endif

#define HOSTQUALIFIER __host__
#define DEVICEQUALIFIER __aicore__
#define GLOBALQUALIFIER __global__
#define INLINEQUALIFIER __forceinline__

namespace embedding {

#if HELIOS_WITH_ERDOS
void EmbeddingInitPrepare(int gridSize, int blockSize, int seed,
                          curandState* state, cudaStream_t stream);

void CudaMemcpyH2D(void* device_dst, void* host_src, size_t size,
                   cudaStream_t stream = nullptr);

void CudaMemcpyD2H(void* host_dst, void* device_src, size_t size,
                   cudaStream_t stream = nullptr);

#endif

template <typename T>
typename std::enable_if<std::is_floating_point<T>::value, bool>::type
AlmostEqual(T a, T b, T epsilon = 1e-9) {
  return std::fabs(a - b) < epsilon;
}

template <typename T>
typename std::enable_if<std::is_floating_point<T>::value, bool>::type LessThan(
    T a, T b, T epsilon = 1e-9) {
  return a < b && !AlmostEqual(a, b, epsilon);
}

template <typename T>
typename std::enable_if<std::is_floating_point<T>::value, bool>::type
GreaterThan(T a, T b, T epsilon = 1e-9) {
  return a > b && !AlmostEqual(a, b, epsilon);
}

#if HELIOS_WITH_ERDOS
cudaStream_t GetNPUIndexTableStream();

void NPUIndexTableSynchronize();
#endif

namespace helpers {

// 是否将子组掩码与 __activemask() 相与：
// 0 = 不关心非激活线程（最快），1 = 仅在激活线程内同步/投票
#ifndef TILE_SAFE_MASK
#define TILE_SAFE_MASK 0
#endif

// 编译期 log2，要求 N 为 2 的幂
template <int N>
struct ILog2 {
  static_assert(N > 0 && (N & (N - 1)) == 0, "N must be a power of two");
  static constexpr int value = 1 + ILog2<(N >> 1)>::value;
};
template <>
struct ILog2<1> {
  static constexpr int value = 0;
};

template <int TileSize>
struct Tile {
  static_assert(TileSize >= 1 && TileSize <= 32 &&
                    (TileSize & (TileSize - 1)) == 0,
                "TileSize must be power-of-two and <= 32");

  static constexpr int WARP_SZ = 32;  // CUDA 目前固定 32
  static_assert(WARP_SZ == 32, "This helper assumes warpSize == 32");
  static constexpr int LOG2_TILE_SIZE = ILog2<TileSize>::value;
  static constexpr int TILES_PER_WARP = WARP_SZ / TileSize;

  // CUDA-compatible 32-lane id for the Ascend SIMT x-thread launch.
  DEVICEQUALIFIER INLINEQUALIFIER static unsigned lane_id() {
    return static_cast<unsigned>(threadIdx.x) & 31u;
  }

  // 本子组（tile）的 32-bit 掩码（位于一个 warp 内）
  DEVICEQUALIFIER INLINEQUALIFIER static unsigned submask() {
    const unsigned lane = lane_id();
    const unsigned base = lane & ~static_cast<unsigned>(TileSize - 1);
    const unsigned low =
        (TileSize == 32) ? 0xFFFFFFFFu : ((1u << TileSize) - 1u);
    return low << base;
  }

  // 如需限制到激活线程，则与 __activemask() 相与
  DEVICEQUALIFIER INLINEQUALIFIER static unsigned submask_active() {
#if TILE_SAFE_MASK
    return submask() & __activemask();
#else
    return submask();
#endif
  }

  // 子组内局部 lane（0..TileSize-1）
  DEVICEQUALIFIER INLINEQUALIFIER static int lane_in_tile() {
    return static_cast<int>(lane_id() & (TileSize - 1));
  }

  // 子组在 warp 内的索引（0..TILES_PER_WARP-1）
  DEVICEQUALIFIER INLINEQUALIFIER static int tile_in_warp() {
    return static_cast<int>(lane_id() >> LOG2_TILE_SIZE);
  }

  // block 内线性线程 id
  DEVICEQUALIFIER INLINEQUALIFIER static int tid_linear_in_block() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  }

  // block 内 warp id
  DEVICEQUALIFIER INLINEQUALIFIER static int warp_id_in_block() {
    return tid_linear_in_block() >> 5;  // /32
  }

  // block 内子组 id
  DEVICEQUALIFIER INLINEQUALIFIER static int tile_id_in_block() {
    return (warp_id_in_block() << (5 - LOG2_TILE_SIZE)) + tile_in_warp();
  }

  // 一个 block 中子组数量（向下取整）
  DEVICEQUALIFIER INLINEQUALIFIER static int tiles_per_block() {
    const int threads_per_block = blockDim.x * blockDim.y * blockDim.z;
    return threads_per_block >> LOG2_TILE_SIZE;  // /TileSize
  }

  // grid 中 tile 的总数
  DEVICEQUALIFIER INLINEQUALIFIER static int tile_num_in_grid() {
    return blockDim.x * gridDim.x / TileSize;
  }

  // grid 线性 block id
  DEVICEQUALIFIER INLINEQUALIFIER static int block_linear_id() {
    return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  }

  // 全局子组 id（64-bit，避免溢出）
  DEVICEQUALIFIER INLINEQUALIFIER static std::uint64_t tile_id_in_grid() {
    return static_cast<std::uint64_t>(block_linear_id()) *
               static_cast<std::uint64_t>(tiles_per_block()) +
           static_cast<std::uint64_t>(tile_id_in_block());
  }

  // 子组内投票/归约
  DEVICEQUALIFIER INLINEQUALIFIER static unsigned ballot(bool pred) {
    const unsigned m = submask_active();
    return __ballot_sync(m, pred) & m;
  }

  DEVICEQUALIFIER INLINEQUALIFIER static bool any(bool pred) {
    return __any_sync(submask_active(), pred);
  }
  DEVICEQUALIFIER INLINEQUALIFIER static bool all(bool pred) {
    return __all_sync(submask_active(), pred);
  }
  DEVICEQUALIFIER INLINEQUALIFIER static bool none(bool pred) {
    return !any(pred);
  }

  // 返回第一个满足 pred 的“warp 绝对 lane”（0..31；无则 -1）
  DEVICEQUALIFIER INLINEQUALIFIER static int first_warp_lane(bool pred) {
    const unsigned m = submask_active();
    const unsigned bm = __ballot_sync(m, pred) & m;
    return bm ? (static_cast<int>(__ffs(static_cast<int>(bm))) - 1) : -1;
  }

  // 返回第一个满足 pred 的“tile 局部 lane”（0..TileSize-1；无则 -1）
  DEVICEQUALIFIER INLINEQUALIFIER static int first(bool pred) {
    const int lane = first_warp_lane(pred);
    return (lane < 0) ? -1 : (lane & (TileSize - 1));
  }

  // 计数
  DEVICEQUALIFIER INLINEQUALIFIER static int count(bool pred) {
    return __popc(ballot(pred));
  }

  // 从“第一个为真”的线程广播一个值；若无则回退到本线程值
  template <typename T>
  DEVICEQUALIFIER INLINEQUALIFIER static T broadcast_from_first(bool pred,
                                                                T value) {
    const unsigned m = submask_active();
    const unsigned b = __ballot_sync(m, pred) & m;
    const int src = __ffs(static_cast<int>(b)) - 1;
    const int lane = (src < 0) ? static_cast<int>(lane_id()) : src;
    return __shfl_sync(m, value, lane);
  }

  // 子组内同步
  DEVICEQUALIFIER INLINEQUALIFIER static void sync() {
    __syncwarp(submask_active());
  }

  // 子组 leader：局部 lane == 0
  DEVICEQUALIFIER INLINEQUALIFIER static bool is_tile_leader() {
    return lane_in_tile() == 0;
  }

  // 本子组在 warp 中的起始 lane（warp 坐标）
  DEVICEQUALIFIER INLINEQUALIFIER static int tile_base_lane() {
    return (static_cast<int>(lane_id()) / TileSize) * TileSize;
  }

  // 从子组内的 src_lane（0..TileSize-1）广播到本子组所有线程
  template <typename T>
  DEVICEQUALIFIER INLINEQUALIFIER static T broadcast(T x,
                                                     int src_lane_in_tile) {
    const unsigned m = submask_active();
    const int src = tile_base_lane() + src_lane_in_tile;  // warp 坐标
    return __shfl_sync(m, x, src, WARP_SZ);
  }
  template <typename VT, typename KT, typename IndexT, typename CompareT>
  DEVICEQUALIFIER INLINEQUALIFIER static void tile_bitonic_sort(
      VT& val, KT& key, IndexT& idx, CompareT compare, uint64_t cur_epoch) {
    int lane = lane_in_tile();
#pragma unroll
    for (int k = 2; k <= TileSize; k *= 2) {
#pragma unroll
      for (int j = k / 2; j > 0; j /= 2) {
        int l = lane ^ j;
        // todo: 这里似乎可以__shfl_sync_xor封一个tile的xor的partner shfl
        VT other_val = broadcast(val, l);
        KT other_key = broadcast(key, l);
        IndexT other_idx = broadcast(idx, l);

        bool should_swap = false;
        if (l > lane) {
          should_swap =
              ((lane & k) == 0 && compare(other_val, val, cur_epoch)) ||
              ((lane & k) != 0 && compare(val, other_val, cur_epoch));
        }

        int pair_swap_i = broadcast<int>(should_swap ? 1 : 0, l);
        bool pair_swap = (pair_swap_i != 0);

        if (should_swap || pair_swap) {
          key = other_key;
          val = other_val;
          idx = other_idx;
        }
      }
    }
  }
};

template <typename T>
DEVICEQUALIFIER INLINEQUALIFIER T atomic_add_i32(T* address, T val) {
  static_assert(sizeof(T) == 4,
                "ATOMIC_ADD_I32 can only be used with 32-bit types.");
  static_assert(std::is_signed<T>::value,
                "ATOMIC_ADD_I32 must be used with signed types.");

  int* casted_address = reinterpret_cast<int*>(address);

  int old_val_int = atomicAdd(casted_address, static_cast<int>(val));

  return static_cast<T>(old_val_int);
}

template <typename T>
DEVICEQUALIFIER INLINEQUALIFIER T atomic_add_i64(T* address, T val) {
  static_assert(sizeof(T) == 8,
                "ATOMIC_ADD_I64 can only be used with 64-bit types.");

  auto* casted_address = reinterpret_cast<unsigned long long*>(address);

  auto old_val_ull =
      atomicAdd(casted_address, static_cast<unsigned long long>(val));

  return static_cast<T>(old_val_ull);
}

template <typename T>
DEVICEQUALIFIER INLINEQUALIFIER T atomic_cas_i32(T* address, T compare, T val) {
  static_assert(sizeof(T) == 4,
                "atomic_cas_32 can only be used with 32-bit types.");

  auto* casted_address = reinterpret_cast<unsigned int*>(address);
  auto casted_compare = *reinterpret_cast<unsigned int*>(&compare);
  auto casted_val = *reinterpret_cast<unsigned int*>(&val);

  unsigned int old_val_uint =
      atomicCAS(casted_address, casted_compare, casted_val);

  return *reinterpret_cast<T*>(&old_val_uint);
}

template <typename T>
DEVICEQUALIFIER INLINEQUALIFIER T atomic_cas_i64(T* address, T compare, T val) {
  static_assert(sizeof(T) == 8,
                "atomic_cas_64 can only be used with 64-bit types.");

  auto* casted_address = reinterpret_cast<unsigned long long*>(address);
  auto casted_compare = *reinterpret_cast<unsigned long long*>(&compare);
  auto casted_val = *reinterpret_cast<unsigned long long*>(&val);

  auto old_val_ull = atomicCAS(casted_address, casted_compare, casted_val);

  return *reinterpret_cast<T*>(&old_val_ull);
}

template <typename T>
DEVICEQUALIFIER INLINEQUALIFIER T ldg64(const T* p) {
  static_assert(sizeof(T) == 8, "ldg64 only accepts 8-byte types");
  return *p;  // Normal typed SIMT global-memory load.
}

#if HELIOS_WITH_ERDOS
template <typename T>
DevicePtr<T>::DevicePtr(std::size_t count) : count_(count) {
  if (count_) {
    void* raw = embedding::DeviceAllocate(count * sizeof(T));
    device_ = static_cast<T*>(raw);
    cudaMemsetAsync(device_, 0, count_ * sizeof(T),
                    GetNPUIndexTableStream());  // default action
  }
}


#endif  // HELIOS_WITH_ERDOS: real SDK DevicePtr constructor

}  // namespace helpers

}  // namespace embedding
