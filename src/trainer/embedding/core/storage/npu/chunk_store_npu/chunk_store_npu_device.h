#pragma once
#include <type_traits>

#include "helios/compat.h"
#if HELIOS_WITH_ERDOS
#include "erdos/trainer/common/cuda/cuda_common.h"
#include "erdos/trainer/embedding/core/storage/chunk_store.h"
#else
#include "trainer/embedding/standalone_types.h"
#endif

namespace embedding {

#define OptimizerTypeT                        \
  typename optimizer::OptimizerType<Ints + 1, \
                                    optimizer::OptDeviceEnum::CUDA>::type

#define KernelLaunchParamGet(tp) \
  int bc = std::get<0>(tp);      \
  int bz = std::get<1>(tp);      \
  int sms = std::get<2>(tp);     \
  auto stm = std::get<3>(tp)

#define KernelParamGet_0(tp)
#define KernelParamGet_1(tp) KernelParamGet_0(tp)  // std::get<4>(tp)
#define KernelParamGet_2(tp) KernelParamGet_1(tp) std::get<5>(tp)
#define KernelParamGet_3(tp) KernelParamGet_2(tp), std::get<6>(tp)
#define KernelParamGet_4(tp) KernelParamGet_3(tp), std::get<7>(tp)
#define KernelParamGet_5(tp) KernelParamGet_4(tp), std::get<8>(tp)
#define KernelParamGet_6(tp) KernelParamGet_5(tp), std::get<9>(tp)
#define KernelParamGet_7(tp) KernelParamGet_6(tp), std::get<10>(tp)
#define KernelParamGet_8(tp) KernelParamGet_7(tp), std::get<11>(tp)
#define KernelParamGet_9(tp) KernelParamGet_8(tp), std::get<12>(tp)
#define KernelParamGet_10(tp) KernelParamGet_9(tp), std::get<13>(tp)
#define KernelParamGet_11(tp) KernelParamGet_10(tp), std::get<14>(tp)
#define KernelParamGet_12(tp) KernelParamGet_11(tp), std::get<15>(tp)
#define KernelParamGet_13(tp) KernelParamGet_12(tp), std::get<16>(tp)
#define KernelParamGet_14(tp) KernelParamGet_13(tp), std::get<17>(tp)
#define KernelParamGet_15(tp) KernelParamGet_14(tp), std::get<18>(tp)
#define KernelParamGet_16(tp) KernelParamGet_15(tp), std::get<19>(tp)
#define KernelParamGet_17(tp) KernelParamGet_16(tp), std::get<20>(tp)
#define KernelParamGet_18(tp) KernelParamGet_17(tp), std::get<21>(tp)
#define KernelParamGet_19(tp) KernelParamGet_18(tp), std::get<22>(tp)
#define KernelParamGet_20(tp) KernelParamGet_19(tp), std::get<23>(tp)

#define KernelLaunchFunctor(kernel_func, param_count)                          \
  template <typename StoreT, typename ComputeT, int... Ints, typename... Args> \
  static void kernel_func##_wrap_impl(std::integer_sequence<int, Ints...>,     \
                                      int opt_idx, Args... args) {             \
    using func_t = std::function<void(Args...)>;                               \
    static func_t func_array[] = {[](Args... f_args) {                         \
      auto tp = std::make_tuple(f_args...);                                    \
      KernelLaunchParamGet(tp);                                                \
      using OptT = OptimizerTypeT;                                             \
      if constexpr (!std::is_void<OptT>::value) {                              \
        auto* opt = (OptT*)(std::get<4>(tp));                                  \
        kernel_func<StoreT, ComputeT, OptT>                                    \
            <<<bc, bz, sms, stm>>>(opt, KernelParamGet_##param_count(tp));     \
      }                                                                        \
    }...};                                                                     \
    func_array[opt_idx - 1](args...);                                          \
  }                                                                            \
                                                                               \
  template <typename StoreT, typename ComputeT, typename... Args>              \
  static void kernel_func##_wrap(int opt_idx, Args... args) {                  \
    kernel_func##_wrap_impl<StoreT, ComputeT>(                                 \
        std::make_integer_sequence<int, opt_num>{}, opt_idx, args...);         \
  }

// Removed anonymous namespace to make ChunkStoreNPUMeta a globally visible type
// within the 'embedding' namespace so that function signatures using it are
// consistent across translation units.
struct ChunkStoreNPUMeta {
  template <typename StoreT>
  HOST_DEVICE_QUALIFIER StoreT* embedding_start(int row_index) {
    int chunk_idx = row_index / chunk_rows;
    auto* embed_start = reinterpret_cast<char*>(chunk_store_vec[chunk_idx]) +
                        row_index % chunk_rows * chunk_row_bytes;
    return reinterpret_cast<StoreT*>(embed_start);
  };

  template <typename StoreT>
  HOST_DEVICE_QUALIFIER StoreT* opt_data_start(int row_index, int slice_begin) {
    return embedding_start<StoreT>(row_index) + slice_begin;
  };

  HOST_DEVICE_QUALIFIER EmbedExtraData* embed_extra_data(int row_index) const {
    int chunk_idx = row_index / chunk_rows;
    auto* embed_start = reinterpret_cast<char*>(chunk_store_vec[chunk_idx]) +
                        row_index % chunk_rows * chunk_row_bytes;
    return reinterpret_cast<EmbedExtraData*>(embed_start + embedding_bytes);
  };

  int fcb_index;
  int embedding_bytes;
  size_t chunk_row_bytes;
  size_t chunk_rows;
  size_t chunk_count;
  void** chunk_store_vec;
};

#ifndef SMEM_ALIGN_TYPE
#define SMEM_ALIGN_TYPE double
#endif
#ifndef SMEM_ALIGN_SIZE
#define SMEM_ALIGN_SIZE sizeof(SMEM_ALIGN_TYPE)
#endif
#ifndef SMEM_ALIGN
#define SMEM_ALIGN(sz) ((sz + SMEM_ALIGN_SIZE - 1) & ~(SMEM_ALIGN_SIZE - 1))
#endif

}  // namespace embedding
