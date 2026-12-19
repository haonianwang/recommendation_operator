#pragma once


#include "helios/curand_compat.h"
#include <ctime>
#include <mutex>
#include "../chunk_store_npu/chunk_store_npu_device.h"
#include "helios/compat.h"
#if HELIOS_WITH_ERDOS
#include "erdos/trainer/common/cuda/cuda_common.h"
#endif
namespace embedding {

// because these two functions are both used in chunk_store_npu.cu and
// embedding_amp_npu.cu, so we split them to seperate file.
inline __global__ void k_gather(ChunkStoreNPUMeta chunk_meta, size_t hvi_num,
                                const OffsetT* hvi, int8_t* embedding) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int stride = blockDim.x;
  if (bid < hvi_num) {
    OffsetT hvi_id = hvi[bid];
    if (hvi_id == FILTERED_HVI) {
      return;
    }
    for (; tid < chunk_meta.chunk_row_bytes; tid += stride) {
      embedding[bid * chunk_meta.chunk_row_bytes + tid] =
          chunk_meta.embedding_start<int8_t>(hvi_id)[tid];
    }
  }
}

inline __global__ void k_scatter_update(ChunkStoreNPUMeta chunk_meta,
                                        size_t hvi_num, const OffsetT* hvi,
                                        const int8_t* embedding) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int stride = blockDim.x;
  if (bid < hvi_num) {
    OffsetT hvi_id = hvi[bid];
    if (hvi_id == FILTERED_HVI) {
      return;
    }
    for (; tid < chunk_meta.chunk_row_bytes; tid += stride) {
      chunk_meta.embedding_start<int8_t>(hvi_id)[tid] =
          embedding[bid * chunk_meta.chunk_row_bytes + tid];
    }
  }
}

enum class RoundingMode { ROUND_UP, ROUND_DOWN, ROUND_NEAREST, ROUND_TRUNCATE };

// helper function for gather and scatter_update
template <int mantissa_bits>
inline __aicore__ uint32_t extract_float_components(const float a,
                                                    unsigned int& sign,
                                                    unsigned int& remainder) {
  uint32_t x;
  x = __float_as_uint(a);
  sign = x >> 31U;
  remainder = ((x << (9U + mantissa_bits)) >> (9U + mantissa_bits));
  return x >> (23U - mantissa_bits);
}

template <int mantissa_bits>
inline __aicore__ float reconstruct_float(uint32_t sign, uint32_t number) {
  return __uint_as_float(number << (23U - mantissa_bits));
}

template <int mantissa_bits, RoundingMode mode>
inline __aicore__ float round_float_mantissa(float a) {
  if (isnan(a) || isinf(a)) {
    return a;
  }
  uint32_t sign = 0U;
  uint remainder = 0U;
  uint32_t number = extract_float_components<mantissa_bits>(a, sign, remainder);
  if constexpr (mode == RoundingMode::ROUND_UP) {
    if ((remainder != 0U) && (sign == 0U)) {
      number++;
    }
  }
  if constexpr (mode == RoundingMode::ROUND_DOWN) {
    if ((remainder != 0U) && (sign != 0U)) {
      number++;
    }
  }
  if constexpr (mode == RoundingMode::ROUND_NEAREST) {
    uint32_t middle = 1U << (23 - mantissa_bits - 1);
    if (remainder > middle ||
        ((remainder == middle) && ((number & 0x1U) != 0U))) {
      number++;
    }
  }
  if constexpr (mode == RoundingMode::ROUND_TRUNCATE) {
    // do nothing
  }
  return reconstruct_float<mantissa_bits>(sign, number);
}

template <int mantissa_bits>
inline __aicore__ uint32_t stochastic_round_float(float vf, float p) {
  float vf_up = round_float_mantissa<mantissa_bits, RoundingMode::ROUND_UP>(vf);
  float vf_down =
      round_float_mantissa<mantissa_bits, RoundingMode::ROUND_DOWN>(vf);
  if (p <= (vf - vf_down) / (vf_up - vf_down)) {
    return __float_as_uint(vf_up);
  } else {
    return __float_as_uint(vf_down);
  }
}

inline __global__ void k_scatter_update_tf32(ChunkStoreNPUMeta chunk_meta,
                                             size_t float_num, size_t extra_num,
                                             size_t smem_num, size_t hvi_num,
                                             const OffsetT* hvi,
                                             float* embedding) {
  extern __shared__ uint8_t smem_int8[];
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int stride = blockDim.x;

  if (bid >= hvi_num) {
    return;
  }
  OffsetT hvi_id = hvi[bid];
  if (hvi_id == FILTERED_HVI) {
    return;
  }

  size_t opt_data_dim = float_num - 1;
  uint16_t* embedding_now = (uint16_t*)&embedding[bid * float_num];
  uint8_t* embedding_int8 = (uint8_t*)&embedding[bid * float_num];
  size_t groups = (opt_data_dim + 7) / 8;  // ceil
  size_t bytes_needed = groups * 3;
  size_t bytes_capacity = extra_num * 2;
  size_t bytes_to_read =
      bytes_needed < bytes_capacity ? bytes_needed : bytes_capacity;

  int i;
  for (i = tid; i < (int)bytes_to_read; i += stride) {
    smem_int8[i] = embedding_int8[opt_data_dim * 2 + i];
  }
  // Zero-fill the rest
  for (; i < (int)bytes_capacity; i += stride) {
    smem_int8[i] = 0;
  }
  __syncthreads();
  size_t groups_stored = bytes_to_read / 3;  // floor
  size_t floats_with_3bits = groups_stored * 8;
  if (floats_with_3bits > opt_data_dim) {  // prevent oob
    floats_with_3bits = opt_data_dim;
  }
  // 解压缩：恢复每个 float 的低 3 bit mantissa，并跟高 16 bit 组装成 TF32
  for (i = tid; i < (int)opt_data_dim; i += stride) {
    uint32_t hi = (uint32_t)embedding_now[i];
    if ((size_t)i < floats_with_3bits) {
      int wh = (i * 3) / 8;
      uint16_t two_bytes = (((uint16_t)smem_int8[wh]) << 8) | smem_int8[wh + 1];
      int offset = (i * 3) % 8;
      uint32_t low3 = (two_bytes >> (16 - 3 - offset)) & 7u;
      chunk_meta.embedding_start<float>(hvi_id)[i] =
          __uint_as_float((hi << 16) | (low3 << 13));
    } else {
      // No packed mantissa bits; treat as pure hi-16 TF32
      chunk_meta.embedding_start<float>(hvi_id)[i] = __uint_as_float(hi << 16);
    }
  }
  if (tid == 0) {
    chunk_meta.embedding_start<uint16_t>(hvi_id)[opt_data_dim * 2] =
        embedding_now[opt_data_dim + extra_num];
    chunk_meta.embedding_start<uint16_t>(hvi_id)[opt_data_dim * 2 + 1] =
        embedding_now[opt_data_dim + extra_num + 1];
  }
}

template <bool enable_stochastic_rounding>
inline __aicore__ void compress_one_embedding(uint16_t* dst, float* src,
                                              uint32_t* smem, int stride,
                                              size_t float_num,
                                              size_t extra_num, size_t smem_num,
                                              unsigned long long base_seed,
                                              unsigned long long subseq) {
  int i;
  curandStatePhilox4_32_10_t state;
  if constexpr (enable_stochastic_rounding) {
    curand_init(base_seed, subseq, threadIdx.x, &state);
  }
  // 1. 每个 float 做 TF32 + 随机舍入，并把 32-bit 暂存到 smem[i]
  for (i = threadIdx.x; i < float_num - 1; i += stride) {
    float p;
    if constexpr (enable_stochastic_rounding) {
      p = curand_uniform(&state);
    } else {
      p = 0.5f;
    }
    smem[i] = stochastic_round_float<10>(src[i], p);
    dst[i] = (smem[i] >> 16);  // 高 16 位直接复制到 dst
    // 提取 3-bit mantissa，按 (7 - i%8) 排位，先放在 smem 里
    smem[i] = (((smem[i] >> 13) & 7) << (3 * (7 - i % 8)));
  }
  for (; i < smem_num; i += stride) {
    smem[i] = 0;
  }
  __syncthreads();
  // 2. 每 8 个 float 聚合成一个 uint32（内部是 8 个 3-bit OR 起来）
  for (int i = threadIdx.x; i < smem_num / 8; i += stride) {
    smem[8 * i] = smem[8 * i] + smem[8 * i + 1] + smem[8 * i + 2] +
                  smem[8 * i + 3] + smem[8 * i + 4] + smem[8 * i + 5] +
                  smem[8 * i + 6] + smem[8 * i + 7];
  }
  __syncthreads();
  uint8_t* output_int8 = (uint8_t*)(dst + float_num - 1);
  // 3. 统一计算 bytes_needed / bytes_capacity / bytes_to_write
  size_t n = float_num - 1;
  size_t group_size = 8;  // number of floats per packed group
  size_t groups = (n + (group_size - 1)) / group_size;  // ceil(n / 8)
  size_t bytes_needed = groups * 3;
  size_t bytes_capacity = extra_num * 2;
  size_t bytes_to_write =
      bytes_needed < bytes_capacity ? bytes_needed : bytes_capacity;
  // 4. 把每组 uint32 的 24 bit 打散成 3 bytes 存到 output_int8
  for (int i = threadIdx.x; i < (int)bytes_to_write; i += stride) {
    output_int8[i] = smem[i / 3 * 8] >> ((2 - i % 3) * 8);
  }

  // 5. 把没用完的 capacity 清零，避免解压时读到脏数据
  for (int i = threadIdx.x + (int)bytes_to_write; i < (int)bytes_capacity;
       i += stride) {
    output_int8[i] = 0;
  }
  if (threadIdx.x == 0) {
    // 保存最后一个 float 的原始 32-bit（两段 uint16_t）
    dst[float_num - 1 + extra_num] = ((uint16_t*)src)[2 * (float_num - 1)];
    dst[float_num + extra_num] = ((uint16_t*)src)[2 * (float_num - 1) + 1];
  }
}

inline __global__ void k_gather_tf32(ChunkStoreNPUMeta chunk_meta,
                                     size_t float_num, size_t extra_num,
                                     size_t smem_num, size_t hvi_num,
                                     const OffsetT* hvi, float* embedding,
                                     unsigned long long base_seed) {
  extern __shared__ uint32_t smem[];
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int stride = blockDim.x;
  if (bid < hvi_num) {
    OffsetT hvi_id = hvi[bid];
    if (hvi_id == FILTERED_HVI) {
      return;
    }
    compress_one_embedding<true>((uint16_t*)&embedding[bid * float_num],
                                 chunk_meta.embedding_start<float>(hvi_id),
                                 smem, stride, float_num, extra_num, smem_num,
                                 base_seed, (unsigned long long)hvi_id);
  }
}

inline __global__ void k_compress_init_value_tf32(float* embedding,
                                                  const OffsetT* empty_indices,
                                                  size_t float_num,
                                                  size_t extra_num,
                                                  size_t smem_num) {
  extern __shared__ uint32_t smem[];
  int bid = empty_indices[blockIdx.x];
  int tid = threadIdx.x;
  int stride = blockDim.x;
  compress_one_embedding<false>((uint16_t*)&embedding[bid * float_num],
                                &embedding[bid * float_num], smem, stride,
                                float_num, extra_num, smem_num, 0ULL, 0ULL);
}

}  // namespace embedding
