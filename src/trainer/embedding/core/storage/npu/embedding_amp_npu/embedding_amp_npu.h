#pragma once
#if HELIOS_WITH_ERDOS
#include "helios/compat.h"
#include <vector>
#include "../chunk_store_npu/chunk_store_npu_device.h"

#include "helios/curand_compat.h"
#include "erdos/trainer/common/cuda/cuda_common.h"
#include "erdos/trainer/embedding/core/framework/flags.h"

DECLARE_int32(max_shared_memory_size);

namespace embedding {

inline int GetMaxOptinSharedMemBytes() {
  int dev = 0;
  cudaGetDevice(&dev);
  int override_size = FLAGS_max_shared_memory_size;
  static bool inited = false;
  static std::vector<int> cache;
  if (!inited) {
    int count = 0;
    cudaGetDeviceCount(&count);
    cache.assign(count > 0 ? count : 1, -1);
    inited = true;
  }
  if (dev >= static_cast<int>(cache.size())) {
    cache.resize(dev + 1, -1);
  }
  // use user specified memroy size first
  if (override_size > 0) {
    cache[dev] = override_size;
    return override_size;
  }
  if (cache[dev] > 0) {
    return cache[dev];
  }
  int maxOptin = 0;
  cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                         dev);
  if (maxOptin == 0) {
    cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlock, dev);
  }
  cache[dev] = maxOptin;
  return maxOptin;
}

class EmbeddingAMPNPU;

void SetEmbeddingAMPNPU(int amp_type);
EmbeddingAMPNPU* GetEmbeddingAMPNPU();

class EmbeddingAMPNPU {
 public:
  virtual void SwapOut(ChunkStoreNPUMeta chunk_meta, size_t swap_out_num,
                       const OffsetT* hvi_swap_out, void* embedding_swap_out,
                       cudaStream_t stream) = 0;
  virtual void SwapIn(ChunkStoreNPUMeta chunk_meta, size_t swap_in_num,  //
                      const OffsetT* hvi_swap_in,                        //
                      const void* embedding_swap_in, cudaStream_t stream) = 0;
  virtual void CompressInitValue(float* embedding, const OffsetT* empty_indices,
                                 size_t empty_num, size_t chunk_row_bytes_,
                                 cudaStream_t stream) = 0;
  virtual int CalcDataDim(int opt_data_dim) { return opt_data_dim; }
  virtual ~EmbeddingAMPNPU() {}
};

class FP32EmbeddingAMPNPU : public EmbeddingAMPNPU {
 public:
  virtual void SwapOut(ChunkStoreNPUMeta chunk_meta, size_t swap_out_num,
                       const OffsetT* hvi_swap_out, void* embedding_swap_out,
                       cudaStream_t stream);
  virtual void SwapIn(ChunkStoreNPUMeta chunk_meta, size_t swap_in_num,  //
                      const OffsetT* hvi_swap_in,                        //
                      const void* embedding_swap_in, cudaStream_t stream);
  virtual void CompressInitValue(float* embedding, const OffsetT* empty_indices,
                                 size_t empty_num, size_t chunk_row_bytes_,
                                 cudaStream_t stream) {
    // do nothing
  }
};

class TF32EmbeddingAMPNPU : public EmbeddingAMPNPU {
 public:
  virtual void SwapOut(ChunkStoreNPUMeta chunk_meta, size_t swap_out_num,
                       const OffsetT* hvi_swap_out, void* embedding_swap_out,
                       cudaStream_t stream) override;
  virtual void SwapIn(ChunkStoreNPUMeta chunk_meta, size_t swap_in_num,  //
                      const OffsetT* hvi_swap_in,                        //
                      const void* embedding_swap_in,
                      cudaStream_t stream) override;
  virtual void CompressInitValue(float* embedding, const OffsetT* empty_indices,
                                 size_t empty_num, size_t chunk_row_bytes_,
                                 cudaStream_t stream) override;
  virtual int CalcDataDim(int opt_data_dim) override {
    return static_cast<int>(static_cast<size_t>(opt_data_dim) +
                            GetExtraDataDim(static_cast<size_t>(opt_data_dim)));
  }
  static size_t GetExtraDataDim(size_t opt_data_dim) {
    // number of 8-float groups
    size_t groups = (opt_data_dim + 7) / 8;  // ceil(opt_data_dim / 8)
    // each group requires exactly 3 bytes for 3-bit mantissas of 8 floats
    size_t mantissa_bytes = groups * 3;
    // extra_dim is number of uint16 slots (2 bytes)
    size_t extra_dim = (mantissa_bytes + 1) / 2;  // ceil(mantissa_bytes / 2)
    return extra_dim;
  }
  // 压缩阶段需要的 smem（以 uint32_t 个数计）
  static size_t GetCompressSmemDim(size_t opt_data_dim) {
    // 向上取整到 8 的倍数，方便后面 8 个一组累加
    return ((opt_data_dim + 7) / 8) * 8;
    ;
  }
  // 解压阶段的 smem（以 uint8_t 个数计）：
  // 存放打包后的 mantissa bytes，再加一个 sentinel byte
  static size_t GetDecompressSmemDim(size_t opt_data_dim) {
    size_t extra_dim = GetExtraDataDim(opt_data_dim);
    size_t bytes_capacity = extra_dim * 2;
    return bytes_capacity + 1;
  }
};

}  // namespace embedding
#endif