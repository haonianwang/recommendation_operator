#pragma once

#if HELIOS_WITH_ERDOS

#define EIGEN_USE_GPU

#include "helios/curand_compat.h"
#include "erdos/trainer/embedding/core/framework/allocator.h"
#include "erdos/trainer/embedding/core/framework/profiler.h"
#include "erdos/trainer/embedding/core/storage/chunk_store_device.h"

DECLARE_int32(hybrid_npu_chunk_rows);

namespace embedding {

template <typename StoreT, typename ComputeT>
class EmbeddingStoreNPU;

template <typename StoreT, typename ComputeT = float>
EmbeddingStoreNPU<StoreT, ComputeT>& GetEmbeddingStoreNPU();

void SetUpdateKernelSharedMemorySize();

class ChunkStoreNPU final : public ChunkStore {
 public:
  explicit ChunkStoreNPU(int fcb_index, const EmbeddingMeta* emb_meta,
                         int store_t_byte, size_t chunk_row_bytes,
                         embedding::Allocator* npu_allocator,
                         embedding::Allocator* host_allocator)
      : fcb_index_(fcb_index),
        emb_meta_(emb_meta),
        dim_size_(emb_meta->opt_data_dim()),
        store_t_byte_(store_t_byte),
        chunk_row_bytes_(chunk_row_bytes),
        chunk_rows_(FLAGS_hybrid_npu_chunk_rows),
        chunk_count_(0),
        total_rows_(0),
        capacity_(0),
        device_data_vec_(nullptr),
        npu_allocator_(npu_allocator),
        host_allocator_(host_allocator) {}

  size_t chunk_row_bytes() const override { return chunk_row_bytes_; }

  size_t size() const override { return total_rows_; }

  size_t capacity() const override { return capacity_; }

  int dimension() const override { return dim_size_; }

  int store_t_byte() const override { return store_t_byte_; }

  void* embedding_start(IndexT row_index) override { return nullptr; }

  EmbedExtraData* embed_extra_data(IndexT row_index) override {
    return nullptr;
  }

  void gather(IndexT index, void* embedding_dst) override {
    NotImplementedFunction("ChunkStoreNPU::gather");
  }

  void expand(size_t min_chunk_rows);

  /**
   * Swap hot embedding into ChunkStore and cold embedding out to CPU
   * @param hvi_swap_in offsets of embedding to swap in
   * @param embedding_swap_in embedding to swap in
   * @param hvi_swap_out offsets of embedding to swap out
   * @param embedding_swap_out embedding to swap out
   */
  template <typename StoreT, AmpType kAmpType = AmpType::FP32>
  void swap_embedding(size_t swap_in_num,             //
                      const OffsetT* hvi_swap_in,     //
                      const void* embedding_swap_in,  //
                      size_t swap_out_num,            //
                      const OffsetT* hvi_swap_out,    //
                      void* embedding_swap_out);

  template <typename StoreT, AmpType kAmpType = AmpType::FP32>
  void swap_embedding_unsafe(size_t swap_in_num,             //
                             const OffsetT* hvi_swap_in,     //
                             const void* embedding_swap_in,  //
                             size_t swap_out_num,            //
                             const OffsetT* hvi_swap_out,    //
                             void* embedding_swap_out);

  /**
   * read embedding from ChunkStore without missing
   * @tparam StoreT chunk_store dtype
   * @tparam ComputeT embedding dtype
   * @param csr FID list
   * @param hvi offsets of embedding to read
   * @param embedding embedding to read
   */
  template <typename StoreT, typename ComputeT>
  void read_embedding(size_t unique_fid_num,       //
                      const int64_t* row_offsets,  //
                      const int64_t* positions,    //
                      const OffsetT* hvi,          //
                      ComputeT* embedding);

  /**
   * update/optimize embedding in ChunkStore through gradients
   * @tparam StoreT chunk_store dtype
   * @tparam ComputeT grad dtype
   * @param csr FID list
   * @param hvi offsets of embedding to update/optimize
   * @param grad gradients to optimize embedding
   */
  template <typename StoreT, typename ComputeT>
  void update_embedding(size_t unique_fid_num,       //
                        int rank_num,                //
                        const int64_t* row_offsets,  //
                        const int64_t* positions,    //
                        const FIDTsT* fid_ts,        //
                        const FIDStatT* fid_stats,   //
                        const CountT* fid_count,     //
                        const OffsetT* hvi,          //
                        const ComputeT* grads,       //
                        const float* has_nan_inf_in_grad,
                        uint32_t* update_nan_flag);

  template <typename StoreT, typename ComputeT,
            AmpType kAmpType = AmpType::FP32>
  void fill_empty_values(size_t grid_size,              //
                         size_t block_size,             //
                         const OffsetT* empty_indices,  //
                         size_t empty_num,              //
                         const int32_t* filter_masks,   //
                         ComputeT* d_embeddings,        //
                         curandState* dev_states);

  /**
   * export embedding from ChunkStore
   * @tparam StoreT chunk_store dtype
   * @param hvi offsets of embedding to read
   * @param embedding embedding to read
   */
  template <typename StoreT, AmpType kAmpType = AmpType::FP32>
  void export_embedding(size_t hvi_num,      //
                        const OffsetT* hvi,  //
                        void* embedding);
  template <typename StoreT, AmpType kAmpType = AmpType::FP32>
  void export_embedding_unsafe(size_t hvi_num,      //
                               const OffsetT* hvi,  //
                               void* embedding);

  template <typename StoreT>
  void copy_embedding_to_host(void* embedding);

  void clear() override;

 private:
  const int fcb_index_;
  const EmbeddingMeta* emb_meta_;
  const int dim_size_;
  const int store_t_byte_;
  const size_t chunk_row_bytes_;
  const size_t chunk_rows_;
  size_t chunk_count_;
  size_t total_rows_;
  size_t capacity_;
  std::vector<void*> data_vec_;
  void** device_data_vec_;
  std::mutex mu_;
  embedding::Allocator* npu_allocator_;
  embedding::Allocator* host_allocator_;
};

template <typename StoreT, typename ComputeT = float>
class EmbeddingStoreNPU final : public EmbeddingStoreDevice<StoreT, ComputeT> {
 public:
  EmbeddingStoreNPU();

  void CreateChunkStore(int fcb_index) override;

  void Expand(const std::vector<int>& fcb_indices,  //
              const std::vector<size_t>& total_fid_nums) override;

  void Clear() override;

  void FillEmptyValues(int fcb_num,                 //
                       const int32_t* fcb_indices,  //
                       ComputeT** h_embeddings) override {}

  void FillEmptyValues(int fcb_num,                         //
                       const int32_t* fcb_indices,          //
                       const OffsetT** empty_indices_list,  //
                       const size_t* empty_nums,            //
                       const int32_t** filter_masks_list,   //
                       ComputeT** d_embeddings) override;

  void SwapEmbedding(int fcb_num,                      //
                     const int32_t* fcb_indices,       //
                     const size_t* swap_in_nums,       //
                     const OffsetT** hvi_swap_ins,     //
                     const void** embedding_swap_ins,  //
                     const size_t* swap_out_nums,      //
                     const OffsetT** hvi_swap_outs,    //
                     void** embedding_swap_outs,
                     const size_t* empty_nums,  // For mlu TF32
                     const embedding::OffsetT** empty_indices_list) override;

  void SwapEmbeddingUnsafe(
      int fcb_num,                      //
      const int32_t* fcb_indices,       //
      const size_t* swap_in_nums,       //
      const OffsetT** hvi_swap_ins,     //
      const void** embedding_swap_ins,  //
      const size_t* swap_out_nums,      //
      const OffsetT** hvi_swap_outs,    //
      void** embedding_swap_outs,       //
      const size_t* empty_nums,         // For mlu TF32
      const embedding::OffsetT** empty_indices_list) override;

  void ReadEmbedding(int fcb_num,                       //
                     const int32_t* fcb_indices,        //
                     const size_t* ufid_num_list,       //
                     const int64_t** row_offsets_list,  //
                     const int64_t** positions_list,    //
                     const OffsetT** hvi_list,          //
                     ComputeT* embedding_out) override;

  void UpdateEmbedding(int fcb_num,                       //
                       int rank_num,                      //
                       const int32_t* fcb_indices,        //
                       const size_t* ufid_num_list,       //
                       const int64_t** row_offsets_list,  //
                       const int64_t** positions_list,    //
                       const FIDTsT** fid_ts_list,        //
                       const FIDStatT** fid_stats_list,   //
                       const CountT** fid_count_list,     //
                       const OffsetT** hvi_list,          //
                       const ComputeT* grads,             //
                       const float* has_nan_inf_in_grad) override;

  void ExportEmbeddingUnsafe(int fcb_num,                 //
                             const int32_t* fcb_indices,  //
                             const size_t* hvi_nums,      //
                             OffsetT** h_hvi_list,        //
                             OffsetT** d_hvi_list,        //
                             void** h_embedding_list,     //
                             void** d_embedding_list,
                             bool is_compressed) override;

  void ExportEmbedding(int fcb_num,                 //
                       const int32_t* fcb_indices,  //
                       const size_t* hvi_nums,      //
                       OffsetT** h_hvi_list,        //
                       OffsetT** d_hvi_list,        //
                       void** h_embedding_list,     //
                       void** d_embedding_list, bool is_compressed) override;

  void CopyEmbeddingToHost(int fcb_num, const int32_t* fcb_indices,
                           void** embedding_list) override;

  size_t GetAllocatedMemorySize(int fcb_idx) const override {
    return chunk_store_list_[fcb_idx]->GetAllocatedMemorySize();
  }

  size_t GetAllocatedMemorySize() const override {
    size_t ret = 0;
    for (auto&& chunk_store : chunk_store_list_) {
      ret += chunk_store->GetAllocatedMemorySize();
    }
    return ret;
  }

  void EmitGPUMemoryMetrics() const override {
    if (ShouldEmitMetrics()) {
      for (int fcb_idx = 0; fcb_idx < chunk_store_list_.size(); fcb_idx++) {
        auto* chunk = chunk_store_list_[fcb_idx];
        EmitFCBundleStat(fcb_idx, chunk->dimension(), "npu_mem",
                         chunk->GetAllocatedMemorySize());
      }
    }
  }

 private:
  static void UpdateNanCallback(void* user_data);

  std::vector<ChunkStoreNPU*> chunk_store_list_;
  std::mutex mu_;
  int grid_size_ = 1024;
  int block_size_ = 1024;
  curandState* dev_states_;
  uint32_t* update_nan_flag_dev_ = nullptr;
  uint32_t* update_nan_flag_host_ = nullptr;
};

}  // namespace embedding

#endif
