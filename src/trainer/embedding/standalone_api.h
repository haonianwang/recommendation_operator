#pragma once
#include "helios/compat.h"
#include "helios/curand_compat.h"
#include "trainer/optimizer/cuda/common/cuda_optimizer/cuda_optimizer.h"
#include "core/storage/npu/chunk_store_npu/chunk_store_npu_device.h"
#if !HELIOS_WITH_ERDOS
namespace embedding {
using StandaloneAdaCountOptimizer = optimizer::AscendOptimizer<
    optimizer::AdaCountConfig, float, optimizer::AdaCountCUDAImpl, 1>;
using StandaloneSGDOptimizer = optimizer::AscendOptimizer<
    optimizer::SGDConfig, float, optimizer::SGDCUDAImpl, 0>;
}
// Standalone launch API. SDK mode uses the original Erdos host classes.
// blocks/threads and shared buffers follow the archived CUDA launch contract.
extern "C" void helios_k_init_embedding(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::StandaloneAdaCountOptimizer* opt,
    const embedding::OffsetT* empty_indices, size_t empty_num,
    const int32_t* filter_masks, int chunk_row_bytes,
    optimizer::EmbeddingSliceMeta emb_slice_meta, float* embedding_out,
    curandState* state);
extern "C" void helios_k_read_embedding(
    void* stream, uint32_t blocks, uint32_t threads, size_t shared_bytes,
    embedding::StandaloneAdaCountOptimizer* opt,
    optimizer::EmbeddingSliceMeta emb_slice_meta,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t ufid_num,
    const embedding::OffsetT* hvi, const int64_t* row_offsets,
    const int64_t* positions, float* embedding_out, bool skip_all);
extern "C" void helios_k_update_embedding(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::StandaloneAdaCountOptimizer* opt,
    optimizer::EmbeddingSliceMeta emb_slice_meta,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t ufid_num,
    const embedding::OffsetT* hvi, const int64_t* row_offsets,
    const int64_t* positions, const embedding::FIDTsT* fid_ts,
    const embedding::FIDStatT* fid_stats, const embedding::CountT* fid_count,
    const float* grads, optimizer::UpdateKernelParams params,
    const float* has_nan_inf_in_grad, uint32_t* update_nan_flag);
extern "C" void helios_k_init_embedding_sgd(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::StandaloneSGDOptimizer* opt,
    const embedding::OffsetT* empty_indices, size_t empty_num,
    const int32_t* filter_masks, int chunk_row_bytes,
    optimizer::EmbeddingSliceMeta emb_slice_meta, float* embedding_out,
    curandState* state);
extern "C" void helios_k_read_embedding_sgd(
    void* stream, uint32_t blocks, uint32_t threads, size_t shared_bytes,
    embedding::StandaloneSGDOptimizer* opt,
    optimizer::EmbeddingSliceMeta emb_slice_meta,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t ufid_num,
    const embedding::OffsetT* hvi, const int64_t* row_offsets,
    const int64_t* positions, float* embedding_out, bool skip_all);
extern "C" void helios_k_update_embedding_sgd(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::StandaloneSGDOptimizer* opt,
    optimizer::EmbeddingSliceMeta emb_slice_meta,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t ufid_num,
    const embedding::OffsetT* hvi, const int64_t* row_offsets,
    const int64_t* positions, const embedding::FIDTsT* fid_ts,
    const embedding::FIDStatT* fid_stats, const embedding::CountT* fid_count,
    const float* grads, optimizer::UpdateKernelParams params,
    const float* has_nan_inf_in_grad, uint32_t* update_nan_flag);
extern "C" void helios_k_gather(void* stream, uint32_t blocks,
                                 uint32_t threads,
                                 embedding::ChunkStoreNPUMeta chunk_meta,
                                 size_t hvi_num, const embedding::OffsetT* hvi,
                                 int8_t* embedding_out);
extern "C" void helios_k_scatter_update(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t hvi_num,
    const embedding::OffsetT* hvi, const int8_t* embedding_in);
extern "C" void helios_k_gather_tf32(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t float_num,
    size_t extra_num, size_t smem_num, size_t hvi_num,
    const embedding::OffsetT* hvi, float* embedding_out,
    unsigned long long base_seed);
extern "C" void helios_k_scatter_update_tf32(
    void* stream, uint32_t blocks, uint32_t threads,
    embedding::ChunkStoreNPUMeta chunk_meta, size_t float_num,
    size_t extra_num, size_t smem_num, size_t hvi_num,
    const embedding::OffsetT* hvi, float* embedding_in);
extern "C" void helios_k_compress_init_value_tf32(
    void* stream, uint32_t blocks, uint32_t threads, float* embedding_data,
    const embedding::OffsetT* empty_indices, size_t float_num,
    size_t extra_num, size_t smem_num);
extern "C" void helios_k_curand_init(void* stream, uint32_t blocks,
                                      uint32_t threads, int seed,
                                      curandState* state);

#endif
