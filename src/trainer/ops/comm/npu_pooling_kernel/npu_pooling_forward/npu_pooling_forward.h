#pragma once

#include "helios/compat.h"
#include "../fastAtomicAdd/fastAtomicAdd.h"
#include "../kernel_macros/kernel_macros.h"

namespace lagrange {

template <typename T>
__global__ void init_kernel(const T num, T *array, const int64_t size) {
  const int64_t total_threads = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t iter_b = ITER(size, total_threads);
  const int64_t iter_b_uint2 = ITER(iter_b, 2);
  int64_t i = 0;
#pragma unroll
  for (int64_t i = 0; i < iter_b; i++) {
    const int64_t thread_offset =
        i * total_threads + (blockIdx.x * blockDim.x) + threadIdx.x;
    if (thread_offset >= size) break;
    array[thread_offset] = num;
  }
}

// CANN's host bfloat16 proxy cannot be copied into a by-value launch argument.
// The supplemental launcher carries its exact bits, then initializes on device.
__global__ void init_bfloat16_bits_kernel(const uint16_t num_bits,
                                          __nv_bfloat16* array,
                                          const int64_t size) {
  union { uint16_t bits; __nv_bfloat16 value; } num;
  num.bits = num_bits;
  const int64_t total_threads = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t iter_b = ITER(size, total_threads);
  for (int64_t i = 0; i < iter_b; i++) {
    const int64_t thread_offset =
        i * total_threads + blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_offset >= size) break;
    array[thread_offset] = num.value;
  }
}

// ctypes has no native half scalar ABI. This supplemental launch carries the
// same 16-bit representation while leaving init_kernel<half> available to C++.
__global__ void init_half_bits_kernel(const uint16_t num_bits, __half* array,
                                      const int64_t size) {
  union { uint16_t bits; __half value; } num;
  num.bits = num_bits;
  const int64_t total_threads = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t iter_b = ITER(size, total_threads);
  for (int64_t i = 0; i < iter_b; i++) {
    const int64_t thread_offset =
        i * total_threads + blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_offset >= size) break;
    array[thread_offset] = num.value;
  }
}

// TODO: check bank conflict
// TODO: Perf
// NOTE: the first dim of emb table and row_ids are used to padding.
template <typename DATA_TYPE, int BLOCK_READ_EMB, int TILE_INDICES>
__global__ void __attribute__((launch_bounds(512, 2)))
    npu_pooling_forward_kernel(const DATA_TYPE *__restrict__ emb_table,
                               const int *__restrict__ edge_in,
                               const int *__restrict__ edge_out,
                               DATA_TYPE *__restrict__ pooling_table,
                               const int64_t emb_dim, const int edge_length) {
  // the thread block size used to read indices in a tile: (block_read_indices,
  // BLOCK_READ_EMB)
  const int block_read_indices = blockDim.x / BLOCK_READ_EMB;
  // In row_ids/indice_values array, for each block, traverse times.
  const int iter_indices_block = ITER(edge_length, TILE_INDICES);
  // In one tile, for each thread, traverse times.
  const int iter_indices_thread = ITER(TILE_INDICES, block_read_indices);
  // In one emb, for each thread, traverse times.
  const int64_t iter_emb = ITER(emb_dim, BLOCK_READ_EMB);

  int64_t indice_value = 0;
  int64_t row_id = 0;

#pragma unroll
  for (int b = 0; b < iter_indices_block; b++) {
    const int block_offset_indices =
        (b * gridDim.x + blockIdx.x) * TILE_INDICES;
    if (block_offset_indices >= edge_length) {
      return;
    }

    const int end = min(block_offset_indices + TILE_INDICES, edge_length);

#pragma unroll
    for (int i = 0; i < iter_indices_thread; i++) {
      const int thread_idx_indices =
          i * block_read_indices + threadIdx.x / BLOCK_READ_EMB;
      const int indice_idx = block_offset_indices + thread_idx_indices;
      if (indice_idx >= end) break;
      indice_value = edge_in[indice_idx] * emb_dim;
      row_id = edge_out[indice_idx] * emb_dim;
#pragma unroll
      for (int64_t j = 0; j < iter_emb; j++) {
        const int64_t thread_idx_emb =
            j * BLOCK_READ_EMB + threadIdx.x % BLOCK_READ_EMB;
        if (thread_idx_emb >= emb_dim) break;
        const int64_t emb_idx = indice_value + thread_idx_emb;
        // const int pooling_idx = row_id + thread_idx_emb;
        fastAtomicAdd(reinterpret_cast<DATA_TYPE *>(pooling_table + row_id),
                      thread_idx_emb, emb_dim,
                      static_cast<DATA_TYPE>(emb_table[emb_idx]));
      }
    }
  }
}

}  // namespace lagrange
