#pragma once
#include <algorithm>

#include "helios/compat.h"
#include "../fastAtomicAdd/fastAtomicAdd.h"
#include "../kernel_macros/kernel_macros.h"

namespace lagrange {

__global__ void generate_assign_edges_kernel(int* edge_in_for_assign,
                                             int* edge_out_for_assign,
                                             const int* edge_in,
                                             const int* edge_out,
                                             const int ufid_cnts, int* counter,
                                             const int edge_in_length) {
  const int iter_b = ITER(edge_in_length, gridDim.x * blockDim.x);
  for (int i = 0; i < iter_b; i++) {
    const int thread_offset =
        (i * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread_offset >= edge_in_length) break;
    const int val_in = edge_in[thread_offset];
    const int val_out = edge_out[thread_offset];
    if (atomicCAS(edge_in_for_assign + val_in, INVALID_EDGE, val_in) ==
        INVALID_EDGE) {
      edge_out_for_assign[val_in] = val_out;
      if (atomicAdd(counter, 1) >= ufid_cnts - 1) return;
    }
  }
}

template <typename DATA_TYPE, int BLOCK_READ_EMB, int TILE_INDICES>
__global__ void npu_pooling_backward_kernel(
    const DATA_TYPE* __restrict__ grad_table, const int* __restrict__ edge_in,
    const int* __restrict__ edge_out, DATA_TYPE* __restrict__ pooling_table,
    const int64_t emb_dim, const int edge_length) {
  const int block_read_indices = blockDim.x / BLOCK_READ_EMB;
  // assert(block_read_indices * BLOCK_READ_EMB == blockDim.x);
  const int64_t iter_emb = ITER(emb_dim, BLOCK_READ_EMB);
  const int iter_indices_block = ITER(edge_length, TILE_INDICES);
  const int iter_indices_thread = ITER(TILE_INDICES, block_read_indices);
  int64_t indice_value = 0;
  int64_t row_id = 0;

  static_assert(BLOCK_READ_EMB >= 4, "BLOCK_READ_EMB must be >= 4");

#pragma unroll
  for (int b = 0; b < iter_indices_block; b++) {
    const int block_offset_indices =
        (b * gridDim.x + blockIdx.x) * TILE_INDICES;
    if (block_offset_indices >= edge_length) {
      return;
    }
    const int end = (block_offset_indices + TILE_INDICES > edge_length)
                        ? edge_length
                        : (block_offset_indices + TILE_INDICES);

// Now, all the threads in the same block can read emb data from buffer in smem.
#pragma unroll
    for (int i = 0; i < iter_indices_thread; i++) {
      const int thread_idx_indices =
          i * block_read_indices + threadIdx.x / BLOCK_READ_EMB;
      const int indice_idx = block_offset_indices + thread_idx_indices;
      // note the border should be end rather than emb_indices_size
      if (indice_idx >= end) break;
      indice_value = edge_in[indice_idx] * emb_dim;
      row_id = edge_out[indice_idx] * emb_dim;
#pragma unroll
      for (int64_t j = 0; j < iter_emb; j++) {
        const int64_t thread_idx_emb =
            j * BLOCK_READ_EMB + threadIdx.x % BLOCK_READ_EMB;
        if (thread_idx_emb >= emb_dim) break;
        const int64_t pooling_idx = row_id + thread_idx_emb;
        fastAtomicAdd(
            reinterpret_cast<DATA_TYPE*>(pooling_table + indice_value),
            thread_idx_emb, emb_dim,
            static_cast<DATA_TYPE>(grad_table[pooling_idx]));
      }
    }
  }
}

}  // namespace lagrange
