#include "helios/compat.h"
#ifndef NPU_TRANSPOSE_H
#define NPU_TRANSPOSE_H


#include <stdint.h>




#define STREAM_COUNT 4

#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

namespace lagrange {

template <typename DATA_TYPE>
__global__ void npu_transpose(const DATA_TYPE *A, const int32_t *src,
                              const int32_t *dst, int32_t n, int32_t k,
                              DATA_TYPE *B);

template <typename DATA_TYPE>
__global__ void npu_transpose_v2(const DATA_TYPE *__restrict__ A,
                                 const size_t *__restrict__ src_block_offset,
                                 const size_t *__restrict__ dst_block_offset,
                                 const size_t *__restrict__ block_copy_size,
                                 DATA_TYPE *__restrict__ B);
// template <typename Device, typename T>
// struct NpuTranspose {
//   void operator()(const Device &d, const DATA_TYPE *A, const int32_t *row,
//                   const int32_t *col, const int32_t *len_row,
//                   const int32_t *len_col, const int32_t n, const int32_t k,
//                   DATA_TYPE *B);
// };

}  // namespace lagrange
#endif
