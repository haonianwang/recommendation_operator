#include "helios/compat.h"
#ifndef UNPACK_ALLGATHER_KERNEL_CUH_
#define UNPACK_ALLGATHER_KERNEL_CUH_



namespace lagrange {

struct SegmentDescriptor {
  long long src_offset;
  long long len;
  long long dest_tensor_id;
  long long dest_offset_in_float_in_dst_tensor;
};

// Kernel declaration
__global__ void unpack_allgather_kernel(
    const float* global_packed,  // Input: The large, contiguous packed tensor
                                 // from all ranks
    float** flat_vars_out,   // Output: Array of pointers, each to a separate
                             // output tensor for a variable
    const int* d_var_sizes,  // Input: Array storing the size (element count) of
                             // each variable's segment within a single rank
    const long long* d_input_rank_offsets,   // Input: Array storing the global
                                             // starting offset of each rank's
                                             // data block within global_packed
    const int* d_input_var_offsets_in_rank,  // Input: Array storing the offset
                                             // of each variable's data relative
                                             // to the start of its rank's block
    int num_vars,   // Input: The total number of distinct variables
    int world_size  // Input: The total number of ranks (e.g., MPI world size)
);

// Segment-based kernel declaration
__global__ void unpack_allgather_with_segments_kernel(
    const float* input_tensor, float** output_tensors,
    const SegmentDescriptor* segments, int num_segments);

__global__ void unpack_allgather_add_with_segments_kernel(
    const float* input_tensor, float** output_tensors,
    const SegmentDescriptor* segments, int num_segments);

}  // namespace lagrange

#endif  // UNPACK_ALLGATHER_KERNEL_CUH_
