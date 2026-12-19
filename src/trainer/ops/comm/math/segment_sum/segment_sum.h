#pragma once
#include "helios/compat.h"
#include <cstdint>
#ifndef HELIOS_ENABLE_FP64
#define HELIOS_ENABLE_FP64 1
#endif
#if HELIOS_ENABLE_FP64
#include "helios/fp64.h"
#endif
#if defined(HELIOS_WITH_TENSORFLOW) && HELIOS_WITH_TENSORFLOW
#define EIGEN_USE_GPU
#include <unsupported/Eigen/CXX11/Tensor>
#endif
namespace lagrange { namespace dandelion {
template <typename T, typename Index, int OuterDimTileSize>
__global__ void UnsortedSegmentRegCachedKernel(
    const int64_t input_outer_dim_size, const int64_t inner_dim_size,
    const int64_t output_outer_dim_size, const Index* segment_ids,
    const T* input, T* output, const int64_t total_stripe_count);
#if defined(HELIOS_WITH_TENSORFLOW) && HELIOS_WITH_TENSORFLOW
template <typename T, typename Index, int OuterDimTileSize>
void UnsortedSegmentRegCached(const Eigen::GpuDevice& d,
    const int64_t input_outer_dim_size, const int64_t inner_dim_size,
    const int64_t output_outer_dim_size, const Index* segment_ids,
    const T* input, T* output, const int64_t total_stripe_count);
template <typename T>
void InitValue(const Eigen::GpuDevice& d, const int64_t output_size, T* output);
#endif
} }  // namespace lagrange::dandelion
