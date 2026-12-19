#pragma once
#if defined(HELIOS_WITH_TENSORFLOW) && HELIOS_WITH_TENSORFLOW
#ifndef NPU_POOLING_FORWARD_H_
#define NPU_POOLING_FORWARD_H_

#define EIGEN_USE_GPU

#include "helios/compat.h"
#include <cstdint>
#include <unsupported/Eigen/CXX11/Tensor>
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/stream_executor/stream.h"

// TODO: refractor these parameters
#define BLOCK_READ_EMB_ 32
#define EMB_DIM_UPPER_BOUND_ 256
// #define EMB_DIM_MAX_ 1024
#define TILE_INDICES_ 16
#define GRID_DIM_ 4096
#define BLOCK_DIM_ 512
#define ITER(x, y) (x + y - 1) / y

// The number of streams should not be set too large (e.g. above 8), it will
// cause data dependency issue.
#define STREAM_COUNT 4

#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

namespace lagrange {

using NPUDevice = Eigen::GpuDevice;

template <typename Device, typename DATA_TYPE, int EMB_DIM_UPPER_BOUND,
          int BLOCK_READ_EMB, int TILE_INDICES>
struct NpuPoolingForwardFunctor {
  void operator()(const Device& d, const tensorflow::Tensor* emb_table,
                  const tensorflow::Tensor* edge_in,
                  const tensorflow::Tensor* edge_out,
                  tensorflow::Tensor* pooling_table, const int total_dims);
};

template <typename Device, typename T>
struct InitFunctor {
  void operator()(const Device& d, const T num, T* array, const int64_t size);
};

#if HELIOS_WITH_TENSORFLOW
template <typename DATA_TYPE>
struct NpuPoolingForwardFunctor<NPUDevice, DATA_TYPE, EMB_DIM_UPPER_BOUND_,
                                BLOCK_READ_EMB_, TILE_INDICES_> {
  void operator()(const NPUDevice& d, const tensorflow::Tensor* emb_table,
                  const tensorflow::Tensor* edge_in,
                  const tensorflow::Tensor* edge_out,
                  tensorflow::Tensor* pooling_table, const int total_dims);
};
template <typename T>
struct InitFunctor<NPUDevice, T> {
  void operator()(const NPUDevice& d, const T num, T* array,
                  const int64_t size);
};
#endif

}  // namespace lagrange

#endif  // NPU_POOLING_FORWARD_H_
#endif
