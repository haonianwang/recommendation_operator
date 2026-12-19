#pragma once
#if defined(HELIOS_WITH_TENSORFLOW) && HELIOS_WITH_TENSORFLOW
#ifndef NPU_POOLING_BACKWARD_H_
#define NPU_POOLING_BACKWARD_H_

#include "../npu_pooling_forward/npu_pooling_forward.h"

#include <unsupported/Eigen/CXX11/Tensor>
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/stream_executor/stream.h"

namespace lagrange {

using NPUDevice = Eigen::GpuDevice;

template <typename Device, typename DATA_TYPE, int EMB_DIM_UPPER_BOUND,
          int BLOCK_READ_EMB, int TILE_INDICES>
struct NpuPoolingBackwardFunctor {
  void operator()(const Device& d, const tensorflow::Tensor* grad_table,
                  const tensorflow::Tensor* edge_in,
                  const tensorflow::Tensor* edge_out,
                  tensorflow::Tensor* pooling_table);
};

template <typename Device>
struct GenerateAssignEdgesFunctor {
  void operator()(const Device& d,
                  tensorflow::Tensor* pooling_edge_in_for_assign,
                  tensorflow::Tensor* pooling_edge_out_for_assign,
                  const tensorflow::Tensor* edge_in,
                  const tensorflow::Tensor* edge_out, const int ufid_cnts);
};

#if HELIOS_WITH_TENSORFLOW
template <typename DATA_TYPE>
struct NpuPoolingBackwardFunctor<NPUDevice, DATA_TYPE, EMB_DIM_UPPER_BOUND_,
                                 BLOCK_READ_EMB_, TILE_INDICES_> {
  void operator()(const NPUDevice& d, const tensorflow::Tensor* grad_table,
                  const tensorflow::Tensor* edge_in,
                  const tensorflow::Tensor* edge_out,
                  tensorflow::Tensor* pooling_table);
};

template <>
struct GenerateAssignEdgesFunctor<NPUDevice> {
  void operator()(const NPUDevice& d,
                  tensorflow::Tensor* pooling_edge_in_for_assign,
                  tensorflow::Tensor* pooling_edge_out_for_assign,
                  const tensorflow::Tensor* edge_in,
                  const tensorflow::Tensor* edge_out, const int ufid_cnts);
};

#endif

}  // namespace lagrange

#endif  // NPU_POOLING_BACKWARD_H_
#endif
