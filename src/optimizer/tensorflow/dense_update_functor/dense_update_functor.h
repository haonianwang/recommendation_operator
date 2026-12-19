#pragma once
#if HELIOS_WITH_TENSORFLOW

#define EIGEN_USE_THREADS

#if HELIOS_WITH_ERDOS
#include "erdos/trainer/common/utils/tensorflow_logging_macro.h"
#endif

#include <tensorflow/core/framework/op_kernel.h>
#include <tensorflow/core/framework/tensor_types.h>
#include <unsupported/Eigen/CXX11/Tensor>

typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice NPUDevice;

using tensorflow::TTypes;

namespace byted_optimizer {
namespace tensorflow {

enum DenseUpdateType { ADD, SUB, ASSIGN };

template <typename Device, typename T, DenseUpdateType OP>
struct DenseUpdate {
  void operator()(const Device& d, typename TTypes<T>::Flat params,
                  typename TTypes<T>::ConstFlat update);
};

template <typename T>
struct DenseUpdate<CPUDevice, T, ADD> {
  void operator()(const CPUDevice& d, typename TTypes<T>::Flat params,
                  typename TTypes<T>::ConstFlat update) {
    params.device(d) += update;
  }
};

template <typename T>
struct DenseUpdate<CPUDevice, T, SUB> {
  void operator()(const CPUDevice& d, typename TTypes<T>::Flat params,
                  typename TTypes<T>::ConstFlat update) {
    params.device(d) -= update;
  }
};

template <typename T>
struct DenseUpdate<CPUDevice, T, ASSIGN> {
  void operator()(const CPUDevice& d, typename TTypes<T>::Flat params,
                  typename TTypes<T>::ConstFlat update) {
    params.device(d) = update;
  }
};

}  // end namespace tensorflow
}  // end namespace byted_optimizer

#endif  // HELIOS_WITH_TENSORFLOW
