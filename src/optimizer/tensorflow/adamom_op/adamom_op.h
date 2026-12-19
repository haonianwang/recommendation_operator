#pragma once
#if HELIOS_WITH_TENSORFLOW

#if HELIOS_WITH_ERDOS
#include "erdos/trainer/common/utils/tensorflow_logging_macro.h"
#endif

#include <tensorflow/core/framework/tensor_types.h>
#include <unsupported/Eigen/CXX11/Tensor>
// #include <tensorflow/core/lib/core/status.h>
// #include <tensorflow/core/platform/types.h>

using tensorflow::TTypes;

namespace byted_optimizer {
namespace tensorflow {

template <typename Device, typename T>
struct ApplyAdaMom {
  void operator()(const Device& d, typename TTypes<T>::Flat weights,
                  typename TTypes<T>::Flat ms, typename TTypes<T>::Flat vs,
                  typename TTypes<T>::Flat v_bias_corrections,
                  typename TTypes<T>::ConstScalar lr,
                  typename TTypes<T>::ConstScalar beta1,
                  typename TTypes<T>::ConstScalar beta2,
                  typename TTypes<T>::ConstScalar epsilon,
                  typename TTypes<T>::ConstScalar weight_decay,
                  typename TTypes<T>::ConstFlat grads, int nan_log_interval);
};

}  // namespace tensorflow
}  // namespace byted_optimizer

#endif  // HELIOS_WITH_TENSORFLOW
