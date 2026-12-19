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
struct ApplyFTML {
  void operator()(const Device& device, typename TTypes<T>::Flat weights,
                  typename TTypes<T>::Flat vs, typename TTypes<T>::Flat ds,
                  typename TTypes<T>::Flat zs,
                  typename TTypes<T>::Flat beta1_power,
                  typename TTypes<T>::Flat beta2_power,
                  typename TTypes<T>::ConstScalar lr,
                  typename TTypes<T>::ConstScalar beta1,
                  typename TTypes<T>::ConstScalar beta2,
                  typename TTypes<T>::ConstScalar weight_decay,
                  typename TTypes<T>::ConstScalar epsilon,
                  typename TTypes<T>::ConstFlat grads, int nan_log_interval);
};

}  // namespace tensorflow
}  // namespace byted_optimizer

#endif  // HELIOS_WITH_TENSORFLOW
