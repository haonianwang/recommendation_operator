#pragma once
#if HELIOS_WITH_TENSORFLOW

#if HELIOS_WITH_ERDOS
#include "erdos/trainer/common/utils/tensorflow_logging_macro.h"
#endif

#include <tensorflow/core/framework/tensor_types.h>
#include <unsupported/Eigen/CXX11/Tensor>

using tensorflow::TTypes;

namespace byted_optimizer {
namespace tensorflow {

template <typename Device, typename T>
struct ApplyRMSPropV2Lamb {
  void operator()(const Device& d, typename TTypes<T>::Flat weights,
                  typename TTypes<T>::Flat vs,
                  typename TTypes<T>::ConstScalar lr,
                  typename TTypes<T>::ConstScalar beta2,
                  typename TTypes<T>::ConstScalar epsilon,
                  typename TTypes<T>::ConstScalar weight_decay,
                  typename TTypes<bool>::ConstScalar ignore_zero_grad,
                  typename TTypes<T>::ConstScalar lamb_max_ratio,
                  typename TTypes<T>::ConstScalar lamb_eps,
                  typename TTypes<T>::ConstFlat grads, int nan_log_interval);
};

}  // namespace tensorflow
}  // namespace byted_optimizer

#endif  // HELIOS_WITH_TENSORFLOW
