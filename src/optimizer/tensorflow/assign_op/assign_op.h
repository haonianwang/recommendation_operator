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
struct ApplyAssign {
  void operator()(const Device& d, typename TTypes<T>::Flat weights,
                  typename TTypes<T>::ConstFlat grads, int nan_log_interval);
};

}  // namespace tensorflow
}  // namespace byted_optimizer

#endif  // HELIOS_WITH_TENSORFLOW
