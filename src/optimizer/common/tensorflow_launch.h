#pragma once
#if HELIOS_WITH_TENSORFLOW
#define EIGEN_USE_GPU
#include <tensorflow/core/framework/register_types.h>
#include <tensorflow/core/framework/tensor_types.h>
#include <tensorflow/core/kernels/training_ops.h>
#include <unsupported/Eigen/CXX11/Tensor>
#include <acl/acl.h>
#include <limits>
#include <stdexcept>
typedef Eigen::GpuDevice NPUDevice;
using tensorflow::TTypes;
struct HeliosLaunchConfig { int block_count; int thread_per_block; };
template <typename Device>
inline HeliosLaunchConfig GetHeliosLaunchConfig(int32_t count, const Device&) {
  return {(count + 255) / 256, 256};
}
#define HELIOS_ACL_CHECK(expr) do { if ((expr) != ACL_SUCCESS) \
  throw std::runtime_error("Helios Ascend Runtime allocation or synchronization failed"); } while (false)
#endif
