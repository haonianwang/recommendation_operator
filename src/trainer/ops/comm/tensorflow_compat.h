#pragma once
#if defined(HELIOS_WITH_TENSORFLOW) && HELIOS_WITH_TENSORFLOW
#include "helios/compat.h"
#include "acl/acl.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/util/gpu_launch_config.h"
namespace lagrange {
template <typename T> struct tf_to_nv_type { using nv_type = T; };
template <> struct tf_to_nv_type<Eigen::half> { using nv_type = __half; };
template <> struct tf_to_nv_type<tensorflow::bfloat16> { using nv_type = __nv_bfloat16; };
}  // namespace lagrange
#endif
