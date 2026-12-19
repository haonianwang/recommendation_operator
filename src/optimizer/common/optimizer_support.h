#pragma once

#include "helios/compat.h"
#include "helios/fp64.h"
#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <type_traits>

// These definitions only make the supplied kernel sources independently
// verifiable. They do not assert ABI compatibility with an absent Erdos SDK.
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"

namespace byted_optimizer::common {
inline constexpr Device NPU = GPU;
}
#else
namespace byted_optimizer { namespace common {
enum Device { CPU, NPU };
struct OptCtx { float lr; };
struct StateInfo {};
class Optimizer {
 public:
  virtual ~Optimizer() = default;
  virtual const StateInfo& GetDefaultStateInfo() const = 0;
  virtual void InitConfig(const std::map<std::string, double>&) = 0;
};
struct VerificationConfig {
  size_t weight_dim = 0;
  int nan_log_interval = 1;
};
struct AdaMomConfig : VerificationConfig {
  float beta1 = .9f, beta2 = .999f, epsilon = 1e-8f, weight_decay = 0;
};
struct AdaNestConfig : VerificationConfig {
  float beta1 = .9f, beta2 = .999f, delta = 0, epsilon = 1e-8f, weight_decay = 0;
};
struct AssignConfig : VerificationConfig {};
struct FTMLConfig : VerificationConfig {
  float beta1 = .9f, beta2 = .999f, epsilon = 1e-8f, weight_decay = 0;
};
struct FTRLConfig : VerificationConfig {
  float epsilon = 0, lambda1 = 0, lambda2 = 0, clip_state_value = 0, const_bias = 0;
};
struct RMSPropV2Config : VerificationConfig {
  float beta2 = .999f, epsilon = 1e-8f, weight_decay = 0;
  bool ignore_zero_grad = false;
};
struct SGDConfig : VerificationConfig { float weight_decay = 0; };
}}  // namespace byted_optimizer::common
#endif

#ifndef OPTIM_XINLINE
#define OPTIM_XINLINE __host__ __device__ __forceinline__
#endif
#if !HELIOS_WITH_TENSORFLOW
#ifndef eigen_assert
#define eigen_assert(condition) ((void)0)
#endif
#endif
// The standalone module has no Erdos logging backend. Numerical rejection and
// nan_inf_found are preserved; the SDK supplies its original NAN_LOG macros.
#if !HELIOS_WITH_ERDOS
#define NAN_LOG_4(...) ((void)0)
#define NAN_LOG_8(...) ((void)0)
#define NAN_LOG_10(...) ((void)0)
#define NAN_LOG_13(...) ((void)0)
#endif
