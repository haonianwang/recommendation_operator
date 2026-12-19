#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/ftrl.h"
#endif


namespace optimizer {

using FTRLConfig = byted_optimizer::common::FTRLConfig;

class FtrlCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = true;
  constexpr static bool kInteractiveUpdate = false;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const FTRLConfig* config, int idx,
                                            StoreT* state_ptrs[]) {
    auto* ns = state_ptrs[0];
    auto* zs = state_ptrs[1];
    device_access::store(zs, idx, 0); device_access::store(ns, idx, 0);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const FTRLConfig* config, int idx,
                                             bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    auto* ns = state_ptrs[0];
    auto* zs = state_ptrs[1];
    if (weights != nullptr) {
      return device_access::load(weights, idx);
    } else {
      StoreT n = device_access::load(ns, idx);
      StoreT z = device_access::load(zs, idx);
      return ftrl_z_to_w<StoreT>(config, n, z, lr);
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const FTRLConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    const float lr = ctx->lr;
    auto* ns = state_ptrs[0];
    auto* zs = state_ptrs[1];

    // TODO(cong.xie): lr could change
    StoreT n = device_access::load(ns, idx);
    StoreT z = device_access::load(zs, idx);
    StoreT w;
    if (weights == nullptr) {
      // recover w from z
      w = ftrl_z_to_w(config, n, z, lr);
    } else {
      w = device_access::load(weights, idx);
    }
    ComputeT grad = device_access::load(grads, idx);

    auto new_n = n + grad * grad;
    auto sigma = (device_math::sqrt(new_n) - device_math::sqrt(n)) / lr;
    auto new_z = z + grad - sigma * w;

    // not sure why, but clip n after computing sigma and z are computed
    // does not make sense
    if (config->clip_state_value > 0 && new_n > config->clip_state_value) {
      new_n = config->clip_state_value;
    }

    if (weights != nullptr) {
      auto new_w = ftrl_z_to_w(config, new_n, new_z, lr);
      device_access::store(weights, idx, new_w);
    }

    if (new_n >= 0 && device_math::isfinite(new_n) && device_math::isfinite(new_z)) {
      device_access::store(ns, idx, new_n);
      device_access::store(zs, idx, new_z);
    } else {
      *nan_inf_found = true;
      NAN_LOG_8(true, FTRL, lr, w, n, z, grad, new_n, new_z, sigma);
    }
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static StoreT ftrl_z_to_w(const FTRLConfig* config,
                                             const StoreT n, const StoreT z,
                                             float lr) {
    StoreT w = config->const_bias;

    if (device_math::abs(z) > config->lambda1) {
      w = -(z - ((z > 0) - (z < 0)) * config->lambda1) /
          ((config->epsilon + device_math::sqrt(n)) / lr + config->lambda2);
    }

    if (device_math::isfinite(w)) return w;
    return config->const_bias;
  }
};

}  // namespace optimizer

