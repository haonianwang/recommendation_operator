#pragma once

#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/ftrl.h"
#endif

namespace byted_optimizer {
namespace common {

namespace ftrl_detail {
// FTRL subtracts two close roots before dividing by a small learning rate.
// A one-ULP native SIMT sqrt error is amplified into a state update error.
// Round each software IEEE754 root back to float at the original boundary.
OPTIM_XINLINE float sqrt(float value) {
  return static_cast<float>(helios::sqrt(helios::SoftDouble(value)));
}
OPTIM_XINLINE helios::SoftDouble sqrt(helios::SoftDouble value) {
  return helios::sqrt(value);
}
}  // namespace ftrl_detail

class FTRL : public Optimizer {
 public:
  const StateInfo& GetDefaultStateInfo() const override { return state_info_; }

  // init the configs
#if HELIOS_WITH_ERDOS
  void InitConfig(const std::map<std::string, double>& param) override;
#else
  void InitConfig(const std::map<std::string, double>& param) override {
    if (auto it = param.find("weight_dim"); it != param.end()) config_.weight_dim = it->second;
    if (auto it = param.find("nan_log_interval"); it != param.end()) config_.nan_log_interval = it->second;
    if (auto it = param.find("epsilon"); it != param.end()) config_.epsilon = it->second;
    if (auto it = param.find("lambda1"); it != param.end()) config_.lambda1 = it->second;
    if (auto it = param.find("lambda2"); it != param.end()) config_.lambda2 = it->second;
    if (auto it = param.find("clip_state_value"); it != param.end()) config_.clip_state_value = it->second;
    if (auto it = param.find("const_bias"); it != param.end()) config_.const_bias = it->second;
  }
#endif

  const FTRLConfig* config() const { return &config_; }

  template <typename StateT>
  static void CPUInitFn(size_t count, StateT* ns, StateT* zs,
                        const FTRLConfig* config) {
    std::fill_n(ns, count, 0);
    std::fill_n(zs, count, 0);
  }

  template <typename WeightT>
  static bool CPUGetFn(size_t count, const WeightT* ns, const WeightT* zs,
                       const WeightT* weights, WeightT* output_weights,
                       const FTRLConfig* config, float lr) {
    bool nan_inf_found = false;
    for (int i = 0; i < count; i++) {
      functor_get<WeightT, CPU>(i, &nan_inf_found, ns, zs, weights,
                                output_weights, config, lr);
    }
    return true;
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* ns, WeightT* zs, WeightT* weights,
                         const FTRLConfig* config, const OptCtx* ctx) {
    return CPUOptimFn(count, nan_inf_found, grads, ns, zs, weights, config,
                      ctx->lr);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* ns, WeightT* zs, WeightT* weights,
                         const FTRLConfig* config, float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, ns, zs,
                                   weights, config, lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, StateT* ns, StateT* zs,
                                         const FTRLConfig* config) {
    helios::store_value(ns + i, 0); helios::store_value(zs + i, 0);
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT ftrl_z_to_w(const WeightT n_storage, const WeightT z_storage,
                                           const FTRLConfig* config, float lr) {
    const auto n = helios::to_compute(n_storage);
    const auto z = helios::to_compute(z_storage);
    typename helios::ComputeType<WeightT>::type w = config->const_bias;

    if (helios::abs(z) > config->lambda1) {
      w = -(z - ((z > 0) - (z < 0)) * config->lambda1) /
          ((config->epsilon + ftrl_detail::sqrt(n)) / lr + config->lambda2);
    }

    if (helios::isfinite(w)) return helios::storage_value<WeightT>(w);
    return helios::storage_value<WeightT>(config->const_bias);
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(size_t i, bool* nan_inf_found,
                                           const WeightT* ns, const WeightT* zs,
                                           const WeightT* weights,
                                           const FTRLConfig* config, float lr) {
    if (i < config->weight_dim) {
      if (weights != nullptr) {
        return helios::storage_value<WeightT>(helios::load_value(weights + i));
      }
      typename helios::ComputeType<WeightT>::type n = helios::load_value(ns + i);
      typename helios::ComputeType<WeightT>::type z = helios::load_value(zs + i);
      return ftrl_z_to_w<WeightT, device>(helios::storage_value<WeightT>(n), helios::storage_value<WeightT>(z), config, lr);
    } else {
      typename helios::ComputeType<WeightT>::type w = 0;
      return helios::storage_value<WeightT>(w);
    }
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static void functor_get(size_t i, bool* nan_inf_found,
                                        const WeightT* ns, const WeightT* zs,
                                        const WeightT* weights,
                                        WeightT* output_weights,
                                        const FTRLConfig* config, float lr) {
    if (i < config->weight_dim) {
      helios::store_value(output_weights + i, functor_get<WeightT, device>(i, nan_inf_found, ns, zs,
                                                       weights, config, lr));
    }
  }

  template <typename WeightT, typename GradT, Device device>
  OPTIM_XINLINE static void functor(size_t i, size_t weight_dim,
                                    bool* nan_inf_found, const GradT* grads,
                                    WeightT* ns, WeightT* zs, WeightT* weights,
                                    const FTRLConfig* config, float lr) {
    if (i >= weight_dim) return;
    // TODO(cong.xie): lr could change
    typename helios::ComputeType<WeightT>::type n = helios::load_value(ns + i);
    typename helios::ComputeType<WeightT>::type z = helios::load_value(zs + i);
    typename helios::ComputeType<WeightT>::type w;
    if (weights == nullptr) {
      // recover w from z
      w = helios::to_compute(ftrl_z_to_w<WeightT, device>(
          helios::storage_value<WeightT>(n), helios::storage_value<WeightT>(z), config, lr));
    } else {
      w = helios::load_value(weights + i);
    }
    typename helios::ComputeType<GradT>::type grad = helios::load_value(grads + i);

    auto new_n = n + grad * grad;
    auto sigma = (ftrl_detail::sqrt(new_n) - ftrl_detail::sqrt(n)) / lr;
    auto new_z = z + grad - sigma * w;

    // not sure why, but clip n after computing sigma and z are computed
    // does not make sense
    if (config->clip_state_value > 0 && new_n > config->clip_state_value) {
      new_n = config->clip_state_value;
    }

    if (weights != nullptr) {
      auto new_w = helios::to_compute(ftrl_z_to_w<WeightT, device>(helios::storage_value<WeightT>(new_n), helios::storage_value<WeightT>(new_z), config, lr));
      helios::store_value(weights + i, new_w);
    }

    if (new_n >= 0 && helios::isfinite(new_n) && helios::isfinite(new_z)) {
      helios::store_value(ns + i, new_n);
      helios::store_value(zs + i, new_z);
    } else {
      *nan_inf_found = true;
      NAN_LOG_8(true, FTRL, lr, w, n, z, grad, new_n, new_z, sigma);
    }
  }

 private:
#if HELIOS_WITH_ERDOS
  static const StateInfo state_info_;
#else
  inline static const StateInfo state_info_{};
#endif
  FTRLConfig config_;
};

}  // namespace common
}  // namespace byted_optimizer
