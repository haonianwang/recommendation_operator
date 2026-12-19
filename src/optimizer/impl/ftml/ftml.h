#pragma once

#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/ftml.h"
#endif

namespace byted_optimizer {
namespace common {

class FTML : public Optimizer {
 public:
  const StateInfo& GetDefaultStateInfo() const override { return state_info_; }

  // init the configs
#if HELIOS_WITH_ERDOS
  void InitConfig(const std::map<std::string, double>& param) override;
#else
  void InitConfig(const std::map<std::string, double>& param) override {
    if (auto it = param.find("weight_dim"); it != param.end()) config_.weight_dim = it->second;
    if (auto it = param.find("nan_log_interval"); it != param.end()) config_.nan_log_interval = it->second;
    if (auto it = param.find("beta1"); it != param.end()) config_.beta1 = it->second;
    if (auto it = param.find("beta2"); it != param.end()) config_.beta2 = it->second;
    if (auto it = param.find("epsilon"); it != param.end()) config_.epsilon = it->second;
    if (auto it = param.find("weight_decay"); it != param.end()) config_.weight_decay = it->second;
  }
#endif

  const FTMLConfig* config() const { return &config_; }

  template <typename StateT>
  static void CPUInitFn(size_t count, StateT* vs, StateT* ds, StateT* zs,
                        StateT* beta1_power, StateT* beta2_power,
                        const FTMLConfig* config) {
    std::fill_n(vs, count, 0);
    std::fill_n(ds, count, 0);
    std::fill_n(zs, count, 0);
    std::fill_n(beta1_power, count, config->beta1);
    std::fill_n(beta2_power, count, config->beta2);
  }

  template <typename WeightT>
  static bool CPUGetFn(size_t count, bool* nan_inf_found, WeightT* vs,
                       WeightT* ds, WeightT* zs, WeightT* beta1_power,
                       WeightT* beta2_power, WeightT* w,
                       WeightT* output_weights, const FTMLConfig* config,
                       float lr) {
    for (int i = 0; i < count; i++) {
      functor_get<WeightT, CPU>(i, nan_inf_found, w, output_weights, config, lr);
    }
    return true;
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* vs, WeightT* ds, WeightT* zs,
                         WeightT* beta1_power, WeightT* beta2_power, WeightT* w,
                         const FTMLConfig* config, const OptCtx* ctx) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, vs, ds, zs,
                                   beta1_power, beta2_power, w, config,
                                   ctx->lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, StateT* vs, StateT* ds,
                                         StateT* zs, StateT* beta1_power,
                                         StateT* beta2_power,
                                         const FTMLConfig* config) {
    helios::store_value(vs + i, 0); helios::store_value(ds + i, 0); helios::store_value(zs + i, 0);
    helios::store_value(beta1_power + i, config->beta1);
    helios::store_value(beta2_power + i, config->beta2);
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(size_t i, bool* nan_inf_found,
                                           WeightT* w,
                                           const FTMLConfig* config) {
    if (i < config->weight_dim) {
      return helios::storage_value<WeightT>(helios::load_value(w + i));
    } else {
      typename helios::ComputeType<WeightT>::type w = 0;
      return helios::storage_value<WeightT>(w);
    }
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static void functor_get(size_t i, bool* nan_inf_found,
                                        WeightT* w, WeightT* output_weights,
                                        const FTMLConfig* config, float lr) {
    helios::store_value(output_weights + i, functor_get<WeightT, device>(i, nan_inf_found, w, config));
  }

  template <typename WeightT, typename GradT, Device device>
  OPTIM_XINLINE static void functor(size_t i, size_t weight_dim,
                                    bool* nan_inf_found, const GradT* grads,
                                    WeightT* vs, WeightT* ds, WeightT* zs,
                                    WeightT* beta1_power, WeightT* beta2_power,
                                    WeightT* w, const FTMLConfig* config,
                                    float lr) {
    if (i >= weight_dim) return;
    lr = static_cast<float>(lr / (1 - helios::load_value(beta1_power + i)));
    typename helios::ComputeType<WeightT>::type grad = helios::load_value(grads + i) + config->weight_decay * helios::load_value(w + i);
    typename helios::ComputeType<WeightT>::type new_v = config->beta2 * helios::load_value(vs + i) + (1 - config->beta2) * grad * grad;
    typename helios::ComputeType<WeightT>::type new_d =
        (helios::sqrt(new_v / (1 - helios::load_value(beta2_power + i))) + config->epsilon) / lr;
    typename helios::ComputeType<WeightT>::type sigma = new_d - config->beta1 * helios::load_value(ds + i);
    typename helios::ComputeType<WeightT>::type new_z =
        config->beta1 * helios::load_value(zs + i) + (1 - config->beta1) * grad - sigma * helios::load_value(w + i);
    typename helios::ComputeType<WeightT>::type new_w = -new_z / new_d;

    if (helios::isfinite(new_w) && helios::isfinite(new_v) && helios::isfinite(new_d) &&
        helios::isfinite(new_z)) {
      helios::store_value(w + i, new_w);
      helios::store_value(vs + i, new_v);
      helios::store_value(ds + i, new_d);
      helios::store_value(zs + i, new_z);
      helios::store_value(beta1_power + i, helios::load_value(beta1_power + i) * (config->beta1));
      helios::store_value(beta2_power + i, helios::load_value(beta2_power + i) * (config->beta2));
    } else {
      *nan_inf_found = true;
    }
  }

 private:
#if HELIOS_WITH_ERDOS
  static const StateInfo state_info_;
#else
  inline static const StateInfo state_info_{};
#endif
  FTMLConfig config_;
};

}  // namespace common
}  // namespace byted_optimizer
