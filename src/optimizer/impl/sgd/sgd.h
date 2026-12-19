#pragma once

#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/sgd.h"
#endif

namespace byted_optimizer {
namespace common {

class SGD : public Optimizer {
 public:
  const StateInfo& GetDefaultStateInfo() const override { return state_info_; }

  // init the configs
#if HELIOS_WITH_ERDOS
  void InitConfig(const std::map<std::string, double>& param) override;
#else
  void InitConfig(const std::map<std::string, double>& param) override {
    if (auto it = param.find("weight_dim"); it != param.end()) config_.weight_dim = it->second;
    if (auto it = param.find("nan_log_interval"); it != param.end()) config_.nan_log_interval = it->second;
    if (auto it = param.find("weight_decay"); it != param.end()) config_.weight_decay = it->second;
  }
#endif

  const SGDConfig* config() const { return &config_; }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* weights, const SGDConfig* config,
                         const OptCtx* ctx) {
    return CPUOptimFn(count, nan_inf_found, grads, weights, config, ctx->lr);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* weights, const SGDConfig* config, float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, weights,
                                   config, lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, const SGDConfig* config) {}

  template <typename WeightT, typename GradT, Device device>
  OPTIM_XINLINE static void functor(size_t i, size_t weight_dim,
                                    bool* nan_inf_found, const GradT* grads,
                                    WeightT* weights, const SGDConfig* config,
                                    float lr) {
    if (i >= weight_dim) return;
    typename helios::ComputeType<WeightT>::type weight = helios::load_value(weights + i);
    typename helios::ComputeType<GradT>::type grad = helios::load_value(grads + i);
    grad += config->weight_decay * weight;
    auto new_w = weight - lr * grad;

    if (helios::isfinite(new_w)) {
      helios::store_value(weights + i, new_w);
    } else {
      *nan_inf_found = true;
      NAN_LOG_4(i % config->nan_log_interval == 0, SGD, lr, weight, grad,
                new_w);
    }
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(size_t i, bool* nan_inf_found,
                                           const WeightT* weights,
                                           const SGDConfig* config, float lr) {
    if (i < config->weight_dim) {
      return helios::storage_value<WeightT>(helios::load_value(weights + i));
    } else {
      typename helios::ComputeType<WeightT>::type w = 0;
      return helios::storage_value<WeightT>(w);
    }
  }

 private:
#if HELIOS_WITH_ERDOS
  static const StateInfo state_info_;
#else
  inline static const StateInfo state_info_{};
#endif
  SGDConfig config_;
};

}  // namespace common
}  // namespace byted_optimizer
