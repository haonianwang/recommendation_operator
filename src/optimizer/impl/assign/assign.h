#pragma once

#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/assign.h"
#endif

namespace byted_optimizer {
namespace common {

class Assign : public Optimizer {
 public:
  const StateInfo& GetDefaultStateInfo() const override { return state_info_; }

  // init the configs
#if HELIOS_WITH_ERDOS
  void InitConfig(const std::map<std::string, double>& param) override;
#else
  void InitConfig(const std::map<std::string, double>& param) override {
    if (auto it = param.find("weight_dim"); it != param.end()) config_.weight_dim = it->second;
    if (auto it = param.find("nan_log_interval"); it != param.end()) config_.nan_log_interval = it->second;
  }
#endif

  const AssignConfig* config() const { return &config_; }

  static void CPUInitFn(size_t count, const AssignConfig* config) {}

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* weights, const AssignConfig* config,
                         const OptCtx* ctx) {
    return CPUOptimFn(count, nan_inf_found, grads, weights, config, ctx->lr);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* weights, const AssignConfig* config,
                         float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, weights,
                                   config, lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, const AssignConfig* config) {
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(size_t i, bool* nan_inf_found,
                                           const WeightT* weights,
                                           const AssignConfig* config,
                                           float lr) {
    if (i < config->weight_dim) {
      return helios::storage_value<WeightT>(helios::load_value(weights + i));
    } else {
      typename helios::ComputeType<WeightT>::type w = 0;
      return helios::storage_value<WeightT>(w);
    }
  }

  template <typename WeightT, typename GradT, Device device>
  OPTIM_XINLINE static void functor(size_t i, size_t weight_dim,
                                    bool* nan_inf_found, const GradT* grads,
                                    WeightT* weights,
                                    const AssignConfig* config, float lr) {
    if (i >= weight_dim) return;
    if (helios::isfinite(helios::load_value(grads + i))) {
      helios::store_value(weights + i, helios::load_value(grads + i));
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
  AssignConfig config_;
};

}  // namespace common
}  // namespace byted_optimizer
