#pragma once

#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/rmsprop_v2.h"
#endif

namespace byted_optimizer {
namespace common {

class RMSPropV2 : public Optimizer {
 public:
  const StateInfo& GetDefaultStateInfo() const override { return state_info_; }

  // init the configs
#if HELIOS_WITH_ERDOS
  void InitConfig(const std::map<std::string, double>& param) override;
#else
  void InitConfig(const std::map<std::string, double>& param) override {
    if (auto it = param.find("weight_dim"); it != param.end()) config_.weight_dim = it->second;
    if (auto it = param.find("nan_log_interval"); it != param.end()) config_.nan_log_interval = it->second;
    if (auto it = param.find("beta2"); it != param.end()) config_.beta2 = it->second;
    if (auto it = param.find("epsilon"); it != param.end()) config_.epsilon = it->second;
    if (auto it = param.find("weight_decay"); it != param.end()) config_.weight_decay = it->second;
    if (auto it = param.find("ignore_zero_grad"); it != param.end()) config_.ignore_zero_grad = it->second;
  }
#endif

  const RMSPropV2Config* config() const { return &config_; }

  template <typename DType>
  static void CPUInitFn(size_t count, DType* vs,
                        const RMSPropV2Config* config) {
    std::fill_n(vs, count, 0);
  }

  template <typename WeightT, typename GradT, typename ComputeT = double>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* vs, WeightT* weights,
                         const RMSPropV2Config* config, const OptCtx* ctx) {
    return CPUOptimFn(count, nan_inf_found, grads, vs, weights, config,
                      ctx->lr);
  }

  template <typename WeightT, typename GradT, typename ComputeT = double>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* vs, WeightT* weights,
                         const RMSPropV2Config* config, float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, vs, weights,
                                   config, lr);
    }
    return true;
  }

  template <typename WeightT, typename GradT, typename ComputeT = double>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* vs, WeightT* weights, WeightT* updates,
                         const RMSPropV2Config* config, float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU, ComputeT>(i, nan_inf_found, grads, vs,
                                             weights, updates, config, lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, StateT* vs,
                                         const RMSPropV2Config* config) {
    helios::store_value(vs + i, 0);
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(size_t i, bool* nan_inf_found,
                                           const WeightT* vs,
                                           const WeightT* weights,
                                           const RMSPropV2Config* config,
                                           float lr) {
    if (i < config->weight_dim) {
      return helios::storage_value<WeightT>(helios::load_value(weights + i));
    } else {
      typename helios::ComputeType<WeightT>::type w = 0;
      return helios::storage_value<WeightT>(w);
    }
  }

  template <typename WeightT, typename GradT, Device device,
            typename ComputeT = double>
  OPTIM_XINLINE static void functor(size_t i, size_t weight_dim,
                                    bool* nan_inf_found, const GradT* grads,
                                    WeightT* vs, WeightT* weights,
                                    const RMSPropV2Config* config, float lr) {
    if (i >= weight_dim) return;
    const typename helios::ComputeType<GradT>::type grad = helios::load_value(grads + i);
    typename helios::ComputeType<WeightT>::type v = helios::load_value(vs + i);
    typename helios::ComputeType<WeightT>::type weight = helios::load_value(weights + i);
    const float weight_decay =
        (grad == 0 && config->ignore_zero_grad) ? 0 : config->weight_decay;
    const float beta2 =
        (grad == 0 && config->ignore_zero_grad) ? 1 : config->beta2;

    typename helios::ComputeType<ComputeT>::type dx = static_cast<typename helios::ComputeType<ComputeT>::type>(grad + static_cast<typename helios::ComputeType<ComputeT>::type>(weight_decay) * weight);
    v = static_cast<typename helios::ComputeType<WeightT>::type>(static_cast<typename helios::ComputeType<ComputeT>::type>(beta2) * v + dx * dx);
    typename helios::ComputeType<ComputeT>::type eta = static_cast<typename helios::ComputeType<ComputeT>::type>(static_cast<typename helios::ComputeType<ComputeT>::type>(lr) / (helios::sqrt(v) + config->epsilon));
    weight = static_cast<typename helios::ComputeType<WeightT>::type>(weight - eta * dx);
    if (helios::isfinite(v) && helios::isfinite(weight) && v >= 0) {
      helios::store_value(vs + i, v);
      helios::store_value(weights + i, weight);
    } else {
      *nan_inf_found = true;
      NAN_LOG_10(i % config->nan_log_interval == 0, RMSPropV2, lr,
                 config->beta2, config->weight_decay, helios::load_value(weights + i), grad, helios::load_value(vs + i),
                 dx, eta, weight, v);
    }
  }

  template <typename WeightT, typename GradT, Device device,
            typename ComputeT = double>
  OPTIM_XINLINE static void functor(
      size_t i, bool* nan_inf_found, const GradT* grads, WeightT* vs,
      WeightT* weights,
      WeightT* updates,  // support lamb normalization
      const RMSPropV2Config* config, float lr) {
    const typename helios::ComputeType<GradT>::type grad = helios::load_value(grads + i);
    typename helios::ComputeType<WeightT>::type v = helios::load_value(vs + i);
    typename helios::ComputeType<WeightT>::type weight = helios::load_value(weights + i);
    const float weight_decay =
        (grad == 0 && config->ignore_zero_grad) ? 0 : config->weight_decay;
    const float beta2 =
        (grad == 0 && config->ignore_zero_grad) ? 1 : config->beta2;

    typename helios::ComputeType<ComputeT>::type dx = static_cast<typename helios::ComputeType<ComputeT>::type>(grad + static_cast<typename helios::ComputeType<ComputeT>::type>(weight_decay) * weight);
    v = static_cast<typename helios::ComputeType<WeightT>::type>(static_cast<typename helios::ComputeType<ComputeT>::type>(beta2) * v + dx * dx);
    // dump updates, for later use
    // do not apply lr to updates
    dx = static_cast<typename helios::ComputeType<ComputeT>::type>(dx / (helios::sqrt(v) + config->epsilon));
    if (helios::isfinite(v) && helios::isfinite(dx) && v >= 0) {
      helios::store_value(vs + i, v);
      helios::store_value(updates + i, dx);
    } else {
      *nan_inf_found = true;
      NAN_LOG_8(i % config->nan_log_interval == 0, RMSPropV2, lr, config->beta2,
                config->weight_decay, weight, grad, helios::load_value(vs + i), dx, v);
    }
  }

 private:
#if HELIOS_WITH_ERDOS
  static const StateInfo state_info_;
#else
  inline static const StateInfo state_info_{};
#endif
  RMSPropV2Config config_;
};

}  // namespace common
}  // namespace byted_optimizer
