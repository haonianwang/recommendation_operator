#pragma once

#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/adamom.h"
#endif

namespace byted_optimizer {
namespace common {

class AdaMom : public Optimizer {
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

  const AdaMomConfig* config() const { return &config_; }

  template <typename DType>
  static void CPUInitFn(size_t count, DType* ms, DType* vs,
                        DType* v_bias_corrections, const AdaMomConfig* config) {
    std::fill_n(ms, count, 0);
    std::fill_n(vs, count, 0);
    std::fill_n(v_bias_corrections, count, 0);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* ms, WeightT* vs, WeightT* v_bias_corrections,
                         WeightT* weights, const AdaMomConfig* config,
                         const OptCtx* ctx) {
    return CPUOptimFn(count, nan_inf_found, grads, ms, vs, v_bias_corrections,
                      weights, config, ctx->lr);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* ms, WeightT* vs, WeightT* v_bias_corrections,
                         WeightT* weights, const AdaMomConfig* config,
                         float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, ms, vs,
                                   v_bias_corrections, weights, config, lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, StateT* ms, StateT* vs,
                                         StateT* v_bias_corrections,
                                         const AdaMomConfig* config) {
    helios::store_value(ms + i, 0);
    helios::store_value(vs + i, 0);
    helios::store_value(v_bias_corrections + i, 0);
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(size_t i, bool* nan_inf_found,
                                           const WeightT* ms, const WeightT* vs,
                                           const WeightT* v_bias_corrections,
                                           const WeightT* weights,
                                           const AdaMomConfig* config,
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
                                    WeightT* ms, WeightT* vs,
                                    WeightT* v_bias_corrections,
                                    WeightT* weights,
                                    const AdaMomConfig* config, float lr) {
    if (i >= weight_dim) return;
    const typename helios::ComputeType<GradT>::type grad = helios::load_value(grads + i);
    typename helios::ComputeType<WeightT>::type m = helios::load_value(ms + i);
    typename helios::ComputeType<WeightT>::type v = helios::load_value(vs + i);
    typename helios::ComputeType<WeightT>::type v_bias_correction = helios::load_value(v_bias_corrections + i);
    typename helios::ComputeType<WeightT>::type weight = helios::load_value(weights + i);
    float dx = static_cast<float>(grad + config->weight_decay * weight);
    v = config->beta2 * v + dx * dx;
    v_bias_correction = config->beta2 * v_bias_correction + 1;
    float eta;
    // force align with ps
    m = m * config->beta1 + dx * (1 - config->beta1);
    eta = static_cast<float>(lr * helios::sqrt(1.0f / (v / v_bias_correction + config->epsilon)));
    weight -= eta * m;
    if (helios::isfinite(m) && helios::isfinite(v) && helios::isfinite(weight) &&
        v >= 0) {
      helios::store_value(ms + i, m);
      helios::store_value(vs + i, v);
      helios::store_value(v_bias_corrections + i, v_bias_correction);
      helios::store_value(weights + i, weight);
    } else {
      *nan_inf_found = true;
      NAN_LOG_13(i % config->nan_log_interval == 0, AdaMom, lr, config->beta1,
                 config->beta2, config->weight_decay, helios::load_value(weights + i), grad, helios::load_value(ms + i),
                 helios::load_value(vs + i), dx, eta, weight, m, v);
    }
  }

 private:
#if HELIOS_WITH_ERDOS
  static const StateInfo state_info_;
#else
  inline static const StateInfo state_info_{};
#endif
  AdaMomConfig config_;
};

}  // namespace common
}  // namespace byted_optimizer
