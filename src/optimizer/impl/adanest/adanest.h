#pragma once
#include "optimizer/common/optimizer_support.h"
#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/common/optimizer.h"
#include "erdos/optimizer/config/adanest.h"
#endif

namespace byted_optimizer {
namespace common {

class AdaNest : public Optimizer {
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
    if (auto it = param.find("delta"); it != param.end()) config_.delta = it->second;
    if (auto it = param.find("epsilon"); it != param.end()) config_.epsilon = it->second;
    if (auto it = param.find("weight_decay"); it != param.end()) config_.weight_decay = it->second;
  }
#endif

  const AdaNestConfig* config() const { return &config_; }
  template <typename DType>
  static void CPUInitFn(size_t count, DType* ms, DType* vs, DType* g_prevs,
                        float beta1_power, float beta2_power,
                        const AdaNestConfig* config) {
    std::fill_n(ms, count, 0);
    std::fill_n(vs, count, 0);
    std::fill_n(g_prevs, count, 0);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* ms, WeightT* vs, WeightT* g_prevs,
                         float beta1_power, float beta2_power, WeightT* weights,
                         const AdaNestConfig* config, const OptCtx* ctx) {
    return CPUOptimFn(count, nan_inf_found, grads, ms, vs, g_prevs, beta1_power,
                      beta2_power, weights, config, ctx->lr);
  }

  template <typename WeightT, typename GradT>
  static bool CPUOptimFn(size_t count, bool* nan_inf_found, const GradT* grads,
                         WeightT* ms, WeightT* vs, WeightT* g_prevs,
                         float beta1_power, float beta2_power, WeightT* weights,
                         const AdaNestConfig* config, float lr) {
    for (size_t i = 0; i < count; ++i) {
      functor<WeightT, GradT, CPU>(i, count, nan_inf_found, grads, ms, vs,
                                   g_prevs, beta1_power, beta2_power, weights,
                                   config, lr);
    }
    return true;
  }

  template <typename StateT, Device device>
  OPTIM_XINLINE static void functor_init(size_t i, StateT* ms, StateT* vs,
                                         StateT* g_prevs,
                                         const AdaNestConfig* config) {
    helios::store_value(ms + i, 0);
    helios::store_value(vs + i, 0);
    helios::store_value(g_prevs + i, 0);
  }

  template <typename WeightT, Device device>
  OPTIM_XINLINE static WeightT functor_get(
      size_t i, bool* nan_inf_found, const WeightT* ms, const WeightT* vs,
      WeightT* g_prevs, float beta1_power, float beta2_power,
      const WeightT* weights, const AdaNestConfig* config, float lr) {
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
                                    WeightT* ms, WeightT* vs, WeightT* g_prevs,
                                    float beta1_power, float beta2_power,
                                    WeightT* weights,
                                    const AdaNestConfig* config, float lr) {
    if (i >= weight_dim) return;
    const typename helios::ComputeType<GradT>::type grad = helios::load_value(grads + i);
    typename helios::ComputeType<WeightT>::type m = helios::load_value(ms + i);
    typename helios::ComputeType<WeightT>::type v = helios::load_value(vs + i);
    typename helios::ComputeType<WeightT>::type g_prev = helios::load_value(g_prevs + i);
    typename helios::ComputeType<WeightT>::type weight = helios::load_value(weights + i);
    typename helios::ComputeType<WeightT>::type m_bias = (config->beta1 + config->delta) +
                     (config->beta1 + config->delta - 1) *
                         (config->beta1 - beta1_power) / (1 - config->beta1);
    typename helios::ComputeType<WeightT>::type v_bias = (1 - beta2_power) / (1 - config->beta2);
    typename helios::ComputeType<WeightT>::type eta = lr / m_bias;
    typename helios::ComputeType<WeightT>::type dx = grad + config->weight_decay * weight;
    typename helios::ComputeType<WeightT>::type new_m = config->beta1 * (m + dx - g_prev) + config->delta * dx;
    typename helios::ComputeType<WeightT>::type new_v = config->beta2 * v + dx * dx;
    typename helios::ComputeType<WeightT>::type new_w =
        weight - (new_m * eta) / helios::sqrt(new_v / v_bias + config->epsilon);

    if (helios::isfinite(new_m) && helios::isfinite(new_v) && helios::isfinite(new_w) &&
        new_v >= 0) {
      helios::store_value(ms + i, new_m);
      helios::store_value(vs + i, new_v);
      helios::store_value(g_prevs + i, dx);
      helios::store_value(weights + i, new_w);
    } else {
      *nan_inf_found = true;
      NAN_LOG_13(i % config->nan_log_interval == 0, AdaNest, lr, config->beta1,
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
  AdaNestConfig config_;
};

}  // namespace common
}  // namespace byted_optimizer
