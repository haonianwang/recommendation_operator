#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/adagrad.h"
#endif


namespace optimizer {

using byted_optimizer::common::AdaGradConfig;

class AdaGradCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = true;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const AdaGradConfig* config,
                                            int idx, StoreT* state_ptrs[]) {
    device_access::store(state_ptrs[0], idx, config->init_state_value);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const AdaGradConfig* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const AdaGradConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    const float lr = ctx->lr;
    auto* states = state_ptrs[0];
    StoreT weight = device_access::load(weights, idx);
    StoreT state = device_access::load(states, idx);
    ComputeT grad = device_access::load(grads, idx);

    if (state < 0) {
      NAN_LOG_2(i % config.nan_log_interval == 0, AdaGrad, state,
                config->init_state_value);
      device_access::store(states, idx, config->init_state_value);
    }
    const float weight_decay =
        (grad == 0 && config->ignore_zero_grad) ? 0 : config->weight_decay;
    float dx = grad + weight_decay * weight;
    auto new_n = state + dx * dx;
    if (config->clip_state_value > 0 && new_n > config->clip_state_value) {
      new_n = config->clip_state_value;
    }
    StoreT eta = lr * ::rsqrtf(new_n);
    auto new_w = weight - eta * dx;
    if (new_n > 0 && device_math::isfinite(new_w) && device_math::isfinite(new_n)) {
      device_access::store(weights, idx, new_w);
      device_access::store(states, idx, new_n);
    } else {
      *nan_inf_found = true;
      NAN_LOG_8(i % config->nan_log_interval == 0, AdaGrad, lr, weight, state,
                grad, dx, eta, new_w, new_n);
    }
  }
};

}  // namespace optimizer
