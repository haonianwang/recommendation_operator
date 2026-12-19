#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/adanorm.h"
#endif


namespace optimizer {

using byted_optimizer::common::AdaNormConfig;

class AdaNormCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = true;
  constexpr static bool kSyncInFunctor = true;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const AdaNormConfig* config,
                                            int idx, StoreT* state_ptrs[]) {
    if (threadIdx.x == 0) {
      auto* states = state_ptrs[0];
      device_access::store(states, 0, config->init_state_value);
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const AdaNormConfig* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const AdaNormConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    auto* states = state_ptrs[0];
    auto n = device_access::load(states, 0);
    StoreT eta, new_n;
    get_new_n_(n, grads, &eta, &new_n, config, ctx);
    update_w_(idx, nan_inf_found, grads, eta, weights, config);
    __syncthreads();

    if (threadIdx.x == 0) {
      update_n_(nan_inf_found, states, new_n);
    }
  }

 private:
  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void get_new_n_(
      StoreT n, const ComputeT* grads, StoreT* eta_ptr, StoreT* new_n_ptr,
      const AdaNormConfig* config, const OptContext<StoreT, ComputeT>* ctx) {
    if (n < 0) {
      NAN_LOG_2(true, AdaNorm, n, config->init_state_value);
      n = config->init_state_value;
    }
    StoreT new_n = 0;
    ComputeT g;
    StoreT g_square;
    for (size_t i = 0; i < config->norm_reduce_size; i++) {
      g = device_access::load(grads, static_cast<uint32_t>(device_math::mod_u64(ctx->current_step + i, config->weight_dim)));
      g_square = g * g;
      if (config->max_reduce)
        new_n = device_math::max(new_n, g_square);
      else
        new_n += g_square;
    }
    if (!config->max_reduce) new_n /= config->norm_reduce_size;
    new_n += n;
    if (config->clip_state_value > 0 && new_n > config->clip_state_value) {
      new_n = config->clip_state_value;
    }

    *eta_ptr = ctx->lr / device_math::sqrt(new_n);
    *new_n_ptr = new_n;
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void update_w_(size_t i, bool* nan_inf_found,
                                         const ComputeT* grads, StoreT eta,
                                         StoreT* weights,
                                         const AdaNormConfig* config) {
    StoreT weight = device_access::load(weights, i);
    ComputeT grad = device_access::load(grads, i);
    const float weight_decay =
        (grad == 0 && config->ignore_zero_grad) ? 0 : config->weight_decay;
    float dx = grad + weight_decay * weight;
    auto new_w = weight - eta * dx;
    if (device_math::isfinite(new_w)) {
      device_access::store(weights, i, new_w);
    } else {
      *nan_inf_found = true;
      NAN_LOG_5(i % config->nan_log_interval == 0, AdaNorm, weight, grad, dx,
                eta, new_w);
    }
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static void update_n_(const bool* nan_inf_found, StoreT* n,
                                         StoreT new_n) {
    if (!*nan_inf_found) {
      device_access::store(n, 0, new_n);
    } else {
      NAN_LOG_2(true, AdaNorm, *n, new_n);
    }
  }
};
}  // namespace optimizer
