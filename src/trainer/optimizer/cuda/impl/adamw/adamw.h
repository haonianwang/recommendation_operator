#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/adamw.h"
#endif


namespace optimizer {

using byted_optimizer::common::AdamWConfig;

class AdamWCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = false;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const AdamWConfig* config, int idx,
                                            StoreT* state_ptrs[]) {
    auto ms = state_ptrs[0];
    auto vs = state_ptrs[1];
    auto step = state_ptrs[2];
    device_access::store(ms, idx, 0);
    device_access::store(vs, idx, 0);
    // TODO: (review impl in case of large vector dim in the future)
    if (threadIdx.x == 0) {
      device_access::store(step, 0, 0);
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const AdamWConfig* config, int idx,
                                             bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const AdamWConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    StoreT weight = device_access::load(weights, idx);
    auto ms_ptr = state_ptrs[0];
    auto vs_ptr = state_ptrs[1];
    auto step_ptr = state_ptrs[2];

    StoreT ms = device_access::load(ms_ptr, idx);
    StoreT vs = device_access::load(vs_ptr, idx);
    ComputeT grad = device_access::load(grads, idx);
    float step = device_access::load(step_ptr, 0) + 1;  // after update, step + 1
    if (device_math::isinf(step)) {
      step = 3.4028234663852886e38f;
    }
    float lr = ctx->lr;

    weight = weight * (1 - lr * config->weight_decay);
    StoreT exp_avg = ms;
    StoreT exp_avg_sq = vs;

    exp_avg = exp_avg + (1 - config->beta1) * (grad - exp_avg);
    exp_avg_sq = exp_avg_sq * config->beta2;
    exp_avg_sq = exp_avg_sq + (1.f - config->beta2) * grad * grad;

    StoreT bias_correction1 = 1 - powf(config->beta1, step);
    StoreT bias_correction2 = 1 - powf(config->beta2, step);
    StoreT step_size = lr / bias_correction1;
    StoreT bias_correction2_sqrt = powf(bias_correction2, 0.5);
    StoreT denom = (device_math::sqrt(exp_avg_sq) / bias_correction2_sqrt) + config->epsilon;

    weight = weight - step_size * exp_avg / denom;

    if (!device_math::isnan(exp_avg) && !device_math::isnan(exp_avg_sq) &&
        !device_math::isnan(weight)) {
      device_access::store(weights, idx, weight);
      device_access::store(ms_ptr, idx, exp_avg);
      device_access::store(vs_ptr, idx, exp_avg_sq);
      if (threadIdx.x == 0) {
        device_access::store(step_ptr, 0, step);
      }
    } else {
      *nan_inf_found = true;
      NAN_LOG_9(i % config->nan_log_interval == 0, AdamW, lr, weight, ms, vs,
                step, grad, new_m, new_v, new_w);
    }
  }
};

}  // namespace optimizer
