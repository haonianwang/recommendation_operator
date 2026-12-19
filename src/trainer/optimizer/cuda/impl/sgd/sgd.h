#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/sgd.h"
#endif



namespace optimizer {

using byted_optimizer::common::SGDConfig;

class SGDCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = false;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const SGDConfig* config, int idx,
                                            StoreT* state_ptrs[]) {}

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const SGDConfig* config, int idx,
                                             bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const SGDConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    StoreT weight = device_access::load(weights, idx);
    ComputeT grad = device_access::load(grads, idx);
    grad += config->weight_decay * weight;
    auto new_w = weight - ctx->lr * grad;

    if (device_math::isfinite(new_w)) {
      device_access::store(weights, idx, new_w);
    } else {
      *nan_inf_found = true;
      NAN_LOG_4(idx % config->nan_log_interval == 0, SGD, lr, weight, grad,
                new_w);
    }
  }
};

}  // namespace optimizer

