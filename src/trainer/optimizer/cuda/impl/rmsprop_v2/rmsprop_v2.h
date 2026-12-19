#pragma once
#include "helios/fp64.h"
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/rmsprop_v2.h"
#endif


namespace optimizer {

using byted_optimizer::common::RMSPropV2Config;

class RMSPropV2CUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = false;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const RMSPropV2Config* config,
                                            int idx, StoreT* state_ptrs[]) {
    device_access::store(state_ptrs[0], idx, 0);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const RMSPropV2Config* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const RMSPropV2Config* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    const float lr = ctx->lr;
    auto* vs = state_ptrs[0];

    const ComputeT grad = device_access::load(grads, idx);
    StoreT v = device_access::load(vs, idx);
    StoreT weight = device_access::load(weights, idx);
    const float weight_decay =
        (grad == 0 && config->ignore_zero_grad) ? 0 : config->weight_decay;
    const float beta2 =
        (grad == 0 && config->ignore_zero_grad) ? 1 : config->beta2;

    helios::SoftDouble dx = helios::SoftDouble(grad) + helios::SoftDouble(weight_decay) * helios::SoftDouble(weight);
    v = static_cast<float>(helios::SoftDouble(beta2) * helios::SoftDouble(v) + dx * dx);
    helios::SoftDouble eta = helios::SoftDouble(lr) / helios::SoftDouble(device_math::sqrt(v) + config->epsilon);
    weight = static_cast<float>(helios::SoftDouble(weight) - eta * dx);
    if (device_math::isfinite(v) && device_math::isfinite(weight) && v >= 0) {
      device_access::store(vs, idx, v);
      device_access::store(weights, idx, weight);
    } else {
      *nan_inf_found = true;
      NAN_LOG_10(i % config->nan_log_interval == 0, RMSPropV2, lr,
                 config->beta2, config->weight_decay, device_access::load(weights, i), grad, device_access::load(vs, i),
                 dx, eta, weight, v);
    }
  }
};

}  // namespace optimizer

