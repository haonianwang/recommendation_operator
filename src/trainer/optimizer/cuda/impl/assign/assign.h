#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/assign.h"
#endif


namespace optimizer {

using byted_optimizer::common::AssignConfig;

class AssignCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = false;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const AssignConfig* config, int idx,
                                            StoreT* state_ptrs[]) {}

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const AssignConfig* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const AssignConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    const float lr = ctx->lr;
    if (device_math::isfinite(device_access::load(grads, idx))) {
      device_access::store(weights, idx, device_access::load(grads, idx));
    } else {
      *nan_inf_found = true;
    }
  }
};

}  // namespace optimizer

