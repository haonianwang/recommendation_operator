#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/moving_average.h"
#endif


namespace optimizer {

using byted_optimizer::common::MovingAverageConfig;

class MovingAverageCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = false;
  constexpr static bool kInteractiveUpdate = false;
  constexpr static bool kSyncInFunctor = false;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const MovingAverageConfig* config,
                                            int idx, StoreT* state_ptrs[]) {}

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const MovingAverageConfig* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    return device_access::load(weights, idx);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const MovingAverageConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    const float lr = ctx->lr;
    // note: lr is unused in this optimizer
    auto momentum = config->momentum;
    float new_w = momentum * device_access::load(weights, idx);
    if (config->fid_cnt_normalization) {
      // Not Implemented
    } else {
      new_w += (1 - momentum) * device_access::load(grads, idx);
    }
    if (!device_math::isnan(new_w)) {
      device_access::store(weights, idx, new_w);
    } else {
      *nan_inf_found = true;
    }
  }
};

}  // namespace optimizer

