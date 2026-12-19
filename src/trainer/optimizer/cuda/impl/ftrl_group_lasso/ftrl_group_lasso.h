#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/ftrl_group_lasso.h"
#endif

#include "../../common/cuda_utils/cuda_utils.h"

namespace optimizer {

using byted_optimizer::common::FTRLGroupLassoConfig;

class FtrlGroupLassoCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = true;
  constexpr static bool kInteractiveUpdate = true;
  constexpr static bool kSyncInFunctor = true;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const FTRLGroupLassoConfig* config,
                                            size_t n_count, size_t idx,
                                            StoreT* ns, StoreT* zs,
                                            const StoreT* weights) {
    if (idx < n_count) {
      device_access::store(ns, idx, 0);
    }
    if (weights == nullptr) {
      device_access::store(zs, idx, 0);
    } else {
      device_access::store(zs, idx, device_access::load(weights, idx));
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const FTRLGroupLassoConfig* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    auto* ns = state_ptrs[0];
    auto* zs = state_ptrs[1];

    if (weights != nullptr) {
      return device_access::load(weights, idx);
    }
    bool iszero_n;
    StoreT z_factor;
    // if nan, get 0
    return functor_recover_w<StoreT>(config, idx, nan_inf_found, ns, zs,
                                     &iszero_n, &z_factor, 0, lr);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const FTRLGroupLassoConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    const float lr = ctx->lr;
    auto* ns = state_ptrs[0];
    auto* zs = state_ptrs[1];

    StoreT w;
    bool iszero_n = false;
    if (weights == nullptr) {
      // recover previous w if w is not stored
      StoreT z_factor;
      // if nan, get 0
      w = functor_recover_w<StoreT>(config, idx, nan_inf_found, ns, zs,
                                    &iszero_n, &z_factor, 0, lr);
      __syncthreads();
    } else {
      w = device_access::load(weights, idx);
    }

    if (idx < config->weight_dim) {
      update_n_z_functor<StoreT, ComputeT>(idx, nan_inf_found, grads, ns,
                                           iszero_n, zs, w, lr);
    }
    // update w if w is stored
    if (weights != nullptr) {
      __syncthreads();
      // iszero_n=false to force computation of z_norm and z_factor
      StoreT z_factor = get_z_factor_<StoreT>(config, false, zs);
      // if nan, get current device_access::load(weights, i)
      if (idx < config->weight_dim) {
        device_access::store(weights, idx, get_w_functor_<StoreT>(config, idx, nan_inf_found, device_access::load(ns, idx), device_access::load(zs, idx),
                                   false, z_factor, device_access::load(weights, idx), lr));
      }
    }
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static StoreT functor_recover_w(
      const FTRLGroupLassoConfig* config, size_t idx, bool* nan_inf_found,
      const StoreT* ns, const StoreT* zs, bool* iszero_n, StoreT* z_factor,
      StoreT w_reset, float lr) {
    *iszero_n = iszero_n_<StoreT>(config->weight_dim, ns);
    *z_factor = get_z_factor_<StoreT>(config, *iszero_n, zs);
    return get_w_functor_<StoreT>(config, idx, nan_inf_found, device_access::load(ns, idx), device_access::load(zs, idx),
                                  *iszero_n, *z_factor, w_reset, lr);
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static bool iszero_n_(size_t count, const StoreT* ns) {
    // compute n sum and check if zero
    StoreT n_sum = reduce_sum<StoreT>(ns, count);
    return n_sum == 0;
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static StoreT get_z_factor_(
      const FTRLGroupLassoConfig* config, bool iszero_n, const StoreT* zs) {
    // if z_norm > z_threshold, output a negative factor
    // otherwise, output 1 to indicate z_norm == 0
    // if ns is all zeros, then it's before 1st step
    // no need to compute z_norm, z_factor, or w

    if (iszero_n) return 1;
    StoreT z_norm = reduce_l2norm<StoreT>(zs, config->weight_dim);
    StoreT z_threshold = config->lambda1;
    if (config->is_group_normalize)
      z_threshold *= device_math::sqrt(static_cast<float>(config->weight_dim));
    // z_factor == 1 indicates all 0 for w
    if (z_norm <= z_threshold) return 1;
    return (z_threshold - z_norm) / z_norm;
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static StoreT get_w_functor_(
      const FTRLGroupLassoConfig* config, size_t idx, bool* nan_inf_found,
      StoreT n, StoreT z, bool iszero_n, StoreT z_factor, StoreT w_reset,
      float lr) {
    // if ns is all zeros, then it's before 1st step
    // z contains the init value of w
    if (iszero_n) return z;
    StoreT w = 0;
    if (z_factor < 0) {
      // z_factor == 1 indicates all 0 for w
      w = z * z_factor /
          ((config->epsilon + device_math::sqrt(n)) / lr + config->lambda2);
    }

    if (!(*nan_inf_found) && device_math::isfinite(w) && device_math::isfinite(z_factor)) {
      return w;
    } else {
      // assign w_reset to w if nan
      *nan_inf_found = true;
      NAN_LOG_4(i % config->nan_log_interval == 0, FTRLGroupLasso, lr, w, n, z);
      return w_reset;
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void update_n_z_functor(
      size_t idx, bool* nan_inf_found, const ComputeT* grads, StoreT* ns,
      bool iszero_n, StoreT* zs, StoreT w, float lr) {
    // elementwisely upate n and z
    StoreT n = device_access::load(ns, idx);
    // if ns is all zeros, then it's before 1st step
    // z contains the init value of w
    // the actual val of z is init 0
    StoreT z = iszero_n ? 0 : device_access::load(zs, idx);
    ComputeT grad = device_access::load(grads, idx);
    // upate n and z
    StoreT new_n = n + grad * grad;
    StoreT sigma = (device_math::sqrt(new_n) - device_math::sqrt(n)) / lr;
    StoreT new_z = z + grad - sigma * w;
    if (device_math::isfinite(new_n) && device_math::isfinite(new_z)) {
      device_access::store(ns, idx, new_n);
      device_access::store(zs, idx, new_z);
    } else {
      *nan_inf_found = true;
      NAN_LOG_8(idx % config->nan_log_interval == 0, FTRLGroupLasso, lr, w, n,
                z, grad, new_n, new_z, sigma);
    }
  }
};

}  // namespace optimizer

