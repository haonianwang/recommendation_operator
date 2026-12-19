#pragma once
#include "../../common/cuda_optimizer_impl/cuda_optimizer_impl.h"

#if HELIOS_WITH_ERDOS
#include "erdos/optimizer/config/adacount_group_lasso.h"
#endif

#include "../../common/cuda_utils/cuda_utils.h"

namespace optimizer {

using byted_optimizer::common::AdaCountGroupLassoConfig;

class AdaCountGroupLassoCUDAImpl : public CUDAOptimizerImpl {
 public:
  constexpr static bool kUseOptStateInGet = true;
  constexpr static bool kInteractiveUpdate = true;
  constexpr static bool kSyncInFunctor = true;

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(
      const AdaCountGroupLassoConfig* config, size_t n_count, size_t idx,
      StoreT* ns, StoreT* zs, const StoreT* weights) {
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
  DEVICE_QUALIFIER static StoreT get_functor(
      const AdaCountGroupLassoConfig* config, int idx, bool* nan_inf_found,
      const StoreT* state_ptrs[], const StoreT* weights, float lr) {
    if (weights != nullptr) {
      return device_access::load(weights, idx);
    } else {
      const StoreT *ns = state_ptrs[0], *zs = state_ptrs[1];
      bool iszero_n;
      StoreT z_factor;
      // if nan, get 0
      return functor_recover_w<StoreT>(idx, nan_inf_found, ns, zs, &iszero_n,
                                       &z_factor, 0, config, lr);
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const AdaCountGroupLassoConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    StoreT *ns = state_ptrs[0], *zs = state_ptrs[1];
    StoreT n = device_access::load(ns, 0);
    StoreT z = device_access::load(zs, idx);
    StoreT w;
    bool iszero_n = false;
    if (weights == nullptr) {
      // recover previous w if w is not stored
      StoreT z_factor;
      // if nan, get 0
      w = functor_recover_w<StoreT>(idx, nan_inf_found, ns, zs, &iszero_n,
                                    &z_factor, 0, config, ctx->lr);
      __syncthreads();
    } else {
      w = device_access::load(weights, idx);
    }
    update_z_functor<StoreT, ComputeT>(idx, nan_inf_found, grads, n, zs, w,
                                       config, ctx);
    StoreT new_n = get_new_n_<StoreT>(n, config, ctx);

    if (idx == 0) update_n_<StoreT>(nan_inf_found, ns, new_n, config);
    // update w if w is stored
    if (weights != nullptr) {
      __syncthreads();
      // iszero_n=false to force computation of z_norm and z_factor
      StoreT z_factor = get_z_factor_<StoreT>(config, false, zs);
      // if nan, get current device_access::load(weights, i)
      device_access::store(weights, idx, get_w_functor_<StoreT>(config, idx, nan_inf_found, device_access::load(ns, 0), device_access::load(zs, idx),
                                 false, z_factor, device_access::load(weights, idx), ctx->lr));
    }
  }

 private:
  template <typename StoreT>
  DEVICE_QUALIFIER static StoreT get_z_factor_(
      const AdaCountGroupLassoConfig* config, bool iszero_n, const StoreT* zs) {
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
      const AdaCountGroupLassoConfig* config, size_t idx, bool* nan_inf_found,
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
      NAN_LOG_4(idx % config->nan_log_interval == 0, AdaCountGroupLasso, lr, w,
                n, z);
      return w_reset;
    }
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static StoreT functor_recover_w(
      size_t i, bool* nan_inf_found, const StoreT* ns, const StoreT* zs,
      bool* iszero_n, StoreT* z_factor, StoreT w_reset,
      const AdaCountGroupLassoConfig* config, float lr) {
    StoreT n = device_access::load(ns, 0);
    *iszero_n = (n == 0);
    *z_factor = get_z_factor_<StoreT>(config, *iszero_n, zs);
    return get_w_functor_<StoreT>(config, i, nan_inf_found, n, device_access::load(zs, i), *iszero_n,
                                  *z_factor, w_reset, lr);
  }
  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void update_z_functor(
      size_t i, bool* nan_inf_found, const ComputeT* grads, StoreT n,
      StoreT* zs, StoreT w, const AdaCountGroupLassoConfig* config,
      const OptContext<StoreT, ComputeT>* ctx) {
    // elementwisely update and z
    // if ns is all zeros, then it's before 1st step
    // z contains the init value of w
    // the actual val of z is init 0
    StoreT z = (n == 0) ? 0 : device_access::load(zs, i);
    ComputeT grad = device_access::load(grads, i);
    // update z using new n
    StoreT new_n = n + ctx->batchsize;
    StoreT sigma = (device_math::sqrt(new_n) - device_math::sqrt(n)) / ctx->lr;
    StoreT new_z = z + grad - sigma * w;
    if (device_math::isfinite(new_n) && device_math::isfinite(new_z)) {
      device_access::store(zs, i, new_z);
    } else {
      *nan_inf_found = true;
      NAN_LOG_8(i % config->nan_log_interval == 0, AdaCountGroupLasso, ctx->lr,
                w, n, z, grad, new_n, new_z, sigma);
    }
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_new_n_(
      StoreT n, const AdaCountGroupLassoConfig* config,
      const OptContext<StoreT, ComputeT>* ctx) {
    if (n < 0) {
      NAN_LOG_1(true, AdaCountGroupLasso, n);
      n = 0;
    }
    return n + ctx->batchsize;
  }

  template <typename StoreT>
  DEVICE_QUALIFIER static void update_n_(
      bool* nan_inf_found, StoreT* ns, StoreT new_n,
      const AdaCountGroupLassoConfig* config) {
    if (*nan_inf_found == false) {
      device_access::store(ns, 0, new_n);
    } else {
      NAN_LOG_2(true, AdaCountGroupLasso, *ns, new_n);
    }
  }
};

}  // namespace optimizer
