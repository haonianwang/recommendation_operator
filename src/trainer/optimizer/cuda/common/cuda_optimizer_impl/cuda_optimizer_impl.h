#pragma once

#include <cassert>
#include <limits>
#include <algorithm>
#include "helios/compat.h"
#include "standalone_config.h"
#include "device_math.h"
#include "device_access.h"
#include <tuple>

namespace optimizer {

template <typename StoreT, typename ComputeT>
struct OptContext {
  size_t fid_count = 0;
  const ComputeT* grad;
  StoreT* data;
  StoreT* w;
  StoreT** state_ptrs;

  int idx;
  StoreT* ext_buffer{nullptr};
  size_t global_step = 0;
  // for update_by_mini_batch && hessian_sketch
  int queue_count = 0;
  int* queue_fid_count;
  const ComputeT** queue_grad;

  // from byted_optimizer::common::OptCtx
  float lr;
  size_t current_step = 0;
  size_t batchsize = 0;
  bool update_by_avg = false;
};

// Interface proto for CUDAOptimizerImpl
class CUDAOptimizerImpl {
 private:
  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void init_functor(const OptCustomConfig* config,
                                            int idx, StoreT* state_ptrs[]) {
    assert(false);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static StoreT get_functor(const OptCustomConfig* config,
                                             int idx, bool* nan_inf_found,
                                             const StoreT* state_ptrs[],
                                             const StoreT* weights, float lr) {
    assert(false);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_functor(const OptCustomConfig* config,
                                           int idx, bool* nan_inf_found,
                                           const ComputeT* grads,
                                           StoreT* state_ptrs[],
                                           StoreT* weights, float lr) {
    assert(false);
  }

  template <typename StoreT, typename ComputeT>
  DEVICE_QUALIFIER static void opt_ctx_functor(
      const OptCustomConfig* config, int idx, bool* nan_inf_found,
      const ComputeT* grads, StoreT* state_ptrs[], StoreT* weights,
      OptContext<StoreT, ComputeT>* ctx) {
    assert(false);
  }
};

}  // namespace optimizer

#ifndef NAN_LOG_1
#define NAN_LOG_1(...) ((void)0)
#define NAN_LOG_2(...) ((void)0)
#define NAN_LOG_3(...) ((void)0)
#define NAN_LOG_4(...) ((void)0)
#define NAN_LOG_5(...) ((void)0)
#define NAN_LOG_6(...) ((void)0)
#define NAN_LOG_7(...) ((void)0)
#define NAN_LOG_8(...) ((void)0)
#define NAN_LOG_9(...) ((void)0)
#define NAN_LOG_10(...) ((void)0)
#endif
