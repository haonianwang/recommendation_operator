#pragma once

#include <cassert>

#include "helios/curand_compat.h"
#include "acl/acl.h"
#include <cstdlib>

#include "erdos/trainer/optimizer/common/common_optimizer.h"
#include "erdos/trainer/optimizer/common/optimizer.h"
#include "erdos/trainer/optimizer/common/optimizer_config.h"
#include "../cuda_optimizer_impl/cuda_optimizer_impl.h"
#include "hessian_sketch_gpu.h"

#ifndef HELIOS_ACL_CHECK
#define HELIOS_ACL_CHECK(expr) do { if ((expr) != ACL_SUCCESS) std::abort(); } while(0)
#endif
namespace optimizer {
template<class T> inline aclError helios_acl_malloc(T** dst,size_t bytes) {
 return aclrtMalloc(reinterpret_cast<void**>(dst),bytes,ACL_MEM_MALLOC_NORMAL_ONLY);
}
inline aclError helios_acl_copy(void*dst,const void*src,size_t bytes) {
 return aclrtMemcpy(dst,bytes,src,bytes,ACL_MEMCPY_HOST_TO_DEVICE);
}


#define SMEM_ALIGN_TYPE double
#define SMEM_ALIGN_SIZE sizeof(SMEM_ALIGN_TYPE)
#define SMEM_ALIGN(sz) ((sz + SMEM_ALIGN_SIZE - 1) & ~(SMEM_ALIGN_SIZE - 1))

template <typename StoreT, typename ComputeT>
UpdateKernelParams get_update_kernel_params(const Optimizer* opt, int rank_num,
                                            int current_step,
                                            bool update_by_mini_batch,
                                            bool update_by_avg,
                                            bool ignore_zero_grad) {
  UpdateKernelParams params{};
  int grad_smem_bytes = update_by_mini_batch
                            ? 0
                            : SMEM_ALIGN(opt->weight_dim() * sizeof(ComputeT));
  int opt_smem_bytes = SMEM_ALIGN(opt->opt_data_dim() * sizeof(StoreT));
  int opt_ext_smem_bytes =
      SMEM_ALIGN(opt->config()->opt_external_buffer_dim * sizeof(StoreT));
  if (opt->config()->weight_dim > 1024) {
    opt_ext_smem_bytes =
        SMEM_ALIGN(opt->config()->opt_external_buffer_dim * 2 * sizeof(StoreT));
  }

  int extern_smem_bytes =
      update_by_mini_batch
          ? SMEM_ALIGN((sizeof(void*) + sizeof(int)) * rank_num)
          : 0;
  int smem_bytes =
      grad_smem_bytes + opt_smem_bytes + opt_ext_smem_bytes + extern_smem_bytes;
  params.grad_smem_bytes = grad_smem_bytes;
  params.opt_smem_bytes = opt_smem_bytes;
  params.opt_ext_smem_bytes = opt_ext_smem_bytes;
  params.total_smem_bytes = smem_bytes;
  params.global_step = current_step;
  params.update_by_mini_batch = update_by_mini_batch;
  params.update_by_avg = update_by_avg;
  params.ignore_zero_grad = ignore_zero_grad;
  return params;
}

template <typename DerivedOptT, typename CustomConfigT, typename OptStoreT,
          typename OptHostImplT, typename OptDeviceImplT>
class CudaOptimizer
    : public CommonOptimizer<CustomConfigT, OptStoreT, OptHostImplT,
                             OptDeviceEnum::CUDA> {
 public:
  friend class CUDAOptimizerProxy;
  using BaseT = CommonOptimizer<CustomConfigT, OptStoreT, OptHostImplT,
                                OptDeviceEnum::CUDA>;
  using BaseT::device_type;
  using BaseT::NumStates;
  using BaseT::opt_idx;
  using BaseT::OptimizerName;
  using typename BaseT::Config;
  using typename BaseT::CustomConfig;
  using typename BaseT::StoreT;

  constexpr static bool kUseOptStateInGet = OptDeviceImplT::kUseOptStateInGet;
  constexpr static bool kInteractiveUpdate = OptDeviceImplT::kInteractiveUpdate;
  constexpr static bool kSyncInFunctor = OptDeviceImplT::kSyncInFunctor;

  CudaOptimizer() : BaseT() {}

  template <typename T>
  DEVICE_QUALIFIER T* get_w(T* opt_data) const {
    return this->device_config()->is_store_w ? opt_data : nullptr;
  }

  DEVICE_QUALIFIER void decompress_state(const OptStoreT* state_ptrs[],
                                         void* ext_buffer) const {
    auto* config = this->device_config();
    auto* sketcher = this->device_sketcher_;
    if (config->opt_hessian_sketch_idx != LG_OPTIMIZER_NO_HESSIAN_SKETCH) {
      // compress
      state_ptrs[config->opt_hessian_sketch_idx] =
          sketcher->decompress(state_ptrs[config->opt_hessian_sketch_idx],
                               reinterpret_cast<OptStoreT*>(ext_buffer));
    }
  }

  template <typename ComputeT>
  DEVICE_QUALIFIER void compress_state(OptStoreT* decompressed_state_ptr,
                                       OptStoreT* compressed_state_ptr,
                                       ComputeT* grad_buffer,
                                       OptStoreT* ns_backups,
                                       bool update_by_mini_batch) const {
    auto* config = this->device_config();
    auto* sketcher = this->device_sketcher_;
    if (config->opt_hessian_sketch_idx != LG_OPTIMIZER_NO_HESSIAN_SKETCH) {
      if (update_by_mini_batch) {
        // accumulate(grad^2) = ns - ns_backup

        // provide an array when weight_dim > 1024
        // else provide a single value in register
        sketcher->compress_with_n(decompressed_state_ptr, compressed_state_ptr,
                                  ns_backups);
      } else {
        sketcher->compress(decompressed_state_ptr, compressed_state_ptr,
                           grad_buffer);
      }
    }
  }

  // Init Interface
  template <typename ComputeT>
  DEVICE_QUALIFIER void init(OptStoreT* embeds, void* state,
                             bool is_filter) const {
    auto* config = this->device_config();
    auto* real_opt = static_cast<const DerivedOptT*>(this);

    for (int sid = threadIdx.x; sid < config->weight_dim; sid += blockDim.x) {
      if (is_filter) {
        reinterpret_cast<ComputeT*>(embeds)[sid] = 0;
        continue;
      }
      real_opt->template element_init<ComputeT>(
          embeds, sid, static_cast<curandState*>(state));
    }
  }

  // Get Interface
  template <typename ComputeT>
  DEVICE_QUALIFIER void get(const OptStoreT* opt_data,
                            const EmbeddingSliceMeta& slice_config,
                            ComputeT* weights, const int64_t* row_offsets,
                            const int64_t* positions, void* ext_buffer,
                            bool skip_all) const {
    auto* config = this->device_config();
    auto* real_opt = static_cast<const DerivedOptT*>(this);

    const OptStoreT* slice_data = opt_data + slice_config.slice_begin;

    int bid = blockIdx.x;
    int tid = threadIdx.x;

    const OptStoreT* w = get_w(slice_data);
    const OptStoreT* state_ptrs[NumStates > 0 ? NumStates : 1];

    bool is_lazy_fill_zero = skip_all || opt_data == nullptr;

    // stage 1: decompress states if needed
    if constexpr (kUseOptStateInGet) {
      if (!is_lazy_fill_zero) {
        unpack_states(slice_data, state_ptrs);
        if (config->opt_hessian_sketch_idx != LG_OPTIMIZER_NO_HESSIAN_SKETCH) {
          decompress_state(state_ptrs, ext_buffer);
        }
      }
    }

    // stage 2: actual get
    for (int sid = tid; sid < config->weight_dim; sid += blockDim.x) {
      OptStoreT value;
      if (is_lazy_fill_zero) {  // skip all or filtered
        value = 0.0;
      } else {
        value = real_opt->template element_get<ComputeT>(w, state_ptrs, sid);
      }
      auto pos_start = (bid > 0) ? row_offsets[bid - 1] : 0;
      auto pos_end = row_offsets[bid];
      for (int64_t p = pos_start; p < pos_end; p++) {
        auto emb_idx = positions[p] + slice_config.weight_begin + sid;
        weights[emb_idx] = (ComputeT)value;  // dtype cast here
      }
    }
  }

  // Opt Interface
  template <typename ComputeT>
  DEVICE_QUALIFIER void opt(OptStoreT* opt_data,
                            const EmbeddingSliceMeta& slice_config,
                            const ComputeT* grads, const int64_t* row_offsets,
                            const int64_t* positions, const FIDStatT* fid_stats,
                            UpdateKernelParams& params, void* ext_buffer,
                            uint32_t* update_nan_flag) const {
    auto* config = this->device_config();
    auto* real_opt = static_cast<const DerivedOptT*>(this);

    OptStoreT* embed_slice_start = opt_data + slice_config.slice_begin;

    int bid = blockIdx.x;
    int tid = threadIdx.x;

    // shared memory format: grad, opt, opt_extra, extern
    auto* shared_memory = reinterpret_cast<char*>(ext_buffer);
    auto* grad_buffer = reinterpret_cast<ComputeT*>(shared_memory);
    auto* opt_buffer = reinterpret_cast<OptStoreT*>(
        shared_memory + SMEM_ALIGN(params.grad_smem_bytes));
    int extra_start =
        SMEM_ALIGN(params.grad_smem_bytes + params.opt_smem_bytes);
    OptStoreT* opt_ext_buffer =
        reinterpret_cast<OptStoreT*>(shared_memory + extra_start);
    // only used when weight_dim > 1024
    OptStoreT* ns_backups = opt_ext_buffer + config->weight_dim;
    int extern_start =
        SMEM_ALIGN(params.grad_smem_bytes + params.opt_smem_bytes +
                   params.opt_ext_smem_bytes);
    auto* extern_buffer =
        reinterpret_cast<OptStoreT*>(shared_memory + extern_start);

    auto functor_skip_update = [config](const ComputeT* grad) {
      bool skip_update = true;
      for (int k = 0; k < config->weight_dim; ++k) {
        if (grad[k] != 0.0f) {
          skip_update = false;
          break;
        }
      }
      return skip_update;
    };

    for (int i = tid; i < config->slice_data_dim; i += blockDim.x) {
      opt_buffer[i] = embed_slice_start[i];
    }
    if constexpr (kInteractiveUpdate) {
      __syncthreads();
    }

    auto pos_start = (bid > 0) ? row_offsets[bid - 1] : 0;
    auto pos_end = row_offsets[bid];

    // stage 1: decompress states
    OptStoreT ns_backup;
    OptStoreT* w = get_w(opt_buffer);
    OptStoreT* state_ptrs[NumStates > 0 ? NumStates : 1];
    unpack_states(opt_buffer, state_ptrs);
    auto* sketcher = static_cast<HessianSketcherGPU*>(this->device_sketcher_);
    OptStoreT *compressed_state_ptr = nullptr,
              *decompressed_state_ptr = nullptr;
    if (config->opt_hessian_sketch_idx != LG_OPTIMIZER_NO_HESSIAN_SKETCH) {
      compressed_state_ptr = state_ptrs[config->opt_hessian_sketch_idx];
      decompress_state(state_ptrs, opt_ext_buffer);
      decompressed_state_ptr = state_ptrs[config->opt_hessian_sketch_idx];
      __syncthreads();
      if (config->weight_dim > 1024) {
        for (int sid = tid; sid < config->weight_dim; sid += blockDim.x) {
          ns_backups[sid] = decompressed_state_ptr[sid];
        }
      } else {
        ns_backup = decompressed_state_ptr[tid];
      }
      __syncthreads();
    }

    OptContext<OptStoreT, ComputeT> opt_ctx;
    opt_ctx.data = opt_buffer;
    opt_ctx.w = w;
    opt_ctx.state_ptrs = state_ptrs;
    opt_ctx.global_step = params.global_step;
    opt_ctx.update_by_avg = params.update_by_avg;

    // stage 2: actual optimize
    // update_by_mini_batch
    bool skip_update = false;
    if (params.update_by_mini_batch) {
      opt_ctx.queue_count = pos_end - pos_start;
      opt_ctx.queue_grad = reinterpret_cast<const ComputeT**>(extern_buffer);
      opt_ctx.queue_fid_count =
          reinterpret_cast<int*>(opt_ctx.queue_grad + opt_ctx.queue_count);
      for (int64_t p = pos_start, j = 0; p < pos_end; ++p) {
        auto grad_first = positions[p] + slice_config.weight_begin;
        if (params.ignore_zero_grad &&
            functor_skip_update(grads + grad_first)) {
          --opt_ctx.queue_count;
        } else {
          opt_ctx.queue_grad[j] = grads + grad_first;
          opt_ctx.queue_fid_count[j] = fid_stats[p];
          ++j;
        }
      }
      skip_update = (opt_ctx.queue_count == 0);

    } else {  // update by sum
      opt_ctx.grad = grad_buffer;
      for (int64_t i = pos_start; i < pos_end; ++i) {
        opt_ctx.fid_count += fid_stats[i];
      }
      for (int sid = tid; sid < config->weight_dim; sid += blockDim.x) {
        grad_buffer[sid] = ComputeT(0.0f);
        for (int64_t i = pos_start; i < pos_end; ++i) {
          auto grad_idx = positions[i] + slice_config.weight_begin + sid;
          grad_buffer[sid] += grads[grad_idx];
        }
      }
      skip_update =
          (params.ignore_zero_grad && functor_skip_update(grad_buffer));
    }

    __syncthreads();
    if (!skip_update) {
      for (int sid = tid; sid < config->weight_dim; sid += blockDim.x) {
        opt_ctx.idx = sid;
        this->element_opt<ComputeT>(opt_ctx, update_nan_flag);
      }
    }
    __syncthreads();

    // stage3: compress back if needed
    if (config->opt_hessian_sketch_idx != LG_OPTIMIZER_NO_HESSIAN_SKETCH) {
      compress_state(decompressed_state_ptr, compressed_state_ptr, grad_buffer,
                     config->weight_dim > 1024 ? ns_backups : &ns_backup,
                     params.update_by_mini_batch);
    }

    if constexpr (kInteractiveUpdate) {
      __syncthreads();
    }
    // write back to chunk store

    for (int sid = tid; sid < config->slice_data_dim; sid += blockDim.x) {
      embed_slice_start[sid] = opt_buffer[sid];
    }
  }

  // public for backward compatibility, should be protected
  // protected:
 public:
  // Element Init
  template <typename ComputeT>
  DEVICE_QUALIFIER void element_init(OptStoreT* opt_data, int idx,
                                     curandState* state) const {
    auto* config = this->device_config();
    auto* sketcher = static_cast<HessianSketcherGPU*>(this->device_sketcher_);

    if (config->is_store_w) {
      OptStoreT* w = opt_data + idx;
      *w = init_weight_from_config(this->device_config(), state);
      //      *w = 0.1;
    }

    // device code doesn't allow 0-size variable
    OptStoreT* state_ptrs[NumStates > 0 ? NumStates : 1];
    unpack_states(opt_data, state_ptrs);
    if (config->opt_hessian_sketch_idx == LG_OPTIMIZER_NO_HESSIAN_SKETCH) {
      OptDeviceImplT::template init_functor<OptStoreT, ComputeT>(
          &this->device_config()->custom_config, idx, state_ptrs);
    } else {
      assert(NumStates == 1);
      // only works when NumStates == 1,
      // otherwise override init in derived class
      if (idx < sketcher->total_size_) {
        OptDeviceImplT::template init_functor<OptStoreT, ComputeT>(
            &this->device_config()->custom_config, idx, state_ptrs);
      }
    }
  }

  template <typename ComputeT>
  DEVICE_QUALIFIER OptStoreT element_get(const OptStoreT* w,
                                         const OptStoreT* state_ptrs[],
                                         int idx) const {
    auto* config = this->device_config();
    bool nan_inf_found = false;
    float real_lr = config->lr * device_opt_state()->lr_scale_factor;
    return OptDeviceImplT::template get_functor<OptStoreT, ComputeT>(
        &this->device_config()->custom_config, idx, &nan_inf_found,
        (const OptStoreT**)state_ptrs, w, real_lr);
  }

  template <typename ComputeT>
  DEVICE_QUALIFIER void element_opt(OptContext<OptStoreT, ComputeT>& context,
                                    uint32_t* update_nan_flag = nullptr) const {
    auto* config = this->device_config();
    auto* sketcher = static_cast<HessianSketcherGPU*>(this->device_sketcher_);

    // unpack context
    int idx = context.idx;
    const ComputeT* g = context.grad;

    // device code doesn't allow 0-size variable
    OptStoreT** state_ptrs = context.state_ptrs;
    OptStoreT* w = context.w;
    context.current_step = context.global_step;
    context.batchsize = context.fid_count;
    context.lr = config->lr * device_opt_state()->lr_scale_factor;
    bool nan_inf_found = false;
    bool any_nan_inf_found = false;

    if (context.queue_count > 0) {  // update_by_mini_batch
      for (int i = 0; i < context.queue_count; ++i) {
        nan_inf_found = false;
        if (context.update_by_avg) {
          const_cast<ComputeT**>(context.queue_grad)[i][idx] /=
              context.queue_fid_count[i];
        }
        g = context.queue_grad[i];
        context.batchsize = context.queue_fid_count[i];
        OptDeviceImplT::template opt_ctx_functor<OptStoreT, ComputeT>(
            &this->device_config()->custom_config, idx, &nan_inf_found, g,
            state_ptrs, w, &context);
        any_nan_inf_found = any_nan_inf_found || nan_inf_found;
        // manually call cuda_sync() to fix some bugs when
        // update_by_mini_batch==true for some cases such as AdaCount
        if (config->call_cuda_sync_after_opt) {
          __syncthreads();
        }
      }
    } else {  // update_by_sum
      if (context.update_by_avg) {
        const_cast<ComputeT*>(g)[idx] /= context.batchsize;
      }
      OptDeviceImplT::template opt_ctx_functor<OptStoreT, ComputeT>(
          &this->device_config()->custom_config, idx, &nan_inf_found, g,
          state_ptrs, w, &context);
      any_nan_inf_found = nan_inf_found;
    }
    if (any_nan_inf_found && update_nan_flag != nullptr) {
      atomicExch(update_nan_flag, uint32_t{1});
    }
  }

  template <typename T>
  DEVICE_QUALIFIER void unpack_states(T* opt_data, T* state_ptrs[]) const {
    auto* config = this->device_config();
    size_t offset = config->is_store_w ? config->weight_dim : 0;
    for (int i = 0; i < NumStates; i++) {
      state_ptrs[i] = opt_data + config->state_offsets[i] + offset;
    }
  }

  Optimizer* ToDevice() {
    if (this->weight_dim() > 1024 && kSyncInFunctor) {
      LOG(FATAL) << "kSyncInFunctor is not supported for weight_dim >= 1024 "
                    "for Optimizer "
                 << OptimizerName << ", weight_dim: " << this->weight_dim()
                 << ", this optimizer debug_string: [" << this->debug_string()
                 << "]";
    }
    if (this->sketcher_ != nullptr) {
      device_sketcher_ =
          static_cast<HessianSketcherGPU*>(this->sketcher_->to_device());
    }
    // copy config
    HELIOS_ACL_CHECK(helios_acl_malloc(&device_config_, sizeof(Config)));
    HELIOS_ACL_CHECK(helios_acl_copy(this->device_config_, this->config_,
                             sizeof(Config)));
    // copy opt_state
    HELIOS_ACL_CHECK(helios_acl_malloc(&device_opt_state_, sizeof(OptState)));
    HELIOS_ACL_CHECK(helios_acl_copy(device_opt_state_, this->opt_state_,
                             sizeof(OptState)));

    Optimizer* device_opt;
    HELIOS_ACL_CHECK(helios_acl_malloc(&device_opt, sizeof(DerivedOptT)));
    HELIOS_ACL_CHECK(helios_acl_copy(device_opt, this, sizeof(DerivedOptT)));
    return device_opt;
  }

  void UpdateStateToDevice() {
    HELIOS_ACL_CHECK(helios_acl_copy(this->device_opt_state_, this->opt_state_,
                             sizeof(OptState)));
  }

  DEVICE_QUALIFIER const Config* device_config() const {
    return device_config_;
  }
  DEVICE_QUALIFIER Config* mut_device_config() { return device_config_; }

  DEVICE_QUALIFIER const OptState* device_opt_state() const {
    return device_opt_state_;
  }
  DEVICE_QUALIFIER OptState* mut_device_opt_state() {
    return device_opt_state_;
  }

 protected:
  DEVICE_QUALIFIER float init_weight_from_config(const OptimizerConfig* config,
                                                 curandState* state) const {
    float w = 0;
    if (config->init_factor > 0) {
      float uniform_rand = curand_uniform(state);
      float normal_rand = curand_normal(state);
      if (config->init_config.init_type == InitType::UNDEFINED ||
          config->init_config.init_type == InitType::UNSUPPORT) {
        w = config->init_factor * (uniform_rand - 0.5);
      } else if (config->init_config.init_type == InitType::UNIFORM) {
        w = config->init_config.low +
            uniform_rand * (config->init_config.high - config->init_config.low);
      } else if (config->init_config.init_type == InitType::NORMAL) {
        w = normal_rand * config->init_config.high;
      }
    } else {
      w = -1 * config->init_factor;
    }
    return w;
  }

  HessianSketcherGPU* device_sketcher_;
  Config* device_config_;
  OptState* device_opt_state_;
};

}  // namespace optimizer

