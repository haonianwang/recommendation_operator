#pragma once
#include "../cuda_optimizer_impl/cuda_optimizer_impl.h"
#include "helios/curand_compat.h"
#include "../../impl/adacount/adacount_impl.h"
#include "../../impl/adacount_group_lasso/adacount_group_lasso.h"
#include "../../impl/adagrad/adagrad.h"
#include "../../impl/adamw/adamw.h"
#include "../../impl/adanorm/adanorm.h"
#include "../../impl/assign/assign.h"
#include "../../impl/ftrl/ftrl.h"
#include "../../impl/ftrl_group_lasso/ftrl_group_lasso.h"
#include "../../impl/ftrl_vec/ftrl_vec.h"
#include "../../impl/moving_average/moving_average.h"
#if !defined(HELIOS_EMBEDDING_PRIMARY_ONLY) || !HELIOS_EMBEDDING_PRIMARY_ONLY
#include "../../impl/rmsprop_v2/rmsprop_v2.h"
#endif
#include "../../impl/sgd/sgd.h"
#if HELIOS_WITH_ERDOS
#include "erdos/trainer/optimizer/common/common_optimizer.h"
#include "hessian_sketch_gpu.h"
#else
#include "trainer/embedding/standalone_types.h"
namespace optimizer {
// Only the fields referenced by the archived kernels, for standalone tests.
struct EmbeddingSliceMeta { size_t slice_begin=0, weight_begin=0, opt_data_dim=0; };
struct UpdateKernelParams {
  int grad_smem_bytes=0, opt_smem_bytes=0, opt_ext_smem_bytes=0, total_smem_bytes=0;
  size_t global_step=0;
  bool update_by_mini_batch=false, update_by_avg=false, ignore_zero_grad=false;
};
using FIDStatT = embedding::FIDStatT;
enum class StandaloneInitType { UNDEFINED=0, UNSUPPORT=1, UNIFORM=2, NORMAL=3 };
struct StandaloneInitConfig { StandaloneInitType init_type=StandaloneInitType::UNDEFINED;float low=0,high=1; };
template<class C> struct StandaloneOptimizerConfig {
  C custom_config{};
  int weight_dim=1, slice_data_dim=1, opt_data_dim=1, opt_external_buffer_dim=0;
  int state_offsets[3]{0,0,0};
  bool is_store_w=true, call_cuda_sync_after_opt=false, is_loss_aware=false;
  float lr=0.01f, init_factor=0.0f;
  StandaloneInitConfig init_config{};
};
struct StandaloneOptState { float lr_scale_factor=1.0f; };
}
#endif

namespace optimizer {
#define SMEM_ALIGN_TYPE double
#define SMEM_ALIGN_SIZE sizeof(SMEM_ALIGN_TYPE)
#define SMEM_ALIGN(sz) (((sz) + SMEM_ALIGN_SIZE - 1) & ~(SMEM_ALIGN_SIZE - 1))

#if !HELIOS_WITH_ERDOS
// Device adapter with the original init/get/opt and element_* signatures.
// ConfigT is a real SDK OptimizerConfig in external mode, or the explicitly
// standalone config above. No virtual dispatch or host SDK ABI is fabricated.
template<class CustomConfigT, class StoreT_, class OptDeviceImplT, int StateCount,
         class RuntimeConfigT = StandaloneOptimizerConfig<CustomConfigT>>
class AscendOptimizer {
public:
  using StoreT=StoreT_;
  using Config=RuntimeConfigT;
  static constexpr int NumStates=StateCount;
  static constexpr bool kUseOptStateInGet=OptDeviceImplT::kUseOptStateInGet;
  static constexpr bool kInteractiveUpdate=OptDeviceImplT::kInteractiveUpdate;
  static constexpr bool kSyncInFunctor=OptDeviceImplT::kSyncInFunctor;
  Config* config_=nullptr;
  StandaloneOptState* opt_state_=nullptr;
  __host__ __aicore__ AscendOptimizer() = default;
  __host__ __aicore__ explicit AscendOptimizer(Config* c, StandaloneOptState* s=nullptr):config_(c),opt_state_(s){}
  // The adapter itself is a GM object in the original embedding contract.
  // Load its pointer fields with a GM intrinsic as well as the pointed data.
  DEVICE_QUALIFIER Config* gm_config_ptr() const {
    auto bits=device_access::gm_load(reinterpret_cast<const uint64_t*>(&config_));
    return reinterpret_cast<Config*>(bits);
  }
  DEVICE_QUALIFIER StandaloneOptState* gm_opt_state_ptr() const {
    auto bits=device_access::gm_load(reinterpret_cast<const uint64_t*>(&opt_state_));
    return reinterpret_cast<StandaloneOptState*>(bits);
  }
  DEVICE_QUALIFIER const Config* device_config() const { return gm_config_ptr(); }
  DEVICE_QUALIFIER Config* mut_device_config() { return gm_config_ptr(); }
  DEVICE_QUALIFIER static bool gm_bool(const bool*p) {
    return device_access::gm_load(reinterpret_cast<const unsigned char*>(p))!=0;
  }
  DEVICE_QUALIFIER static bool generic_bool(const bool*p) {
    // A private/UB byte load at packed bool offset 25/26 need not be aligned.
    // Read its aligned containing word and extract only the requested byte.
    uintptr_t address=reinterpret_cast<uintptr_t>(p);
    const uint32_t*word=reinterpret_cast<const uint32_t*>(address&~uintptr_t(3));
    uint32_t value=device_access::load(word);
    return ((value>>((address&3)*8))&255)!=0;
  }
  DEVICE_QUALIFIER static EmbeddingSliceMeta load_slice(const EmbeddingSliceMeta&slice) {
    EmbeddingSliceMeta value;
    value.slice_begin=device_access::load(&slice.slice_begin);
    value.weight_begin=device_access::load(&slice.weight_begin);
    value.opt_data_dim=device_access::load(&slice.opt_data_dim);
    return value;
  }
  DEVICE_QUALIFIER static UpdateKernelParams load_params(const UpdateKernelParams&params) {
    UpdateKernelParams value;
    value.grad_smem_bytes=device_access::load(&params.grad_smem_bytes);
    value.opt_smem_bytes=device_access::load(&params.opt_smem_bytes);
    value.opt_ext_smem_bytes=device_access::load(&params.opt_ext_smem_bytes);
    value.total_smem_bytes=device_access::load(&params.total_smem_bytes);
    value.global_step=device_access::load(&params.global_step);
    value.update_by_mini_batch=generic_bool(&params.update_by_mini_batch);
    value.update_by_avg=generic_bool(&params.update_by_avg);
    value.ignore_zero_grad=generic_bool(&params.ignore_zero_grad);
    return value;
  }
  DEVICE_QUALIFIER CustomConfigT load_custom_config(const CustomConfigT*p) const {
    CustomConfigT c;
    using namespace byted_optimizer::common;
    if constexpr(std::is_same<CustomConfigT,AdaCountConfig>::value || std::is_same<CustomConfigT,AdaGradConfig>::value || std::is_same<CustomConfigT,AdaNormConfig>::value) {
      c.init_state_value=device_access::gm_load(&p->init_state_value);
      c.clip_state_value=device_access::gm_load(&p->clip_state_value);
      c.weight_decay=device_access::gm_load(&p->weight_decay);
      c.ignore_zero_grad=gm_bool(&p->ignore_zero_grad);
      c.nan_log_interval=device_access::gm_load(&p->nan_log_interval);
      if constexpr(std::is_same<CustomConfigT,AdaNormConfig>::value) {
        c.norm_reduce_size=device_access::gm_load(&p->norm_reduce_size);
        c.weight_dim=device_access::gm_load(&p->weight_dim);
        c.max_reduce=gm_bool(&p->max_reduce);
      }
    } else if constexpr(std::is_same<CustomConfigT,AdamWConfig>::value) {
      c.weight_decay=device_access::gm_load(&p->weight_decay);
      c.beta1=device_access::gm_load(&p->beta1);c.beta2=device_access::gm_load(&p->beta2);
      c.epsilon=device_access::gm_load(&p->epsilon);c.nan_log_interval=device_access::gm_load(&p->nan_log_interval);
    } else if constexpr(std::is_same<CustomConfigT,FTRLConfig>::value) {
      c.clip_state_value=device_access::gm_load(&p->clip_state_value);
      c.const_bias=device_access::gm_load(&p->const_bias);
      c.lambda1=device_access::gm_load(&p->lambda1);c.lambda2=device_access::gm_load(&p->lambda2);
      c.epsilon=device_access::gm_load(&p->epsilon);c.nan_log_interval=device_access::gm_load(&p->nan_log_interval);
    } else if constexpr(std::is_same<CustomConfigT,AdaCountGroupLassoConfig>::value || std::is_same<CustomConfigT,FTRLGroupLassoConfig>::value) {
      c.weight_dim=device_access::gm_load(&p->weight_dim);
      c.lambda1=device_access::gm_load(&p->lambda1);c.lambda2=device_access::gm_load(&p->lambda2);
      c.epsilon=device_access::gm_load(&p->epsilon);c.is_group_normalize=gm_bool(&p->is_group_normalize);
      c.nan_log_interval=device_access::gm_load(&p->nan_log_interval);
    } else if constexpr(std::is_same<CustomConfigT,MovingAverageConfig>::value) {
      c.momentum=device_access::gm_load(&p->momentum);c.fid_cnt_normalization=gm_bool(&p->fid_cnt_normalization);
    } else if constexpr(std::is_same<CustomConfigT,RMSPropV2Config>::value) {
      c.beta2=device_access::gm_load(&p->beta2);c.weight_decay=device_access::gm_load(&p->weight_decay);
      c.epsilon=device_access::gm_load(&p->epsilon);c.ignore_zero_grad=gm_bool(&p->ignore_zero_grad);
      c.nan_log_interval=device_access::gm_load(&p->nan_log_interval);
    } else if constexpr(std::is_same<CustomConfigT,SGDConfig>::value) {
      c.weight_decay=device_access::gm_load(&p->weight_decay);c.nan_log_interval=device_access::gm_load(&p->nan_log_interval);
    } else {
      static_assert(std::is_same<CustomConfigT,AssignConfig>::value,"Unknown standalone config requires explicit member loads");
    }
    return c;
  }
  DEVICE_QUALIFIER Config load_config() const {
    const Config*p=gm_config_ptr();
    Config c;
    c.custom_config=load_custom_config(&p->custom_config);
    c.weight_dim=device_access::gm_load(&p->weight_dim);
    c.slice_data_dim=device_access::gm_load(&p->slice_data_dim);
    c.opt_data_dim=device_access::gm_load(&p->opt_data_dim);
    c.opt_external_buffer_dim=device_access::gm_load(&p->opt_external_buffer_dim);
    for(int i=0;i<3;++i)c.state_offsets[i]=device_access::gm_load(p->state_offsets,i);
    c.is_store_w=gm_bool(&p->is_store_w);
    c.call_cuda_sync_after_opt=gm_bool(&p->call_cuda_sync_after_opt);
    c.is_loss_aware=gm_bool(&p->is_loss_aware);
    c.lr=device_access::gm_load(&p->lr);c.init_factor=device_access::gm_load(&p->init_factor);
    c.init_config.init_type=static_cast<StandaloneInitType>(device_access::gm_load(reinterpret_cast<const int*>(&p->init_config.init_type)));
    c.init_config.low=device_access::gm_load(&p->init_config.low);c.init_config.high=device_access::gm_load(&p->init_config.high);
    return c;
  }
  DEVICE_QUALIFIER float real_lr() const {
    const Config*c=gm_config_ptr();const StandaloneOptState*s=gm_opt_state_ptr();
    float scale=s?device_access::gm_load(&s->lr_scale_factor):1.0f;
    return device_access::gm_load(&c->lr)*scale;
  }
  template<class T> DEVICE_QUALIFIER T* get_w(T* data) const {
    return gm_bool(&gm_config_ptr()->is_store_w)?data:nullptr;
  }
  template<class T> DEVICE_QUALIFIER void unpack_states(T* data,T* ptrs[]) const {
    const Config*c=gm_config_ptr();
    size_t off=gm_bool(&c->is_store_w)?device_access::gm_load(&c->weight_dim):0;
    for(int i=0;i<NumStates;++i)ptrs[i]=data+off+device_access::gm_load(c->state_offsets,i);
  }
  template<class ComputeT> DEVICE_QUALIFIER void element_init(StoreT* data,int idx,curandState* rng) const {
    const Config cfg=load_config();
    const CustomConfigT custom=cfg.custom_config;
    if(cfg.is_store_w) {
      float value=-cfg.init_factor;
      if(cfg.init_factor>0) {
        curandState*state=static_cast<curandState*>(rng);
        // Original code consumes both draws before selecting the init mode.
        float uniform=curand_uniform(state),normal=curand_normal(state);
        if(cfg.init_config.init_type==StandaloneInitType::UNIFORM)
          value=cfg.init_config.low+uniform*(cfg.init_config.high-cfg.init_config.low);
        else if(cfg.init_config.init_type==StandaloneInitType::NORMAL)
          value=normal*cfg.init_config.high;
        else value=cfg.init_factor*(uniform-0.5f);
      }
      device_access::gm_store(data,idx,value);
    }
    StoreT* ptrs[NumStates?NumStates:1]; unpack_states(data,ptrs);
    if constexpr(std::is_same<OptDeviceImplT,AdaCountGroupLassoCUDAImpl>::value) {
      OptDeviceImplT::template init_functor<StoreT,ComputeT>(&custom,1,idx,ptrs[0],ptrs[1],get_w(data));
    } else if constexpr(std::is_same<OptDeviceImplT,FtrlGroupLassoCUDAImpl>::value) {
      OptDeviceImplT::template init_functor<StoreT,ComputeT>(&custom,cfg.weight_dim,idx,ptrs[0],ptrs[1],get_w(data));
    } else {
      OptDeviceImplT::template init_functor<StoreT,ComputeT>(&custom,idx,ptrs);
    }
  }
  template<class ComputeT> DEVICE_QUALIFIER void init(StoreT* embeds,void* state,bool is_filter) const {
    const Config cfg=load_config();
    for(int sid=threadIdx.x;sid<cfg.weight_dim;sid+=blockDim.x) {
      if(is_filter) device_access::gm_store(reinterpret_cast<ComputeT*>(embeds),sid,0);
      else element_init<ComputeT>(embeds,sid,static_cast<curandState*>(state));
    }
  }
  template<class ComputeT> DEVICE_QUALIFIER StoreT element_get(const StoreT*w,const StoreT*ptrs[],int idx) const {
    if constexpr(!kUseOptStateInGet) {
      return device_access::gm_load(w,idx);
    } else {
      const CustomConfigT custom=load_custom_config(&gm_config_ptr()->custom_config);
      bool bad=false;
      return OptDeviceImplT::template get_functor<StoreT,ComputeT>(&custom,idx,&bad,ptrs,w,real_lr());
    }
  }
  template<class ComputeT> DEVICE_QUALIFIER void get(const StoreT*data,const EmbeddingSliceMeta&slice,ComputeT*weights,const int64_t*offsets,const int64_t*positions,void*ext,bool skip_all) const {
    const EmbeddingSliceMeta meta=load_slice(slice);
    const Config*c=gm_config_ptr();
    const int dim=device_access::gm_load(&c->weight_dim);
    const bool store_w=gm_bool(&c->is_store_w);
    const bool zero=skip_all||data==nullptr;
    const StoreT*slice_data=zero?nullptr:data+meta.slice_begin;
    const StoreT*w=store_w?slice_data:nullptr;
    const StoreT*ptrs[NumStates?NumStates:1];
    if constexpr(kUseOptStateInGet)if(!zero)unpack_states(slice_data,ptrs);
    const int64_t begin=blockIdx.x?device_access::gm_load(offsets,blockIdx.x-1):0;
    const int64_t end=device_access::gm_load(offsets,blockIdx.x);
    for(int sid=threadIdx.x;sid<dim;sid+=blockDim.x) {
      const StoreT value=zero?StoreT(0):element_get<ComputeT>(w,ptrs,sid);
      for(int64_t p=begin;p<end;++p) {
        const int64_t index=device_access::gm_load(positions,p)+meta.weight_begin+sid;
        device_access::gm_store(weights,index,ComputeT(value));
      }
    }
  }
  template<class ComputeT> DEVICE_QUALIFIER void element_opt(OptContext<StoreT,ComputeT>&ctx,uint32_t*flag=nullptr) const {
    const Config cfg=load_config();
    const CustomConfigT custom=cfg.custom_config;
    int idx=ctx.idx;
    const ComputeT*g=ctx.grad;
    ctx.current_step=ctx.global_step; ctx.batchsize=ctx.fid_count; ctx.lr=real_lr();
    bool bad=false,any=false;
    if(ctx.queue_count>0) {
      for(int i=0;i<ctx.queue_count;++i) {
        bad=false;
        if(ctx.update_by_avg) device_access::gm_store(const_cast<ComputeT*>(ctx.queue_grad[i]),idx,device_math::div_rn(device_access::gm_load(ctx.queue_grad[i],idx),static_cast<float>(ctx.queue_fid_count[i])));
        g=ctx.queue_grad[i]; ctx.batchsize=ctx.queue_fid_count[i];
        OptDeviceImplT::template opt_ctx_functor<StoreT,ComputeT>(&custom,idx,&bad,g,ctx.state_ptrs,ctx.w,&ctx);
        any=any||bad;
        if(cfg.call_cuda_sync_after_opt) __syncthreads();
      }
    } else {
      if(ctx.update_by_avg) device_access::store(const_cast<ComputeT*>(g),idx,device_math::div_rn(device_access::load(g,idx),static_cast<float>(ctx.batchsize)));
      OptDeviceImplT::template opt_ctx_functor<StoreT,ComputeT>(&custom,idx,&bad,g,ctx.state_ptrs,ctx.w,&ctx);
      any=bad;
    }
    if(any&&flag) atomicExch(flag,uint32_t(1));
  }
  template<class ComputeT> DEVICE_QUALIFIER void opt(StoreT*data,const EmbeddingSliceMeta&slice,const ComputeT*grads,const int64_t*offsets,const int64_t*positions,const FIDStatT*stats,UpdateKernelParams&params,void*ext,uint32_t*flag) const {
    const Config cfg=load_config();
    const EmbeddingSliceMeta meta=load_slice(slice);
    const UpdateKernelParams settings=load_params(params);
    StoreT* slice_data=reinterpret_cast<StoreT*>(data)+meta.slice_begin;
    const int64_t*gm_offsets=reinterpret_cast<const int64_t*>(offsets);
    const int64_t*gm_positions=reinterpret_cast<const int64_t*>(positions);
    const ComputeT*gm_grads=reinterpret_cast<const ComputeT*>(grads);
    const FIDStatT*gm_stats=reinterpret_cast<const FIDStatT*>(stats);
    char* shared=reinterpret_cast<char*>(ext);
    ComputeT*grad=reinterpret_cast<ComputeT*>(shared);
    StoreT*buffer=reinterpret_cast<StoreT*>(shared+SMEM_ALIGN(settings.grad_smem_bytes));
    StoreT*extra=reinterpret_cast<StoreT*>(shared+SMEM_ALIGN(settings.grad_smem_bytes+settings.opt_smem_bytes));
    void*external=shared+SMEM_ALIGN(settings.grad_smem_bytes+settings.opt_smem_bytes+settings.opt_ext_smem_bytes);
    for(int i=threadIdx.x;i<cfg.slice_data_dim;i+=blockDim.x) buffer[i]=device_access::gm_load(slice_data,i);
    if constexpr(kInteractiveUpdate) __syncthreads();
    StoreT* ptrs[NumStates?NumStates:1]; unpack_states(buffer,ptrs);
    OptContext<StoreT,ComputeT>ctx;
    ctx.data=buffer;ctx.w=get_w(buffer);ctx.state_ptrs=ptrs;ctx.ext_buffer=extra;ctx.global_step=settings.global_step;ctx.update_by_avg=settings.update_by_avg;
    int64_t begin=blockIdx.x?device_access::gm_load(gm_offsets,blockIdx.x-1):0,end=device_access::gm_load(gm_offsets,blockIdx.x);
    bool skip=false;
    if(settings.update_by_mini_batch) {
      ctx.queue_count=end-begin;ctx.queue_grad=reinterpret_cast<const ComputeT**>(external);
      ctx.queue_fid_count=reinterpret_cast<int*>(ctx.queue_grad+ctx.queue_count);
      int j=0;
      for(int64_t p=begin;p<end;++p) {
        auto*g=gm_grads+device_access::gm_load(gm_positions,p)+meta.weight_begin;
        bool allzero=true;
        for(int k=0;k<cfg.weight_dim;++k) if(device_access::gm_load(g,k)!=ComputeT(0)) {allzero=false;break;}
        if(settings.ignore_zero_grad&&allzero) --ctx.queue_count;
        else {ctx.queue_grad[j]=g;ctx.queue_fid_count[j]=device_access::gm_load(gm_stats,p);++j;}
      }
      skip=ctx.queue_count==0;
    } else {
      ctx.grad=grad;
      for(int64_t p=begin;p<end;++p) ctx.fid_count+=device_access::gm_load(gm_stats,p);
      for(int sid=threadIdx.x;sid<cfg.weight_dim;sid+=blockDim.x) {
        grad[sid]=ComputeT(0);
        for(int64_t p=begin;p<end;++p) grad[sid]+=device_access::gm_load(gm_grads,device_access::gm_load(gm_positions,p)+meta.weight_begin+sid);
      }
      __syncthreads();
      if(settings.ignore_zero_grad) {
        skip=true;for(int k=0;k<cfg.weight_dim;++k) if(grad[k]!=ComputeT(0)){skip=false;break;}
      }
    }
    __syncthreads();
    if(!skip) for(int sid=threadIdx.x;sid<cfg.weight_dim;sid+=blockDim.x) {ctx.idx=sid;element_opt<ComputeT>(ctx,flag);}
    __syncthreads();
    for(int sid=threadIdx.x;sid<cfg.slice_data_dim;sid+=blockDim.x) device_access::gm_store(slice_data,sid,buffer[sid]);
  }
};
#endif
}
#if HELIOS_WITH_ERDOS
#include "cuda_optimizer_sdk.h"
#endif
