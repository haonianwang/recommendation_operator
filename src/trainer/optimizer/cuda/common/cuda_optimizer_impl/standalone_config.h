#pragma once
#include <cstddef>
#include <cstdint>
#ifndef HELIOS_WITH_ERDOS
#define HELIOS_WITH_ERDOS 0
#endif
#if HELIOS_WITH_ERDOS
#include "erdos/trainer/optimizer/common/optimizer.h"
#include "erdos/trainer/optimizer/common/optimizer_config.h"
#else
// Compilation/verification-only definitions. This is NOT an Erdos ABI mirror.
namespace byted_optimizer { namespace common {
struct AdaCountConfig { float init_state_value=1, clip_state_value=0, weight_decay=0; bool ignore_zero_grad=false; int nan_log_interval=1; };
struct AdaGradConfig { float init_state_value=1, clip_state_value=0, weight_decay=0; bool ignore_zero_grad=false; int nan_log_interval=1; };
struct AdaNormConfig { float init_state_value=1, clip_state_value=0, weight_decay=0; bool ignore_zero_grad=false; int nan_log_interval=1; size_t norm_reduce_size=1, weight_dim=1; bool max_reduce=false; };
struct AdamWConfig { float weight_decay=0, beta1=0.9f, beta2=0.999f, epsilon=1e-8f; int nan_log_interval=1; };
struct AssignConfig {};
struct FTRLConfig { float clip_state_value=0, const_bias=0, lambda1=0, lambda2=0, epsilon=0; int nan_log_interval=1; };
struct AdaCountGroupLassoConfig { size_t weight_dim=1; float lambda1=0, lambda2=0, epsilon=0; bool is_group_normalize=false; int nan_log_interval=1; };
struct FTRLGroupLassoConfig { size_t weight_dim=1; float lambda1=0, lambda2=0, epsilon=0; bool is_group_normalize=false; int nan_log_interval=1; };
struct MovingAverageConfig { float momentum=0.9f; bool fid_cnt_normalization=false; };
struct RMSPropV2Config { float beta2=0.9f, weight_decay=0, epsilon=1e-8f; bool ignore_zero_grad=false; int nan_log_interval=1; };
struct SGDConfig { float weight_decay=0; int nan_log_interval=1; };
}}
namespace optimizer { struct OptCustomConfig {}; }
#endif
