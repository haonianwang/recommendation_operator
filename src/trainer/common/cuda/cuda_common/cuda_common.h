#pragma once

#include "helios/compat.h"
#include "helios/runtime_compat.h"

#if defined(__NPU_COMPILER_INTERNAL_PURE_SIMT__) || GOOGLE_CUDA || TENSORFLOW_USE_ROCM
#ifndef HOST_DEVICE_QUALIFIER
#define HOST_DEVICE_QUALIFIER __host__ __device__
#endif

#ifndef HOST_QUALIFIER
#define HOST_QUALIFIER __host__ __forceinline__
#endif

#ifndef DEVICE_QUALIFIER
#define DEVICE_QUALIFIER __device__ __forceinline__
#endif
#else
#ifndef HOST_DEVICE_QUALIFIER
#define HOST_DEVICE_QUALIFIER inline
#endif

#ifndef HOST_QUALIFIER
#define HOST_QUALIFIER inline
#endif

#ifndef DEVICE_QUALIFIER
#define DEVICE_QUALIFIER inline
#endif
#endif

#define EMB_FATAL_IF_CUDA_ERR(expr)                                   \
  do {                                                                \
    auto ret = (expr);                                                \
    if (ret != cudaSuccess) {                                         \
      LOG(FATAL) << "CUDA runtime error: " << cudaGetErrorString(ret) \
                 << " at " << __FILE__ << ":" << __LINE__ << ".";     \
    }                                                                 \
  } while (0)

#define CHECK_CUDA_OK(expr) EMB_FATAL_IF_CUDA_ERR(expr)

#define CUDA_CHECK(call) CHECK_CUDA_OK(call)
