#ifndef HELIOS_ADACOUNT_H
#define HELIOS_ADACOUNT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// FP32 weights/grads: [rows, dim]; FP32 state: [rows]; uint32 flags: [rows].
// All pointers are device addresses. The stream is an aclrtStream.
// Return 0 after enqueueing, or -1 for an invalid host-side argument.
int helios_adacount(void* stream, void* weights, const void* grads, void* state,
                    void* flags, uint32_t rows, uint32_t dim, float lr,
                    uint64_t batchsize, float init_state_value,
                    float clip_state_value, float weight_decay,
                    uint32_t ignore_zero_grad);

// Initialize only the shared counts; weights are not initialized here.
int helios_adacount_init(void* stream, void* state, uint32_t rows,
                         float init_state_value);

#ifdef __cplusplus
}
#if __has_include("helios/compat.h") || defined(HELIOS_EXPOSE_OPTIMIZER_FUNCTORS)
#include "adacount_impl.h"
#endif
#endif

#endif
