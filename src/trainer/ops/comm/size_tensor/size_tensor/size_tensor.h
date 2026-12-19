#include "helios/compat.h"
#pragma once


#include <stdint.h>

namespace lagrange {

__global__ void size_tensor_kernel(const int32_t *edge_out, int32_t *output,
                                   int32_t n);

}  // namespace lagrange
