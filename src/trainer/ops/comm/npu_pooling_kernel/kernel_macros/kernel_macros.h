#pragma once

#include <limits>

#define EIGEN_USE_GPU

// TODO: refractor these parameters
#define BLOCK_READ_EMB_ 32
#define EMB_DIM_UPPER_BOUND_ 256
// #define EMB_DIM_MAX_ 1024
#define TILE_INDICES_ 16
#define GRID_DIM_ 4096
#define BLOCK_DIM_ 512
#define ITER(x, y) (x + y - 1) / y

#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

static constexpr int INVALID_EDGE = std::numeric_limits<int>::max();
