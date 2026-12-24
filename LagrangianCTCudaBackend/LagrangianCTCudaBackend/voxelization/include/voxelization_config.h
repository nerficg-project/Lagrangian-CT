#pragma once

#include "helper_math.h"
#include "density_falloff.h"

#define DEF inline constexpr

namespace lagrangian_ct::voxelization::config {
    DEF bool debug = false;
    // block size constants (one warp per primitive)
    DEF int block_size_voxelize = 256;
    DEF int block_size_voxelize_backward = 256;
}

namespace config = lagrangian_ct::voxelization::config;

#undef DEF
