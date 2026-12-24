#pragma once

#define DEF inline constexpr

namespace lagrangian_ct::adam::config {
    DEF bool debug = false;
    // block size constants
    DEF int block_size_adam_step = 256;
}

namespace config = lagrangian_ct::adam::config;

#undef DEF