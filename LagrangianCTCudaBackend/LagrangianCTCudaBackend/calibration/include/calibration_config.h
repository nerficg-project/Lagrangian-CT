#pragma once

#define DEF inline constexpr

namespace lagrangian_ct::calibration::config {
    DEF bool debug = false;
    // block size constants
    DEF int block_size_ct_ppisp = 256;
    DEF int block_size_ct_ppisp_backward = 256;
    // the grid-stride loop of the backward bounds the number of atomics into the parameter gradients
    DEF int max_blocks_ct_ppisp_backward = 1024;
}

namespace config = lagrangian_ct::calibration::config;

#undef DEF
