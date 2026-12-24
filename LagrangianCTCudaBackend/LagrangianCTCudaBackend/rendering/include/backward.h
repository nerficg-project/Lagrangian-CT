#pragma once

#include "rendering_config.h"
#include "helper_math.h"
#include <functional>

namespace lagrangian_ct::rendering {

    void backward(
        const float* grad_optical_depth,
        const float3* means,
        const float3* scales,
        const float4* rotations,
        const float* densities,
        const float4* w2c,
        const float3* cam_position,
        const float3* clip_box,
        char* primitive_buffers_blob,
        char* tile_buffers_blob,
        char* instance_buffers_blob,
        char* bucket_buffers_blob,
        float3* grad_means,
        float3* grad_scales,
        float4* grad_rotations,
        float* grad_densities,
        float* grad_w2c,
        float4* grad_MT1,
        float4* grad_MT2,
        float4* grad_MT3,
        float* densification_info,
        const int n_primitives,
        const DensityFalloff density_falloff,
        const int n_instances,
        const int n_buckets,
        const int n_buckets_clipped,
        const int instance_primitive_indices_selector,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const cudaStream_t stream,
        const cudaStream_t side_stream);

}
