#pragma once

#include "voxelization_config.h"
#include "helper_math.h"

namespace lagrangian_ct::voxelization {

    void forward(
        const float3* means,
        const float3* raw_scales,
        const float4* raw_rotations,
        const float* raw_densities,
        float* volume,
        const int n_primitives,
        const float3 lower,
        const float voxel_size,
        const int n_voxels,
        const DensityFalloff density_falloff,
        const cudaStream_t stream);

    void backward(
        const float* grad_volume,
        const float3* means,
        const float3* raw_scales,
        const float4* raw_rotations,
        const float* raw_densities,
        float3* grad_means,
        float3* grad_scales,
        float4* grad_rotations,
        float* grad_densities,
        const int n_primitives,
        const float3 lower,
        const float voxel_size,
        const int n_voxels,
        const DensityFalloff density_falloff,
        const cudaStream_t stream);

}
