#include "voxelization.h"
#include "kernels_voxelization.cuh"
#include "voxelization_config.h"
#include "utils.h"
#include "helper_math.h"

void lagrangian_ct::voxelization::forward(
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
    const cudaStream_t stream)
{
    constexpr int warps_per_block = config::block_size_voxelize / 32;
    const int n_blocks = div_round_up(n_primitives, warps_per_block);
    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        kernels::voxelize_cu<mode><<<n_blocks, config::block_size_voxelize, 0, stream>>>(
            means,
            raw_scales,
            raw_rotations,
            raw_densities,
            volume,
            n_primitives,
            lower,
            voxel_size,
            n_voxels
        );
    });
    CHECK_CUDA(config::debug, "voxelize")
}

void lagrangian_ct::voxelization::backward(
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
    const cudaStream_t stream)
{
    constexpr int warps_per_block = config::block_size_voxelize_backward / 32;
    const int n_blocks = div_round_up(n_primitives, warps_per_block);
    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        kernels::voxelize_backward_cu<mode><<<n_blocks, config::block_size_voxelize_backward, 0, stream>>>(
            grad_volume,
            means,
            raw_scales,
            raw_rotations,
            raw_densities,
            grad_means,
            grad_scales,
            grad_rotations,
            grad_densities,
            n_primitives,
            lower,
            voxel_size,
            n_voxels
        );
    });
    CHECK_CUDA(config::debug, "voxelize_backward")
}
