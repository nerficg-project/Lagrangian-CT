#pragma once

#include "voxelization_config.h"
#include "helper_math.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

namespace lagrangian_ct::voxelization::kernels {

    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

    __device__ inline mat3x3 convert_quaternion_to_rotation_matrix(
        const float4& quaternion,
        float& norm_sq)
    {
        auto [r, x, y, z] = quaternion;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        norm_sq = r * r + xx + yy + zz;
        const float norm_sq_rcp = 1.0f / norm_sq;
        return {
            1.0f - 2.0f * (yy + zz) * norm_sq_rcp, 2.0f * (xy - rz) * norm_sq_rcp, 2.0f * (xz + ry) * norm_sq_rcp,
            2.0f * (xy + rz) * norm_sq_rcp, 1.0f - 2.0f * (xx + zz) * norm_sq_rcp, 2.0f * (yz - rx) * norm_sq_rcp,
            2.0f * (xz - ry) * norm_sq_rcp, 2.0f * (yz + rx) * norm_sq_rcp, 1.0f - 2.0f * (xx + yy) * norm_sq_rcp
        };
    }

    __device__ inline float4 convert_quaternion_to_rotation_matrix_backward(
        const float4& quaternion,
        const mat3x3& dL_dR)
    {
        auto [r, x, y, z] = quaternion;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        const float norm_sq = r * r + xx + yy + zz;
        const float norm_sq_rcp = 1.0f / norm_sq;
        const float dL_dxx = dL_dR.m22 + dL_dR.m33;
        const float dL_dyy = dL_dR.m11 + dL_dR.m33;
        const float dL_dzz = dL_dR.m11 + dL_dR.m22;
        const float dL_drz = dL_dR.m21 - dL_dR.m12;
        const float dL_dxy = dL_dR.m21 + dL_dR.m12;
        const float dL_dry = dL_dR.m13 - dL_dR.m31;
        const float dL_dxz = dL_dR.m13 + dL_dR.m31;
        const float dL_drx = dL_dR.m32 - dL_dR.m23;
        const float dL_dyz = dL_dR.m32 + dL_dR.m23;
        const float two_over_norm_sq = 2.0f * norm_sq_rcp;
        const float dL_dnorm_helper = two_over_norm_sq * (xy * dL_dxy + xz * dL_dxz + yz * dL_dyz + rx * dL_drx + ry * dL_dry + rz * dL_drz - xx * dL_dxx - yy * dL_dyy - zz * dL_dzz);
        return two_over_norm_sq * make_float4(
            x * dL_drx + y * dL_dry + z * dL_drz - r * dL_dnorm_helper,
            r * dL_drx - 2.0f * x * dL_dxx + y * dL_dxy + z * dL_dxz - x * dL_dnorm_helper,
            r * dL_dry + x * dL_dxy - 2.0f * y * dL_dyy + z * dL_dyz - y * dL_dnorm_helper,
            r * dL_drz + x * dL_dxz + y * dL_dyz - 2.0f * z * dL_dzz - z * dL_dnorm_helper
        );
    }

    // unit-peak density falloff at squared local-space distance rho_sq from the center (inside the cutoff ellipsoid);
    // optionally also returns its derivative with respect to rho_sq
    template <DensityFalloff density_falloff>
    __device__ inline float falloff(
        const float rho_sq,
        float* dfalloff_drho_sq = nullptr)
    {
        if constexpr (density_falloff == DensityFalloff::Constant) {
            if (dfalloff_drho_sq) *dfalloff_drho_sq = 0.0f;
            return 1.0f;
        }
        else if constexpr (density_falloff == DensityFalloff::Gaussian) {
            const float value = expf(-0.5f * rho_sq);
            if (dfalloff_drho_sq) *dfalloff_drho_sq = -0.5f * value;
            return value;
        }
        else if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
            constexpr float max_cutoff_sq_rcp = 1.0f / ModeTraits<density_falloff>::max_cutoff_sq;
            if (dfalloff_drho_sq) *dfalloff_drho_sq = -max_cutoff_sq_rcp;
            return 1.0f - rho_sq * max_cutoff_sq_rcp;
        }
    }

    // range of voxel indices whose centers may lie inside the primitive's cutoff ellipsoid, clamped to the volume
    __device__ inline bool compute_voxel_box(
        const float3 position,
        const float3 scale,
        const mat3x3& R,
        const float max_cutoff_sq,
        const float3 lower,
        const float voxel_size_rcp,
        const int n_voxels,
        int3& idx_min,
        int3& box_size)
    {
        const float3 half_extent = sqrtf(max_cutoff_sq) * make_float3(
            sqrtf(R.m11 * R.m11 * scale.x * scale.x + R.m12 * R.m12 * scale.y * scale.y + R.m13 * R.m13 * scale.z * scale.z),
            sqrtf(R.m21 * R.m21 * scale.x * scale.x + R.m22 * R.m22 * scale.y * scale.y + R.m23 * R.m23 * scale.z * scale.z),
            sqrtf(R.m31 * R.m31 * scale.x * scale.x + R.m32 * R.m32 * scale.y * scale.y + R.m33 * R.m33 * scale.z * scale.z)
        );
        const float3 idx_min_f = (position - half_extent - lower) * voxel_size_rcp - 0.5f;
        const float3 idx_max_f = (position + half_extent - lower) * voxel_size_rcp - 0.5f;
        idx_min = make_int3(max(0, __float2int_ru(idx_min_f.x)), max(0, __float2int_ru(idx_min_f.y)), max(0, __float2int_ru(idx_min_f.z)));
        const int3 idx_max = make_int3(min(n_voxels - 1, __float2int_rd(idx_max_f.x)), min(n_voxels - 1, __float2int_rd(idx_max_f.y)), min(n_voxels - 1, __float2int_rd(idx_max_f.z)));
        box_size = idx_max - idx_min + 1;
        return box_size.x > 0 && box_size.y > 0 && box_size.z > 0;
    }

    template <DensityFalloff density_falloff>
    __global__ void voxelize_cu(
        const float3* __restrict__ means,
        const float3* __restrict__ raw_scales,
        const float4* __restrict__ raw_rotations,
        const float* __restrict__ raw_densities,
        float* __restrict__ volume,
        const uint n_primitives,
        const float3 lower,
        const float voxel_size,
        const int n_voxels)
    {
        auto warp = cg::tiled_partition<32>(cg::this_thread_block());
        // one warp per primitive, so all early exits are warp-uniform
        const uint primitive_idx = cg::this_grid().thread_rank() / 32;
        if (primitive_idx >= n_primitives) return;

        // load and activate attributes
        const float3 position = means[primitive_idx];
        const float3 scale = expf(raw_scales[primitive_idx]);
        float quaternion_norm_sq;
        const mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotations[primitive_idx], quaternion_norm_sq);
        if (quaternion_norm_sq < 1e-8f) return;
        const float density = expf(raw_densities[primitive_idx]);

        int3 idx_min, box_size;
        if (!compute_voxel_box(position, scale, R, ModeTraits<density_falloff>::max_cutoff_sq, lower, 1.0f / voxel_size, n_voxels, idx_min, box_size)) return;

        // lanes evaluate the density at the voxel centers in the box
        const float3 scale_rcp = 1.0f / scale;
        const int n_box_voxels = box_size.x * box_size.y * box_size.z;
        for (int i = warp.thread_rank(); i < n_box_voxels; i += 32) {
            const int3 idx = idx_min + make_int3(i % box_size.x, (i / box_size.x) % box_size.y, i / (box_size.x * box_size.y));
            const float3 offset = lower + (make_float3(idx) + 0.5f) * voxel_size - position;
            const float3 local = make_float3(
                R.m11 * offset.x + R.m21 * offset.y + R.m31 * offset.z,
                R.m12 * offset.x + R.m22 * offset.y + R.m32 * offset.z,
                R.m13 * offset.x + R.m23 * offset.y + R.m33 * offset.z
            ) * scale_rcp;
            const float rho_sq = dot(local, local);
            if (rho_sq >= ModeTraits<density_falloff>::max_cutoff_sq) continue;
            atomicAdd(&volume[(idx.x * n_voxels + idx.y) * n_voxels + idx.z], density * falloff<density_falloff>(rho_sq));
        }
    }

    template <DensityFalloff density_falloff>
    __global__ void voxelize_backward_cu(
        const float* __restrict__ grad_volume,
        const float3* __restrict__ means,
        const float3* __restrict__ raw_scales,
        const float4* __restrict__ raw_rotations,
        const float* __restrict__ raw_densities,
        float3* __restrict__ grad_means,
        float3* __restrict__ grad_scales,
        float4* __restrict__ grad_rotations,
        float* __restrict__ grad_densities,
        const uint n_primitives,
        const float3 lower,
        const float voxel_size,
        const int n_voxels)
    {
        auto warp = cg::tiled_partition<32>(cg::this_thread_block());
        // one warp per primitive, so all early exits are warp-uniform and the reductions below see the full warp
        const uint primitive_idx = cg::this_grid().thread_rank() / 32;
        if (primitive_idx >= n_primitives) return;

        // load and activate attributes
        const float3 position = means[primitive_idx];
        const float3 scale = expf(raw_scales[primitive_idx]);
        const float4 raw_rotation = raw_rotations[primitive_idx];
        float quaternion_norm_sq;
        const mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotation, quaternion_norm_sq);
        if (quaternion_norm_sq < 1e-8f) return;
        const float density = expf(raw_densities[primitive_idx]);

        int3 idx_min, box_size;
        if (!compute_voxel_box(position, scale, R, ModeTraits<density_falloff>::max_cutoff_sq, lower, 1.0f / voxel_size, n_voxels, idx_min, box_size)) return;

        // lanes accumulate the gradients of their voxels
        const float3 scale_rcp = 1.0f / scale;
        float3 dL_dposition = make_float3(0.0f);
        float3 dL_draw_scale = make_float3(0.0f);
        mat3x3 dL_dR = {};
        float dL_draw_density = 0.0f;
        const int n_box_voxels = box_size.x * box_size.y * box_size.z;
        for (int i = warp.thread_rank(); i < n_box_voxels; i += 32) {
            const int3 idx = idx_min + make_int3(i % box_size.x, (i / box_size.x) % box_size.y, i / (box_size.x * box_size.y));
            const float3 offset = lower + (make_float3(idx) + 0.5f) * voxel_size - position;
            const float3 local = make_float3(
                R.m11 * offset.x + R.m21 * offset.y + R.m31 * offset.z,
                R.m12 * offset.x + R.m22 * offset.y + R.m32 * offset.z,
                R.m13 * offset.x + R.m23 * offset.y + R.m33 * offset.z
            ) * scale_rcp;
            const float rho_sq = dot(local, local);
            if (rho_sq >= ModeTraits<density_falloff>::max_cutoff_sq) continue;
            const float dL_dvalue = grad_volume[(idx.x * n_voxels + idx.y) * n_voxels + idx.z];
            float dfalloff_drho_sq;
            const float value = density * falloff<density_falloff>(rho_sq, &dfalloff_drho_sq);
            dL_draw_density += dL_dvalue * value;
            // local = R^T offset / scale and rho_sq = dot(local, local)
            const float3 dL_dlocal = 2.0f * dL_dvalue * density * dfalloff_drho_sq * local;
            dL_draw_scale -= dL_dlocal * local;
            const float3 dL_dlocal_unscaled = dL_dlocal * scale_rcp;
            dL_dposition -= make_float3(
                R.m11 * dL_dlocal_unscaled.x + R.m12 * dL_dlocal_unscaled.y + R.m13 * dL_dlocal_unscaled.z,
                R.m21 * dL_dlocal_unscaled.x + R.m22 * dL_dlocal_unscaled.y + R.m23 * dL_dlocal_unscaled.z,
                R.m31 * dL_dlocal_unscaled.x + R.m32 * dL_dlocal_unscaled.y + R.m33 * dL_dlocal_unscaled.z
            );
            dL_dR.m11 += offset.x * dL_dlocal_unscaled.x; dL_dR.m12 += offset.x * dL_dlocal_unscaled.y; dL_dR.m13 += offset.x * dL_dlocal_unscaled.z;
            dL_dR.m21 += offset.y * dL_dlocal_unscaled.x; dL_dR.m22 += offset.y * dL_dlocal_unscaled.y; dL_dR.m23 += offset.y * dL_dlocal_unscaled.z;
            dL_dR.m31 += offset.z * dL_dlocal_unscaled.x; dL_dR.m32 += offset.z * dL_dlocal_unscaled.y; dL_dR.m33 += offset.z * dL_dlocal_unscaled.z;
        }

        // reduce over the warp
        const auto sum = [&warp](const float value) { return cg::reduce(warp, value, cg::plus<float>()); };
        dL_dposition = make_float3(sum(dL_dposition.x), sum(dL_dposition.y), sum(dL_dposition.z));
        dL_draw_scale = make_float3(sum(dL_draw_scale.x), sum(dL_draw_scale.y), sum(dL_draw_scale.z));
        dL_dR = {
            sum(dL_dR.m11), sum(dL_dR.m12), sum(dL_dR.m13),
            sum(dL_dR.m21), sum(dL_dR.m22), sum(dL_dR.m23),
            sum(dL_dR.m31), sum(dL_dR.m32), sum(dL_dR.m33)
        };
        dL_draw_density = sum(dL_draw_density);
        if (warp.thread_rank() != 0) return;
        grad_means[primitive_idx] = dL_dposition;
        grad_scales[primitive_idx] = dL_draw_scale;
        grad_rotations[primitive_idx] = convert_quaternion_to_rotation_matrix_backward(raw_rotation, dL_dR);
        grad_densities[primitive_idx] = dL_draw_density;
    }

}
