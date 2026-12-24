#pragma once

#include <torch/extension.h>
#include <tuple>

namespace lagrangian_ct::voxelization {

    torch::Tensor
    forward_wrapper(
        const torch::Tensor& means,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const torch::Tensor& densities,
        const float lower_x,
        const float lower_y,
        const float lower_z,
        const float voxel_size,
        const int n_voxels,
        const int density_falloff);

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
    backward_wrapper(
        const torch::Tensor& grad_volume,
        const torch::Tensor& means,
        const torch::Tensor& scales,
        const torch::Tensor& rotations,
        const torch::Tensor& densities,
        const float lower_x,
        const float lower_y,
        const float lower_z,
        const float voxel_size,
        const int n_voxels,
        const int density_falloff);

}
