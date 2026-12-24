#include "voxelization_api.h"
#include "voxelization.h"
#include "voxelization_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <tuple>

torch::Tensor
lagrangian_ct::voxelization::forward_wrapper(
    const torch::Tensor& means,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& densities,
    const float lower_x,
    const float lower_y,
    const float lower_z,
    const float voxel_size,
    const int n_voxels,
    const int density_falloff)
{
    const at::cuda::CUDAGuard device_guard(means.device());

    // all optimizable tensors must be passed as contiguous CUDA float tensors
    CHECK_INPUT(config::debug, means, "means");
    CHECK_INPUT(config::debug, scales, "scales");
    CHECK_INPUT(config::debug, rotations, "rotations");
    CHECK_INPUT(config::debug, densities, "densities");

    torch::Tensor volume = torch::zeros({n_voxels, n_voxels, n_voxels}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
    forward(
        reinterpret_cast<float3*>(means.data_ptr<float>()),
        reinterpret_cast<float3*>(scales.data_ptr<float>()),
        reinterpret_cast<float4*>(rotations.data_ptr<float>()),
        densities.data_ptr<float>(),
        volume.data_ptr<float>(),
        means.size(0),
        make_float3(lower_x, lower_y, lower_z),
        voxel_size,
        n_voxels,
        to_density_falloff(density_falloff),
        at::cuda::getCurrentCUDAStream()
    );
    return volume;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
lagrangian_ct::voxelization::backward_wrapper(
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
    const int density_falloff)
{
    const at::cuda::CUDAGuard device_guard(means.device());


    // primitives that do not overlap the volume keep a zero gradient
    torch::Tensor grad_means = torch::zeros_like(means);
    torch::Tensor grad_scales = torch::zeros_like(scales);
    torch::Tensor grad_rotations = torch::zeros_like(rotations);
    torch::Tensor grad_densities = torch::zeros_like(densities);
    backward(
        grad_volume.contiguous().data_ptr<float>(),
        reinterpret_cast<float3*>(means.data_ptr<float>()),
        reinterpret_cast<float3*>(scales.data_ptr<float>()),
        reinterpret_cast<float4*>(rotations.data_ptr<float>()),
        densities.data_ptr<float>(),
        reinterpret_cast<float3*>(grad_means.data_ptr<float>()),
        reinterpret_cast<float3*>(grad_scales.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_rotations.data_ptr<float>()),
        grad_densities.data_ptr<float>(),
        means.size(0),
        make_float3(lower_x, lower_y, lower_z),
        voxel_size,
        n_voxels,
        to_density_falloff(density_falloff),
        at::cuda::getCurrentCUDAStream()
    );
    return {grad_means, grad_scales, grad_rotations, grad_densities};
}
