#pragma once

#include <torch/extension.h>
#include <tuple>

namespace lagrangian_ct::calibration {

    std::tuple<torch::Tensor, torch::Tensor> geometric_calibration_forward_wrapper(
        const torch::Tensor& detector_poses,
        const torch::Tensor& w2c,
        const torch::Tensor& c2w,
        const int detector_idx);

    torch::Tensor geometric_calibration_backward_wrapper(
        const torch::Tensor& grad_calibrated_w2c,
        const torch::Tensor& detector_poses,
        const torch::Tensor& w2c,
        const int detector_idx);

    torch::Tensor ct_ppisp_forward_wrapper(
        const torch::Tensor& optical_depth,
        const torch::Tensor& projection_offsets,
        const torch::Tensor& detector_offsets,
        const torch::Tensor& response_weights,
        const torch::Tensor& response_attenuations,
        const int projection_idx,
        const int detector_idx);

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ct_ppisp_backward_wrapper(
        const torch::Tensor& grad_calibrated_optical_depth,
        const torch::Tensor& optical_depth,
        const torch::Tensor& projection_offsets,
        const torch::Tensor& detector_offsets,
        const torch::Tensor& response_weights,
        const torch::Tensor& response_attenuations,
        const int projection_idx,
        const int detector_idx);

}
