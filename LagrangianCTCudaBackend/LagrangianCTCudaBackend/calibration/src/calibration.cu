#include "calibration.h"
#include "calibration_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include "utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <tuple>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

namespace lagrangian_ct::calibration {

    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

    // rotation matrix of the normalized quaternion (1, v)
    __device__ inline mat3x3 convert_quaternion_to_rotation_matrix(
        const float3& v)
    {
        auto [x, y, z] = v;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float norm_sq_rcp = 1.0f / (1.0f + xx + yy + zz);
        return {
            1.0f - 2.0f * (yy + zz) * norm_sq_rcp, 2.0f * (xy - z) * norm_sq_rcp, 2.0f * (xz + y) * norm_sq_rcp,
            2.0f * (xy + z) * norm_sq_rcp, 1.0f - 2.0f * (xx + zz) * norm_sq_rcp, 2.0f * (yz - x) * norm_sq_rcp,
            2.0f * (xz - y) * norm_sq_rcp, 2.0f * (yz + x) * norm_sq_rcp, 1.0f - 2.0f * (xx + yy) * norm_sq_rcp
        };
    }

    // gradient with respect to v of the rotation matrix of the normalized quaternion (1, v)
    __device__ inline float3 convert_quaternion_to_rotation_matrix_backward(
        const float3& v,
        const mat3x3& dL_dR)
    {
        auto [x, y, z] = v;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float dL_dxx = dL_dR.m22 + dL_dR.m33;
        const float dL_dyy = dL_dR.m11 + dL_dR.m33;
        const float dL_dzz = dL_dR.m11 + dL_dR.m22;
        const float dL_dz = dL_dR.m21 - dL_dR.m12;
        const float dL_dxy = dL_dR.m21 + dL_dR.m12;
        const float dL_dy = dL_dR.m13 - dL_dR.m31;
        const float dL_dxz = dL_dR.m13 + dL_dR.m31;
        const float dL_dx = dL_dR.m32 - dL_dR.m23;
        const float dL_dyz = dL_dR.m32 + dL_dR.m23;
        const float two_over_norm_sq = 2.0f / (1.0f + xx + yy + zz);
        const float dL_dnorm_helper = two_over_norm_sq * (xy * dL_dxy + xz * dL_dxz + yz * dL_dyz + x * dL_dx + y * dL_dy + z * dL_dz - xx * dL_dxx - yy * dL_dyy - zz * dL_dzz);
        return two_over_norm_sq * make_float3(
            dL_dx - 2.0f * x * dL_dxx + y * dL_dxy + z * dL_dxz - x * dL_dnorm_helper,
            dL_dy + x * dL_dxy - 2.0f * y * dL_dyy + z * dL_dyz - y * dL_dnorm_helper,
            dL_dz + x * dL_dxz + y * dL_dyz - 2.0f * z * dL_dzz - z * dL_dnorm_helper
        );
    }

    // softmax weights w and attenuations c = a / sum_k(w_k * a_k) with a = exp(raw attenuations) of the four response components;
    // the normalization to unit slope at zero keeps the density scale calibrated; returns the normalizer sum_k(w_k * a_k)
    __device__ inline float setup_response(
        const float* __restrict__ response_weights,
        const float* __restrict__ response_attenuations,
        float (&w)[4],
        float (&a)[4],
        float (&c)[4])
    {
        float max_weight = response_weights[0];
        #pragma unroll
        for (int k = 1; k < 4; k++) max_weight = fmaxf(max_weight, response_weights[k]);
        float weight_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            w[k] = expf(response_weights[k] - max_weight);
            weight_sum += w[k];
        }
        float normalizer = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            w[k] /= weight_sum;
            a[k] = expf(response_attenuations[k]);
            normalizer += w[k] * a[k];
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) c[k] = a[k] / normalizer;
        return normalizer;
    }

    // single thread: applies the pose correction (rotation R of the normalized quaternion (1, omega / 2), translation t) to the camera,
    // i.e., inverse(correction) @ w2c with inverse(correction) = [R^T, -R^T t], and moves the camera position to c2w @ (t, 1)
    __global__ void geometric_calibration_cu(
        const float3* __restrict__ detector_pose,
        const float4* __restrict__ w2c,
        const float4* __restrict__ c2w,
        float4* __restrict__ calibrated_w2c,
        float3* __restrict__ calibrated_position)
    {
        const float3 omega = detector_pose[0];
        const float3 t = detector_pose[1];
        const mat3x3 R = convert_quaternion_to_rotation_matrix(0.5f * omega);
        const float3 R_c1 = make_float3(R.m11, R.m21, R.m31);
        const float3 R_c2 = make_float3(R.m12, R.m22, R.m32);
        const float3 R_c3 = make_float3(R.m13, R.m23, R.m33);
        const float4 M1 = w2c[0], M2 = w2c[1], M3 = w2c[2], M4 = w2c[3];
        // row i of R^T is column i of R
        calibrated_w2c[0] = R_c1.x * M1 + R_c1.y * M2 + R_c1.z * M3 - dot(R_c1, t) * M4;
        calibrated_w2c[1] = R_c2.x * M1 + R_c2.y * M2 + R_c2.z * M3 - dot(R_c2, t) * M4;
        calibrated_w2c[2] = R_c3.x * M1 + R_c3.y * M2 + R_c3.z * M3 - dot(R_c3, t) * M4;
        calibrated_w2c[3] = M4;
        const float4 C1 = c2w[0], C2 = c2w[1], C3 = c2w[2];
        calibrated_position[0] = make_float3(C1.w + dot(make_float3(C1), t), C2.w + dot(make_float3(C2), t), C3.w + dot(make_float3(C3), t));
    }

    // single thread: detector pose gradient from the gradient of the calibrated w2c (the calibrated position is not differentiated)
    __global__ void geometric_calibration_backward_cu(
        const float4* __restrict__ grad_calibrated_w2c,
        const float3* __restrict__ detector_pose,
        const float4* __restrict__ w2c,
        float3* __restrict__ grad_detector_pose)
    {
        const float3 omega = detector_pose[0];
        const float3 t = detector_pose[1];
        const float3 v = 0.5f * omega;
        const mat3x3 R = convert_quaternion_to_rotation_matrix(v);
        const float3 R_c1 = make_float3(R.m11, R.m21, R.m31);
        const float3 R_c2 = make_float3(R.m12, R.m22, R.m32);
        const float3 R_c3 = make_float3(R.m13, R.m23, R.m33);
        const float4 M1 = w2c[0], M2 = w2c[1], M3 = w2c[2], M4 = w2c[3];
        const float4 G1 = grad_calibrated_w2c[0], G2 = grad_calibrated_w2c[1], G3 = grad_calibrated_w2c[2];

        // row i of the calibrated w2c is R_ci.x * M1 + R_ci.y * M2 + R_ci.z * M3 + b_i * M4 with b_i = -dot(R_ci, t)
        const float dL_db1 = dot(G1, M4), dL_db2 = dot(G2, M4), dL_db3 = dot(G3, M4);
        const float3 dL_dR_c1 = make_float3(dot(G1, M1), dot(G1, M2), dot(G1, M3)) - dL_db1 * t;
        const float3 dL_dR_c2 = make_float3(dot(G2, M1), dot(G2, M2), dot(G2, M3)) - dL_db2 * t;
        const float3 dL_dR_c3 = make_float3(dot(G3, M1), dot(G3, M2), dot(G3, M3)) - dL_db3 * t;
        const float3 dL_dt = -dL_db1 * R_c1 - dL_db2 * R_c2 - dL_db3 * R_c3;

        // rotation backward (omega enters the quaternion halved)
        const float3 dL_domega = 0.5f * convert_quaternion_to_rotation_matrix_backward(v, {
            dL_dR_c1.x, dL_dR_c2.x, dL_dR_c3.x,
            dL_dR_c1.y, dL_dR_c2.y, dL_dR_c3.y,
            dL_dR_c1.z, dL_dR_c2.z, dL_dR_c3.z
        });

        grad_detector_pose[0] = dL_domega;
        grad_detector_pose[1] = dL_dt;
    }

    // measured optical depth -log(sum_k(w_k * exp(-c_k * x))) + projection offset + flat field offset of the rendered optical depth x;
    // the flat field is quadratic in the detector coordinates (u, v), which are centered and lie in [-0.5, 0.5] along the longer side
    __global__ void ct_ppisp_cu(
        const float* __restrict__ optical_depth,
        const float* __restrict__ projection_offset,
        const float* __restrict__ detector_offsets,
        const float* __restrict__ response_weights,
        const float* __restrict__ response_attenuations,
        float* __restrict__ calibrated_optical_depth,
        const uint n_pixels,
        const uint width,
        const float2 center,
        const float size_rcp)
    {
        const uint pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (pixel_idx >= n_pixels) return;
        float w[4], a[4], c[4];
        setup_response(response_weights, response_attenuations, w, a, c);
        const float x = optical_depth[pixel_idx];
        float transmittance = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) transmittance += w[k] * expf(-c[k] * x);
        const float u = (static_cast<float>(pixel_idx % width) - center.x) * size_rcp;
        const float v = (static_cast<float>(pixel_idx / width) - center.y) * size_rcp;
        // views without a detector (e.g., free views in the GUI) have no flat field
        const float flat_field = detector_offsets == nullptr ? 0.0f : detector_offsets[0] * u + detector_offsets[1] * v + detector_offsets[2] * u * u + detector_offsets[3] * u * v + detector_offsets[4] * v * v;
        // no log-sum-exp needed, as all terms are in (0, 1] for non-negative optical depths
        calibrated_optical_depth[pixel_idx] = -logf(transmittance) + projection_offset[0] + flat_field;
    }

    // per-pixel optical depth gradient and per-block reduction of the parameter gradients; the chain rule through the softmax and
    // the attenuation normalization is linear in the reduced gradients and therefore applied once per block
    __global__ void ct_ppisp_backward_cu(
        const float* __restrict__ grad_calibrated_optical_depth,
        const float* __restrict__ optical_depth,
        const float* __restrict__ response_weights,
        const float* __restrict__ response_attenuations,
        float* __restrict__ grad_optical_depth,
        float* __restrict__ grad_projection_offset,
        float* __restrict__ grad_detector_offsets,
        float* __restrict__ grad_response_weights,
        float* __restrict__ grad_response_attenuations,
        const uint n_pixels,
        const uint width,
        const float2 center,
        const float size_rcp)
    {
        float w[4], a[4], c[4];
        const float normalizer = setup_response(response_weights, response_attenuations, w, a, c);

        // reduced values: projection offset, 5 flat field coefficients, 4 weights, 4 attenuations
        float values[14] = {};
        for (uint pixel_idx = blockIdx.x * blockDim.x + threadIdx.x; pixel_idx < n_pixels; pixel_idx += gridDim.x * blockDim.x) {
            const float dL_dcalibrated = grad_calibrated_optical_depth[pixel_idx];
            const float x = optical_depth[pixel_idx];
            float transmittances[4];
            float transmittance = 0.0f;
            float dtransmittance_dx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                transmittances[k] = expf(-c[k] * x);
                transmittance += w[k] * transmittances[k];
                dtransmittance_dx -= w[k] * c[k] * transmittances[k];
            }
            const float dL_dtransmittance = -dL_dcalibrated / transmittance;
            grad_optical_depth[pixel_idx] = dL_dtransmittance * dtransmittance_dx;
            const float u = (static_cast<float>(pixel_idx % width) - center.x) * size_rcp;
            const float v = (static_cast<float>(pixel_idx / width) - center.y) * size_rcp;
            values[0] += dL_dcalibrated;
            values[1] += dL_dcalibrated * u;
            values[2] += dL_dcalibrated * v;
            values[3] += dL_dcalibrated * u * u;
            values[4] += dL_dcalibrated * u * v;
            values[5] += dL_dcalibrated * v * v;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                values[6 + k] += dL_dtransmittance * transmittances[k]; // w.r.t. w_k
                values[10 + k] -= dL_dtransmittance * w[k] * x * transmittances[k]; // w.r.t. c_k
            }
        }

        // reduce over the block
        constexpr int n_warps = config::block_size_ct_ppisp_backward / 32;
        __shared__ float warp_values[n_warps][14];
        const cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
        #pragma unroll
        for (int i = 0; i < 14; i++) {
            const float sum = cg::reduce(warp, values[i], cg::plus<float>());
            if (warp.thread_rank() == 0) warp_values[warp.meta_group_rank()][i] = sum;
        }
        __syncthreads();
        if (threadIdx.x != 0) return;
        #pragma unroll
        for (int i = 0; i < 14; i++) {
            values[i] = warp_values[0][i];
            for (int j = 1; j < n_warps; j++) values[i] += warp_values[j][i];
        }
        atomicAdd(grad_projection_offset, values[0]);
        if (grad_detector_offsets != nullptr) {
            #pragma unroll
            for (int i = 0; i < 5; i++) atomicAdd(&grad_detector_offsets[i], values[1 + i]);
        }

        // c_k = a_k / normalizer with normalizer = sum_j(w_j * a_j) and a = exp(raw attenuations), w = softmax(raw weights)
        const float* dL_dw = values + 6;
        const float* dL_dc = values + 10;
        float dL_dnormalizer = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) dL_dnormalizer -= dL_dc[k] * c[k] / normalizer;
        float dL_dw_total[4];
        float dL_dw_total_mean = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            atomicAdd(&grad_response_attenuations[k], a[k] * (dL_dc[k] / normalizer + w[k] * dL_dnormalizer)); // exp backward
            dL_dw_total[k] = dL_dw[k] + a[k] * dL_dnormalizer;
            dL_dw_total_mean += w[k] * dL_dw_total[k];
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) atomicAdd(&grad_response_weights[k], w[k] * (dL_dw_total[k] - dL_dw_total_mean)); // softmax backward
    }

    // index -1 (views without a detector) selects the last detector for the response, as in torch indexing
    inline int wrap_detector_idx(const int detector_idx, const torch::Tensor& per_detector) {
        return detector_idx < 0 ? detector_idx + per_detector.size(0) : detector_idx;
    }

    std::tuple<torch::Tensor, torch::Tensor> geometric_calibration_forward_wrapper(
        const torch::Tensor& detector_poses,
        const torch::Tensor& w2c,
        const torch::Tensor& c2w,
        const int detector_idx)
    {
        const at::cuda::CUDAGuard device_guard(w2c.device());

        // all optimizable tensors must be passed as contiguous CUDA float tensors
        CHECK_INPUT(config::debug, detector_poses, "detector_poses");
        CHECK_INPUT(config::debug, w2c, "w2c");
        CHECK_INPUT(config::debug, c2w, "c2w");

        const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
        torch::Tensor calibrated_w2c = torch::empty({4, 4}, float_options);
        torch::Tensor calibrated_position = torch::empty({3}, float_options);
        geometric_calibration_cu<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<float3*>(detector_poses.data_ptr<float>() + 6 * wrap_detector_idx(detector_idx, detector_poses)),
            reinterpret_cast<float4*>(w2c.data_ptr<float>()),
            reinterpret_cast<float4*>(c2w.data_ptr<float>()),
            reinterpret_cast<float4*>(calibrated_w2c.data_ptr<float>()),
            reinterpret_cast<float3*>(calibrated_position.data_ptr<float>())
        );
        CHECK_CUDA(config::debug, "geometric_calibration")
        return {calibrated_w2c, calibrated_position};
    }

    torch::Tensor geometric_calibration_backward_wrapper(
        const torch::Tensor& grad_calibrated_w2c,
        const torch::Tensor& detector_poses,
        const torch::Tensor& w2c,
        const int detector_idx)
    {
        const at::cuda::CUDAGuard device_guard(grad_calibrated_w2c.device());


        torch::Tensor grad_detector_poses = torch::zeros_like(detector_poses);
        const int offset = 6 * wrap_detector_idx(detector_idx, detector_poses);
        geometric_calibration_backward_cu<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<float4*>(grad_calibrated_w2c.contiguous().data_ptr<float>()),
            reinterpret_cast<float3*>(detector_poses.data_ptr<float>() + offset),
            reinterpret_cast<float4*>(w2c.data_ptr<float>()),
            reinterpret_cast<float3*>(grad_detector_poses.data_ptr<float>() + offset)
        );
        CHECK_CUDA(config::debug, "geometric_calibration_backward")
        return grad_detector_poses;
    }

    torch::Tensor ct_ppisp_forward_wrapper(
        const torch::Tensor& optical_depth,
        const torch::Tensor& projection_offsets,
        const torch::Tensor& detector_offsets,
        const torch::Tensor& response_weights,
        const torch::Tensor& response_attenuations,
        const int projection_idx,
        const int detector_idx)
    {
        const at::cuda::CUDAGuard device_guard(optical_depth.device());

        CHECK_INPUT(config::debug, optical_depth, "optical_depth");
        CHECK_INPUT(config::debug, projection_offsets, "projection_offsets");
        CHECK_INPUT(config::debug, detector_offsets, "detector_offsets");
        CHECK_INPUT(config::debug, response_weights, "response_weights");
        CHECK_INPUT(config::debug, response_attenuations, "response_attenuations");

        const int width = optical_depth.size(2);
        const int height = optical_depth.size(1);
        const int n_pixels = width * height;
        const int detector = wrap_detector_idx(detector_idx, detector_offsets);
        torch::Tensor calibrated_optical_depth = torch::empty_like(optical_depth);
        ct_ppisp_cu<<<div_round_up(n_pixels, config::block_size_ct_ppisp), config::block_size_ct_ppisp, 0, at::cuda::getCurrentCUDAStream()>>>(
            optical_depth.data_ptr<float>(),
            projection_offsets.data_ptr<float>() + projection_idx,
            detector_idx == -1 ? nullptr : detector_offsets.data_ptr<float>() + 5 * detector, // no flat field without a detector
            response_weights.data_ptr<float>() + 4 * detector,
            response_attenuations.data_ptr<float>() + 4 * detector,
            calibrated_optical_depth.data_ptr<float>(),
            n_pixels,
            width,
            make_float2(0.5f * static_cast<float>(width - 1), 0.5f * static_cast<float>(height - 1)),
            1.0f / static_cast<float>(std::max(width, height))
        );
        CHECK_CUDA(config::debug, "ct_ppisp")
        return calibrated_optical_depth;
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ct_ppisp_backward_wrapper(
        const torch::Tensor& grad_calibrated_optical_depth,
        const torch::Tensor& optical_depth,
        const torch::Tensor& projection_offsets,
        const torch::Tensor& detector_offsets,
        const torch::Tensor& response_weights,
        const torch::Tensor& response_attenuations,
        const int projection_idx,
        const int detector_idx)
    {
        const at::cuda::CUDAGuard device_guard(grad_calibrated_optical_depth.device());


        const int width = optical_depth.size(2);
        const int height = optical_depth.size(1);
        const int n_pixels = width * height;
        const int detector = wrap_detector_idx(detector_idx, detector_offsets);
        torch::Tensor grad_optical_depth = torch::empty_like(optical_depth);
        torch::Tensor grad_projection_offsets = torch::zeros_like(projection_offsets);
        torch::Tensor grad_detector_offsets = torch::zeros_like(detector_offsets);
        torch::Tensor grad_response_weights = torch::zeros_like(response_weights);
        torch::Tensor grad_response_attenuations = torch::zeros_like(response_attenuations);
        const int n_blocks = std::min(div_round_up(n_pixels, config::block_size_ct_ppisp_backward), config::max_blocks_ct_ppisp_backward);
        ct_ppisp_backward_cu<<<n_blocks, config::block_size_ct_ppisp_backward, 0, at::cuda::getCurrentCUDAStream()>>>(
            grad_calibrated_optical_depth.contiguous().data_ptr<float>(),
            optical_depth.data_ptr<float>(),
            response_weights.data_ptr<float>() + 4 * detector,
            response_attenuations.data_ptr<float>() + 4 * detector,
            grad_optical_depth.data_ptr<float>(),
            grad_projection_offsets.data_ptr<float>() + projection_idx,
            detector_idx == -1 ? nullptr : grad_detector_offsets.data_ptr<float>() + 5 * detector,
            grad_response_weights.data_ptr<float>() + 4 * detector,
            grad_response_attenuations.data_ptr<float>() + 4 * detector,
            n_pixels,
            width,
            make_float2(0.5f * static_cast<float>(width - 1), 0.5f * static_cast<float>(height - 1)),
            1.0f / static_cast<float>(std::max(width, height))
        );
        CHECK_CUDA(config::debug, "ct_ppisp_backward")
        return {grad_optical_depth, grad_projection_offsets, grad_detector_offsets, grad_response_weights, grad_response_attenuations};
    }

}
