from typing import Any
import torch
from torch.autograd.function import once_differentiable

from LagrangianCTCudaBackend import _C


class _GeometricCalibration(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        detector_poses: torch.Tensor,
        w2c: torch.Tensor,
        c2w: torch.Tensor,
        detector_idx: int,
    ) -> 'tuple[torch.Tensor, torch.Tensor]':
        calibrated_w2c, calibrated_position = _C.geometric_calibration_forward(
            detector_poses,
            w2c,
            c2w,
            detector_idx,
        )
        ctx.detector_idx = detector_idx
        ctx.save_for_backward(detector_poses, w2c)
        ctx.mark_non_differentiable(calibrated_position)
        return calibrated_w2c, calibrated_position

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_calibrated_w2c: torch.Tensor,
        _: torch.Tensor,
    ) -> 'tuple[torch.Tensor, None, None, None]':
        grad_detector_poses = _C.geometric_calibration_backward(
            grad_calibrated_w2c,
            *ctx.saved_tensors,
            ctx.detector_idx,
        )
        return grad_detector_poses, None, None, None


class _CTPPISP(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        optical_depth: torch.Tensor,
        projection_offsets: torch.Tensor,
        detector_offsets: torch.Tensor,
        response_weights: torch.Tensor,
        response_attenuations: torch.Tensor,
        projection_idx: int,
        detector_idx: int,
    ) -> torch.Tensor:
        ctx.indices = (projection_idx, detector_idx)
        ctx.save_for_backward(optical_depth, projection_offsets, detector_offsets, response_weights, response_attenuations)
        return _C.ct_ppisp_forward(
            optical_depth,
            projection_offsets,
            detector_offsets,
            response_weights,
            response_attenuations,
            projection_idx,
            detector_idx,
        )

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_calibrated_optical_depth: torch.Tensor,
    ) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]':
        grads = _C.ct_ppisp_backward(
            grad_calibrated_optical_depth,
            *ctx.saved_tensors,
            *ctx.indices,
        )
        return *grads, None, None


def apply_geometric_calibration(
    detector_poses: torch.Tensor,
    w2c: torch.Tensor,
    c2w: torch.Tensor,
    detector_idx: int,
) -> 'tuple[torch.Tensor, torch.Tensor]':
    """Applies the pose correction (rotation omega and translation in camera space, (N, 6)) of the given detector to its w2c and camera position."""
    return _GeometricCalibration.apply(detector_poses, w2c, c2w, detector_idx)


def apply_ct_ppisp(
    optical_depth: torch.Tensor,
    projection_offsets: torch.Tensor,
    detector_offsets: torch.Tensor,
    response_weights: torch.Tensor,
    response_attenuations: torch.Tensor,
    projection_idx: int,
    detector_idx: int,
) -> torch.Tensor:
    """Maps the rendered optical depth (1, H, W) to the measured one: beam hardening response, projection offset, and flat field offset."""
    return _CTPPISP.apply(optical_depth, projection_offsets, detector_offsets, response_weights, response_attenuations, projection_idx, detector_idx)
