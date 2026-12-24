from typing import NamedTuple, Any
from enum import IntEnum
import torch
from torch.autograd.function import once_differentiable

from LagrangianCTCudaBackend import _C


class DensityFalloff(IntEnum):
    CONSTANT = 0  # constant density inside the ellipsoid
    GAUSSIAN = 1  # exact line integral of a Gaussian truncated at its 1/255 cutoff ellipsoid
    EPANECHNIKOV = 2  # exact line integral of an Epanechnikov kernel with the same covariance as the Gaussian


class RendererSettings(NamedTuple):
    w2c: torch.Tensor  # affine transformation from model/world space to view space
    cam_position: torch.Tensor  # camera position in world space
    density_falloff: DensityFalloff  # density falloff inside the primitives
    width: int  # width of the image plane in pixels
    height: int  # height of the image plane in pixels
    focal_x: float  # focal length in x direction in pixels
    focal_y: float  # focal length in y direction in pixels
    center_x: float  # x coordinate of the image center in pixels (positive -> right)
    center_y: float  # y coordinate of the image center in pixels (positive -> down)
    near_plane: float  # near clipping plane distance
    far_plane: float  # far clipping plane distance
    clip_box: torch.Tensor  # (2, 3) min and max corner to clip the density to (empty: no clipping)

    def as_tuple(self) -> tuple:
        return (
            self.w2c,
            self.cam_position,
            int(self.density_falloff),
            self.width,
            self.height,
            self.focal_x,
            self.focal_y,
            self.center_x,
            self.center_y,
            self.near_plane,
            self.far_plane,
            self.clip_box,
        )


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        densities: torch.Tensor,
        w2c: torch.Tensor,
        densification_info: torch.Tensor,
        renderer_settings: RendererSettings,
    ) -> torch.Tensor:
        (
            optical_depth,
            primitive_buffers, tile_buffers, instance_buffers, bucket_buffers,
            n_instances, n_buckets, n_buckets_clipped, instance_primitive_indices_selector
        ) = _C.forward(
            means,
            scales,
            rotations,
            densities,
            *renderer_settings.as_tuple(),
        )
        ctx.renderer_settings = renderer_settings
        ctx.buffer_state = (n_instances, n_buckets, n_buckets_clipped, instance_primitive_indices_selector)
        ctx.save_for_backward(
            means,
            scales,
            rotations,
            densities,
            primitive_buffers,
            tile_buffers,
            instance_buffers,
            bucket_buffers,
        )
        ctx.densification_info = densification_info
        ctx.mark_non_differentiable(densification_info)
        return optical_depth

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_optical_depth: torch.Tensor,
    ) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, None, None]':
        grad_means, grad_scales, grad_rotations, grad_densities, grad_w2c = _C.backward(
            ctx.densification_info,
            grad_optical_depth,
            *ctx.saved_tensors,
            *ctx.renderer_settings.as_tuple(),
            *ctx.buffer_state,
            ctx.needs_input_grad[4],
        )
        return (
            grad_means,
            grad_scales,
            grad_rotations,
            grad_densities,
            grad_w2c if ctx.needs_input_grad[4] else None,
            None,  # densification_info
            None,  # renderer_settings
        )


def diff_render(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    densities: torch.Tensor,
    densification_info: torch.Tensor,
    renderer_settings: RendererSettings,
) -> torch.Tensor:
    return _Render.apply(
        means,
        scales,
        rotations,
        densities,
        renderer_settings.w2c,  # separate input so that autograd tracks it (geometric calibration)
        densification_info,
        renderer_settings,
    )


def render(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    densities: torch.Tensor,
    renderer_settings: RendererSettings,
) -> torch.Tensor:
    return _C.forward(
        means,
        scales,
        rotations,
        densities,
        *renderer_settings.as_tuple(),
    )[0]
