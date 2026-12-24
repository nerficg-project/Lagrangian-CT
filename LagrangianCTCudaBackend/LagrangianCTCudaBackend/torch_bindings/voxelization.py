from typing import NamedTuple, Any
import torch
from torch.autograd.function import once_differentiable

from LagrangianCTCudaBackend import _C
from .rendering import DensityFalloff


class VoxelizationSettings(NamedTuple):
    lower: 'tuple[float, float, float]'  # world-space corner of the volume (the first voxel center is lower + 0.5 * voxel_size)
    voxel_size: float  # edge length of the cubic voxels
    n_voxels: int  # number of voxels along each axis
    density_falloff: DensityFalloff  # density falloff inside the primitives

    def as_tuple(self) -> tuple:
        return (*self.lower, self.voxel_size, self.n_voxels, int(self.density_falloff))


class _Voxelize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        densities: torch.Tensor,
        voxelization_settings: VoxelizationSettings,
    ) -> torch.Tensor:
        ctx.voxelization_settings = voxelization_settings
        ctx.save_for_backward(means, scales, rotations, densities)
        return _C.voxelize_forward(
            means,
            scales,
            rotations,
            densities,
            *voxelization_settings.as_tuple(),
        )

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_volume: torch.Tensor,
    ) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]':
        grad_means, grad_scales, grad_rotations, grad_densities = _C.voxelize_backward(
            grad_volume,
            *ctx.saved_tensors,
            *ctx.voxelization_settings.as_tuple(),
        )
        return grad_means, grad_scales, grad_rotations, grad_densities, None


def diff_voxelize(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    densities: torch.Tensor,
    voxelization_settings: VoxelizationSettings,
) -> torch.Tensor:
    """Point-samples the density field at the voxel centers of a cubic volume (n_voxels x n_voxels x n_voxels, indexed [x, y, z])."""
    return _Voxelize.apply(means, scales, rotations, densities, voxelization_settings)
