"""LagrangianCT/Model.py"""

import itertools
import math
import random
from pathlib import Path

import torch
import numpy as np
from matplotlib import pyplot

import Framework
from CudaUtils.MortonEncoding import morton_encode
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, View, AxisAlignedBox
from Logging import Logger
from Methods.Base.Model import BaseModel
from Cameras.utils import quaternion_to_rotation_matrix
from Methods.LagrangianCT.LagrangianCTCudaBackend import DensityFalloff, FusedAdam, diff_voxelize, VoxelizationSettings, apply_geometric_calibration, apply_ct_ppisp
from Optim.adam_utils import prune_param_groups, extend_param_groups, sort_param_groups
from Optim.lr_utils import LRDecayPolicy
from Optim.knn_utils import compute_root_mean_squared_knn_distances


TRUNCATION_VARIANCE_3DGS = -2 * math.log(1 / 255)  # roughly 11.083
TRUNCATION_SIGMA_3DGS = math.sqrt(TRUNCATION_VARIANCE_3DGS)  # roughly 3.329


def max_cutoff_sq(density_falloff: DensityFalloff) -> float:
    """Returns the squared radius of the primitive's extent in units of its scales (ModeTraits<MODE>::max_cutoff_sq)."""
    match density_falloff:
        case DensityFalloff.CONSTANT:
            return 1.0
        case DensityFalloff.GAUSSIAN:
            return TRUNCATION_VARIANCE_3DGS
        case DensityFalloff.EPANECHNIKOV:
            return 7.0


def reference_length_factor(density_falloff: DensityFalloff) -> float:
    """Returns the reference intersection length in units of the largest scale (ModeTraits<MODE>::reference_length_factor)."""
    match density_falloff:
        case DensityFalloff.CONSTANT:
            return 2.0
        case DensityFalloff.GAUSSIAN:
            return math.sqrt(2.0 * math.pi) * math.erf(math.sqrt(0.5 * TRUNCATION_VARIANCE_3DGS))
        case DensityFalloff.EPANECHNIKOV:
            return 4.0 / 3.0 * math.sqrt(7.0)


def get_reference_length(scales: torch.Tensor, density_falloff: DensityFalloff) -> torch.Tensor:
    """Returns the length of the reference intersection along the largest axis: the diameter for constant density, the central line integral otherwise."""
    return torch.max(scales, dim=-1, keepdim=True).values.mul(reference_length_factor(density_falloff))


class Primitives(torch.nn.Module):
    """Stores a set of 3D ellipsoids with constant, Gaussian, or Epanechnikov density."""

    def __init__(self, density_falloff: str) -> None:
        super().__init__()
        match density_falloff:
            case 'constant':
                self.density_falloff = DensityFalloff.CONSTANT
            case 'gaussian':
                self.density_falloff = DensityFalloff.GAUSSIAN
            case 'epanechnikov':
                self.density_falloff = DensityFalloff.EPANECHNIKOV
            case _:
                raise Framework.ModelError(f'unknown density falloff: {density_falloff} (supported: constant, gaussian, epanechnikov)')
        self.register_parameter('_means', None)
        self.register_parameter('_scales', None)
        self.register_parameter('_rotations', None)
        self.register_parameter('_densities', None)
        self.register_buffer('clip_box', None)
        self._densification_info = None
        self.optimizer = None
        self.percent_dense = 0.0
        self.training_cameras_extent = 1.0
        self.filter_3d = None  # lower bound for the unactivated scales
        self.lr_schedulers = {}
        self.preserve_mass_on_clone = False
        self.offset_clones = False
        self.max_raw_density = 20.0  # guards against overflow

    @property
    def means(self) -> torch.Tensor:
        """Returns the primitives' means (N, 3)."""
        return self._means

    @property
    def scales(self) -> torch.Tensor:
        """Returns the primitives' scales (N, 3)."""
        return self._scales.exp()

    @property
    def raw_scales(self) -> torch.Tensor:
        """Returns the primitives' unactivated scales (N, 3)."""
        return self._scales

    @property
    def rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as quaternions (N, 4)."""
        return torch.nn.functional.normalize(self._rotations)

    @property
    def raw_rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as unnormalized quaternions (N, 4)."""
        return self._rotations

    @property
    def densities(self) -> torch.Tensor:
        """Returns the primitives' densities (N, 1)."""
        return self._densities.exp()

    @property
    def raw_densities(self) -> torch.Tensor:
        """Returns the primitives' unactivated densities (N, 1)."""
        return self._densities

    @property
    def opacities(self) -> torch.Tensor:
        """Returns the primitives' opacities (N, 1), i.e., the opacity of the reference intersection."""
        return -torch.expm1(-self.densities * get_reference_length(self.scales.detach(), self.density_falloff))

    def raw_densities_from_opacities(self, opacities: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Returns the unactivated densities that yield the given opacities for the given scales."""
        optical_depths = -torch.log1p(-opacities.clamp_max(1.0 - torch.finfo(torch.float32).eps))
        return (optical_depths / get_reference_length(scales, self.density_falloff)).log()

    @property
    def densification_info(self) -> torch.Tensor:
        """Returns the current densification info buffers (2, N): [visibility count, grad]."""
        return self._densification_info

    @property
    def covariances(self) -> torch.Tensor:
        """Returns the primitives' covariance matrices (N, 3, 3)."""
        R = quaternion_to_rotation_matrix(self.rotations, normalize=False)
        S = torch.diag_embed(self.scales)
        RS = R @ S
        return RS @ RS.transpose(-2, -1)

    def tv_regularization_loss(self, lower_min: list[float], lower_range: list[float], n_voxels: int, voxel_size: float) -> torch.Tensor:
        """Encourages a piecewise constant density field (mean anisotropic total variation of the density on a random cubic voxel grid)."""
        lower = tuple(m + r * random.random() for m, r in zip(lower_min, lower_range))
        volume = diff_voxelize(self._means, self._scales, self._rotations, self._densities, VoxelizationSettings(lower, voxel_size, n_voxels, self.density_falloff))
        tv = volume.diff(dim=0).abs().sum() + volume.diff(dim=1).abs().sum() + volume.diff(dim=2).abs().sum()
        return tv / (3 * (n_voxels - 1) * n_voxels * n_voxels)

    def setup_3d_filter(self, dataset: 'BaseDataset') -> None:
        """Sets up the 3D filter as one lower bound for all scales, based on the closest distance of the bounding box to the training cameras."""
        # depth is linear in the position, so its minimum over the bounding box is attained at a corner
        corners = np.array([[x, y, z, 1.0] for x, y, z in itertools.product(*dataset.bounding_box.data.T.tolist())])
        min_pixel_footprint = min((corners @ view.w2c_numpy[2]).min() / max(view.camera.focal_x, view.camera.focal_y) for view in dataset.train())
        # the scale at which the primitive's cutoff has a radius of one pixel
        self.filter_3d = math.log(min_pixel_footprint / math.sqrt(max_cutoff_sq(self.density_falloff)))

    def initialize_from_point_cloud(self, point_cloud: BasicPointCloud) -> None:
        """Initializes the model from a point cloud."""
        # initial means
        means = point_cloud.positions.cuda()
        n_initial_primitives = means.shape[0]
        Logger.log_info(f'number of primitives at initialization: {n_initial_primitives:,}')
        # initial scales
        distances = compute_root_mean_squared_knn_distances(means)
        # the primitive's extent covers the 1/255 truncation of a Gaussian with the distances as standard deviations
        distances = distances * (TRUNCATION_SIGMA_3DGS / math.sqrt(max_cutoff_sq(self.density_falloff)))
        scales = distances.log()[..., None].repeat(1, 3)
        # initial rotations
        rotations = torch.zeros((n_initial_primitives, 4), dtype=torch.float32, device='cuda')
        rotations[:, 0] = 1.0
        # initial densities
        if point_cloud.colors is not None:
            # CT datasets provide initial densities in the color channels
            densities = point_cloud.colors[:, 0:1].cuda().clamp_min(1e-8).log()
        else:
            initial_opacities = torch.full((n_initial_primitives, 1), fill_value=0.1, dtype=torch.float32, device='cuda')
            densities = self.raw_densities_from_opacities(initial_opacities, scales.exp())
        # setup parameters
        self._means = torch.nn.Parameter(means.contiguous())
        self._scales = torch.nn.Parameter(scales.contiguous())
        self._rotations = torch.nn.Parameter(rotations.contiguous())
        self._densities = torch.nn.Parameter(densities.contiguous())

    def training_setup(self, training_wrapper, training_cameras_extent: float) -> None:
        """Sets up the optimizer."""
        self.percent_dense = training_wrapper.DENSIFICATION_PERCENT_DENSE
        self.preserve_mass_on_clone = training_wrapper.DENSIFICATION_PRESERVE_MASS_ON_CLONE
        self.offset_clones = training_wrapper.DENSIFICATION_OFFSET_CLONES
        self.training_cameras_extent = training_cameras_extent

        param_groups = [
            {'params': [self._means], 'lr': 0.0, 'name': 'means'},
            {'params': [self._densities], 'lr': 0.0, 'name': 'densities'},
            {'params': [self._scales], 'lr': 0.0, 'name': 'scales'},
            {'params': [self._rotations], 'lr': 0.0, 'name': 'rotations'}
        ]

        self.optimizer = FusedAdam(param_groups, lr=0.0, eps=1e-15)

        # unlike 3DGS, all learning rates are decayed, as CT reconstructions are sensitive to the noise floor of the optimizer
        self.lr_schedulers = {
            'means': LRDecayPolicy(
                lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent,
                lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_FINAL * self.training_cameras_extent,
                max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MAX_STEPS
            ),
            'densities': LRDecayPolicy(
                lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_DENSITIES_INIT,
                lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_DENSITIES_FINAL,
                max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MAX_STEPS
            ),
            'scales': LRDecayPolicy(
                lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_SCALES_INIT,
                lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_SCALES_FINAL,
                max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MAX_STEPS
            ),
            'rotations': LRDecayPolicy(
                lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_ROTATIONS_INIT,
                lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_ROTATIONS_FINAL,
                max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MAX_STEPS
            ),
        }

    def update_learning_rate(self, iteration: int) -> None:
        """Computes the current learning rates for the given iteration."""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.lr_schedulers[param_group['name']](iteration)

    def prune(self, prune_mask: torch.Tensor) -> None:
        """Prunes primitives that are not visible or too large."""
        valid_mask = ~prune_mask
        param_groups = prune_param_groups(self.optimizer, valid_mask)

        self._means = param_groups['means']
        self._densities = param_groups['densities']
        self._scales = param_groups['scales']
        self._rotations = param_groups['rotations']

        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, valid_mask].contiguous()

    def sort(self, ordering: torch.Tensor) -> None:
        """Applies the given ordering to the primitives."""
        param_groups = sort_param_groups(self.optimizer, ordering)

        self._means = param_groups['means']
        self._densities = param_groups['densities']
        self._scales = param_groups['scales']
        self._rotations = param_groups['rotations']

        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, ordering].contiguous()

    def outside_clip_box(self) -> torch.Tensor:
        """Returns the mask of primitives whose cutoff ellipsoid lies outside the clip box."""
        extents = (max_cutoff_sq(self.density_falloff) * self.covariances.diagonal(dim1=-2, dim2=-1)).sqrt()
        return ((self._means + extents <= self.clip_box[0]) | (self._means - extents >= self.clip_box[1])).any(dim=1)

    def reset_densification_info(self) -> None:
        """Resets the densification info buffers to zero."""
        self._densification_info = torch.zeros((2, self._means.shape[0]), dtype=torch.float32, device='cuda')

    def adaptive_density_control(self, grad_threshold: float, min_opacity: float, prune_large_primitives: bool, max_primitives: int, bounding_box: AxisAlignedBox) -> None:
        """Densify primitives and prune those that are not visible, too large, or outside the bounding box."""
        grads = self.densification_info[1] / self.densification_info[0].clamp_min(1.0)
        densification_mask = grads >= grad_threshold
        if max_primitives > 0:
            # every selected primitive adds exactly one, so keep the highest-scoring ones that fit
            n_free = max(max_primitives - self._means.shape[0], 0)
            if densification_mask.sum().item() > n_free:
                densification_mask = torch.zeros_like(densification_mask)
                densification_mask[grads.topk(n_free).indices] = True
        is_small = torch.max(self._scales, dim=1).values <= math.log(self.percent_dense * self.training_cameras_extent)

        # duplicate small primitives
        # the duplicate gets half of the original's density, which adds half of the original's mass;
        # with mass preservation, the original is halved as well, which keeps the total mass
        duplicate_mask = densification_mask & is_small
        n_new_primitives_duplicate = duplicate_mask.sum().item()
        duplicated_means = self._means[duplicate_mask]
        duplicated_densities = self._densities[duplicate_mask] - math.log(2.0)
        if self.preserve_mass_on_clone:
            self._densities[duplicate_mask] = duplicated_densities
        duplicated_scales = self._scales[duplicate_mask]
        duplicated_rotations = self._rotations[duplicate_mask]
        if self.offset_clones:
            # sample the duplicate within the original (from Gaussian Opacity Fields)
            duplicated_means = duplicated_means + (quaternion_to_rotation_matrix(duplicated_rotations) @ (duplicated_scales.exp() * torch.randn_like(duplicated_scales))[..., None])[..., 0]

        # split large primitives
        split_mask = densification_mask & ~is_small
        n_new_primitives_split = 2 * split_mask.sum().item()
        parent_scales = self._scales[split_mask].exp().expand(2, -1, -1).flatten(end_dim=1)
        split_rotations = self._rotations[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        offsets = (quaternion_to_rotation_matrix(split_rotations) @ (parent_scales * torch.randn_like(parent_scales))[..., None])[..., 0]
        split_means = self._means[split_mask].expand(2, -1, -1).flatten(end_dim=1) + offsets
        split_scales = parent_scales.mul(0.625).log()  # 1 / 1.6 = 0.625
        split_densities = self._densities[split_mask].expand(2, -1, -1).flatten(end_dim=1) + math.log(1.6)  # keeps the opacity equivalent

        # incorporate
        n_new_primitives = n_new_primitives_duplicate + n_new_primitives_split
        param_groups = extend_param_groups(self.optimizer, {
            'means': torch.cat([duplicated_means, split_means]),
            'densities': torch.cat([duplicated_densities, split_densities]),
            'scales': torch.cat([duplicated_scales, split_scales]),
            'rotations': torch.cat([duplicated_rotations, split_rotations])
        })
        self._means = param_groups['means']
        self._densities = param_groups['densities']
        self._scales = param_groups['scales']
        self._rotations = param_groups['rotations']

        # if it was set, densification info is now no longer valid
        self._densification_info = None

        # prune
        prune_mask = torch.cat([split_mask, torch.zeros(n_new_primitives, dtype=torch.bool, device='cuda')])
        prune_mask |= self.opacities.flatten() < min_opacity
        prune_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        if prune_large_primitives:
            prune_mask |= self._scales.max(dim=1).values > math.log(0.1 * self.training_cameras_extent)
        if self.clip_box is not None:
            prune_mask |= self.outside_clip_box()
        else:
            prune_mask |= ((self._means < bounding_box.min) | (self._means > bounding_box.max)).any(dim=1)
        self.prune(prune_mask)

    def apply_morton_ordering(self) -> None:
        """Applies Morton ordering to the primitives."""
        morton_encoding = morton_encode(self._means.data)
        order = torch.argsort(morton_encoding)
        self.sort(order)

    @torch.no_grad()
    def post_optimizer_step(self) -> None:
        """Applies modifications to the primitives after every optimizer step."""
        if self.filter_3d is not None:
            self._scales.clamp_min_(self.filter_3d)
        self._densities.clamp_max_(self.max_raw_density)

    @torch.no_grad()
    def training_cleanup(self) -> int:
        """Cleans the model after training."""
        # densification info no longer needed
        self._densification_info = None

        # prune degenerate primitives and those outside the clip box
        prune_mask = self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        if self.clip_box is not None:
            prune_mask |= self.outside_clip_box()
        self.prune(prune_mask)

        # sort by morton code
        self.apply_morton_ordering()

        # clear any leftover gradients and delete optimizer
        self.optimizer.zero_grad()
        self.optimizer = None

        return self.means.shape[0]

    @torch.no_grad()
    def as_ply_dict(self) -> dict[str, np.ndarray]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        if self.means.shape[0] == 0:
            return {}

        # construct attributes (activated values)
        means = self.means.detach().contiguous().cpu().numpy()
        densities = self.densities.detach().contiguous().cpu().numpy()
        scales = self.scales.detach().contiguous().cpu().numpy()
        rotations = self.rotations.detach().contiguous().cpu().numpy()
        attributes = np.concatenate((means, densities, scales, rotations), axis=1)

        # construct structured array
        attribute_names = (
              ['x', 'y', 'z']                       # 3d mean
            + ['density']                           # density (before the anti-aliasing filter)
            + ['scale_0', 'scale_1', 'scale_2']     # 3d scale (semi-axes for constant density, standard deviations for Gaussian density)
            + ['rot_0', 'rot_1', 'rot_2', 'rot_3']  # rotation quaternion
        )
        dtype = 'f4'  # store all attributes as float32 for compatibility
        full_dtype = [(attribute_name, dtype) for attribute_name in attribute_names]
        vertices = np.empty(means.shape[0], dtype=full_dtype)

        # insert attributes into structured array
        vertices[:] = list(map(tuple, attributes))

        return {'vertex': vertices}


class ToneMapper(torch.nn.Module):
    """Tone mapping module capable of learning per-camera exposure, sensor bias, and response (adopted from NeAT)."""

    def __init__(self) -> None:
        """Initialize submodules."""
        super().__init__()
        # init response params
        n_params = 25
        self.response_range = 2.0
        response = torch.linspace(0.0, self.response_range, n_params)[None, None, None, :]
        self.register_parameter('response_params', torch.nn.Parameter(response))
        smoothness_factor = 1.0e-5
        self.response_smoothness_factor = n_params * math.sqrt(smoothness_factor)
        self.optimizer = None
        self.scheduler = None

    def initialize(self, dataset: 'BaseDataset', n_iterations: int) -> None:
        """Sets up the per-camera parameters and the optimizer."""
        # init exposure params
        n_projections = max(view.global_frame_idx for view in [*dataset.train(), *dataset.test()]) + 1
        exposure_params = torch.zeros(n_projections)
        self.register_parameter('exposure_params', torch.nn.Parameter(exposure_params))
        self.register_buffer('novel_view_exposure', torch.zeros(()))
        # init sensor bias
        camera = dataset.default_camera
        sensor_bias = torch.zeros((1, 1, camera.height, camera.width), dtype=torch.float32)
        self.register_parameter('sensor_params', torch.nn.Parameter(sensor_bias))
        # optimizer
        param_groups = [
            {'params': [self.exposure_params], 'lr': 1.0},
            {'params': [self.sensor_params], 'lr': 1.0},
            {'params': [self.response_params], 'lr': 1.0},
        ]
        schedulers = [
            LRDecayPolicy(lr_init=0.00001, lr_final=0.00001, lr_delay_steps=15000, lr_delay_mult=1.0e-6, max_steps=n_iterations),  # NeAT uses 0.01
            LRDecayPolicy(lr_init=0.00001, lr_final=0.00001, lr_delay_steps=15000, lr_delay_mult=1.0e-6, max_steps=n_iterations),  # NeAT uses 0.05
            LRDecayPolicy(lr_init=0.01, lr_final=0.01, lr_delay_steps=15000, lr_delay_mult=1.0e-6, max_steps=n_iterations),  # NeAT uses 0.1
        ]
        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, betas=(0.9, 0.999), eps=1e-15, fused=True)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedulers)

    def step(self) -> None:
        """Perform one optimization step."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        self.apply_constraints()

    def apply_exposure(self, image: torch.Tensor, view_idx: int) -> torch.Tensor:
        """Apply exposure correction to the image, novel views use the median over the training projections."""
        return image + (self.exposure_params[view_idx] if view_idx != -1 else self.novel_view_exposure)

    def get_detector_offsets(self, _: int, height: int, width: int) -> torch.Tensor:
        """Returns the per-pixel sensor bias, resampling it if the resolution differs from the training resolution."""
        if self.sensor_params.shape[2] == height and self.sensor_params.shape[3] == width:
            return self.sensor_params.squeeze(0)
        uvs = torch.stack((
            torch.linspace(-1.0, 1.0, width)[None, :].expand(height, width),
            torch.linspace(-1.0, 1.0, height)[:, None].expand(height, width),
        ), dim=-1)  # (height, width, 2)
        sensor_bias = torch.nn.functional.grid_sample(
            input=self.sensor_params, grid=uvs.unsqueeze(0), mode='bilinear', padding_mode='border', align_corners=True,
        )
        return sensor_bias.squeeze(0)

    def apply_response(self, image: torch.Tensor, _: int) -> torch.Tensor:
        """Apply response correction to the image."""
        leak_add = None
        if self.training:
            leak_add = (image - self.response_range) * (image > self.response_range)
        x = torch.empty(*image.shape, 2, dtype=image.dtype, device=image.device)
        x[..., 0] = image.mul(1.0 / self.response_range).mul(2.0).sub(1.0)
        x[..., 1].zero_()
        result = torch.nn.functional.grid_sample(
            input=self.response_params, grid=x,
            align_corners=True, mode='bilinear', padding_mode='border'
        )[0]
        if leak_add is not None:
            result += leak_add
        return result

    def apply_constraints(self) -> None:
        """Apply constraints to the parameters (adopted from NeAT)."""
        self.exposure_params.data.clamp_min_(0.0)
        self.sensor_params.data.clamp_min_(0.0)

    def get_regularization_loss(self) -> torch.Tensor:
        """Calculate the response smoothness loss."""
        low = self.response_params[..., :-2]
        up = self.response_params[..., 2:]
        target = self.response_params.clone()
        target[..., 0] = 0.0
        target[..., 1:-1] = (up + low) * 0.5
        return torch.nn.functional.mse_loss(self.response_params * self.response_smoothness_factor, target * self.response_smoothness_factor, reduction='sum')

    @torch.no_grad()
    def interpolate_testset_offsets(self, dataset: 'BaseDataset') -> None:
        """Linearly interpolates the exposure parameters of the test set between the closest training projections and updates the novel view exposure."""
        train_indices = np.array(sorted(view.global_frame_idx for view in dataset.train()))
        test_indices = np.array([view.global_frame_idx for view in dataset.test()])
        exposures = self.exposure_params.cpu().numpy()
        self.exposure_params[test_indices] = torch.as_tensor(np.interp(test_indices, train_indices, exposures[train_indices]), dtype=self.exposure_params.dtype)
        self.novel_view_exposure = self.exposure_params.data[train_indices].median()

    @torch.no_grad()
    def create_report(self, output_directory, *_) -> None:
        """Plots the learned camera response function."""
        xs = torch.linspace(0.0, self.response_range, self.response_params.shape[-1], device='cpu').numpy()
        figure, ax = pyplot.subplots()
        ax.plot(xs, self.response_params.detach().flatten().cpu().numpy())
        ax.set_xlabel('optical depth')
        ax.set_ylabel('response')
        figure.savefig(output_directory / 'tone_mapper_response.png')
        pyplot.close(figure)

    def forward(self, image: torch.Tensor, view: View) -> torch.Tensor:
        """Apply tone mapping to the input image."""
        image = self.apply_exposure(image, view.global_frame_idx)
        image = image + self.get_detector_offsets(view.camera_index, *image.shape[1:])
        image = self.apply_response(image, view.camera_index)
        return image


class GeometricCalibration(torch.nn.Module):
    """Learns per-detector pose corrections for miscalibrated CT scanners."""

    def __init__(self, fused: bool) -> None:
        super().__init__()
        self.fused = fused
        self.register_parameter('detector_poses', None)
        self.optimizer = None
        self.scheduler = None

    def initialize(self, dataset: BaseDataset, n_iterations: int) -> None:
        """Sets up the per-detector pose corrections and the optimizer."""
        n_detectors = max(view.camera_index for view in dataset.train()) + 1
        # init detector pose corrections (rotation omega and translation in camera space)
        self.detector_poses = torch.nn.Parameter(torch.zeros(n_detectors, 6))
        self.optimizer = torch.optim.Adam([{'params': [self.detector_poses], 'lr': 0.01}], eps=1e-15, fused=True)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, LRDecayPolicy(
            lr_init=2e-3, lr_final=2e-5, lr_delay_steps=5000, lr_delay_mult=0.01, max_steps=n_iterations,
        ))

    def step(self) -> None:
        """Performs one optimization step."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()

    def get_detector_pose(self, view: View) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the world-to-view transformation and position of the given view's detector with its pose correction applied."""
        if self.fused:
            return apply_geometric_calibration(self.detector_poses, view.w2c, view.c2w, view.camera_index)
        pose = self.detector_poses[view.camera_index]
        # rotation of the normalized quaternion (1, omega / 2), which matches the axis-angle rotation omega up to third order
        R = quaternion_to_rotation_matrix(torch.cat([torch.ones(1), 0.5 * pose[:3]])[None])[0]
        # inverse in closed form, as inv synchronizes with the host
        inverse_correction = torch.eye(4)
        inverse_correction[:3, :3] = R.T
        inverse_correction[:3, 3] = -R.T @ pose[3:]
        return inverse_correction @ view.w2c, view.position + view.c2w[:3, :3] @ pose[3:]

    @torch.no_grad()
    def create_report(self, output_directory: Path, *_) -> None:
        """Writes the learned detector pose corrections."""
        lines = []
        for i, pose in enumerate(self.detector_poses):
            # axis-angle rotation with angle 2 * atan(|omega| / 2)
            angle = pose[:3].norm()
            rotation = pose[:3] * (2.0 * torch.atan(0.5 * angle) / angle if angle > 0.0 else 1.0)
            lines.append(f'detector {i}: rotation (deg) {" ".join(f"{v:.4f}" for v in rotation.rad2deg().tolist())}, translation {" ".join(f"{v:.5f}" for v in pose[3:].tolist())}')
        (output_directory / 'geometric_calibration.txt').write_text('\n'.join(lines) + '\n')


class CTPPISP(torch.nn.Module):
    """Detector model for real CT scans, learning beam hardening, source intensity, and flat field (adapts PPISP, see https://arxiv.org/abs/2601.18336)."""

    def __init__(self, fused: bool) -> None:
        super().__init__()
        self.fused = fused
        self.register_parameter('projection_offsets', None)
        self.register_parameter('detector_offsets', None)
        self.register_parameter('response_weights', None)
        self.register_parameter('response_attenuations', None)
        self.register_buffer('is_training_projection', None)
        self.register_buffer('novel_view_offset', None)
        self.optimizer = None
        self.scheduler = None

    def initialize(self, dataset: BaseDataset, n_iterations: int) -> None:
        """Sets up the per-projection and per-detector parameters and the optimizer."""
        n_projections = max(view.global_frame_idx for view in [*dataset.train(), *dataset.test()]) + 1
        n_detectors = max(view.camera_index for view in dataset.train()) + 1
        # init projection offsets (source intensity) with the air level, as uniform fog would absorb it otherwise
        projection_offsets = torch.zeros(n_projections)
        for view in dataset.train():
            optical_depth = view.alpha[0]
            size = max(min(optical_depth.shape) // 16, 1)
            corners = torch.stack([optical_depth[:size, :size], optical_depth[:size, -size:], optical_depth[-size:, :size], optical_depth[-size:, -size:]])
            projection_offsets[view.global_frame_idx] = corners.flatten(1).median(dim=1).values.min()
        self.projection_offsets = torch.nn.Parameter(projection_offsets)
        # init detector offsets (flat field), whose low order keeps them from absorbing the object
        self.detector_offsets = torch.nn.Parameter(torch.zeros(n_detectors, 5))  # coefficients of u, v, u^2, uv, v^2 (constant carried by the projection offsets)
        # init response near identity (exactly equal attenuations would never separate)
        self.response_weights = torch.nn.Parameter(torch.zeros(n_detectors, 4))
        self.response_attenuations = torch.nn.Parameter(torch.linspace(-0.01, 0.01, 4).repeat(n_detectors, 1))
        self.is_training_projection = torch.zeros(n_projections, dtype=torch.bool)
        self.is_training_projection[[view.global_frame_idx for view in dataset.train()]] = True
        self.novel_view_offset = projection_offsets[self.is_training_projection].median()
        # optimizer (offsets use smaller steps, as uniform fog leaves them nearly unconstrained)
        param_groups = [
            {'params': [self.projection_offsets, self.detector_offsets], 'lr': 0.1},
            {'params': [self.response_weights, self.response_attenuations], 'lr': 1.0},
        ]
        self.optimizer = torch.optim.Adam(param_groups, eps=1e-15, fused=True)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, LRDecayPolicy(
            lr_init=2e-3, lr_final=2e-5, lr_delay_steps=5000, lr_delay_mult=0.01, max_steps=n_iterations,
        ))

    def step(self) -> None:
        """Performs one optimization step."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()

    def apply_response(self, optical_depth: torch.Tensor, detector_idx: int) -> torch.Tensor:
        """Applies the beam hardening response -log(sum_k w_k * exp(-c_k * x)) of a polychromatic source."""
        # normalize the attenuations to unit slope at zero, so that the density scale stays calibrated
        weights = self.response_weights[detector_idx].softmax(dim=0)
        attenuations = self.response_attenuations[detector_idx].exp()
        attenuations = attenuations / (weights * attenuations).sum()
        # no log-sum-exp needed, as all terms are in (0, 1] for non-negative optical depths
        return -torch.tensordot(weights, torch.exp(-attenuations[:, None, None, None] * optical_depth), dims=1).log()

    def get_detector_offsets(self, detector_idx: int, height: int, width: int) -> torch.Tensor:
        """Returns the flat field offsets at the given resolution."""
        # detector coordinates in [-0.5, 0.5] along the longer side
        u = (torch.arange(width) + 0.5 - 0.5 * width)[None] / max(height, width)
        v = (torch.arange(height) + 0.5 - 0.5 * height)[:, None] / max(height, width)
        a = self.detector_offsets[detector_idx]
        return (a[0] * u + a[1] * v + a[2] * u * u + a[3] * u * v + a[4] * v * v)[None]

    @torch.no_grad()
    def interpolate_testset_offsets(self, dataset: BaseDataset) -> None:
        """Linearly interpolates the projection offsets of the test set between the closest training projections and updates the novel view offset."""
        train_indices = np.array(sorted(view.global_frame_idx for view in dataset.train()))
        test_indices = np.array([view.global_frame_idx for view in dataset.test()])
        offsets = self.projection_offsets.cpu().numpy()
        self.projection_offsets[test_indices] = torch.as_tensor(np.interp(test_indices, train_indices, offsets[train_indices]), dtype=self.projection_offsets.dtype)
        self.novel_view_offset = self.projection_offsets.data[train_indices].median()

    @torch.no_grad()
    def create_report(self, output_directory: Path, height: int, width: int) -> None:
        """Plots the learned projection offsets, detector offsets, and responses."""
        figure, (ax_projection, ax_detector, ax_response) = pyplot.subplots(1, 3, figsize=(15, 4))
        training_projections = self.is_training_projection.nonzero()[:, 0]
        ax_projection.plot(training_projections.cpu().numpy(), self.projection_offsets[training_projections].cpu().numpy(), marker='.')
        ax_projection.set_xlabel('training projection')
        ax_projection.set_ylabel('optical depth offset')
        image = ax_detector.imshow(self.get_detector_offsets(0, height, width)[0].cpu().numpy(), cmap='RdBu')
        figure.colorbar(image, ax=ax_detector)
        ax_detector.set_title('flat field offsets')
        optical_depth = torch.linspace(0.0, 2.0, 201, device='cpu')
        for detector_idx in range(self.response_weights.shape[0]):
            ax_response.plot(optical_depth.numpy(), self.apply_response(optical_depth[None, None].to(self.response_weights), detector_idx).flatten().cpu().numpy())
        ax_response.plot(optical_depth.numpy(), optical_depth.numpy(), linestyle='--', color='gray')
        ax_response.set_xlabel('rendered optical depth')
        ax_response.set_ylabel('measured optical depth')
        figure.tight_layout()
        figure.savefig(output_directory / 'ct_ppisp_report.png')
        pyplot.close(figure)

    def forward(self, optical_depth: torch.Tensor, view: View) -> torch.Tensor:
        """Maps the rendered optical depth (1, H, W) to the measured one; novel views use the median projection offset and views without a detector skip the flat field."""
        if self.fused:
            projection_offsets, projection_idx = (self.projection_offsets, view.global_frame_idx) if view.global_frame_idx != -1 else (self.novel_view_offset[None], 0)
            return apply_ct_ppisp(optical_depth, projection_offsets, self.detector_offsets, self.response_weights, self.response_attenuations, projection_idx, view.camera_index)
        optical_depth = self.apply_response(optical_depth, view.camera_index)
        projection_offset = self.projection_offsets[view.global_frame_idx] if view.global_frame_idx != -1 else self.novel_view_offset
        if view.camera_index == -1:
            return optical_depth + projection_offset
        return optical_depth + projection_offset + self.get_detector_offsets(view.camera_index, *optical_depth.shape[1:])


class AutoCalibration(torch.nn.Module):
    """Combines an optional geometric and an optional photometric calibration for real CT scans."""

    def __init__(self, calibration_config: Framework.ConfigParameterList) -> None:
        super().__init__()
        if calibration_config.PHOTOMETRIC not in (None, 'neat', 'ct_ppisp'):
            raise Framework.ModelError(f'MODEL.CALIBRATION.PHOTOMETRIC must be one of null/neat/ct_ppisp, got {calibration_config.PHOTOMETRIC}')
        self.geometric = GeometricCalibration(calibration_config.FUSED) if calibration_config.GEOMETRIC else None
        match calibration_config.PHOTOMETRIC:
            case None:
                self.photometric = None
            case 'neat':
                self.photometric = ToneMapper()
            case 'ct_ppisp':
                self.photometric = CTPPISP(calibration_config.FUSED)

    def initialize(self, dataset: BaseDataset, n_iterations: int) -> None:
        """Sets up all calibrations."""
        for calibration in self.children():
            calibration.initialize(dataset, n_iterations)

    def step(self) -> None:
        """Performs one optimization step."""
        for calibration in self.children():
            calibration.step()

    def interpolate_testset_offsets(self, dataset: BaseDataset) -> None:
        """Interpolates the per-projection parameters of the test set."""
        if self.photometric is not None:
            self.photometric.interpolate_testset_offsets(dataset)

    def create_report(self, output_directory: Path, height: int, width: int) -> None:
        """Writes the reports of all calibrations."""
        for calibration in self.children():
            calibration.create_report(output_directory, height, width)

    def forward(self, optical_depth: torch.Tensor, view: View) -> torch.Tensor:
        """Applies the photometric calibration to the optical depth."""
        if self.photometric is None:
            return optical_depth
        return self.photometric(optical_depth, view)


@Framework.Configurable.configure(
    DENSITY_FALLOFF='gaussian',  # 'constant', 'epanechnikov', or 'gaussian' (truncated at 1/255)
    CLIP_TO_BOUNDING_BOX=False,  # if True, the density is clipped to the dataset's bounding box
    CALIBRATION=Framework.ConfigParameterList(
        GEOMETRIC=True,  # if True, per-detector pose corrections are learned
        PHOTOMETRIC='ct_ppisp',  # None, 'neat' (NeAT tone mapper), or 'ct_ppisp'
        FUSED=True,  # if True, the calibrations use fused CUDA kernels instead of torch
    ),
)
class LagrangianCTModel(BaseModel):
    """Defines the LagrangianCT model."""

    def __init__(self, name: str = None) -> None:
        super().__init__(name)
        self.primitives: Primitives | None = None
        self.calibration: AutoCalibration | None = None

    def build(self) -> 'LagrangianCTModel':
        """Builds the model."""
        self.primitives = Primitives(self.DENSITY_FALLOFF)
        self.calibration = AutoCalibration(self.CALIBRATION)
        return self

    def get_ply_dict(self) -> dict[str, np.ndarray | list[str]]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        data: dict[str, np.ndarray | list[str]] = {}
        if self.primitives is None or not (data := self.primitives.as_ply_dict()):
            return data

        # add method-specific comments
        data['comments'] = [f'DensityFalloff: {self.DENSITY_FALLOFF}', 'Generated with NeRFICG/LagrangianCT']

        return data
