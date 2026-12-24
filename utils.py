"""LagrangianCT/utils.py"""

import math

import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud
from Logging import Logger


def enable_expandable_segments() -> bool:
    """Return True if 'expandable_segments' allocator feature is available on this device."""
    torch.cuda.memory._set_allocator_settings('expandable_segments:True')
    with torch.cuda.stream(torch.cuda.Stream()):  # fresh stream has no cached blocks, so this forces a new segment
        torch.empty(1, device='cuda')
    return any(segment['is_expandable'] for segment in torch.cuda.memory_snapshot())


def remove_air(optical_depth: torch.Tensor, segmentation: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Subtracts the air level of the least attenuated image corner and returns the result, a noise-aware background threshold, and the valid pixel mask."""
    size = max(min(optical_depth.shape) // 16, 1)
    corners = torch.stack([optical_depth[:size, :size], optical_depth[:size, -size:], optical_depth[-size:, :size], optical_depth[-size:, -size:]]).flatten(1)
    air = corners[corners.median(dim=1).values.argmin()]
    valid = segmentation[0] > 0 if segmentation is not None else None
    return optical_depth - air.median(), air.std().clamp_min(0.002), valid


def carve(points: torch.Tensor, dataset: BaseDataset, in_all_frustums: bool, enforce_alpha: bool) -> torch.Tensor:
    """
    Carves away points based on visibility and alpha.
    - Points that are never in-frustum in any view are removed.
    - If in_all_frustums=True, points not in-frustum in all views are removed.
    - If enforce_alpha=True, points that project to a background pixel in any view (where the point is in-frustum) are removed.
    """
    Logger.log_info(f'removing points that would not be visible in any training view (in_all_frustums={in_all_frustums}, enforce_alpha={enforce_alpha})')
    in_frustum_any = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    in_frustum_all = torch.ones_like(in_frustum_any)
    in_alpha_all = torch.ones_like(in_frustum_any)
    for view in dataset:
        xy_screen, _, in_frustum = view.project_points(points)
        in_frustum_any |= in_frustum
        if in_all_frustums:
            in_frustum_all &= in_frustum
        if enforce_alpha and in_frustum.any() and (alpha_gt := view.alpha) is not None:
            # CT backgrounds are noisy and often clamped at zero, so a smoothed optical depth is thresholded instead
            optical_depth, threshold, valid = remove_air(alpha_gt[0], view.segmentation)
            alpha_gt = torch.nn.functional.avg_pool2d(optical_depth[None, None], 5, stride=1, padding=2, count_include_pad=False) > threshold
            if valid is not None:
                alpha_gt |= ~valid
            alpha_gt = torch.nn.functional.max_pool2d(alpha_gt.float(), 3, stride=1, padding=1)[0]
            xy_screen = torch.floor(xy_screen[in_frustum]).long()
            valid_alpha = alpha_gt[0, xy_screen[:, 1], xy_screen[:, 0]] > 0
            in_alpha_all[in_frustum] &= valid_alpha
    valid_mask = in_frustum_any & in_alpha_all & in_frustum_all
    return points[valid_mask].contiguous()


def backproject_densities(points: torch.Tensor, dataset: BaseDataset, volume: float) -> torch.Tensor:
    """Unfiltered backprojection, scaled such that the volume holds the projected mass times the 0.15 overlap factor of R2-Gaussian's FDK initialization."""
    backprojection = torch.zeros(points.shape[0], device=points.device)
    n_views = torch.zeros_like(backprojection)
    mass = 0.0
    for view in dataset:
        optical_depth, _, valid = remove_air(view.alpha[0], view.segmentation)
        if valid is not None:
            optical_depth = optical_depth * valid
        xy_screen, _, in_frustum = view.project_points(points)
        xy_screen = torch.floor(xy_screen[in_frustum]).long()
        backprojection[in_frustum] += optical_depth[xy_screen[:, 1], xy_screen[:, 0]]
        n_views[in_frustum] += valid[xy_screen[:, 1], xy_screen[:, 0]] if valid is not None else 1.0
        # optical depth integrates density along rays, so the mass is its sum times the pixel area at the rotation center
        mass = mass + optical_depth.sum() * view.position.square().sum() / (view.camera.focal_x * view.camera.focal_y)
    backprojection = backprojection / n_views.clamp_min(1)
    backprojection = backprojection.clamp_min(0.01 * backprojection.mean())  # air-corrected noise can be negative
    return 0.15 * backprojection / backprojection.mean() * mass / len(dataset) / volume


def sample_point_cloud(dataset: BaseDataset, config: Framework.ConfigParameterList) -> BasicPointCloud:
    """Samples points from a scrambled Sobol sequence within the carved bounding box, with backprojected densities."""
    # the surviving subset of a low-discrepancy sequence stays evenly spread within the carved region
    sobol = torch.quasirandom.SobolEngine(3, scramble=True, seed=Framework.config.GLOBAL.RANDOM_SEED)
    positions = []
    n_sampled = n_kept = 0
    n_samples = config.N_POINTS
    while n_kept < config.N_POINTS:
        samples = sobol.draw(n_samples).to(Framework.config.GLOBAL.DEFAULT_DEVICE) * dataset.bounding_box.size + dataset.bounding_box.min
        if config.ENABLE_CARVING:
            samples = carve(samples, dataset, config.CARVING_IN_ALL_FRUSTUMS, config.CARVING_ENFORCE_ALPHA)
        positions.append(samples)
        n_sampled += n_samples
        n_kept += samples.shape[0]
        # draw the expected number of missing points plus a margin, as every batch costs a pass over the dataset
        n_samples = math.ceil(1.2 * (config.N_POINTS - n_kept) * n_sampled / max(n_kept, 1))
    positions = torch.cat(positions)[:config.N_POINTS]
    volume = dataset.bounding_box.size.prod().item() * n_kept / n_sampled
    densities = backproject_densities(positions, dataset, volume)
    Logger.log_info(f'initial densities from backprojection: carved volume {volume:.3f}, mean density {densities.mean().item():.4f}')
    return BasicPointCloud(positions, densities[:, None].expand(-1, 3))
