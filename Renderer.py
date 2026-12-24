"""LagrangianCT/Renderer.py"""

import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
import torchmetrics

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import save_image, View
from Logging import Logger
from Methods.Base.Renderer import BaseModel
from Methods.Base.Renderer import BaseRenderer
from Methods.LagrangianCT.Model import LagrangianCTModel
from Methods.LagrangianCT.LagrangianCTCudaBackend import diff_render, render, RendererSettings, DensityFalloff, diff_voxelize, VoxelizationSettings
from Thirdparty.FusedSSIM import fused_ssim
from Visual.utils import apply_color_map


def extract_settings(view: View, w2c: torch.Tensor, position: torch.Tensor, density_falloff: DensityFalloff, clip_box: torch.Tensor | None) -> RendererSettings:
    if not isinstance(view.camera, PerspectiveCamera):
        raise Framework.RendererError('LagrangianCT renderer only supports perspective cameras')
    if view.camera.distortion is not None:
        Logger.log_warning('found distortion parameters that will be ignored by the renderer')
    return RendererSettings(
        w2c,
        position,
        density_falloff,
        view.camera.width,
        view.camera.height,
        view.camera.focal_x,
        view.camera.focal_y,
        view.camera.center_x,
        view.camera.center_y,
        view.camera.near_plane,
        view.camera.far_plane,
        clip_box if clip_box is not None else torch.empty(0),
    )


@Framework.Configurable.configure(
    SCALE_MODIFIER=1.0,
    APPLY_PHOTOMETRIC_CALIBRATION=True,  # if False, inference outputs the ideal line integrals
)
class LagrangianCTRenderer(BaseRenderer):
    """Wrapper around the optical depth renderer."""

    def __init__(self, model: 'BaseModel') -> None:
        super().__init__(model, [LagrangianCTModel])
        if not Framework.config.GLOBAL.GPU_INDICES:
            raise Framework.RendererError('LagrangianCT renderer not implemented in CPU mode')
        if len(Framework.config.GLOBAL.GPU_INDICES) > 1:
            Logger.log_warning(f'LagrangianCT renderer not implemented in multi-GPU mode: using GPU {Framework.config.GLOBAL.GPU_INDICES[0]}')

    def render_image(self, view: View, to_chw: bool = False, benchmark: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        if benchmark:
            return self.render_image_benchmark(view, to_chw=True)
        elif self.model.training:
            raise Framework.RendererError('please directly call render_image_training() instead of render_image() during training')
        else:
            return self.render_image_inference(view, to_chw)

    def render_image_training(self, view: View, update_densification_info: bool) -> torch.Tensor:
        """Renders the optical depth for a given view."""
        w2c, position = (view.w2c, view.position) if self.model.calibration.geometric is None else self.model.calibration.geometric.get_detector_pose(view)
        optical_depth = diff_render(
            means=self.model.primitives.means,
            scales=self.model.primitives.raw_scales,
            rotations=self.model.primitives.raw_rotations,
            densities=self.model.primitives.raw_densities,
            densification_info=self.model.primitives.densification_info if update_densification_info else torch.empty(0),
            renderer_settings=extract_settings(view, w2c, position, self.model.primitives.density_falloff, self.model.primitives.clip_box),
        )
        optical_depth = self.model.calibration(optical_depth, view)
        return optical_depth

    @torch.no_grad()
    def render_image_inference(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders the optical depth for a given view."""
        w2c, position = (view.w2c, view.position) if self.model.calibration.geometric is None else self.model.calibration.geometric.get_detector_pose(view)
        optical_depth = render(
            means=self.model.primitives.means,
            scales=self.model.primitives.raw_scales + math.log(max(self.SCALE_MODIFIER, 1e-6)),
            rotations=self.model.primitives.raw_rotations,
            densities=self.model.primitives.raw_densities,
            renderer_settings=extract_settings(view, w2c, position, self.model.primitives.density_falloff, self.model.primitives.clip_box),
        )
        if self.APPLY_PHOTOMETRIC_CALIBRATION:
            optical_depth = self.model.calibration(optical_depth, view)
        optical_depth_colorized = apply_color_map('VIRIDIS', optical_depth)
        return {
            'optical_depth': optical_depth if to_chw else optical_depth.permute(1, 2, 0),
            'rgb': optical_depth_colorized if to_chw else optical_depth_colorized.permute(1, 2, 0),  # the gui expects one output named rgb
        }

    @torch.inference_mode()
    def render_image_benchmark(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders the optical depth for a given view."""
        w2c, position = (view.w2c, view.position) if self.model.calibration.geometric is None else self.model.calibration.geometric.get_detector_pose(view)
        optical_depth = render(
            means=self.model.primitives.means,
            scales=self.model.primitives.raw_scales,
            rotations=self.model.primitives.raw_rotations,
            densities=self.model.primitives.raw_densities,
            renderer_settings=extract_settings(view, w2c, position, self.model.primitives.density_falloff, self.model.primitives.clip_box),
        )
        if self.APPLY_PHOTOMETRIC_CALIBRATION:
            optical_depth = self.model.calibration(optical_depth, view)
        return {'optical_depth': optical_depth if to_chw else optical_depth.permute(1, 2, 0)}

    def postprocess_outputs(self, outputs: dict[str, torch.Tensor], *_) -> dict[str, torch.Tensor]:
        """Postprocesses the model outputs, returning tensors of shape 3xHxW."""
        optical_depth = outputs['optical_depth'].clamp(0.0, 1.0)
        transmittance = torch.exp(-optical_depth)
        absorption = 1.0 - transmittance
        return {
            'optical_depth': optical_depth.expand(3, -1, -1),
            'transmittance': transmittance.expand(3, -1, -1),
            'absorption': absorption.expand(3, -1, -1),
            'optical_depth_colorized': apply_color_map('VIRIDIS', optical_depth, interpolate=True),
            'transmittance_colorized': apply_color_map('VIRIDIS', transmittance, interpolate=True),
            'absorption_colorized': apply_color_map('VIRIDIS', absorption, interpolate=True),
        }

    def postprocess_reference_data(self, view: View, *_) -> dict[str, torch.Tensor]:
        """Postprocesses the reference data relevant for this method, returning tensors of shape 3xHxW."""
        if (optical_depth_gt := view.alpha) is None:
            optical_depth_gt = torch.zeros(1, view.camera.height, view.camera.width)
        transmittance_gt = torch.exp(-optical_depth_gt)
        absorption_gt = 1.0 - transmittance_gt
        return {
            'optical_depth_gt': optical_depth_gt.expand(3, -1, -1),
            'transmittance_gt': transmittance_gt.expand(3, -1, -1),
            'absorption_gt': absorption_gt.expand(3, -1, -1),
            'optical_depth_gt_colorized': apply_color_map('VIRIDIS', optical_depth_gt, interpolate=True),
            'transmittance_gt_colorized': apply_color_map('VIRIDIS', transmittance_gt, interpolate=True),
            'absorption_gt_colorized': apply_color_map('VIRIDIS', absorption_gt, interpolate=True),
        }

    @torch.no_grad()
    def compute_image_metrics(self, results: list[torch.Tensor], targets: list[torch.Tensor], masks: list[torch.Tensor | None], dataset: 'BaseDataset', output_path: Path) -> None:
        """Calculate PSNR and SSIM on the projections (inside the dataset's masks) and, for R2-Gaussian data, on the volume."""
        Logger.log_info('calculating quality metrics')
        metrics = {
            'PSNR': {'values': [], 'num_decimals': 2},
            'SSIM': {'values': [], 'num_decimals': 3},
        }
        for result, target, mask in Logger.log_progress(zip(results, targets, masks), total=len(results), desc='calculate metrics', leave=False):
            if mask is None:
                mask = torch.ones_like(target)
            metrics['PSNR']['values'].append(10.0 * torch.log10(mask.sum() / ((result - target).square() * mask).sum()).item())
            ssim_map = torchmetrics.functional.image.structural_similarity_index_measure(result[None], target[None], data_range=1.0, return_full_image=True)[1]
            metrics['SSIM']['values'].append(((ssim_map[0] * mask).sum() / mask.sum()).item())
        for metric_data in metrics.values():
            metric_data['final'] = mean(metric_data['values'])
        volume_rows = []
        if Framework.config.GLOBAL.DATASET_TYPE == 'R2Gaussian':
            # as in R2-Gaussian: density sampled at the voxel centers of the cubic ground truth, whose CT point (x, y, z) is the world point (x, -z, y)
            meta_data = json.loads((dataset.dataset_path / 'meta_data.json').read_text())
            n_voxels = meta_data['scanner']['nVoxel'][0]
            volume = diff_voxelize(
                self.model.primitives.means, self.model.primitives.raw_scales, self.model.primitives.raw_rotations, self.model.primitives.raw_densities,
                VoxelizationSettings(tuple(dataset.bounding_box.min.tolist()), dataset.bounding_box.size[0].item() / n_voxels, n_voxels, self.model.primitives.density_falloff),
            ).flip(1).permute(0, 2, 1)
            volume_gt = torch.from_numpy(np.load(dataset.dataset_path / meta_data['vol'])).to(volume)
            metrics['PSNR']['final'] = 10.0 * torch.log10(1.0 / (volume - volume_gt).square().mean()).item()
            # SSIM averaged over the non-empty slices along each axis
            ssims = []
            for axis in range(3):
                slices, slices_gt = volume.movedim(axis, 0)[:, None], volume_gt.movedim(axis, 0)[:, None]
                non_empty = slices_gt.flatten(1).amax(dim=1) > 0
                ssims.append(fused_ssim(slices[non_empty], slices_gt[non_empty], train=False).item())
            metrics['SSIM']['final'] = mean(ssims)
            volume_rows = ['', 'Volume'] + [f'{metric_name}\t{metric_data["final"]:.{metric_data["num_decimals"]}f}' for metric_name, metric_data in metrics.items()]
        Logger.log_info('\n'.join(['results:'] + [f'{metric_name}\t{metric_data["final"]:.{metric_data["num_decimals"]}f}' for metric_name, metric_data in metrics.items()]))
        with open(output_path / 'metrics_8bit.txt', 'w') as f:  # file called metrics_8bit.txt for compatibility with framework
            # write summary (the last row holds the final metrics, as parsed by the framework)
            f.write(
                '\n'.join(
                    [f'{self.model.model_name}', 'Metric\tMean\tMedian'] +
                    [f'{metric_name}\t{mean(metric_data["values"]):.{metric_data["num_decimals"]}f}\t{median(metric_data["values"]):.{metric_data["num_decimals"]}f}'
                        for metric_name, metric_data in metrics.items()] +
                    volume_rows +
                    ['', '\t'.join(['Image'] + list(metrics.keys()))] +
                    [f'{i}\t' + '\t'.join([f'{metric_data["values"][i]:.{metric_data["num_decimals"]}f}' for metric_data in metrics.values()]) for i in range(len(results))] +
                    [' '.join([f'{metric_name}:{metric_data["final"]}' for metric_name, metric_data in metrics.items()]) + '\n']
                )
            )

    @torch.no_grad()
    def render_subset(
        self,
        output_directory: Path,
        dataset: 'BaseDataset',
        calculate_metrics: bool = False,
        visualize_errors: bool = False,
        verbose: bool = True,
        image_extension: str = 'png',
        save_gt: bool = False,
        closest_train: bool = False,
    ) -> None:
        """Render a data subset and save the results to disk (the base implementation expects rgb outputs)."""
        if not verbose:
            Logger.set_mode(Logger.MODE_SILENT)
        self.model.eval()
        if len(dataset) > 0:
            Logger.log_info(f'rendering {dataset.mode} set projections')
            results = []
            targets = []
            masks = []
            # loop over subset
            for index, view in Logger.log_progress(enumerate(dataset), total=len(dataset), desc="image", leave=False):
                # render image
                outputs = self.render_image(view, to_chw=True, benchmark=False)
                optical_depth = outputs['optical_depth']
                outputs = self.postprocess_outputs(outputs)
                # append ground truth data
                if save_gt:
                    outputs.update(self.postprocess_reference_data(view))
                elif calculate_metrics and (optical_depth_gt := view.alpha) is not None:
                    # append only ground truth optical depths for metric calculation
                    outputs['optical_depth_gt'] = optical_depth_gt.expand(3, -1, -1)
                if calculate_metrics and 'optical_depth_gt' in outputs:
                    # metrics use the unclamped optical depths, the saved images are clamped to [0, 1]
                    results.append(optical_depth)
                    targets.append(outputs['optical_depth_gt'][:1])
                    masks.append(view.segmentation)
                if index == 0:
                    # create output directories
                    output_directory_main = output_directory / f'{dataset.mode}_{self.model.num_iterations_trained}'
                    output_directories = {key: output_directory_main / key for key in outputs.keys()}
                    for output_directory in output_directories.values():
                        output_directory.mkdir(parents=True, exist_ok=True)
                # save images
                for key, output_directory in output_directories.items():
                    if outputs[key] is not None:
                        save_image(output_directory / f'{index:05d}.{image_extension}', outputs[key])
            # calculate PSNR and SSIM
            if calculate_metrics and 'optical_depth_gt' in output_directories:
                self.compute_image_metrics(results, targets, masks, dataset, output_directory_main)
        Logger.set_mode(Framework.config.GLOBAL.LOG_LEVEL)
