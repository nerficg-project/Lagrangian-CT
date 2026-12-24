"""LagrangianCT/Loss.py"""

from functools import partial

import torch
import torchmetrics

from Framework import ConfigParameterList
from Datasets.utils import AxisAlignedBox
from Optim.Losses.Base import BaseLoss
from Optim.Losses.DSSIM import fused_dssim
from Methods.LagrangianCT.Model import LagrangianCTModel, ToneMapper


class LagrangianCTLoss(BaseLoss):
    def __init__(self, loss_config: ConfigParameterList, model: LagrangianCTModel, bounding_box: AxisAlignedBox) -> None:
        super().__init__()
        self.add_loss_metric('L1_Optical_Depth', torch.nn.functional.l1_loss, loss_config.LAMBDA_L1)
        self.add_loss_metric('DSSIM_Optical_Depth', fused_dssim, loss_config.LAMBDA_DSSIM)
        tv_voxel_size = bounding_box.size.max().item() / loss_config.TV_REGULARIZATION_RESOLUTION
        self.add_loss_metric('TV_REGULARIZATION', partial(
            model.primitives.tv_regularization_loss,
            lower_min=bounding_box.min.tolist(),
            lower_range=(bounding_box.size - loss_config.TV_REGULARIZATION_PATCH_SIZE * tv_voxel_size).clamp_min(0.0).tolist(),
            n_voxels=loss_config.TV_REGULARIZATION_PATCH_SIZE,
            voxel_size=tv_voxel_size,
        ), loss_config.LAMBDA_TV_REGULARIZATION)
        if isinstance(model.calibration.photometric, ToneMapper):
            self.add_loss_metric('TONE_MAPPER_REGULARIZATION', model.calibration.photometric.get_regularization_loss, 1.0)
        else:
            self.add_loss_metric('TONE_MAPPER_REGULARIZATION', lambda: 0.0, 0.0)
        self.add_quality_metric('PSNR_Optical_Depth', torchmetrics.functional.image.peak_signal_noise_ratio)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return super().forward({
            'L1_Optical_Depth': {'input': input, 'target': target},
            'DSSIM_Optical_Depth': {'input': input, 'target': target},
            'TV_REGULARIZATION': {},
            'TONE_MAPPER_REGULARIZATION': {},
            'PSNR_Optical_Depth': {'preds': input, 'target': target, 'data_range': 1.0},
        })
