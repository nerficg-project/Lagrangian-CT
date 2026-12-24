"""LagrangianCT/Trainer.py"""

import torch

import Framework
from Datasets.Base import BaseDataset
from Logging import Logger
from Methods.Base.GuiTrainer import GuiTrainer
from Methods.Base.utils import pre_training_callback, training_callback, post_training_callback
from Methods.LagrangianCT.utils import enable_expandable_segments, sample_point_cloud
from Methods.LagrangianCT.Loss import LagrangianCTLoss
from Optim.Samplers.DatasetSamplers import DatasetSampler
from Visual.utils import apply_color_map


@Framework.Configurable.configure(
    NUM_ITERATIONS=30_000,
    DENSIFICATION_START_ITERATION=600,  # while official code states 500, densification actually starts at 600 there
    DENSIFICATION_END_ITERATION=14_900,  # while official code states 15000, densification actually stops at 14900 there
    DENSIFICATION_INTERVAL=100,
    DENSIFICATION_GRAD_THRESHOLD=0.00005,
    DENSIFICATION_PERCENT_DENSE=0.0364,  # primitives up to this fraction of the camera extent are cloned instead of split
    DENSIFICATION_MAX_PRIMITIVES=0,  # if > 0, densification stops adding primitives at this count, preferring those with the highest gradients
    DENSIFICATION_MIN_OPACITY=0.001,  # primitives below this opacity are pruned
    DENSIFICATION_PRESERVE_MASS_ON_CLONE=False,  # if True, the original's density is halved as well when cloning; otherwise cloning adds mass like in 3DGS
    DENSIFICATION_OFFSET_CLONES=False,  # if True, duplicates are sampled within the original as in Gaussian Opacity Fields
    MORTON_ORDERING_INTERVAL=5_000,  # lowering to 2500 or 1000 may improve performance when number of primitives is high
    MORTON_ORDERING_END_ITERATION=15_000,
    USE_3D_FILTER=True,  # lower-bounds the primitive radii by the size of a pixel at the closest distance to the training cameras
    INITIALIZATION=Framework.ConfigParameterList(
        IGNORE_DATASET=True,  # if True, the point cloud from the dataset will be ignored
        N_POINTS=50_000,  # number of initial points, drawn from a scrambled Sobol sequence within the scene bounding box until this many survive carving
        ENABLE_CARVING=True,  # removes points that are never in-frustum in any training view
        CARVING_IN_ALL_FRUSTUMS=False,  # removes points not in-frustum in all views
        CARVING_ENFORCE_ALPHA=True,  # removes points that project to a background pixel in any view where the point is in-frustum, i.e., outside the visual hull
    ),
    LOSS=Framework.ConfigParameterList(
        LAMBDA_L1=0.8,  # weight for the per-pixel L1 loss on the optical depth
        LAMBDA_DSSIM=0.2,  # weight for the DSSIM loss on the optical depth
        DISABLE_DSSIM_AFTER_DENSIFICATION=True,  # sets LAMBDA_DSSIM to zero once densification has ended
        LAMBDA_TV_REGULARIZATION=0.02,  # weight for the 3D total variation of the density field on a random patch
        TV_REGULARIZATION_PATCH_SIZE=32,  # edge length of the cubic patch in voxels
        TV_REGULARIZATION_RESOLUTION=256,  # number of voxels along the largest side of the scene's bounding box
    ),
    OPTIMIZER=Framework.ConfigParameterList(
        LEARNING_RATE_MAX_STEPS=30_000,  # all learning rates decay exponentially from their initial to their final value over this many iterations
        LEARNING_RATE_MEANS_INIT=0.0002,
        LEARNING_RATE_MEANS_FINAL=0.00002,
        LEARNING_RATE_DENSITIES_INIT=0.05,
        LEARNING_RATE_DENSITIES_FINAL=0.005,
        LEARNING_RATE_SCALES_INIT=0.005,
        LEARNING_RATE_SCALES_FINAL=0.0005,
        LEARNING_RATE_ROTATIONS_INIT=0.001,
        LEARNING_RATE_ROTATIONS_FINAL=0.0001,
    ),
    WANDB=Framework.ConfigParameterList(
        LOG_PHOTOMETRIC_CALIBRATION=False,
    ),
)
class LagrangianCTTrainer(GuiTrainer):
    """Defines the trainer for the LagrangianCT method."""

    def __init__(self, **kwargs) -> None:
        self.requires_empty_cache = True
        if not Framework.config.TRAINING.GUI.ACTIVATE:
            if enable_expandable_segments():
                self.requires_empty_cache = False
                Logger.log_info('using "expandable_segments:True" with the torch cuda memory allocator')
        super().__init__(**kwargs)
        self.train_sampler = None
        self.test_sampler = None
        self.loss = None

    @pre_training_callback(priority=50)
    @torch.no_grad()
    def create_sampler(self, _, dataset: 'BaseDataset') -> None:
        """Creates the samplers."""
        self.train_sampler = DatasetSampler(dataset=dataset.train(), random=True)
        if self.RUN_VALIDATION:
            self.test_sampler = DatasetSampler(dataset=dataset.test(), random=True)

    @pre_training_callback(priority=40)
    @torch.no_grad()
    def setup_model(self, _, dataset: 'BaseDataset') -> None:
        """Sets up the model."""
        dataset.train()
        camera_centers = torch.stack([view.position for view in dataset])
        radius = (1.1 * torch.max(torch.linalg.norm(camera_centers - torch.mean(camera_centers, dim=0), dim=1))).item()
        Logger.log_info(f'training cameras extent: {radius:.2f}')

        if dataset.point_cloud is not None and not self.INITIALIZATION.IGNORE_DATASET:
            point_cloud = dataset.point_cloud
        else:
            point_cloud = sample_point_cloud(dataset, self.INITIALIZATION)
        self.model.primitives.initialize_from_point_cloud(point_cloud)
        if self.model.CLIP_TO_BOUNDING_BOX:
            self.model.primitives.clip_box = dataset.bounding_box.data.cuda()
        self.model.primitives.training_setup(self, radius)
        self.model.primitives.reset_densification_info()
        self.model.calibration.initialize(dataset, self.NUM_ITERATIONS)
        if self.USE_3D_FILTER:
            self.model.primitives.setup_3d_filter(dataset)
        self.loss = LagrangianCTLoss(loss_config=self.LOSS, model=self.model, bounding_box=dataset.bounding_box)

    @training_callback(priority=100, start_iteration='DENSIFICATION_START_ITERATION', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='DENSIFICATION_INTERVAL')
    @torch.no_grad()
    def densify(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Apply densification."""
        self.model.primitives.adaptive_density_control(
            grad_threshold=self.DENSIFICATION_GRAD_THRESHOLD,
            min_opacity=self.DENSIFICATION_MIN_OPACITY,
            prune_large_primitives=iteration > self.DENSIFICATION_START_ITERATION,
            max_primitives=self.DENSIFICATION_MAX_PRIMITIVES,
            bounding_box=dataset.bounding_box,
        )
        if iteration < self.DENSIFICATION_END_ITERATION:
            self.model.primitives.reset_densification_info()
        if self.requires_empty_cache:
            torch.cuda.empty_cache()

    @training_callback(priority=99, end_iteration='MORTON_ORDERING_END_ITERATION', iteration_stride='MORTON_ORDERING_INTERVAL')
    @torch.no_grad()
    def morton_ordering(self, *_) -> None:
        """Apply morton ordering to all primitive parameters and their optimizer states."""
        self.model.primitives.apply_morton_ordering()

    @training_callback(priority=80)
    def training_iteration(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Performs a training step."""
        # init modes
        self.model.train()
        dataset.train()
        self.loss.train()
        # update learning rate
        self.model.primitives.update_learning_rate(iteration + 1)
        # get random view
        view = self.train_sampler.get(dataset=dataset)['view']
        # render
        optical_depth = self.renderer.render_image_training(view=view, update_densification_info=iteration < self.DENSIFICATION_END_ITERATION)
        # calculate loss, excluding invalid pixels if the dataset provides a mask
        target = view.alpha
        if (mask := view.segmentation) is not None:
            optical_depth, target = optical_depth * mask, target * mask
        loss = self.loss(optical_depth, target)
        # backward
        loss.backward()
        # optimizer step
        self.model.primitives.optimizer.step()
        self.model.primitives.optimizer.zero_grad()
        self.model.primitives.post_optimizer_step()
        self.model.calibration.step()

    @training_callback(priority=70, active='RUN_VALIDATION')
    @torch.no_grad()
    def validation_iteration(self, _, dataset: 'BaseDataset') -> None:
        """Processes a validation sample every iteration."""
        # init modes
        self.model.eval()
        self.loss.eval()
        dataset.test()
        # get random view
        view = self.test_sampler.get(dataset=dataset)['view']
        # render
        optical_depth = self.renderer.render_image_training(view=view, update_densification_info=False)
        # calculate loss
        target = view.alpha
        if (mask := view.segmentation) is not None:
            optical_depth, target = optical_depth * mask, target * mask
        self.loss(optical_depth, target)

    @training_callback(active='LOSS.DISABLE_DSSIM_AFTER_DENSIFICATION', priority=60, start_iteration='DENSIFICATION_END_ITERATION', end_iteration='DENSIFICATION_END_ITERATION')
    @torch.no_grad()
    def disable_dssim_loss(self, *_) -> None:
        """Disables the DSSIM loss after densification."""
        self.loss.update_loss_weight('DSSIM_Optical_Depth', 0.0)

    @training_callback(active='WANDB.ACTIVATE', priority=10, iteration_stride='WANDB.INTERVAL')
    @torch.no_grad()
    def log_wandb(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Adds primitive count and detector model info to default Weights & Biases logging."""
        Framework.wandb.log({
            '#primitives': self.model.primitives.means.shape[0]
        }, step=iteration)
        # default logging
        super().log_wandb(iteration, dataset)
        # log photometric calibration info
        if self.model.calibration.photometric is not None and self.WANDB.LOG_PHOTOMETRIC_CALIBRATION:
            detector_offsets = self.model.calibration.photometric.get_detector_offsets(0, dataset.default_camera.height, dataset.default_camera.width)
            detector_offsets_colorized = apply_color_map('VIRIDIS', detector_offsets, interpolate=True)
            Framework.wandb.log({'Detector Offsets': Framework.wandb.Image(detector_offsets_colorized)}, step=iteration)
            xs = torch.linspace(0.0, 2.0, 101)
            ys = self.model.calibration.photometric.apply_response(xs[None, None], 0).flatten().cpu().numpy()
            Framework.wandb.log({'Response': Framework.wandb.plot.line_series(xs=xs.cpu().numpy(), ys=[ys], keys=['response'], title='Response', xname='optical depth')}, step=iteration)

    @post_training_callback(priority=1000)
    @torch.no_grad()
    def finalize(self, _, dataset: 'BaseDataset') -> None:
        """Clean up after training."""
        n_primitives = self.model.primitives.training_cleanup()
        Logger.log_info(f'final number of primitives: {n_primitives:,}')
        with open(str(self.output_directory / 'n_primitives.txt'), 'w') as n_primitives_file:
            n_primitives_file.write(
                f'Final number of primitives: {n_primitives:,}\n\n'
                f'N_primitives:{n_primitives}'
            )
        self.model.calibration.interpolate_testset_offsets(dataset)
        self.model.calibration.create_report(self.output_directory, dataset.default_camera.height, dataset.default_camera.width)
