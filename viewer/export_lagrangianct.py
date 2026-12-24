#!/usr/bin/env python3
"""
Export a trained LagrangianCT run to a compact .lct binary for the web viewer in
this directory. Besides the primitives, the file carries everything the
reference renderer needs to reproduce the run's projections: the scanner
geometry (the test projections with their native intrinsics, the near/far
planes, the scene's bounding box, the clip box) and the learned calibration
(MODEL.CALIBRATION), i.e., the per-detector pose corrections and the
photometric detector model (CT-PPISP or the NeAT tone mapper).

The model and the dataset are loaded through the NeRFICG Framework, so run it
from the NeRFICG root (the relative DATASET.PATH in training_config.yaml must
resolve):

    python src/Methods/LagrangianCT/viewer/export_lagrangianct.py output/LagrangianCT/<run> [--out FILE]

The default output file is <run>/scene.lct.

Calibration semantics (must match Model.py and the CUDA backend's
calibration/src/calibration.cu):
  - geometric: the pose correction [R | t] of a detector right-multiplies the
    view's c2w (camera space, COLMAP convention), with R the rotation of the
    normalized quaternion (1, omega / 2)
  - CT-PPISP: -log(sum_k w_k exp(-c_k x)) + projection offset + flat field
    a0 u + a1 v + a2 u^2 + a3 uv + a4 v^2, with (u, v) the centered detector
    coordinates in [-0.5, 0.5] along the longer side; the weights w are the
    softmax of the raw weights and c = a / sum_k(w_k a_k) with a = exp(raw
    attenuations)
  - NeAT tone mapper: response(x + exposure + sensor bias), the response being
    piecewise linear over 25 samples on [0, response range] (clamped), the
    sensor bias a per-pixel image at the training resolution, resampled with
    align_corners semantics at other resolutions
  - views without a detector (free views) use the last detector's pose
    correction and response, the median projection offset (exposure), and
    no flat field (CT-PPISP)

Binary layout (little-endian). P = texWidth * texHeight padded texel count.
  "LCT" + 5 zero bytes  8 bytes   magic
  version            u32       1
  numPrimitives      u32
  texWidth           u32       2048
  texHeight          u32       ceil(numPrimitives / texWidth)
  densityFalloff     u32       0 constant | 1 gaussian | 2 epanechnikov
  photometric        u32       0 none | 1 neat | 2 ct_ppisp
  geometric          u32       1 if pose corrections are present
  nDetectors         u32       number of detectors of the training projections
  clipBox            u32       1 if the density is clipped to a box (MODEL.CLIP_TO_BOUNDING_BOX)
  near, far          f32x2     near/far planes of the dataset cameras
  bboxMin, bboxMax   f32x6     the scene's bounding box
  meanScale          f32x3     mean = meanOffset + code16 * meanScale (per axis)
  meanOffset         f32x3
  densityScale       f32       log density = densityOffset + code16 * densityScale
  densityOffset      f32
  scaleScale         f32       log scale = scaleOffset + code10 * scaleScale
  scaleOffset        f32
  CLIP BOX BLOCK, only with clipBox = 1:
    clipMin, clipMax f32x6     the box the density is clipped to
  nTestCameras       u32
  testCameras        nTestCameras x (f32x19 + i32): c2w rows (3x4 row-major, COLMAP
                     convention: columns = right/down/forward), fx, fy, cx, cy, width,
                     height, the photometric offset of the projection (CT-PPISP:
                     projection offset, NeAT: exposure; 0 without), detector index
  novelOffset        f32       photometric offset of free views (0 without)
  GEOMETRIC BLOCK, only with geometric = 1:
    corrections      f32x12 x nDetectors   [R | t] rows (3x4 row-major)
  CT-PPISP BLOCK, only with photometric = 2:
    detectors        f32x13 x nDetectors   weights w (4), attenuations c (4),
                                           flat field coefficients a0..a4
  NEAT BLOCK, only with photometric = 1:
    responseRange    f32
    response         f32x25
    biasWidth        u32
    biasHeight       u32
    sensorBias       f32 x biasWidth x biasHeight   row-major, top row first
  primitives         u32x4 x P   one RGBA32UI texel per primitive:
                                 word0 mean x code16 | mean y code16 << 16
                                 word1 mean z code16 | log density code16 << 16, the density
                                       before the anti-aliasing filter
                                 word2 log scale codes x | y << 10 | z << 20 (10 bit each; semi-axes
                                       for constant density, standard deviations otherwise)
                                 word3 unit quaternion (x, y, z, w), smallest three: the other three
                                       components as 10-bit codes on [-1/sqrt(2), 1/sqrt(2)]
                                       (bits 0-29, in x, y, z, w order) and the index of the largest
                                       one (bits 30-31), which is reconstructed as positive

Precision (inherent to the format): the means, log densities, and log scales are
range-coded over the extent of their values in the file (16 bits per mean axis,
16 bits for the log density, 10 bits per log scale with one shared range), and the
quaternion components have a step of about 0.0014. Measured on paper runs of all
three falloffs and both datasets, this changes the paper metrics by at most
0.002 dB PSNR.
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC = b'LCT\0\0\0\0\0'
FORMAT_VERSION = 1
TEX_WIDTH = 2048
PHOTOMETRIC_CODES = {None: 0, 'neat': 1, 'ct_ppisp': 2}


def range_code(x: np.ndarray, bits: int, axis: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Range-codes x to `bits` bits over its extent (along `axis`): x = offset + code * scale."""
    offset = x.min(axis=axis)
    scale = np.maximum(x.max(axis=axis) - offset, 1e-6) / (2 ** bits - 1)
    return np.round((x - offset) / scale).clip(0, 2 ** bits - 1).astype(np.uint32), scale, offset


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description='Exports a trained LagrangianCT run to a .lct file for the web viewer.')
    parser.add_argument('run', type=Path, help='training output directory (with checkpoints/final.pt and training_config.yaml)')
    parser.add_argument('--out', type=Path, default=None, help='output file (default: <run>/scene.lct)')
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import Framework
    Framework.setup(config_path=str(args.run / 'training_config.yaml'), require_custom_config=True)
    from Cameras.utils import quaternion_to_rotation_matrix
    from Implementations import Methods as MI, Datasets as DI
    model = MI.get_model(method=Framework.config.GLOBAL.METHOD_TYPE, checkpoint=str(args.run / 'checkpoints' / 'final.pt')).eval()
    dataset = DI.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    primitives = model.primitives
    geometric, photometric = model.calibration.geometric, model.calibration.photometric
    photometric_type = model.CALIBRATION.PHOTOMETRIC

    # primitives
    n = primitives.means.shape[0]
    tex_height = max(1, math.ceil(n / TEX_WIDTH))
    means = primitives.means.double().cpu().numpy()
    log_densities = primitives.raw_densities[:, 0].double().cpu().numpy()
    log_scales = primitives.raw_scales.double().cpu().numpy()
    mean_codes, mean_scale, mean_offset = range_code(means, 16, axis=0)
    density_codes, density_scale, density_offset = range_code(log_densities, 16)
    scale_codes, scale_scale, scale_offset = range_code(log_scales, 10)
    quaternions = primitives.rotations[:, [1, 2, 3, 0]].double().cpu().numpy()
    largest = np.abs(quaternions).argmax(axis=1)
    quaternions *= np.sign(quaternions[np.arange(n), largest])[:, None]
    others = quaternions[np.arange(4)[None] != largest[:, None]].reshape(n, 3)
    # smallest three: the components besides the largest lie in [-1/sqrt(2), 1/sqrt(2)]
    quaternion_codes = np.round((others * math.sqrt(2.0) * 0.5 + 0.5) * 1023.0).clip(0, 1023).astype(np.uint32)
    texels = np.zeros((TEX_WIDTH * tex_height, 4), dtype='<u4')
    texels[:n, 0] = mean_codes[:, 0] | mean_codes[:, 1] << 16
    texels[:n, 1] = mean_codes[:, 2] | density_codes << 16
    texels[:n, 2] = scale_codes[:, 0] | scale_codes[:, 1] << 10 | scale_codes[:, 2] << 20
    texels[:n, 3] = quaternion_codes[:, 0] | quaternion_codes[:, 1] << 10 | quaternion_codes[:, 2] << 20 | largest.astype(np.uint32) << 30

    # test cameras with the photometric offset of their projection
    match photometric_type:
        case 'ct_ppisp':
            offsets, novel_offset = photometric.projection_offsets.cpu().numpy(), photometric.novel_view_offset.item()
        case 'neat':
            offsets, novel_offset = photometric.exposure_params.cpu().numpy(), photometric.novel_view_exposure.item()
        case _:
            offsets, novel_offset = None, 0.0
    views = list(dataset.test())
    cameras = b''.join(struct.pack(
        '<19fi', *view.c2w_numpy[:3, :4].reshape(-1), view.camera.focal_x, view.camera.focal_y, view.camera.center_x, view.camera.center_y,
        view.camera.width, view.camera.height, offsets[view.global_frame_idx] if offsets is not None else 0.0, view.camera_index,
    ) for view in views)
    n_detectors = max(view.camera_index for view in dataset.train()) + 1

    out = args.out or args.run / 'scene.lct'
    with open(out, 'wb') as f:
        f.write(MAGIC)
        f.write(struct.pack('<I', FORMAT_VERSION))
        f.write(struct.pack('<8I', n, TEX_WIDTH, tex_height, int(primitives.density_falloff), PHOTOMETRIC_CODES[photometric_type], int(geometric is not None), n_detectors, int(primitives.clip_box is not None)))
        f.write(struct.pack('<2f', views[0].camera.near_plane, views[0].camera.far_plane))
        f.write(dataset.bounding_box.data.cpu().numpy().astype('<f4').tobytes())  # min, max
        f.write(np.concatenate([mean_scale, mean_offset, [density_scale, density_offset, scale_scale, scale_offset]]).astype('<f4').tobytes())
        if primitives.clip_box is not None:
            f.write(primitives.clip_box.cpu().numpy().astype('<f4').tobytes())  # min, max
        f.write(struct.pack('<I', len(views)))
        f.write(cameras)
        f.write(struct.pack('<f', novel_offset))
        if geometric is not None:
            # rotation of the normalized quaternion (1, omega / 2), as in GeometricCalibration
            poses = geometric.detector_poses
            R = quaternion_to_rotation_matrix(torch.cat([torch.ones_like(poses[:, :1]), 0.5 * poses[:, :3]], dim=1))
            f.write(torch.cat([R, poses[:, 3:, None]], dim=2).cpu().numpy().astype('<f4').tobytes())
        if photometric_type == 'ct_ppisp':
            weights = photometric.response_weights.softmax(dim=1)
            attenuations = photometric.response_attenuations.exp()
            attenuations = attenuations / (weights * attenuations).sum(dim=1, keepdim=True)
            f.write(torch.cat([weights, attenuations, photometric.detector_offsets], dim=1).cpu().numpy().astype('<f4').tobytes())
        elif photometric_type == 'neat':
            sensor_bias = photometric.sensor_params[0, 0].cpu().numpy()
            f.write(struct.pack('<f', photometric.response_range))
            f.write(photometric.response_params.flatten().cpu().numpy().astype('<f4').tobytes())
            f.write(struct.pack('<2I', sensor_bias.shape[1], sensor_bias.shape[0]))
            f.write(sensor_bias.astype('<f4').tobytes())
        f.write(texels.tobytes())

    print(f'wrote {out}: {n:,} primitives, {len(views)} test cameras ({views[0].camera.width}x{views[0].camera.height}), '
          f'clip box: {primitives.clip_box is not None}, geometric calibration: {geometric is not None}, photometric calibration: {photometric_type}, '
          f'{out.stat().st_size / 2**20:.1f} MiB')


if __name__ == '__main__':
    main()
