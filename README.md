# Lagrangian-CT: Fast Cone-Beam CT with Rasterized Ellipsoidal Particles
![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=PyTorch&logoColor=white)&nbsp;
![CUDA](https://img.shields.io/badge/-CUDA-76B900?logo=NVIDIA&logoColor=white)&nbsp;
![Three.js](https://img.shields.io/badge/-Three.js-049EF4?logo=threedotjs&logoColor=white)&nbsp;
![WebGL](https://img.shields.io/badge/-WebGL-990000?logo=WebGL&logoColor=white)&nbsp;
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

__Cone-beam CT with ellipsoidal particles, not voxels.__  
Lagrangian-CT reconstructs a volume from X-ray projections as a set of ellipsoidal primitives that move and adapt during the optimization, and renders them with exact line integrals in a fast differentiable rasterizer.  
This repository contains the official implementation of Lagrangian-CT, the CT framework introduced in "_EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS_".
EViL itself, which uses a Lagrangian-CT model to keep a 3D error volume in the loop of 3DGS training, is available at [nerficg-project/EViL](https://github.com/nerficg-project/EViL).

> __EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS__  
> [Florian Hahlbohm](https://fhahlbohm.github.io/), [Linus Franke](https://lfranke.github.io/), [Lukas Radl](https://r4dl.github.io/), [Darius Rückert](https://scholar.google.com/citations?user=mAeJ6OkAAAAJ), [Tim Weyrich](https://reality.tf.fau.de/weyrich.html), [Martin Eisemann](https://graphics.tu-bs.de/people/eisemann), [Marcus Magnor](https://graphics.tu-bs.de/people/magnor)  
> _arXiv, 2026_  
> __[Project page](https://fhahlbohm.github.io/evil/)&nbsp;| [Paper](https://fhahlbohm.github.io/evil/assets/hahlbohm2026evil.pdf)&nbsp;| [CT Viewer](https://fhahlbohm.github.io/evil/ct-viewer/)&nbsp;| [BibTeX](https://fhahlbohm.github.io/evil/assets/hahlbohm2026evil.bib)__


## Overview

- __Exact:__ the line integrals of the primitives are evaluated in closed form, with exact bounding, per-tile culling, and clipping to the near and far planes, in a sorting-free tile-based renderer.
- __Calibrated:__ for real scanners, Lagrangian-CT learns a correction of the detector pose and a physically plausible detector model (CT-PPISP) for source drift, flat field, and beam hardening.
- __Flexible:__ the primitives have a constant, Epanechnikov, or truncated Gaussian density falloff.

Lagrangian-CT improves on the state of the art on the synthetic sparse-view scans of R²-Gaussian in about two minutes per volume.
On the real scans of NeAT, it outperforms NeAT by more than 1 dB with sparse views at a quarter of its training time and matches it with limited angles.
If you are interested in the details, we recommend you read our paper.


## Installation

Requirements: an NVIDIA GPU, Linux (preferred) or Windows, a recent CUDA SDK ([CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive) recommended) with a compatible C++ compiler, and [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install).

1. Set up the [NeRFICG framework](https://github.com/nerficg-project/nerficg) and its Conda environment as described in its README.
2. Clone this repository into `src/Methods/LagrangianCT`:
   ```shell
   git clone https://github.com/nerficg-project/Lagrangian-CT.git src/Methods/LagrangianCT
   ```
3. Install the method's dependencies and CUDA extension:
   ```shell
   python ./scripts/install.py -m LagrangianCT
   ```

__Tips for Windows:__ CUDA 12.8 requires a specific compiler version; we used 19.44.35228 (VS 2022). If you still get `fatal error C1189: #error:  -- unsupported Microsoft Visual Studio version!` after installing it, set up its environment in PowerShell before installing the method:

```powershell
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && set' | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }

$env:DISTUTILS_USE_SDK = "1"
```


## Data

Both datasets are used exactly as released, and NeRFICG already provides their loaders (`src/Datasets/R2Gaussian.py`, `src/Datasets/NeAT.py`):

- __Synthetic scans:__ the cone-beam dataset of [R²-Gaussian](https://github.com/Ruyi-Zha/r2_gaussian) (15 volumes, 25 or 50 projections), expected in `dataset/ct/r2gaussian/synthetic_dataset/cone_ntrain_<25|50>_angle_360/<case>`.
- __Real scans:__ the six scans of [NeAT](https://github.com/darglein/NeAT) in its format, expected in `dataset/ct/neat/<scan>`. The sparse-view and limited-angle splits of NeAT are selected with `DATASET.SPLIT` (`uniform_25`, `limited_80`).


## Usage

The method works with all NeRFICG scripts (`train.py`, `sequential_train.py`, `benchmark.py`, `inference.py`, `gui.py`, ...).
For example, to train on one synthetic scan of R²-Gaussian:
```shell
python scripts/train.py -c src/Methods/LagrangianCT/lagrangianct_r2gaussian.yaml
```

| Config                       | Data                     | Description                                                                             |
|------------------------------|--------------------------|-----------------------------------------------------------------------------------------|
| `lagrangianct_r2gaussian`    | R²-Gaussian (synthetic)  | density clipped to the scene's bounding box, no calibration                             |
| `lagrangianct_neat`          | NeAT (real)              | pose correction (`MODEL.CALIBRATION.GEOMETRIC`) and CT-PPISP (`MODEL.CALIBRATION.PHOTOMETRIC`) |

Both use the truncated Gaussian falloff; set `MODEL.DENSITY_FALLOFF` to `constant` or `epanechnikov` for the other two.

__Paper configs:__ `paper_configs/<experiment>/<scene>.yaml` contains the config of every run in the paper.
Train all scenes of an experiment with `python scripts/sequential_train.py -d src/Methods/LagrangianCT/paper_configs/<experiment>`.

| Experiment                       | Paper                                                                           |
|----------------------------------|---------------------------------------------------------------------------------|
| `r2gaussian/<falloff>`           | Table 1: synthetic scans, 25 and 50 views (`gaussian` = Lagrangian-CT)          |
| `neat/<calibration>_<split>`     | Table 2: real scans, nominal geometry, + pose correction, + CT-PPISP (`full`)   |

The test metrics written after training and by `inference.py -m` (`metrics_8bit.txt`) are the ones of the paper.
On the synthetic scans, these are the 3D PSNR and SSIM of the volume against `vol_gt.npy`, sampled on its voxel grid and computed as in R²-Gaussian; the PSNR and SSIM of the test projections are listed above them.
On the real scans, these are PSNR and SSIM of the held-out projections inside NeAT's masks.

__Ablations of the supplemental material:__
- Total variation and initialization on the synthetic scans: train the configs of `r2gaussian/<falloff>` with one change, e.g., `python scripts/train.py -c <config> TRAINING.LOSS.LAMBDA_TV_REGULARIZATION=0.0`.
  The rows use `TRAINING.LOSS.LAMBDA_TV_REGULARIZATION` 0.0 (no TV) or 0.05, and `DATASET.LOAD_POINT_CLOUD=True TRAINING.INITIALIZATION.IGNORE_DATASET=False` for the FDK initialization shipped with the R²-Gaussian data.
  The random-points row replaces the initialization by uniformly random points in the bounding box, carved only by the camera frustums (`TRAINING.INITIALIZATION.CARVING_ENFORCE_ALPHA=False`), with an initial opacity of 0.1.
- Auto-calibration on the real scans (`uniform_25`): the first, second, and last rows are the experiments `neat/nominal_uniform_25`, `neat/pose_uniform_25`, and `neat/full_uniform_25`.
  The two rows in between train `neat/full_uniform_25` with the beam-hardening response (and, for the first of them, also the flat field) kept at its identity, i.e., removed from the optimizer of CT-PPISP with equal attenuations (and zero flat-field coefficients).

`RENDERER.APPLY_PHOTOMETRIC_CALIBRATION: false` renders the ideal line integrals without the learned detector model.
Auto-calibration (`MODEL.CALIBRATION`) is meant for real scans and should not be used with the synthetic R²-Gaussian data: their scanner geometry is exact, and CT-PPISP interpolates the offsets of test projections between neighboring projections in acquisition order, which the R²-Gaussian loader does not preserve (it numbers all training projections before the test projections).

__Additional features__ (not used in the paper):
- The tone mapper of NeAT as an alternative detector model (`MODEL.CALIBRATION.PHOTOMETRIC: neat`).
- A cap on the number of primitives during densification (`TRAINING.DENSIFICATION_MAX_PRIMITIVES`).

__Viewer:__ `viewer/` contains a WebGL viewer that shows trained models as X-ray projections or as slices through the density field.
`viewer/export_lagrangianct.py` converts trained models for it, see [viewer/README.md](viewer/README.md).


## Acknowledgements

We thank Timon Scholz and Kjell Keune for their contributions to the software infrastructure supporting this work.
We also thank Jannis Möller for sharing computational resources.

This work was partially funded by the DFG projects
[Real-Action VR](https://graphics.tu-bs.de/projects/real-action-vr) (ID 523421583) and
[Increasing Realism of Omnidirectional Videos in Virtual Reality](https://graphics.tu-bs.de/projects/increasing-perceived-realism-in-omnidirectional-visual-media) (ID 491805996).

This repository builds on our own [Faster-GS](https://fhahlbohm.github.io/faster-gaussian-splatting) implementation; please see its [acknowledgements](https://github.com/nerficg-project/faster-gaussian-splatting#acknowledgements) for the works it integrates.

We thank the authors of the following works, whose ideas and/or open-source implementations form the foundation of this project:
- Zha et al. [_R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction._](https://github.com/Ruyi-Zha/r2_gaussian) NeurIPS 2024.
- Rückert et al. [_NeAT: Neural Adaptive Tomography._](https://github.com/darglein/NeAT) SIGGRAPH 2022.
- Deutsch et al. [_PPISP: Physically-Plausible Compensation and Control of Photometric Variations in Radiance Field Reconstruction._](https://research.nvidia.com/labs/sil/projects/ppisp/) CVPR 2026.
- Condor et al. [_Don't Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media._](https://arcanous98.github.io/projectPages/gaussianVolumes) TOG 2025.
- Hahlbohm et al. [_Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency._](https://fhahlbohm.github.io/htgs/) Eurographics 2025.
- Steiner et al. [_AAA-Gaussians: Anti-Aliased and Artifact-Free 3D Gaussian Rendering._](https://derthomy.github.io/AAA-Gaussians/) ICCV 2025.
- Gumhold. [_Splatting Illuminated Ellipsoids with Depth Correction._](https://tu-dresden.de/ing/informatik/smt/cgv/ressourcen/dateien/publikationen/2003/siewdc/ellipsoid.pdf?lang=en) VMV 2003.


## License and Citation

This project is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

If you use this project in your research, please cite our paper:

```bibtex
@misc{hahlbohm2026evil,
  title         = {EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS},
  author        = {Florian Hahlbohm and Linus Franke and Lukas Radl and Darius Rückert and Tim Weyrich and Martin Eisemann and Marcus Magnor},
  year          = {2026},
  eprint        = {2612.39566},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.39566},
}
```
