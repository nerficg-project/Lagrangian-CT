# Lagrangian-CT WebGL Viewer

A standalone Three.js viewer for Lagrangian-CT reconstructions exported
to `.lct` files: ellipsoids with **constant** density, 3D **Gaussians**
(truncated at 1/255), or **Epanechnikov** kernels, shown either as X-ray
**projections** (the exact optical depth per pixel) or as planar **slices**
through the density field. Besides the primitives, a file carries the scanner
geometry and the learned calibration of its training run, so the projections
reproduce the reference renderer's.

## Export

From the repository root (the relative `DATASET.PATH` in the run's
`training_config.yaml` must resolve, as the dataset is reloaded for the test
cameras):

```bash
python src/Methods/LagrangianCT/viewer/export_lagrangianct.py output/LagrangianCT/<run>   # writes <run>/scene.lct
```

## Run

Serve this directory and open it in a browser:

```bash
python3 -m http.server 8000   # from this directory
# then open http://localhost:8000/
```

Gallery entries come from `models.json`. An entry has a `name`, a `group` (one
gallery section per group), and either an `id`, a `variants` map from a
falloff to a file URL, or a single `url`; the file of an `id` is
`<baseUrl>/<falloff>/<id>.lct` for every falloff in `falloffs`. A variant may
also be given as `{"url": ..., "subtitle": ...}` (and a `url` entry may carry a
`subtitle`): the subtitle is a second line on its card, e.g., the download size:

```json
{
    "baseUrl": "./models",
    "falloffs": ["constant", "epanechnikov", "gaussian"],
    "defaultFalloff": "gaussian",
    "models": [
        { "name": "Pepper", "group": "NeAT", "id": "pepper" },
        { "name": "Chest", "group": "R²-Gaussian", "variants": { "gaussian": "models/chest.lct" } }
    ]
}
```

A section with more than one falloff per entry filters its cards by falloff,
plus "All" for one card per file; `defaultFalloff` preselects a falloff (else
"All"). A file that fails to load shows its
error above the gallery. The gitignored `models/` folder is a convenient place
for local exports.

The hosted viewer (https://fhahlbohm.github.io/evil/ct-viewer/) is this directory,
with a `models.json` that points to the exports on Hugging Face
(https://huggingface.co/datasets/fhahlbohm/lct).

## URL parameters

| Parameter | Values | Effect |
|---|---|---|
| `model` | `.lct` path or URL | load that file directly, skipping the gallery |
| `view` | test view index, or `-1` | start on that test view (`-1`: free camera) |
| `slice` | `1` | start in the slice view |

## .lct format

See the docstring of `export_lagrangianct.py` for the exact binary layout. The
file holds:

- the primitives as the RGBA32UI texture the viewer uploads, 16 bytes per
  primitive (2048 per row): fixed-point codes of the center (3 x 16 bit), the
  log density before the anti-aliasing filter (16 bit), and the log scales
  (3 x 10 bit) over per-file ranges, and the unit quaternion as its smallest
  three components (3 x 10 bit + 2 bit index); this changes the paper metrics
  by at most 0.002 dB PSNR;
- the near/far planes of the dataset cameras, the scene's bounding box, and the
  clip box if the density is clipped to one (`MODEL.CLIP_TO_BOUNDING_BOX`);
- the test cameras: pose, native intrinsics, detector, and photometric offset
  of every test projection;
- the calibration (`MODEL.CALIBRATION`): the per-detector pose corrections and
  the photometric detector model (CT-PPISP or the NeAT tone mapper).

## Camera

The viewer starts on test view 0 (`Test view` slider, `?view=N`): its pose and
native intrinsics, with the detector fitted into the window (off-axis
projection, so the principal point and non-square detectors are exact).
Orbiting, panning, or zooming leaves the pinned view; the free camera keeps the
intrinsics of the last pinned view and orbits the bounding box center around
the mean up axis of the test cameras.

## Calibration

Both calibrations are applied as in the reference renderer and can be
switched off in the GUI (**Photometric calibration** corresponds to
`RENDERER.APPLY_PHOTOMETRIC_CALIBRATION`):

- **Geometric**: the pose correction of the view's detector right-multiplies
  the camera-to-world matrix of the rendering camera.
- **Photometric** (`shaders/resolve.frag`), on the accumulated optical depth:
  CT-PPISP's beam hardening response, the projection offset, and the
  quadratic flat field of the detector; or the NeAT tone mapper's exposure,
  per-pixel sensor bias (resampled with `align_corners` semantics to the
  displayed detector), and piecewise linear response.

A pinned test view uses its own detector and projection offset (exposure).
Free views behave like views without a detector in the reference renderer
(e.g., free views in the GUI): the last detector's pose correction and
response, the median projection offset of the training projections, and no
CT-PPISP flat field. Slices show the density field and are not calibrated.

## Rendering

Optical depth is a sum of per-primitive line integrals, so it is order
independent: every primitive is drawn once, additively blended into a
single-channel float target (fp32, or fp16 without float blending), and no
sorting is needed. A resolve pass maps it to the screen.

**Bounding quads.** Each primitive's extent is its *cutoff ellipsoid*: the
ellipsoid itself for constant density, `√(2 ln 255) ≈ 3.33` standard
deviations for Gaussians (the 1/255 truncation of the reference
renderer), and `√7` standard deviations for the Epanechnikov kernel (its
support, which gives it the Gaussian's covariance). `main.js` prepends the
falloff's define and this squared cutoff `c²` to every shader, plus
`CLIP_BOX` if the model's density is clipped to a box.
The quad is the square circumscribing the cutoff ellipsoid's silhouette
circle, built in the primitive's parameter space where that ellipsoid is the
unit sphere (Gumhold, *Splatting Illuminated Ellipsoids with Depth
Correction*, VMV 2003), and emitted as a real 3D primitive. Perspective-correct
interpolation then hands every fragment its ray in parameter space (`vT`) and
in world space (`vD`) for the same ray parameter. Unlike a screen-space
bounding box of the projected ellipse, this stays exact for primitives that
cross the camera plane. A primitive whose cutoff ellipsoid contains the camera
has no silhouette and covers the whole image, so its quad fills the viewport on
the near plane instead.

**Line integrals** (`shaders/projection.frag`). Each ray is integrated
exactly between the near and far plane and, with `CLIP_BOX`, inside the clip
box. With the camera at `e` in parameter space, `vv = |vT|²` and
`cc = |e × vT|²`, the ray's squared distance to the center is
`ρ² = c² cc / vv` in units of the scales (the ray misses iff `cc ≥ vv`), and
`s = c √vv (t − t_mid)` is the arc length from its closest point to the center
at `t_mid = −dot(e, vT) / vv`. The optical depth is
`density · F / (c √vv) · |vD|`, where `F` integrates the falloff over the arc
lengths of this range, `[s0, s1]`, which are also clipped to the half chord
`h = √(c² − ρ²)`:

- constant: `F = s1 − s0`;
- Gaussian: `F = √(π/2) · exp(−ρ²/2) · (erf(s1/√2) − erf(s0/√2))` (GLSL has no
  `erf`, so it uses Abramowitz and Stegun 7.1.26, error below 1.5e-7);
- Epanechnikov: `F = ((c² − ρ²)(s1 − s0) − (s1³ − s0³) / 3) / c²`, the
  integral of `1 − (ρ² + s²) / c²`.

These are the reference renderer's formulas.

**Culling and anti-aliasing** (`shaders/projection.vert`), as in the reference
renderer: primitives whose cutoff ellipsoid lies entirely before near or
beyond far, or whose bounding box lies outside the clip box, are dropped. The
mass-preserving anti-aliasing filter adds `(z / f)² / c²` to every squared
scale (`z` = the center's view depth, `f` = the larger focal length in pixels,
`c²` = the squared cutoff, so the filter's cutoff has a radius of one pixel in
every mode) and rescales the density by the determinant ratio. It can be switched off in the GUI. The **Scale modifier**
scales all axes and keeps the densities, like the reference.

**Slices** (`shaders/slice.*`). The slice plane passes through the orbit
target, perpendicular to the view direction, and shifted along it by the slice
offset. It is shown at the projection's scale at the target, so it follows the
zoom. The wheel scrubs the offset instead of zooming. On the plane,
parameter-space position is affine in the plane coordinates; the fragment
stage evaluates it per pixel and outputs the constant density inside the
ellipsoid, `ρ₀ · exp(−r²/2)` for Gaussians, or `ρ₀ · (1 − r²/7)` for the
Epanechnikov kernel (r in standard deviations) inside the cutoff, and zero
outside the clip box.
The quad is the ellipsoid's orthographic extent along the plane axes. The
expanded conic of the cut would lose precision in fp32 for needle-thin
primitives.

**Resolve** (`shaders/resolve.frag`). The accumulated value `x` passes through
the photometric calibration (projections only), is scaled by **Intensity**, and
is shown as clamped optical depth, transmittance `exp(−x)`, or
absorption `1 − exp(−x)` (projection), or clamped density (slice), through a
gray, viridis, or inferno map. With intensity 1 and the gray map the optical
depth of a pinned test view reproduces the reference renderer's saved test
image (its saved transmittance and absorption images use the optical depth
clamped to [0, 1] before the exponential).

The scene is static, so the viewer redraws only after the camera or a
setting changed.

## Benchmark

The collapsed **Benchmark** folder times the projections of all test views
with their exact poses, detectors, and native intrinsics: **Resolution**
native renders at the detector resolution like the reference renderer, and
the other presets crop or extend the field of view around the detector. After
an untimed warmup pass over all views, each view gets one warmup render and
the configured timed renders. Each render is the full accumulation + resolve
(including the photometric calibration if enabled), and ends in a 1×1
readback so the timings include GPU completion. The button shows the
progress; the results panel lists avg/med/min/max ms and FPS.

## Verification

The pinned test views were compared against the CUDA renderer's optical depth
(clamped to [0, 1], 8-bit like the saved test images) at the native detector
resolution in headless Chrome, for every density falloff and calibration:
with and without the photometric calibration, and as free views after
unpinning (against the reference with no detector and no projection index).
All match to within one 8-bit step. The slice shading was checked against an
independent float64 PyTorch evaluation: within one step for the Gaussian and
Epanechnikov falloffs; for constant density the only differences are a few
pixels on ellipse boundaries.
