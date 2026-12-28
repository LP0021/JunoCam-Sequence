# JunoCam Sequence · Jupiter image reconstruction

**V5.8 Final Production and V5.8 Final R3 · Python · OpenCV · SPICE · Machine learning research**

An independent study of image geometry, orientation stabilisation and the reconstruction of intermediate views between JunoCam observations of Jupiter. JunoCam is Juno's visible-light outreach camera. The project explores how its image products can be assembled into coherent sequences while preserving the distinction between observations and synthetic frames.

## Two production workflows

| Stage | V5.8 Final Production | V5.8 Final R3 StableHD |
|---|---|---|
| Input | Geographic RGB mosaics from the earlier C2/E stages | Individual map-projected JunoCam images |
| Geometry | SPICE-informed mapping in Jupiter's rotating geographic frame | Alignment using the visible image mask and reference orientation |
| Intermediate views | Blend corresponding supported map cells | Optical flow between aligned images |
| Production | Geographic chronology, spacecraft presentation and fixed-location comparisons | Stabilised individual-image sequences |
| Public implementation | [Geographic production companion](productions/v58-geographic/) | [R3 source](src/) |

The geographic workflow qualified 141 source maps (116 historical RGB products and 25 remapped candidates) and admitted 53 distinct shots at each of four output widths. The published companion assembles those previously qualified clips. The switch to individual-image production began with Final R1, using components from V3.2 and earlier visual references from V3.3. R3 subsequently stabilised mask orientation.

SPICE geometry and optical flow serve different roles. SPICE provides the spacecraft and planetary reference geometry. Optical flow estimates apparent image displacement. A separate spacecraft presentation can apply trajectory-informed displacement to synthetic frames. Apparent cloud speeds in these animations cannot be interpreted as measured winds.

## PJ36 demonstration and recorded results

The PJ36 sequence spans 2–3 September 2021. R3 places 21 synthetic frames in each of 47 gaps between observations. At 24 fps, **48 observations and 987 interpolated frames** play back in 43.125 seconds. The animation compresses time.

| Question | R3 result |
|---|---|
| Did the processing preserve the reference masks? | All 48 matched. Mask intersection over union was 1.00 and angular difference was 0° for every comparison. |
| Did optical flow improve the withheld image? | A simple blend scored slightly better. Mean absolute error (MAE) was 6.80 digital numbers (DN) for blending and 6.86 for flow. |

The reference measures consistency with an earlier processing target. Translation can affect the orientation estimate, so this check cannot establish spacecraft pointing accuracy. The original R3 reconstruction test used one withheld observation and only 7.60% common image area.

### Extended research findings

The following findings summarise the wider private study, including experiments whose code, training data and full evaluation records are outside this repository.

| Experiment | Recorded outcome |
|---|---|
| C1B spatial reconstruction | Validation MAE decreased by 6.82% across 315 cases after six additional training epochs. This experiment addressed missing regions within images. |
| V5.8 E geographic motion trial | Local optical flow improved 3 of 22 held-out cases. The planned learned motion training could not run in that environment, so same-cell interpolation remained selected. |
| Final R3.1 temporal reconstruction | A previously trained Hubble OPAL animation model was applied as a pixel-value correction. The PJ36 chronology received 987 corrections, with no additional training during production. |

The extended R3.1 comparison used 28 withheld PJ36 views under common alignment and support conditions.

| Method | Mean MAE (DN) |
|---|---:|
| Simple blending | 7.345 |
| Optical flow | 7.362 |
| Blending + OPAL V2 | 7.380 |
| Optical flow + OPAL V2 | 7.398 |

Simple blending achieved the lowest average pixel error, while optical flow alone performed best on the recorded structural similarity and edge metrics. OPAL V2 improved the same five views for both methods, but slightly increased average error. The earlier spatial learning gain and the temporal comparison address separate tasks. These results establish neither mission-wide reconstruction accuracy nor atmospheric forecasting skill.

## Explore and test the code

### R3 · Orientation and image interpolation

Run from the repository root with Python 3.11 or later. No additional packages or downloads are required for the metadata check.

```sh
python tools/check_results.py
```

The check reads the [observation index](results/pj36.csv) and [withheld-frame report](results/heldout.json). It verifies chronology, frame counts and recorded reference comparisons. It does not recalculate image measurements.

- [Mask geometry](src/mask_centerline.py) estimates direction and splits sequences at gaps.
- [Stabilisation](src/stable.py) applies the transformation and checks mask agreement.
- [Motion](src/motion.py) estimates intermediate views between observations.
- [Production](src/production.py) assembles sequences and scores the withheld observation.

The reviewed R3 run used OpenCV on CPU without learned-model inference.

### V5.8 Final · Geographic film assembly

From the repository root, use a Python 3.11+ virtual environment with Pillow 10.1+ and FFmpeg with libx264 on PATH.

```sh
cd productions/v58-geographic
python -m pip install "Pillow>=10.1"
python test_assembly.py
```

The synthetic test exercises PNG and MP4 input routes, segment reuse and frame-accurate encoding using temporary procedural images. See the [companion README](productions/v58-geographic/README.md) for full production dependencies and limitations.

## Sources and reproducibility

See the [source index](sources/README.md) for JunoCam observation identifiers, acquisition links, instrument documentation and source credits.

This repository contains selected production code, a synthetic assembly test and compact R3 result records. Original mission datasets, local SPICE kernels, model weights, training datasets, frozen references, intermediate outputs and full production films are outside the public repository. Full reconstruction requires those dependencies and the corresponding processing environment. Representative examples and inventory records support archival reference but cannot replace complete production inputs.

JunoCam imagery credit — NASA/JPL-Caltech/SwRI/MSSS. Independent processing. Consult individual image records for additional credits and reuse terms.

**This project has no affiliation with NASA or any other space agency.**
