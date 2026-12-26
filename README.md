# JunoCam reconstruction · Jupiter’s 36th close pass

**V5.8 Final R3 · Python · OpenCV**

How do you keep Jupiter’s cloud bands oriented consistently as the camera view changes? This independent project uses the shape of the visible image area to stabilise JunoCam observations, then estimates intermediate frames with optical flow.

The PJ36 sequence spans 2–3 September 2021. R3 places 21 synthetic frames in each of 47 gaps between observations. At 24 fps, **48 observations and 987 interpolated frames** play back in 43.125 seconds. The animation compresses time. Its apparent cloud speeds cannot be interpreted as measured winds.

## Check the results

Run from the repository root with Python 3.11 or later. No packages or downloads are required for this check.

```sh
python tools/check_results.py
```

The check reads the [observation index](results/pj36.csv) and [withheld-frame report](results/heldout.json). It verifies chronology, frame counts and recorded reference comparisons. It does not recalculate image measurements.

| Question | R3 result |
|---|---|
| Did the processing preserve the reference masks? | All 48 matched. Mask intersection over union was 1.00 and angular difference was 0° for every comparison. |
| Did optical flow improve the withheld image? | A simple blend scored slightly better. Mean absolute error was 6.80 digital numbers for blending and 6.86 for flow. |

The reference measures consistency with an earlier processing target. Translation can affect the orientation estimate, so this check cannot establish spacecraft pointing accuracy. The reconstruction test used one withheld observation and only 7.60% common image area. It cannot establish which method works better across the mission.

## Explore the implementation

- [Mask geometry](src/mask_centerline.py) estimates direction and splits sequences at gaps.
- [Stabilisation](src/stable.py) applies the transformation and checks mask agreement.
- [Motion](src/motion.py) estimates intermediate views between observations.
- [Production](src/production.py) assembles sequences and scores the withheld observation.

This is a source showcase of one release. The [source index](sources/README.md) explains the observation IDs and the local inputs needed for full rendering. The reviewed run used OpenCV on CPU. No learned model was used for these results.

JunoCam imagery credit — NASA/JPL-Caltech/SwRI/MSSS. Independent processing. This project has no affiliation with NASA or any other space agency.
