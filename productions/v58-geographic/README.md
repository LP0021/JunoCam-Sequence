# V5.8 Final Production | Geographic film assembly

This companion to the R3 image sequence shows how a fixed geographic view was assembled. The upstream V5.8 E run blended corresponding cells on maps of Jupiter or cut between observations. This script selects, labels and encodes those existing clips. It does not estimate cloud velocity. The separate spacecraft film retains a small presentation shift.

## Run the synthetic test

From this folder use Python 3.11+, Pillow 10.1+ and FFmpeg with libx264 on PATH. Run the following in a virtual environment.

    python -m pip install "Pillow>=10.1"
    python test_assembly.py

The test creates temporary square frames, masks and a clip, uses Pillow’s default font and checks both input routes, segment reuse and decoded frame counts. It requires no planetary images. It does not test the original geography or UTC conversion.

## Production dependencies

The public copy defaults to the working directory. Supply --root explicitly for a private run. Production requires the frozen E_EXPANDED_REFERENCE.zip and C2_FULL_REFERENCE.zip beside v58final.py, fonts/DejaVuSans.ttf and fonts/DejaVuSans-Bold.ttf, SpiceyPy, the pinned spice/data/lsk/naif0012.tls and 53 approved E inputs for the selected width. Those local dependencies are excluded here. Changing the source also changes the resume hash. Keep the original build for reproducing existing runs.

    python v58final.py check --root "D:\JunoCam_study" --width 1920 --source mp4

See the [repository source index](../../sources/README.md). Independent processing. No affiliation with NASA or any space agency.
