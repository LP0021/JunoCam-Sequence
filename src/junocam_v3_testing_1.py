"""JunoCam V3_TESTING_1: rotation-constrained, centroid-locked diagnostics.

No ML, no optical-flow synthetic frames, and NO camera-attitude inference.
All rotations are image-space estimates derived from image texture or the
ambiguous visible-footprint principal axis. SPICE geometry is not modified.

Run in VS Code or:  py junocam_v3_testing_1.py
Edit USER SETTINGS below; no argparse required.
"""
from __future__ import annotations

import csv
import math
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ========================= USER SETTINGS ===============================
PROJECT_DIR = Path.home() / 'JunoCam_study'
IMAGE_DIR = PROJECT_DIR / "images"
IMAGE_POSITIONS_CSV = PROJECT_DIR / "spice" / "results_v3_1" / "image_positions.csv"
OUTPUT_DIR = PROJECT_DIR / "spice" / "results_v3_testing_1"

SELECT_PERIJOVES = [36]       # [] -> all; use one perijove for first trial
MAX_IMAGES_PER_PASS = 12      # 0 -> no limit
START_IMAGE_INDEX = 0
IMAGE_SIZE = 640              # diagnostic 640 -> later 1024 or 1600
CANVAS_SCALE = 0.76          # conservative margins for rotation
OUTPUT_FPS = 12
HOLD_FRAMES = 8               # no interpolation in testing version
FFMPEG_EXECUTABLE = "ffmpeg"
CREATE_VIDEOS = True
SAVE_COMPARISON_JPG = True
SAVE_ALL_KEYFRAMES = False
RUN_SELF_TEST = True
RUN_TWO_JUNO_EXAMPLE = False  # demo uses paths below, when enabled
EXAMPLE_A = Path(r"C:\JunoCam\images\JNCE_2021245_36C00023_V01-mapprojected.png")
EXAMPLE_B = Path(r"C:\JunoCam\images\JNCE_2021245_36C00024_V01-mapprojected.png")

# Texture matching (ORIGINAL frames only). Registration angle comes from ORB.
MASK_THRESHOLD = 16
MIN_VISIBLE_FRACTION = 0.025
MIN_MATCH_COUNT = 18
MIN_INLIERS = 12
MIN_INLIER_FRACTION = 0.22
MAX_PAIR_ROTATION_DEG = 65.0
MIN_PAIR_SCALE = 0.65       # validation only in rotation-only method
MAX_PAIR_SCALE = 1.55
MAX_INLIER_RMSE_PX = 6.0
MAX_REFERENCE_CANDIDATES = 3
RESET_AFTER_FAILURES = 2    # starts a NEW segment; never accumulates rejection

# The camera-view centroid is ALWAYS locked; it is not a physical map location.
# Scale variation is optional in the fourth diagnostic, and strictly bounded.
MIN_RELATIVE_DISPLAY_SCALE = 0.82
MAX_RELATIVE_DISPLAY_SCALE = 1.18
MAX_ALLOWED_CLIPPED_AREA = 0.08  # fraction of transformed mask outside canvas
AUTO_SHRINK_TO_FIT = True
# ======================================================================

IMAGE_RE = re.compile(r"(JNCE_\d{7}_(\d{2})C\d{5}_V\d+)", re.I)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
METHODS = ("raw_centered", "mask_axis_centered", "orb_rotation_centered", "orb_rotation_scale_centered")
LABELS = ("CENTRE ONLY", "MASK AXIS + CENTRE", "ORB ROTATION + CENTRE", "ORB ROTATION + BOUNDED SCALE")


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for row in rows for k in row)) or ["message"]
    with path.open("w", encoding="utf-8-sig", newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", path)


def mask_measure(im: np.ndarray) -> dict:
    """Largest bright connected region; PCA angle is NOT spacecraft attitude."""
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    binary = np.uint8(gray > MASK_THRESHOLD) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count < 2:
        return dict(valid=False, mask=np.zeros_like(binary), cx=np.nan, cy=np.nan,
                    angle=np.nan, anisotropy=np.nan, area=0, area_fraction=0.0)
    comp = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.uint8(labels == comp) * 255
    area = int(stats[comp, cv2.CC_STAT_AREA])
    if area / (h * w) < MIN_VISIBLE_FRACTION:
        return dict(valid=False, mask=mask, cx=np.nan, cy=np.nan,
                    angle=np.nan, anisotropy=np.nan, area=area,
                    area_fraction=area / (h * w))
    y, x = np.nonzero(mask)
    cx, cy = float(np.mean(x)), float(np.mean(y))
    cov = np.cov(np.stack((x, y), axis=1), rowvar=False)
    eigval, eigvec = np.linalg.eigh(cov)
    v = eigvec[:, np.argmax(eigval)]
    angle = math.degrees(math.atan2(float(v[1]), float(v[0]))) % 180.
    return dict(valid=True, mask=mask, cx=cx, cy=cy, angle=angle,
                anisotropy=float(eigval.max() / max(eigval.min(), 1e-9)),
                area=area, area_fraction=area / (h * w))


def read_image(path: Path) -> np.ndarray:
    # imdecode supports Unicode paths reliably on Windows.
    try:
        buff = np.fromfile(str(path), dtype=np.uint8)
        im = cv2.imdecode(buff, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        im = None
    if im is None:
        raise OSError(f"Image unreadable: {path}")
    return cv2.resize(im, (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_AREA if max(im.shape[:2]) > IMAGE_SIZE else cv2.INTER_LINEAR)


def get_records():
    catalog = {}
    if IMAGE_POSITIONS_CSV.is_file():
        with IMAGE_POSITIONS_CSV.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                id_ = str(row.get("image_id", "")).upper()
                if id_: catalog[id_] = row
    if not IMAGE_DIR.is_dir():
        print("Missing IMAGE_DIR", IMAGE_DIR)
        return []
    rows = []
    for path in IMAGE_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS or "-mapprojected" not in path.stem.lower():
            continue
        m = IMAGE_RE.search(path.name)
        if not m: continue
        pj = int(m.group(2))
        if SELECT_PERIJOVES and pj not in SELECT_PERIJOVES: continue
        id_ = m.group(1).upper()
        meta = catalog.get(id_, {})
        rows.append(dict(image_id=id_, perijove=pj,
                         utc=meta.get("utc", ""), path=path,
                         range_km=meta.get("range_km", ""),
                         longitude_deg=meta.get("east_longitude_deg", ""),
                         latitude_deg=meta.get("planetocentric_latitude_deg", "")))
    rows.sort(key=lambda r: (r["perijove"], r["utc"] or r["image_id"], r["image_id"], str(r["path"])))
    seen = set(); result = []
    for r in rows:
        key = (r["perijove"], r["image_id"])
        if key not in seen: seen.add(key); result.append(r)
    return result


def match_pair(anchor: np.ndarray, current: np.ndarray) -> tuple[dict, dict]:
    """Estimate current->anchor similarity using texture; use ONLY its rotation.

    Fitted scale and translation are diagnostic and are never accumulated.
    """
    first = mask_measure(anchor); second = mask_measure(current)
    base = dict(status="bad_mask", matches=0, inliers=0, inlier_fraction=0.0,
                matrix_angle_deg=0.0, pair_scale=1.0, reprojection_rmse_px="")
    if not first["valid"] or not second["valid"]: return {}, base
    erode = np.ones((7, 7), np.uint8)
    ma = cv2.erode(first["mask"], erode)
    mb = cv2.erode(second["mask"], erode)
    orb = cv2.ORB_create(nfeatures=8000, scaleFactor=1.14, fastThreshold=6)
    kpa, da = orb.detectAndCompute(cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY), ma)
    kpb, db = orb.detectAndCompute(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), mb)
    if da is None or db is None:
        base["status"] = "no_descriptors"
        return {}, base
    matches = []
    for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2):
        if len(pair) == 2 and pair[0].distance < .77 * pair[1].distance:
            matches.append(pair[0])
    base["matches"] = len(matches)
    if len(matches) < MIN_MATCH_COUNT:
        base["status"] = "few_matches"
        return {}, base
    src = np.float32([kpb[m.queryIdx].pt for m in matches])
    dst = np.float32([kpa[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2),
                                          method=cv2.RANSAC, ransacReprojThreshold=3.5,
                                          maxIters=5000, confidence=.995)
    if M is None or inl is None:
        base["status"] = "ransac_failure"
        return {}, base
    good = inl.flatten().astype(bool)
    n = int(np.sum(good))
    ratio = n / len(matches)
    predicted = src[good] @ M[:, :2].T + M[:, 2]
    rmse = float(np.sqrt(np.mean(np.sum((predicted - dst[good]) ** 2, axis=1)))) if n else float("inf")
    angle = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
    scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
    st = dict(status="accepted", matches=len(matches), inliers=n,
              inlier_fraction=round(ratio, 4), matrix_angle_deg=round(angle, 3),
              pair_scale=round(scale, 4), reprojection_rmse_px=round(rmse, 3))
    if n < MIN_INLIERS or ratio < MIN_INLIER_FRACTION or abs(angle) > MAX_PAIR_ROTATION_DEG \
       or not (MIN_PAIR_SCALE <= scale <= MAX_PAIR_SCALE) or rmse > MAX_INLIER_RMSE_PX:
        st["status"] = "rejected_quality"
        return {}, st
    return dict(angle=angle, scale=scale), st


def shortest_180(d):
    return (d + 90.) % 180. - 90.


def put_centered(im, rotation_cv2_deg: float, rel_scale: float, base_scale: float):
    """Rotate about CURRENT visible centroid, then put centroid at canvas centre.

    No pairwise translation is accumulated. Validate unclipped planet mask
    using an explicit warped source mask rather than detecting bright text.
    """
    info = mask_measure(im)
    if not info["valid"]:
        return np.zeros_like(im), dict(status="invalid_source_mask", center_px="", clipped_fraction=1., output_scale=0.)
    n = im.shape[0]
    center = np.array([n / 2., n / 2.])
    scale = float(base_scale * rel_scale)
    for attempt in range(5):
        M = cv2.getRotationMatrix2D((info["cx"], info["cy"]), rotation_cv2_deg, scale)
        moved = M[:, :2] @ np.array([info["cx"], info["cy"]]) + M[:, 2]
        M[:, 2] += center - moved
        warped_mask = cv2.warpAffine(info["mask"], M, (n, n),
                                     flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        actual = np.count_nonzero(warped_mask)
        expected = info["area"] * scale * scale
        clipped = float(max(0., 1. - actual / max(1., expected)))
        if clipped <= MAX_ALLOWED_CLIPPED_AREA or not AUTO_SHRINK_TO_FIT:
            break
        scale *= .90
    output = cv2.warpAffine(im, M, (n, n), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
    yy, xx = np.nonzero(warped_mask)
    cx = float(xx.mean()) if len(xx) else np.nan
    cy = float(yy.mean()) if len(xx) else np.nan
    offset = float(math.hypot(cx - n / 2., cy - n / 2.)) if len(xx) else np.nan
    status = "ok" if clipped <= MAX_ALLOWED_CLIPPED_AREA and len(xx) else "clipped_or_missing"
    return output, dict(status=status, center_px=round(offset, 2) if math.isfinite(offset) else "",
                        clipped_fraction=round(clipped, 4), output_scale=round(scale, 5))


class Film:
    def __init__(self, path: Path, width: int):
        self.process = None
        if CREATE_VIDEOS and shutil.which(FFMPEG_EXECUTABLE):
            path.parent.mkdir(parents=True, exist_ok=True)
            self.process = subprocess.Popen([
                FFMPEG_EXECUTABLE, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                "-pixel_format", "bgr24", "-video_size", f"{width}x{IMAGE_SIZE}",
                "-framerate", str(OUTPUT_FPS), "-i", "-", "-an", "-c:v", "libx264",
                "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", str(path)
            ], stdin=subprocess.PIPE)
    def write(self, im):
        if self.process is not None:
            data = np.ascontiguousarray(im).tobytes()
            for _ in range(HOLD_FRAMES):
                self.process.stdin.write(data)
    def close(self):
        if self.process:
            self.process.stdin.close()
            ret = self.process.wait()
            if ret: raise RuntimeError(f"FFmpeg error {ret}")


def analyze(records: list[dict], label: str, output: Path):
    if len(records) < 2:
        print("Skip", label, "requires 2 images")
        return []
    output.mkdir(parents=True, exist_ok=True)
    images = [(r, read_image(Path(r["path"]))) for r in records]
    reference_mask = mask_measure(images[0][1])
    if not reference_mask["valid"]:
        raise RuntimeError("First image lacks valid visible Jupiter mask")
    writers = {kind: Film(output / (kind + ".mp4"), IMAGE_SIZE) for kind in METHODS}
    writers["comparison"] = Film(output / "comparison.mp4", IMAGE_SIZE * len(METHODS))
    logs = []
    accepted = []   # (image, accumulated MATRIX angle, sequence index)
    seg = 1
    failed = 0
    current_angle = 0.   # Matrix angle, not OpenCV rotation parameter
    for i, (r, img) in enumerate(images):
        measure = mask_measure(img)
        if not measure["valid"]:
            print("Invalid source mask:", r["image_id"])
            continue
        if i == 0:
            st = dict(status="reference", matches=0, inliers=0, inlier_fraction=1.,
                      matrix_angle_deg=0., pair_scale=1., reprojection_rmse_px="")
            accepted.append((img, 0., i))
            match_ref_index = i
        else:
            chosen = None; st = {}; match_ref_index = ""
            # Search recent *accepted* originals only; none of their rejected
            # image transforms or raw translations can contaminate the state.
            for accepted_img, anchor_angle, anchor_idx in reversed(accepted[-MAX_REFERENCE_CANDIDATES:]):
                candidate, stats = match_pair(accepted_img, img)
                if candidate:
                    # current -> anchor -> start of this segment
                    chosen = anchor_angle + candidate["angle"]
                    st = stats
                    match_ref_index = anchor_idx
                    break
                st = stats
            if chosen is None:
                failed += 1
                if failed >= RESET_AFTER_FAILURES:
                    seg += 1
                    current_angle = 0.
                    accepted = [(img, 0., i)]
                    st["status"] = "SEGMENT_RESET_" + st.get("status", "unmatched")
                    failed = 0
                    match_ref_index = i
                else:
                    st["status"] = "HOLD_UNCERTAIN_" + st.get("status", "unmatched")
            else:
                # Check rotation plausibility: strong roll is allowed locally;
                # no wrapping/averaging that would erase actual cumulative turns.
                current_angle = chosen
                failed = 0
                accepted.append((img, current_angle, i))
        # Three controlled methods. None accumulates affine translations.
        mask_delta = shortest_180(measure["angle"] - reference_mask["angle"])
        if i == 0: mask_delta = 0.
        # Mask orientation is only compared across a whole segment as a visual
        # diagnostic. If shape becomes symmetric, do NOT trust its angle.
        if measure["anisotropy"] < 1.12 or reference_mask["anisotropy"] < 1.12:
            mask_delta = 0.
        rel_s = math.sqrt(reference_mask["area"] / max(1, measure["area"]))
        rel_s = float(np.clip(rel_s, MIN_RELATIVE_DISPLAY_SCALE, MAX_RELATIVE_DISPLAY_SCALE))
        frames = {}; geometry = {}
        specs = {
            "raw_centered": (0., 1.),
            "mask_axis_centered": (mask_delta, 1.),
            "orb_rotation_centered": (-current_angle, 1.),
            "orb_rotation_scale_centered": (-current_angle, rel_s),
        }
        for method, (ang, sc) in specs.items():
            frames[method], geometry[method] = put_centered(img, ang, sc, CANVAS_SCALE)
        comp = np.hstack([frames[m] for m in METHODS])
        for k, heading in enumerate(LABELS):
            cv2.putText(comp, heading, (k * IMAGE_SIZE + 10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .55 * IMAGE_SIZE / 640.,
                        (250, 250, 250), max(1, round(IMAGE_SIZE / 640.)), cv2.LINE_AA)
        if SAVE_COMPARISON_JPG:
            cv2.imwrite(str(output / f"{i:03d}_comparison.jpg"), comp,
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
        if SAVE_ALL_KEYFRAMES:
            for kind in METHODS:
                cv2.imwrite(str(output / f"{i:03d}_{kind}.png"), frames[kind])
        for method in METHODS:
            writers[method].write(frames[method])
        writers["comparison"].write(comp)
        log = {
            "index": i, "image_id": r["image_id"], "perijove": r["perijove"],
            "utc": r.get("utc", ""), "segment": seg, "matching_anchor_index": match_ref_index,
            "spice_range_km_read_only": r.get("range_km", ""),
            "spice_east_longitude_deg_read_only": r.get("longitude_deg", ""),
            "spice_planetocentric_latitude_deg_read_only": r.get("latitude_deg", ""),
            "registration_status": st.get("status", ""), "matches": st.get("matches", 0),
            "inliers": st.get("inliers", 0), "inlier_fraction": st.get("inlier_fraction", 0),
            "pair_matrix_angle_deg": st.get("matrix_angle_deg", 0),
            "pair_estimated_scale_DIAGNOSTIC": st.get("pair_scale", 1.),
            "inlier_rmse_px": st.get("reprojection_rmse_px", ""),
            "cumulative_matrix_angle_deg": round(current_angle, 4),
            "applied_cv2_rotation_deg": round(-current_angle, 4),
            "mask_axis_angle_deg_180_ambiguous": round(measure["angle"], 3),
            "mask_axis_delta_deg_ambiguous": round(mask_delta, 3),
            "mask_centroid_x_source_px": round(measure["cx"], 2),
            "mask_centroid_y_source_px": round(measure["cy"], 2),
            "relative_scale_applied_bounded": round(rel_s, 4),
            "view_rotation_centroid_offset_px": geometry["orb_rotation_centered"]["center_px"],
            "view_rotation_clipped_fraction": geometry["orb_rotation_centered"]["clipped_fraction"],
            "view_rotation_status": geometry["orb_rotation_centered"]["status"],
            "view_scale_clipped_fraction": geometry["orb_rotation_scale_centered"]["clipped_fraction"],
            "interpretation": "IMAGE-SPACE roll estimate, NOT spacecraft CK attitude nor System III alignment"
        }
        logs.append(log)
        print(f" {label} {i:02d} {r['image_id']} {log['registration_status']} "
              f"angle={log['applied_cv2_rotation_deg']:+.2f}deg "
              f"center={log['view_rotation_centroid_offset_px']}px "
              f"clipped={log['view_rotation_clipped_fraction']:.1%}")
    for w in writers.values(): w.close()
    save_csv(output / "rotation_diagnostics.csv", logs)
    make_plot(logs, output)
    return logs


def make_plot(logs, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    x = [r["index"] for r in logs]
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(x, [r["applied_cv2_rotation_deg"] for r in logs], "o-", label="ORB rotation")
    ax[0].plot(x, [r["mask_axis_delta_deg_ambiguous"] for r in logs], "x--", alpha=.65, label="mask axis (ambiguous)")
    ax[0].set_ylabel("Image rotation (degrees)"); ax[0].legend(); ax[0].grid(alpha=.25)
    ax[1].plot(x, [r["view_rotation_centroid_offset_px"] for r in logs], "o-")
    ax[1].set_ylabel("Output mask centre offset (px)"); ax[1].grid(alpha=.25)
    ax[2].plot(x, [r["view_rotation_clipped_fraction"] for r in logs], "o-")
    ax[2].set_ylabel("Clipped visible fraction"); ax[2].set_xlabel("Original observation index")
    ax[2].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(output / "rotation_quality.png", dpi=145); plt.close(fig)


def self_test():
    """Use real Jupiter texture with known artificial rotations to verify sign."""
    possible = [Path(__file__).resolve().parent / "JNCE_2021245_36C00023_V01-mapprojected.png"]
    if IMAGE_DIR.exists():
        possible.extend(IMAGE_DIR.rglob("JNCE_*mapprojected.png"))
    path = next((p for p in possible if p.exists()), None)
    if path is None:
        print("Self test skipped: no source Jupiter texture")
        return
    base = read_image(path)
    folder = OUTPUT_DIR / "selftest"
    folder.mkdir(parents=True, exist_ok=True)
    # Keep margins on synthetic source image to avoid rotating texture out.
    initial, _ = put_centered(base, 0., 0.88, 0.78)
    angles = [0., 12., 24., 36.]
    records = []
    for i, a in enumerate(angles):
        M = cv2.getRotationMatrix2D((IMAGE_SIZE / 2., IMAGE_SIZE / 2.), a, 1.)
        M[:, 2] += [3. * i, -2. * i]
        changed = cv2.warpAffine(initial, M, (IMAGE_SIZE, IMAGE_SIZE), borderMode=cv2.BORDER_CONSTANT)
        name = folder / f"synthetic_{i:02d}.png"
        cv2.imwrite(str(name), changed)
        records.append(dict(image_id=f"SYNTH_{i}", perijove=0, utc="", path=name))
    rows = analyze(records, "KNOWN_ROTATION", folder / "analysis")
    if len(rows) != len(angles):
        raise AssertionError("Synthetic test missing frames")
    # OpenCV positive rotation should require the corresponding negative
    # inverse rotation in the corrected frame, within estimated tolerance.
    recovered = float(rows[-1]["applied_cv2_rotation_deg"])
    print(f"Known synthetic +36deg camera-like rotation -> estimated correction {recovered:+.2f}deg")
    if abs(recovered + 36.) > 6.0:
        print("WARNING: synthetic rotation sign/precision check did not pass")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("V3_TESTING_1: independent rotation / centre experiment")
    print("Output:", OUTPUT_DIR)
    if CREATE_VIDEOS and not shutil.which(FFMPEG_EXECUTABLE):
        print("FFmpeg unavailable: comparison JPG + CSV only")
    if RUN_SELF_TEST: self_test()
    if RUN_TWO_JUNO_EXAMPLE and EXAMPLE_A.is_file() and EXAMPLE_B.is_file():
        rows = [dict(image_id=p.stem, perijove=36, utc="", path=p) for p in [EXAMPLE_A, EXAMPLE_B]]
        analyze(rows, "PAIR_36", OUTPUT_DIR / "PAIR_36")
    originals = get_records()
    groups = {}
    for row in originals: groups.setdefault(row["perijove"], []).append(row)
    for pj, values in sorted(groups.items()):
        values = values[START_IMAGE_INDEX:]
        if MAX_IMAGES_PER_PASS > 0: values = values[:MAX_IMAGES_PER_PASS]
        analyze(values, f"PJ_{pj:02d}", OUTPUT_DIR / f"PJ_{pj:02d}")
    if not groups:
        print("No local original images found. Check IMAGE_DIR or run synthetic test.")
    print("Finished. SPICE image positions and UTC are read-only, never modified.")


if __name__ == "__main__":
    main()
