"""JunoCam nominal pointing diagnostics using SPICE. Not pixel georeferencing.

Reads JunoCam IMAGE_TIME at one epoch per processed composite image.
The pushframe detector captures multiple RGB framelets at different times;
without original framelet timing, detector model, and projection pipeline, the
nominal boresight and boundary intercepts must NOT be called exact image pixels.
The official IK itself says its FOV boundary vectors are for visualization only.
"""
from __future__ import annotations
import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BANDS = {"TOTAL": -61500, "BLUE": -61501, "GREEN": -61502, "RED": -61503}
NAIF_BASE = "https://naif.jpl.nasa.gov/pub/naif/JUNO/kernels"


def load_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", path)


def load_kernels(project_dir: Path):
    """Load explicit absolute paths to avoid metakernel working-directory issues.

    Only local CKs are loaded. Do NOT load arbitrary mixed predicted and
    reconstructed CKs without knowing precedence. Latest selected SCLK only.
    """
    import spiceypy as spice
    base = Path(project_dir) / "spice" / "data"
    fixed = [
        base / "lsk" / "naif0012.tls", base / "pck" / "pck00010.tpc",
        base / "spk" / "de440s.bsp", base / "spk" / "jup380s.bsp",
        base / "spk" / "jup388s.bsp", base / "spk" / "juno_rec_orbit.bsp",
        base / "spk" / "juno_struct_v04.bsp", base / "fk" / "juno_v12.tf",
        base / "ik" / "juno_junocam_v03.ti",
    ]
    missing = [str(p) for p in fixed if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing SPICE kernels (run the selective kernel downloader):\n"+"\n".join(missing))
    sclk = sorted((base / "sclk").glob("JNO_SCLKSCET.*.tsc"), key=lambda p: int(p.name.split(".")[1]))
    if not sclk:
        raise FileNotFoundError("No JNO_SCLKSCET.*.tsc under spice/data/sclk")
    cks = sorted((base / "ck").glob("juno_sc_rec_*.bc"))
    if not cks:
        raise FileNotFoundError("No reconstructed Juno spacecraft CK under spice/data/ck")
    # Restrict to exact selected reconstructed CKs, not mixed predicted files.
    # Kernel conflicts are resolved by SPICE load order. Avoid overlapping
    # reconstructed CKs in production by curating the files in this directory.
    files = fixed + [sclk[-1]] + cks
    spice.kclear()
    for file in files:
        spice.furnsh(str(file.resolve()))
    return files


def lonlat(point, spice):
    _, lon, lat = spice.reclat(point)
    return round(math.degrees(lon) % 360, 7), round(math.degrees(lat), 7)


def intersect_ray(spice, et, frame, vector):
    try:
        pt, target_et, vector_to_point = spice.sincpt(
            "ELLIPSOID", "JUPITER", et, "IAU_JUPITER", "NONE", "JUNO", frame,
            np.asarray(vector, dtype=np.float64),
        )
        lo, la = lonlat(pt, spice)
        return {"hit": True, "lon": lo, "lat": la, "slant_km": round(float(np.linalg.norm(vector_to_point)), 4)}
    except Exception as exc:
        # CK gaps, ray misses, SCLK errors are distinct. Preserve diagnostics.
        return {"hit": False, "lon": "", "lat": "", "slant_km": "", "error": str(exc).splitlines()[0][:200]}


def compute_catalogue(project_dir, positions_csv, output_csv, select_perijoves=None,
                      max_images_per_pass=0, max_boundary_rays=16):
    try:
        import spiceypy as spice
    except ImportError as exc:
        raise RuntimeError("Install spiceypy: py -m pip install spiceypy") from exc
    rows = load_csv(positions_csv)
    if select_perijoves:
        chosen = {int(v) for v in select_perijoves}
        rows = [r for r in rows if str(r.get("perijove","")).isdigit() and int(r["perijove"]) in chosen]
    rows.sort(key=lambda r: (int(r.get("perijove") or 0), r.get("utc", "")))
    if max_images_per_pass > 0:
        counter = {}
        new = []
        for r in rows:
            pj = r.get("perijove", "")
            counter[pj] = counter.get(pj, 0) + 1
            if counter[pj] <= max_images_per_pass:
                new.append(r)
        rows = new
    result = []
    files = load_kernels(Path(project_dir))
    print(f"Pointing kernels loaded: {len(files)}; observations: {len(rows)}")
    # Audit genuine CK time coverage from file contents, not inferred filename dates.
    coverage_rows = []
    for ck in (f for f in files if f.suffix.lower() == ".bc"):
        try:
            for object_id in spice.ckobj(str(ck)):
                window = spice.ckcov(str(ck), int(object_id), False, "SEGMENT", 0.0, "TDB")
                for w in range(spice.wncard(window)):
                    t0,t1 = spice.wnfetd(window,w)
                    coverage_rows.append({"ck_file":str(ck),"object_id":int(object_id),
                        "start_utc":spice.et2utc(t0,"ISOC",3),
                        "end_utc":spice.et2utc(t1,"ISOC",3),
                        "coverage_level":"SEGMENT; does not resolve internal interpolation gaps"})
        except Exception as exc:
            coverage_rows.append({"ck_file":str(ck),"status":"coverage_read_failed", "error":str(exc).splitlines()[0]})
    save_csv(Path(output_csv).parent / "ck_segment_coverage.csv", coverage_rows)
    try:
        # Model availability and FK/IK are checked before observations.
        fovs = {}
        for band, instrument_id in BANDS.items():
            fovs[band] = spice.getfov(instrument_id, 32)
        for i, row in enumerate(rows, 1):
            output = dict(row)
            output["pointing_status"] = ""
            output["pointing_interpretation"] = "single-epoch nominal JunoCam rays; NOT image centre or pixel footprint"
            try:
                utc = str(row["utc"]).strip().replace("Z", "")
                et = spice.str2et(utc)
                # Subspacecraft ellipsoid reference (independent of pointing)
                sp, _, _ = spice.subpnt("INTERCEPT/ELLIPSOID", "JUPITER", et,
                                         "IAU_JUPITER", "NONE", "JUNO")
                output["subpoint_lon_deg"], output["subpoint_lat_deg"] = lonlat(sp, spice)
                # First verify ability to transform instrument axes to body fixed.
                spice.pxform("JUNO_JUNOCAM", "IAU_JUPITER", et)
                output["ck_frame_transform_available"] = True
                hits = []
                for band, fov in fovs.items():
                    shape, frame, boresight, bounds = fov
                    nominal = intersect_ray(spice, et, frame, boresight)
                    prefix = f"nominal_{band.lower()}"
                    output[prefix+"_hit"] = nominal["hit"]
                    output[prefix+"_lon_deg"] = nominal["lon"]
                    output[prefix+"_lat_deg"] = nominal["lat"]
                    output[prefix+"_slant_km"] = nominal["slant_km"]
                    if nominal["hit"]:
                        hits.append(band)
                    if band == "TOTAL":
                        # Nominal polygon from official IK: VISUALIZATION ONLY.
                        # These vertices do not model exposure timing/distortion.
                        vertices = list(bounds)[:max_boundary_rays]
                        vertex_data = [intersect_ray(spice,et,frame,v) for v in vertices]
                        hit_vertices = [v for v in vertex_data if v["hit"]]
                        output["nominal_polygon_rays"] = len(vertex_data)
                        output["nominal_polygon_hits"] = len(hit_vertices)
                        output["nominal_polygon_lonlat"] = ";".join(
                            f"{v['lon']:.5f}:{v['lat']:.5f}" for v in hit_vertices)
                output["pointing_status"] = ("NOMINAL_HIT_"+"_".join(hits)) if hits else "NO_NOMINAL_RAY_INTERSECT"
            except Exception as exc:
                e = str(exc)
                output["ck_frame_transform_available"] = False
                output["pointing_status"] = "POINTING_UNAVAILABLE"
                output["pointing_error"] = e.split("SPICE(")[-1].split(")")[0] if "SPICE(" in e else e[:160]
            result.append(output)
            if i % 25 == 0:
                print(f"  Pointing: {i}/{len(rows)}")
    finally:
        spice.kclear()
    save_csv(output_csv, result)
    summary = {}
    for x in result:
        status = x["pointing_status"]
        summary[status] = summary.get(status, 0) + 1
    print("Pointing summary:", summary)
    return result

if __name__ == "__main__":
    # For direct execution prefer junocam_four_videos_v3_2.py settings.
    PROJECT_DIR = Path.home() / 'JunoCam_study'
    compute_catalogue(PROJECT_DIR, PROJECT_DIR/"spice/results_v3_1/image_positions.csv",
                      PROJECT_DIR/"spice/results_pointing_v3_2/pointing_catalogue.csv",
                      select_perijoves=[36], max_images_per_pass=0)
