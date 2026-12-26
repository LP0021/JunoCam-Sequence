"""JunoCam V3.2: rotation-locked chronology + nominal SPICE pointing + four videos.

File layout (all four Python files in the same progra folder):
    junocam_four_videos_v3_2.py       <- run this
    junocam_four_videos_v3.py         <- previous four-video/OpenCV/PyTorch code
    junocam_multi_location_v1_1.py  <- FFmpeg/image/CSV support
    junocam_v3_testing_1.py          <- validated rotation-only registration
    junocam_pointing_v1.py           <- genuine CK/FK/IK/SCLK ray intersections

Position-only data and nominal SPICE pointing are strictly separate.
JunoCam is pushframe; single IMAGE_TIME is NOT sufficient for accurate RGB
pixel geolocation. Official IK polygon corners are visualization-only.
All intermediate frames are synthetic, never time-stamped observations.
"""
from __future__ import annotations
import csv
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import junocam_four_videos_v3 as previous
import junocam_v3_testing_1 as testing
import junocam_pointing_v1 as pointing

# ================== IN-CODE CONFIGURATION (NO ARGPARSE) ===================
PROJECT_DIR = Path.home() / 'JunoCam_study'
POSITION_CSV = PROJECT_DIR / "spice/results_v3_1/image_positions.csv"
OUTPUT_DIR = PROJECT_DIR / "spice/results_ml_v3_2"

# For first successful test, [36] then [] for the complete mission.
SELECT_PERIJOVES = [36]
MAX_IMAGES_PER_PASS = 0      # 0 = all observations in each selected perijove
MAX_SPACECRAFT_PASSES = 0   # 0 = all selected passes
SIZE = 1024                 # 512 quick check; 1024 normal; 1600 full detail
FPS = 24
INTERMEDIATE_FRAMES = 3     # Increase to 15 only after confirming registration
VIDEO_CRF = 17
MAX_FLOW_GAP_HOURS = 8

# Registration: estimate rotation only from ORIGINAL images, independent
# visible-mask centring. Never accumulate scale or image-space translation.
REGISTRATION_SIZE = 640
CANVAS_SCALE = 0.76
MAX_REFERENCE_CANDIDATES = 3
RESET_AFTER_FAILURES = 2
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.22
MAX_RMSE_PX = 6
SAVE_ALL_STABILIZED_FRAMES = True
SAVE_INTERPOLATED_FRAME_PNGS = False

# More ambitious location test; still reject unsupported visual matches.
RENDER_LOCATIONS = True
MAX_BINS_TO_EVALUATE = 80      # 0 = all bins
MAX_LOCATION_SEQUENCES = 6    # 0 = all accepted bins
MAX_IMAGES_PER_BIN = 0
MAX_LOCATION_ANCHORS = 6
MIN_LOCATION_DISTINCT_PERIJOVES = 2
MIN_LOCATION_REF_MASK_OVERLAP = 0.10
MIN_LOCATION_MATCH_INLIERS = 12
LOCATION_MAX_PAIR_GAP_DAYS = 3650
# Optional very approximate geographic screen from nominal CK rays; only when
# both have verified ray hits. This is NOT verified image footprint overlap.
USE_NOMINAL_POINTING_PREFILTER = False
MAX_NOMINAL_RAY_SEPARATION_DEG = 45.0

# Pointing is optional, but outputs explicit status for every observation.
# Run download_junocam_pointing_kernels.py first to enable this stage.
RUN_SPICE_POINTING = True
REQUIRE_POINTING_KERNELS = False  # True means stop if CK/IK/FK/SCLK missing
MAX_FOV_BOUNDARY_RAYS = 16

# Four outputs: 2 OpenCV baseline + 2 PyTorch when OPAL checkpoint is available.
# If no checkpoint exists, TRAIN_OPAL_IF_NO_CHECKPOINT uses local STSIC_reference.
RENDER_SPACECRAFT = True
RENDER_PYTORCH = True
TRAIN_OPAL_IF_NO_CHECKPOINT = True
RETRAIN_OPAL = False
REQUIRE_ML_CHECKPOINT = False  # True -> error, never masquerade as trained output

DRY_RUN = False
# ========================================================================


def save_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    print("Saved", path)


def mask_overlap(a, b):
    ma, mb = previous.core.mask_of(a)>0, previous.core.mask_of(b)>0
    return float(np.count_nonzero(ma & mb)/max(1,np.count_nonzero(ma)))


def angle_separation_deg(a_lat,a_lon,b_lat,b_lon):
    phi1,lam1,phi2,lam2=map(math.radians,[a_lat,a_lon,b_lat,b_lon])
    x=math.sin(phi1)*math.sin(phi2)+math.cos(phi1)*math.cos(phi2)*math.cos(lam1-lam2)
    return math.degrees(math.acos(max(-1.,min(1.,x))))


def nominal_rays_separation(a,b):
    try:
        if a.get("pointing_status", "").startswith("NOMINAL_HIT") and b.get("pointing_status", "").startswith("NOMINAL_HIT"):
            return angle_separation_deg(float(a["nominal_total_lat_deg"]),float(a["nominal_total_lon_deg"]),
                                        float(b["nominal_total_lat_deg"]),float(b["nominal_total_lon_deg"]))
    except (ValueError, KeyError, TypeError):
        pass
    return None


class RotationCentredStabilizer:
    """Only accumulate accepted pairwise IMAGE rotation; re-centre independently.

    Rejected camera translations and fitted scales are never accumulated.
    No mask-axis angle is used for final attitude or scientific coordinates.
    """
    def __init__(self, perijove):
        self.pj = perijove
        self.previous_accepted = []  # (downsampled original, accumulated angle)
        self.rotation = 0.
        self.bad = 0
        self.segment = 1
        self.rows = []

    def add(self, raw, record):
        small=cv2.resize(raw,(REGISTRATION_SIZE,REGISTRATION_SIZE),interpolation=cv2.INTER_AREA)
        if not self.previous_accepted:
            st={"status":"anchor", "matches":0,"inliers":0,"inlier_ratio":1.0,
                "rotation_deg":0.0, "scale":1., "segment":self.segment}
            self.previous_accepted=[(small,0.)]
        else:
            proposal=None; st={"status":"no_match"}
            for anchor_image,anchor_angle in reversed(self.previous_accepted[-MAX_REFERENCE_CANDIDATES:]):
                try:
                    estimate, quality=testing.match_pair(anchor_image,small)
                except cv2.error as exc:
                    estimate,quality={}, {"status":"opencv_error", "error":str(exc)[:120]}
                st=quality
                if estimate:
                    proposal=anchor_angle+estimate["angle"]
                    break
            if proposal is None:
                self.bad+=1
                if self.bad >= RESET_AFTER_FAILURES:
                    self.segment += 1
                    self.rotation = 0.
                    self.bad = 0
                    self.previous_accepted=[(small,0.)]
                    st["status"]="reset_after_registration_failure"
                else:
                    st["status"]="rejected_no_rotation_update"
            else:
                self.rotation=float(proposal)
                self.bad=0
                self.previous_accepted.append((small,self.rotation))
                st["status"]="orb_accepted"
            st["segment"]=self.segment
        # NB testing.put_centered has safe source-mask validation and clipping
        # control. It never retains raw pairwise translation or fitted scale.
        rendered, quality=testing.put_centered(raw,-self.rotation,1.,CANVAS_SCALE)
        if quality["status"]!="ok" or quality["clipped_fraction"]>testing.MAX_ALLOWED_CLIPPED_AREA:
            st["status"]="render_invalid_or_clipped"
            # Restore an independently centred frame; never propagate a bad pose.
            rendered,quality=testing.put_centered(raw,0.,1.,CANVAS_SCALE)
            self.segment+=1
            self.rotation=0.
            self.previous_accepted=[(small,0.)]
        row={"image_id":record.get("image_id", ""),"perijove":self.pj,
             "utc":record.get("utc", ""), "accumulated_image_rotation_deg":round(self.rotation,4),
             "applied_cv2_rotation_deg":round(-self.rotation,4),
             "canvas_centroid_offset_px":quality.get("center_px"),
             "clipped_fraction":quality.get("clipped_fraction"),
             "pointing_status":record.get("pointing_status", ""),
             "nominal_total_lon_deg":record.get("nominal_total_lon_deg", ""),
             "nominal_total_lat_deg":record.get("nominal_total_lat_deg", ""),
             "subspacecraft_lon_deg":record.get("east_longitude_deg", ""),
             "subspacecraft_lat_deg":record.get("planetocentric_latitude_deg", ""),
             **st}
        self.rows.append(row)
        if SAVE_ALL_STABILIZED_FRAMES or len(self.rows)==1:
            path=OUTPUT_DIR / "stabilized_originals" / f"PJ_{self.pj}" / (record.get("image_id", "frame")+".png")
            path.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(path),rendered)
        return rendered, st


def location_process(name,group,image_index):
    """Screen multi-perijove bins using rotation-only feature registration.

    A match has a valid texture transform and a minimum overlap of masked
    pixels in a COMMON DISPLAY CANVAS. This is NOT proof of geographic overlap.
    """
    unique={previous.core.ident(r):r for r in group}
    rows=list(unique.values())
    if not rows: return [],[],"empty"
    reference=next((r for r in rows if r.get("role")=="reference"), rows[0])
    selected=previous.core.sample_spread(rows,MAX_IMAGES_PER_BIN,anchor=reference)
    # Preserve first reference; remaining candidates nearest in time to any
    # accepted observation, not only nearest to original reference date.
    ordered=[reference]+sorted((r for r in selected if previous.core.ident(r)!=previous.core.ident(reference)),
                                key=lambda r:abs((previous.core.parse_utc(r["utc"])-previous.core.parse_utc(reference["utc"])).total_seconds()))
    reference_image=previous.read_frame(reference,image_index)
    ref_view,_=testing.put_centered(reference_image,0.,1.,CANVAS_SCALE)
    accepted=[]; logs=[]
    cache=OUTPUT_DIR/"aligned_keyframes"/name
    for i,r in enumerate(ordered):
        img=previous.read_frame(r,image_index)
        thumb=cv2.resize(img,(REGISTRATION_SIZE,REGISTRATION_SIZE),interpolation=cv2.INTER_AREA)
        if i==0:
            view=ref_view
            stats={"status":"reference","matches":0,"inliers":0,"inlier_ratio":1.,"mask_overlap":1.,"rotation_deg":0.,"reference_anchor_id":r["image_id"]}
            angle=0.
        else:
            view=None; angle=None
            stats={"status":"all_candidates_rejected","attempts":0}
            nearest=sorted(accepted,key=lambda a:abs((previous.core.parse_utc(a["row"]["utc"])-previous.core.parse_utc(r["utc"])).total_seconds()))
            for anchor in nearest[:MAX_LOCATION_ANCHORS]:
                gap=abs((previous.core.parse_utc(anchor["row"]["utc"])-previous.core.parse_utc(r["utc"])).total_seconds())/86400
                if gap>LOCATION_MAX_PAIR_GAP_DAYS:continue
                separation=nominal_rays_separation(anchor["row"],r)
                if USE_NOMINAL_POINTING_PREFILTER and separation is not None and separation>MAX_NOMINAL_RAY_SEPARATION_DEG:
                    stats={"status":"nominal_pointing_prefilter_reject","nominal_separation_deg":round(separation,3)}
                    continue
                estimate,quality=testing.match_pair(anchor["small"],thumb)
                stats={"attempts":stats.get("attempts",0)+1,"reference_anchor_id":anchor["row"]["image_id"],
                       "nominal_separation_deg":round(separation,3) if separation is not None else "", **quality}
                if not estimate or quality.get("inliers",0)<MIN_LOCATION_MATCH_INLIERS:continue
                proposed_angle=anchor["angle"]+estimate["angle"]
                candidate,render=testing.put_centered(img,-proposed_angle,1.,CANVAS_SCALE)
                overlap=mask_overlap(ref_view,candidate)
                stats["mask_overlap"]=round(overlap,4)
                stats["clipped_fraction"]=render.get("clipped_fraction",1.)
                if (render.get("status")!="ok" or overlap<MIN_LOCATION_REF_MASK_OVERLAP
                    or render.get("clipped_fraction",1.)>testing.MAX_ALLOWED_CLIPPED_AREA):
                    stats["status"]="insufficient_reference_overlap_or_clipping"
                    continue
                view=candidate;angle=proposed_angle
                stats["status"]="provisional_visual_chain_not_geolocated"
                stats["rotation_deg"]=round(-angle,4)
                break
        logs.append({"bin":name,"image_id":r["image_id"],"perijove":r.get("perijove",""),
                     "utc":r.get("utc",""),"pointing_status":r.get("pointing_status",""), **stats})
        if view is None: continue
        cache.mkdir(parents=True,exist_ok=True)
        dest=cache/(r["image_id"]+".png")
        cv2.imwrite(str(dest),view)
        if previous.SAVE_OVERLAY_PREVIEWS and i>0:
            out=OUTPUT_DIR/"overlays"/name/(r["image_id"]+".jpg")
            out.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(out),cv2.resize(cv2.addWeighted(ref_view,.5,view,.5,0),(512,512)))
        accepted.append({"row":r,"image_path":dest,"status":stats["status"],
                         "angle":angle,"small":thumb})
    accepted.sort(key=lambda a:a["row"]["utc"])
    distinct=len({str(a["row"].get("perijove", "")) for a in accepted})
    state="provisional_visual_only_not_geolocated" if len(accepted)>=2 and distinct>=MIN_LOCATION_DISTINCT_PERIJOVES else "registration_failed"
    return logs, accepted, state


def add_pointing_metadata(rows, bins, geom_rows):
    by_id={r["image_id"].upper():r for r in geom_rows if r.get("image_id")}
    fields=("pointing_status","nominal_total_lon_deg","nominal_total_lat_deg",
            "nominal_green_lon_deg","nominal_green_lat_deg","nominal_polygon_hits")
    for collection in [rows]+list(bins.values()):
        for r in collection:
            info=by_id.get(str(r.get("image_id", "")).upper())
            if info:
                for k in fields:
                    r[k]=info.get(k, "")
            else:
                r["pointing_status"]="NOT_COMPUTED"
    return rows,bins


def configure_previous():
    overrides={
        "PROJECT_DIR":PROJECT_DIR,"IMAGE_DIR":PROJECT_DIR/"images",
        "SPICE_RESULTS":PROJECT_DIR/"spice/results_v3_1",
        "OPAL_DIR":PROJECT_DIR/"STSIC_reference", "OUTPUT_DIR":OUTPUT_DIR,
        "SELECT_PERIJOVES":SELECT_PERIJOVES,"MAX_IMAGES_PER_PASS":MAX_IMAGES_PER_PASS,
        "MAX_SPACECRAFT_PASSES":MAX_SPACECRAFT_PASSES,"SIZE":SIZE,"FPS":FPS,
        "INTERMEDIATE_FRAMES":INTERMEDIATE_FRAMES,"VIDEO_CRF":VIDEO_CRF,
        "MAX_FLOW_GAP_HOURS":MAX_FLOW_GAP_HOURS,"MAX_FLOW_CALC_SIZE":min(SIZE,1024),
        "MAX_BINS_TO_EVALUATE":MAX_BINS_TO_EVALUATE,
        "MAX_LOCATION_SEQUENCES":MAX_LOCATION_SEQUENCES,"MAX_IMAGES_PER_BIN":MAX_IMAGES_PER_BIN,
        "MIN_DISTINCT_PERIJOVES":MIN_LOCATION_DISTINCT_PERIJOVES,
        "LOCATION_MAX_ANCHORS":MAX_LOCATION_ANCHORS,
        "RENDER_PYTORCH":RENDER_PYTORCH,
        "TRAIN_OPAL_IF_NO_CHECKPOINT":TRAIN_OPAL_IF_NO_CHECKPOINT,
        "RETRAIN_OPAL":RETRAIN_OPAL,"REQUIRE_ML_CHECKPOINT":REQUIRE_ML_CHECKPOINT,
        "RENDER_SPACECRAFT":RENDER_SPACECRAFT,"RENDER_LOCATIONS":RENDER_LOCATIONS,
        "SAVE_INTERPOLATED_FRAME_PNGS":SAVE_INTERPOLATED_FRAME_PNGS,
        "DRY_RUN":DRY_RUN,
        "MODEL_CHECKPOINT":OUTPUT_DIR/"opal_visual_interpolation_v2.pt",
    }
    for name,value in overrides.items():setattr(previous,name,value)
    previous.configure_core()
    testing.IMAGE_SIZE=SIZE
    testing.MIN_INLIERS=MIN_INLIERS
    testing.MIN_INLIER_FRACTION=MIN_INLIER_RATIO
    testing.MAX_INLIER_RMSE_PX=MAX_RMSE_PX
    previous.SpacecraftStabilizer=RotationCentredStabilizer
    previous.process_location=location_process



def plot_diagnostics(geom_rows):
    """Generate review plots; NEVER promote nominal rays to actual PNG footprints."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib unavailable; plots skipped")
        return
    from collections import defaultdict
    by_pj=defaultdict(list)
    for r in geom_rows:
        by_pj[str(r.get("perijove", ""))].append(r)
    for pj,records in list(by_pj.items())[:8]:
        records=sorted(records,key=lambda r:r.get("utc", ""))
        def vector(field):
            arr=[]
            for r in records:
                try:arr.append(float(r.get(field,"")))
                except (ValueError,TypeError):arr.append(float("nan"))
            return np.array(arr,dtype=float)
        sub_lat=vector("subpoint_lat_deg")
        sub_lon=vector("subpoint_lon_deg")
        ray_lat=vector("nominal_green_lat_deg")
        ray_lon=vector("nominal_green_lon_deg")
        if not np.any(np.isfinite(sub_lat)):continue
        x=np.arange(len(records))
        fig,axs=plt.subplots(2,1,figsize=(11,7),sharex=True,constrained_layout=True)
        axs[0].plot(x,sub_lat,"o-",label="Subspacecraft ellipsoid subpoint")
        axs[0].plot(x,ray_lat,"x--",label="Nominal green-band single-epoch intercept")
        axs[0].set_ylabel("Planetocentric latitude (degrees)")
        axs[0].legend(fontsize=8);axs[0].grid(alpha=.25)
        axs[1].plot(x,sub_lon,"o-",label="Subspacecraft east longitude")
        axs[1].plot(x,ray_lon,"x--",label="Nominal green-band east longitude")
        axs[1].set_ylabel("East longitude (degrees)")
        axs[1].set_xlabel("Observation index (original UTC stored in CSV)")
        axs[1].grid(alpha=.25);axs[1].legend(fontsize=8)
        fig.suptitle(f"PJ {pj} — spacecraft position vs nominal JunoCam pointing")
        fig.text(.5,.005,"Nominal IK ray at one epoch; NOT verified mapprojected PNG centre or pixel footprint",ha="center",fontsize=9)
        out=OUTPUT_DIR/f"PJ_{pj}_pointing_vs_subpoint.png"
        fig.savefig(out,dpi=140);plt.close(fig)
    stab=OUTPUT_DIR/"spacecraft_stabilization_v2_2.csv"
    if stab.exists():
        data=pointing.load_csv(stab)
        by=defaultdict(list)
        for r in data:by[str(r.get("perijove", ""))].append(r)
        for pj,rs in list(by.items())[:8]:
            t=np.arange(len(rs))
            def to_float(key):
                try:return np.array([float(r.get(key,"nan")) for r in rs])
                except (ValueError,TypeError):return np.full(len(rs),np.nan)
            fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True,constrained_layout=True)
            axs[0].plot(t,to_float("applied_cv2_rotation_deg"),".-")
            axs[0].set_ylabel("Image-space correction (deg)")
            axs[1].plot(t,to_float("canvas_centroid_offset_px"),".-")
            axs[1].set_ylabel("Display-mask offset (px)")
            axs[1].set_xlabel("Original observation index")
            for a in axs:a.grid(alpha=.25)
            fig.suptitle(f"PJ {pj} — visual registration diagnostic (not CK attitude)")
            fig.savefig(OUTPUT_DIR/f"PJ_{pj}_rotation_registration.png",dpi=140)
            plt.close(fig)


def main():
    if SIZE < 64 or SIZE % 2:raise ValueError("SIZE must be an even integer >=64")
    configure_previous()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows,bins=previous.core.read_inputs()
    pointing_csv = OUTPUT_DIR / "pointing_catalogue.csv"
    # Don't require pointing to render image-only baseline. Missing CK is recorded.
    geometry=[]
    if RUN_SPICE_POINTING:
        try:
            geometry=pointing.compute_catalogue(PROJECT_DIR,POSITION_CSV,pointing_csv,
                          select_perijoves=SELECT_PERIJOVES,
                          max_images_per_pass=MAX_IMAGES_PER_PASS,
                          max_boundary_rays=MAX_FOV_BOUNDARY_RAYS)
        except (FileNotFoundError, RuntimeError) as exc:
            if REQUIRE_POINTING_KERNELS:raise
            print("Pointing stage skipped:",exc)
            geometry=[{**r,"pointing_status":"KERNELS_MISSING_NO_FOOTPRINT"} for r in pointing.load_csv(POSITION_CSV)]
            save_csv(pointing_csv,geometry)
    if geometry:
        rows,bins=add_pointing_metadata(rows,bins,geometry)
    images=previous.core.scan_images()
    print(f"JunoCam V3.2: {len(rows)} timestamps, {len(images)} images, {len(bins)} candidate bins")
    previous.write_csv("study_configuration_v3_2.csv", [
        {"size":SIZE,"fps":FPS,"interpolation":INTERMEDIATE_FRAMES,
         "selected_perijoves":str(SELECT_PERIJOVES),"max_images_per_pass":MAX_IMAGES_PER_PASS,
         "max_bins":MAX_BINS_TO_EVALUATE,"pointing_kernel_rows":len(geometry),
         "orientation_method":"ORB rotation only + independent mask-centre; NOT CK attitude"}])
    movies,fits,notes=previous.opal_sources()
    previous.inventory_opal(movies,fits,notes)
    if not DRY_RUN:
        previous.fits_map_previews(fits)
    if RENDER_PYTORCH and not DRY_RUN and (RETRAIN_OPAL or (TRAIN_OPAL_IF_NO_CHECKPOINT and not previous.MODEL_CHECKPOINT.exists())):
        previous.train_opal_visual_model(movies,fits)
    model=previous.V2ML() if (RENDER_PYTORCH and not DRY_RUN) else type("NoML",(),{"ok":False})()
    if RENDER_PYTORCH and not model.ok:
        message="OPAL PyTorch checkpoint unavailable: no ML-labelled MP4s will be written."
        if REQUIRE_ML_CHECKPOINT:raise RuntimeError(message)
        print("WARNING:",message)
    if RENDER_SPACECRAFT:previous.render_spacecraft(rows,images,model)
    if RENDER_LOCATIONS:previous.render_locations(bins,images,model)
    plot_diagnostics(geometry)
    print("V3.2 completed. Inspect pointing_catalogue.csv, stabilization CSV, and location scores.")

if __name__=="__main__":main()
