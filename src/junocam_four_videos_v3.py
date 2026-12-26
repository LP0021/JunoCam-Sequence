"""JunoCam V3 — mask-guided stabilised chronology, multi-location / OPAL PyTorch experiment.

Run from VS Code without arguments. Bundled with junocam_multi_location_v1_1.py
as the numerical / FFmpeg compatibility module. JunoCam source images and SPICE
CSV catalogues remain in the user's project directory.

Outputs (if an OPAL-trained checkpoint is available):
    spacecraft_baseline.mp4, spacecraft_pytorch.mp4,
    locations_baseline.mp4, locations_pytorch.mp4.

Scientific warning: JunoCam pixel coordinates are NOT georeferenced by this script.
A visual match, contour, or SPICE-derived spacecraft XYZ coincidence does not prove
shared latitude/longitude. Video interpolation is synthetic, not an observation.
An OPAL animation frame's presentation timestamp is NOT its observing timestamp.
"""
from __future__ import annotations

import csv
import math
import random
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import junocam_multi_location_v1_1 as core

# ============================== USER SETTINGS ==============================
PROJECT_DIR = Path.home() / 'JunoCam_study'
IMAGE_DIR = PROJECT_DIR / "images"  # recursive: .../632-ImageSet/ImageSet/
SPICE_RESULTS = PROJECT_DIR / "spice" / "results_v3_1"
ROTATION_CSV = PROJECT_DIR / "spice" / "results_v4_rotation_alignment" / "jupiter_rotation_cycles.csv"
OPAL_DIR = PROJECT_DIR / "STSIC_reference"  # OPAL MP4 + FITS and READMEs
OUTPUT_DIR = PROJECT_DIR / "spice" / "results_ml_v3"

# Full mission and image selection — 0 = no limit.
SELECT_PERIJOVES = []        # []=all, e.g. [32, 36] for a test
MAX_SPACECRAFT_PASSES = 0    # 0=all perijoves
MAX_IMAGES_PER_PASS = 0     # 0=all images (including PJ36's full sequence)
SELECT_BIN_NAMES = []       # []=auto ranked by distinct perijoves
MAX_BINS_TO_EVALUATE = 100   # 0=all (can be very expensive)
MAX_LOCATION_SEQUENCES = 6  # 0=all accepted location bins
MAX_IMAGES_PER_BIN = 0     # 0=all; or e.g. 10 for test
MIN_DISTINCT_PERIJOVES = 2
MIN_VERIFIED_VISUAL_IMAGES = 2

# If all candidate registrations fail, produce a clearly labelled screening
# movie (not a geographically aligned timelapse), so the location hypothesis
# can still be inspected. A screening ML movie normally resembles its baseline
# because long-gap optical flow is deliberately disabled.
SCREENING_FALLBACK = True
MAX_SCREENING_LOCATIONS = 2
MAX_SCREENING_IMAGES = 8

# Video geometry and colour. 1600 uses native 1600x1600 PNG pixels.
SIZE = 1600                   # 512 quick test; 1024 or 1600 quality
FPS = 24
INTERMEDIATE_FRAMES = 15     # 0 disables inserted images
VIDEO_CRF = 17               # lower is visually higher quality
SATURATION = 1.20
CONTRAST = 1.10
CLARITY = 0.12
SHARPEN = 0.50
MASK_THRESHOLD = 12
FFMPEG = "ffmpeg"             # full executable path accepted
SECTION_TITLE_SECONDS = 0.7
MAX_FLOW_GAP_HOURS = 8.0      # no fake optical flow across multi-week orbits
LONG_GAP_MODE = "cut"        # "cut" is scientifically clearer than fade
SPACECRAFT_SHORT_GAP_MODE = "flow"  # "flow" or "fade"
MAX_FLOW_CALC_SIZE = 1024    # use 1600 for full-res flow; 640 for faster test

# Image-only registration for hypothesis screening, never geographic proof.
REGISTRATION_SIZE = 800     # ORB feature search on resized copies
MIN_INLIERS = 9
MIN_INLIER_RATIO = 0.15
MIN_OVERLAP = 0.10
MIN_SCALE = 0.45
MAX_SCALE = 2.20
SAVE_OVERLAY_PREVIEWS = True
SAVE_ALIGNED_KEYFRAMES = True

# V2.2: Stabilize spacecraft images BEFORE optical-flow interpolation.
# This is a visual registration, NOT a SPICE camera solution.
STABILIZE_SPACECRAFT = True
# V3: mask-derived orientation is a candidate IMAGE transformation, never attitude.
ENABLE_MASK_ROTATION_PRIOR = True
MASK_PRIOR_MAX_ROTATION_DEG = 65.0
MASK_PRIOR_MIN_ANISOTROPY = 1.18
SAVE_EVERY_N_STABILIZED = 8   # 0 disables; saves actual keyframes, not interpolations
SAVE_INTERPOLATED_FRAME_PNGS = False  # expensive at 1600 pixels
# V3: compare prospective location images to recently accepted aligned neighbours.
LOCATION_MULTI_ANCHOR = True
LOCATION_MAX_ANCHORS = 5
LOCATION_MAX_SPAN_DAYS_FOR_FLOW = 0.33 # 8 hours; overrides only where needed
LOCATION_REQUIRE_GEOMETRIC_OVERLAP = True
LOCATION_MIN_REFERENCE_OVERLAP = 0.08
LOCATION_MAX_PAIR_GAP_DAYS = 3650 # discovery bound; does not authorize optical flow

STABILIZATION_METHOD = "orb"         # "orb" with phase-correlation fallback
STABILIZATION_MIN_INLIERS = 10
STABILIZATION_MIN_INLIER_RATIO = 0.17
STABILIZATION_MAX_ROTATION_DEG = 45.0
STABILIZATION_MIN_SCALE = 0.70
STABILIZATION_MAX_SCALE = 1.40
STABILIZATION_MAX_SHIFT_FRACTION = 0.50
STABILIZATION_CANVAS_SCALE = 0.88  # leave margin for camera roll and translation
STABILIZATION_RESET_AFTER_FAILURES = 3
SAVE_STABILIZATION_PREVIEWS = True
MAX_STABILIZATION_PREVIEWS = 30
# Location diagnosis: currently single-anchor ORB matching is extremely sparse.
# Preserve the conservative location acceptance rule until geographic footprints exist.

# OPAL: animation MP4s support VISUAL interpolation training. FITS maps are
# inventoried and compared in System III coordinates where compatible;
# mosaic map intervals are NOT per-pixel exposure times.
TRAIN_OPAL_IF_NO_CHECKPOINT = True
RETRAIN_OPAL = False
MODEL_CHECKPOINT = OUTPUT_DIR / "opal_visual_interpolation_v2.pt"
TRAIN_IMAGE_SIZE = 192       # independent of full video resolution
TRAIN_EPOCHS = 2
TRAIN_MAX_VIDEOS = 6
TRAIN_FRAMES_PER_VIDEO = 45
TRAIN_MAX_TRIPLETS = 120
VALIDATION_MAX_TRIPLETS = 24
TRAIN_BATCH_SIZE = 4
TRAIN_LEARNING_RATE = 0.0005
ML_RESIDUAL_STRENGTH = 1.0
MAX_FITS_PAIRS = 6
TRAIN_FITS_GEOMETRY_EXAMPLES = 16  # optional synthetic known transforms; TRAIN ONLY, not atmospheric motion

# Control execution and cost.
RENDER_SPACECRAFT = True
RENDER_LOCATIONS = True
RENDER_PYTORCH = True
REQUIRE_ML_CHECKPOINT = False   # True: error if no ML; False: baseline only
MAKE_FRAME_COMPARISON_PNGS = True
COMPARISON_EVERY_N_FRAMES = 240
MAX_COMPARISON_PNGS = 12
OVERWRITE_OUTPUT = True
DRY_RUN = False
SEED = 42
# ========================================================================


def configure_core():
    for key, value in {
        "PROJECT_DIR": PROJECT_DIR, "IMAGE_DIR": IMAGE_DIR,
        "SPICE_RESULTS": SPICE_RESULTS,
        "POSITIONS_CSV": SPICE_RESULTS / "image_positions.csv",
        "BINS_CSV": SPICE_RESULTS / "candidate_bins_members.csv",
        "ROTATION_CSV": ROTATION_CSV, "OUTPUT_DIR": OUTPUT_DIR,
        "SIZE": SIZE, "FPS": FPS, "INTERMEDIATE_FRAMES": INTERMEDIATE_FRAMES,
        "VIDEO_CRF": VIDEO_CRF, "SATURATION": SATURATION,
        "CONTRAST": CONTRAST, "CLARITY": CLARITY, "SHARPEN": SHARPEN,
        "MASK_THRESHOLD": MASK_THRESHOLD, "FFMPEG": FFMPEG,
        "SECTION_TITLE_SECONDS": SECTION_TITLE_SECONDS,
        "MAX_FLOW_GAP_HOURS": MAX_FLOW_GAP_HOURS,
        "LONG_GAP_MODE": LONG_GAP_MODE,
        "OVERWRITE_OUTPUT": OVERWRITE_OUTPUT, "DRY_RUN": DRY_RUN,
        "ENABLE_PYTORCH_COMPARISON": RENDER_PYTORCH,
        "PYTORCH_CHECKPOINT": MODEL_CHECKPOINT,
        "ML_RESIDUAL_STRENGTH": ML_RESIDUAL_STRENGTH,
    }.items():
        setattr(core, key, value)


def write_csv(filename, records, fields=None):
    p=OUTPUT_DIR/filename
    if fields is None:
        fields=list(dict.fromkeys(k for r in records for k in r)) if records else ["status"]
    core.save_csv(p, records, fields)


def source_utc(dt):
    return core.parse_utc(dt).strftime("%Y-%m-%d %H:%M:%S UTC")


def read_frame(record, image_index):
    p=core.resolve_path(record,image_index)
    if p is None:
        raise FileNotFoundError(record.get("image_id", "unknown"))
    frame=core.read_scaled(p)
    return core.enhance(frame,core.mask_of(frame))


def resize_training_frame(image, size):
    h,w=image.shape[:2]
    fac=min(size/max(1,w),size/max(1,h))
    nw=max(2,int(round(w*fac))); nh=max(2,int(round(h*fac)))
    resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if fac<1 else cv2.INTER_LINEAR)
    canvas=np.zeros((size,size,3),np.uint8)
    y=(size-nh)//2;x=(size-nw)//2
    canvas[y:y+nh,x:x+nw]=resized
    return canvas


def opal_sources():
    if not OPAL_DIR.is_dir():
        print("OPAL directory does not exist:",OPAL_DIR)
        return [],[],[]
    allp=[p for p in OPAL_DIR.rglob("*") if p.is_file()]
    movies=sorted(p for p in allp if p.suffix.lower() in {".mp4",".mov",".avi",".mkv"})
    fits=sorted(p for p in allp if p.name.lower().endswith((".fits",".fit",".fits.gz",".fz")))
    notes=sorted(p for p in allp if p.suffix.lower()==".txt" and "readme" in p.name.lower())
    return movies,fits,notes


def inventory_opal(movies,fits,notes):
    rows=[]
    for p in movies:
        cap=cv2.VideoCapture(str(p))
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        rows.append({"kind":"animation_mp4","path":str(p),"frames":frames,
                     "fps":fps,"utc_semantics":"rendering frame; NOT exposure time"})
    for p in fits:
        meta={"kind":"fits_map","path":str(p),"frames":"","fps":"",
              "utc_semantics":"mosaic observation window; NOT per-pixel time"}
        try:
            from astropy.io import fits as afits
            with afits.open(p,memmap=False) as hdul:
                h=hdul[0].header
                meta.update(filter=str(h.get("FILTER","")),date_obs=str(h.get("DATE-OBS","")))
        except ImportError:
            meta["note"]="install astropy to inspect FITS"
        except Exception as exc:
            meta["note"]=str(exc)[:180]
        rows.append(meta)
    for p in notes:
        rows.append({"kind":"readme","path":str(p),"utc_semantics":"observation windows only"})
    write_csv("opal_source_inventory.csv",rows)
    write_csv("opal_2015_map_windows.csv",[
        {"map":"A", "first_utc":"2015-01-19T02:00:00Z","last_utc":"2015-01-19T12:30:00Z",
         "semantics":"window only; no per-pixel exposure times"},
        {"map":"B", "first_utc":"2015-01-19T15:00:00Z","last_utc":"2015-01-19T23:40:00Z",
         "semantics":"window only; no per-pixel exposure times"},
    ])
    print(f"OPAL inventory: {len(movies)} videos, {len(fits)} FITS, {len(notes)} readmes")


def fits_map_previews(fits_paths):
    """FITS A/B diagnostic ONLY, not a per-pixel scientific time validation."""
    if not fits_paths or MAX_FITS_PAIRS<=0: return
    try:
        from astropy.io import fits as afits
    except ImportError:
        print("Optional FITS previews skipped: install astropy")
        return
    indexed=defaultdict(dict)
    for p in fits_paths:
        s=p.name.lower()
        fil=re.search(r"(f\d{3,4}[a-z]|fq\d{3,4}[a-z])",s)
        # Restrict pairs to identical filter and map year. Do not pair random bands.
        # Actual MAST OPAL filename: jupiter-2015a_f631n_v2_globalmap.fits
        # (2015a = first rotation, 2015b = second rotation).
        epoch=re.search(r"jupiter[-_](20\d{2})([a-z])(?=[_-])",s)
        if fil and epoch and epoch.group(2) in ("a","b"):
            indexed[(epoch.group(1),fil.group(1).upper())][epoch.group(2).upper()]=p
    rows=[]; saved=0
    for (year,filter_id),mapped in sorted(indexed.items()):
        if saved>=MAX_FITS_PAIRS: break
        if not all(k in mapped for k in ("A","B")):continue
        try:
            arrays=[]
            for k in ("A","B"):
                with afits.open(mapped[k],memmap=False) as hdul:
                    arr=next((np.asarray(h.data,dtype=np.float32) for h in hdul if h.data is not None),None)
                if arr is None:raise ValueError("no image HDU")
                while arr.ndim>2: arr=arr[0]
                arrays.append(arr)
            if arrays[0].shape!=arrays[1].shape:
                raise ValueError("Map dimensions differ; cannot compare pixels")
            def render(arr):
                finite=arr[np.isfinite(arr)]
                lo,hi=np.percentile(finite,[2,98]) if finite.size else (0,1)
                out=np.clip((np.nan_to_num(arr,nan=lo)-lo)/(max(1e-8,hi-lo))*255,0,255).astype(np.uint8)
                return cv2.resize(out,(512,256),interpolation=cv2.INTER_AREA)
            aa,bb=map(render,arrays)
            display=np.hstack([aa,bb,cv2.absdiff(aa,bb)])
            out=OUTPUT_DIR/"opal_fits_diagnostics"/f"{year}_{filter_id}_maps_A_B.png"
            out.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(out),display)
            rows.append({"year":year,"filter":filter_id,"map_a":str(mapped["A"]),
                         "map_b":str(mapped["B"]),"preview":str(out),
                         "assumption":"pixels share same System III grid; verify FITS header WCS"})
            saved+=1
        except Exception as exc:
            rows.append({"year":year,"filter":filter_id,"error":str(exc)[:180]})
    write_csv("opal_fits_comparison.csv",rows)


def extract_train_frames(movie, count, size):
    cap=cv2.VideoCapture(str(movie)); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total<12:
        cap.release(); return []
    steps=np.unique(np.linspace(0,total-1,min(total,count),dtype=int))
    frames=[]
    for k in steps:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(k))
        ok,im=cap.read()
        if ok:frames.append((int(k),resize_training_frame(im,size)))
    cap.release()
    return frames


def training_triplets(frames):
    out=[]
    for i in range(len(frames)-4):
        for step in (2,3,4):
            j=i+step
            if j>=len(frames):continue
            center=i+step//2
            out.append((frames[i],frames[center],frames[j]))
    return out


def training_data(movies):
    rng=random.Random(SEED)
    groups=[]
    for p in movies[:TRAIN_MAX_VIDEOS]:
        frames=extract_train_frames(p,TRAIN_FRAMES_PER_VIDEO,TRAIN_IMAGE_SIZE)
        if len(frames)>=12:groups.append((p,frames))
    if not groups:return [],[],"no_videos"
    if len(groups)>=2:
        rng.shuffle(groups)
        validation=training_triplets(groups[0][1])
        training=[trip for _,frames in groups[1:] for trip in training_triplets(frames)]
        split="held_out_video"
    else:
        _,frames=groups[0]
        boundary=int(len(frames)*0.70)
        # Gap avoids nearly identical neighbouring triplets crossing split.
        training=training_triplets(frames[:max(0,boundary-4)])
        validation=training_triplets(frames[min(len(frames),boundary+4):])
        split="one_video_nonoverlapping_blocks_weak_validation"
    rng.shuffle(training);rng.shuffle(validation)
    return training[:TRAIN_MAX_TRIPLETS], validation[:VALIDATION_MAX_TRIPLETS],split


def flow_interpolated(a,b,t,flow_size=None):
    """Bidirectional Farneback at controlled resolution, upsample displacement."""
    h,w=a.shape[:2]
    step=min(h,w,flow_size or MAX_FLOW_CALC_SIZE)
    if step<min(h,w):
        ta=cv2.resize(a,(step,step),interpolation=cv2.INTER_AREA)
        tb=cv2.resize(b,(step,step),interpolation=cv2.INTER_AREA)
    else: ta,tb=a,b
    g0=cv2.cvtColor(ta,cv2.COLOR_BGR2GRAY)
    g1=cv2.cvtColor(tb,cv2.COLOR_BGR2GRAY)
    common=(core.mask_of(ta)>0)&(core.mask_of(tb)>0)
    g0=np.where(common,g0,0).astype(np.uint8)
    g1=np.where(common,g1,0).astype(np.uint8)
    kw=dict(pyr_scale=.5,levels=4,winsize=25,iterations=3,poly_n=7,poly_sigma=1.5,flags=0)
    fwd=cv2.calcOpticalFlowFarneback(g0,g1,None,**kw)
    rev=cv2.calcOpticalFlowFarneback(g1,g0,None,**kw)
    if fwd.shape[:2]!=(h,w):
        fwd=cv2.resize(fwd,(w,h),interpolation=cv2.INTER_LINEAR)
        rev=cv2.resize(rev,(w,h),interpolation=cv2.INTER_LINEAR)
        fwd[:,:,0]*=w/step;fwd[:,:,1]*=h/step
        rev[:,:,0]*=w/step;rev[:,:,1]*=h/step
    return fwd,rev


def flow_render(a,b,t,flow):
    if flow is None:return cv2.addWeighted(a,1-t,b,t,0)
    fwd,rev=flow
    h,w=a.shape[:2]
    xx,yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    wa=cv2.remap(a,xx-t*fwd[:,:,0],yy-t*fwd[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    wb=cv2.remap(b,xx-(1-t)*rev[:,:,0],yy-(1-t)*rev[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    ma=cv2.remap(core.mask_of(a),xx-t*fwd[:,:,0],yy-t*fwd[:,:,1],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    mb=cv2.remap(core.mask_of(b),xx-(1-t)*rev[:,:,0],yy-(1-t)*rev[:,:,1],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    out=cv2.addWeighted(wa,1-t,wb,t,0)
    out[ma&~mb]=wa[ma&~mb];out[mb&~ma]=wb[mb&~ma];out[~(ma|mb)]=0
    return out



def synthetic_fits_geometry_samples(paths, limit):
    """Construct known geometric motion from OPAL FITS mapped textures.

    This helps the visual network learn artifact recovery; it is not a measured
    atmospheric-motion series, and is NEVER added to scientific validation.
    """
    if not paths or limit<=0:return []
    try:
        from astropy.io import fits as afits
    except ImportError:
        print("FITS geometry augmentation skipped: install astropy")
        return []
    rng=np.random.default_rng(SEED)
    examples=[]
    for p in paths[:min(len(paths),4)]:
        try:
            with afits.open(p,memmap=False) as hdul:
                arr=next((np.asarray(h.data,dtype=np.float32) for h in hdul if h.data is not None),None)
            if arr is None:continue
            while arr.ndim>2:arr=arr[0]
            arr=cv2.resize(arr,(TRAIN_IMAGE_SIZE,TRAIN_IMAGE_SIZE),interpolation=cv2.INTER_AREA)
            good=arr[np.isfinite(arr)]
            if len(good)<TRAIN_IMAGE_SIZE*TRAIN_IMAGE_SIZE*.2:continue
            low,high=np.percentile(good,[3,98])
            gray=np.clip((np.nan_to_num(arr,nan=low)-low)*255/max(1e-6,high-low),0,255).astype(np.uint8)
            image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            for _ in range(max(1,limit//min(len(paths),4))):
                shift=rng.uniform(2,7)
                theta=float(rng.uniform(-3,3))
                mat=cv2.getRotationMatrix2D((TRAIN_IMAGE_SIZE/2,TRAIN_IMAGE_SIZE/2),theta,1)
                a_mat=mat.copy();b_mat=mat.copy()
                a_mat[:,2]+=(-shift,shift*.5)
                b_mat[:,2]+=(shift,-shift*.5)
                a=cv2.warpAffine(image,a_mat,(TRAIN_IMAGE_SIZE,TRAIN_IMAGE_SIZE),borderMode=cv2.BORDER_CONSTANT)
                b=cv2.warpAffine(image,b_mat,(TRAIN_IMAGE_SIZE,TRAIN_IMAGE_SIZE),borderMode=cv2.BORDER_CONSTANT)
                examples.append(((0,a),(1,image.copy()),(2,b)))
                if len(examples)>=limit:break
        except Exception as e:
            print("Synthetic FITS augmentation skipped for",p.name,type(e).__name__)
        if len(examples)>=limit:break
    return examples

def train_opal_visual_model(movies,fits_paths):
    try:import torch
    except ImportError as exc:raise RuntimeError("Install PyTorch first: py -m pip install torch") from exc
    train,val,split=training_data(movies)
    geometry_examples=synthetic_fits_geometry_samples(fits_paths,TRAIN_FITS_GEOMETRY_EXAMPLES)
    if geometry_examples:
        train.extend(geometry_examples)
        print("Additional synthetic FITS geometry examples:",len(geometry_examples),"(training only)")
    if not train or not val:
        print("OPAL training not possible: need sufficiently long animation videos.")
        return False
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn=torch.nn
    class ResidualInterp(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(nn.Conv2d(10,24,5,padding=2),nn.ReLU(),
                nn.Conv2d(24,24,3,padding=1),nn.ReLU(),
                nn.Conv2d(24,16,3,padding=1),nn.ReLU(),
                nn.Conv2d(16,3,3,padding=1),nn.Tanh())
        def forward(self,x):return (x[:,6:9]+.15*self.net(x)).clamp(0,1)
    def encode(entries):
        xs=[];ys=[]
        for ((ia,a),(im,truth),(ib,b)) in entries:
            t=(im-ia)/max(1,(ib-ia))
            try:
                flow=flow_interpolated(a,b,t,flow_size=TRAIN_IMAGE_SIZE)
                baseline=flow_render(a,b,t,flow)
            except cv2.error:
                baseline=cv2.addWeighted(a,1-t,b,t,0)
            x=np.concatenate([a,b,baseline],axis=2).astype(np.float32)/255
            x=np.concatenate([x,np.full((*a.shape[:2],1),t,np.float32)],axis=2)
            xs.append(np.moveaxis(x,2,0));ys.append(np.moveaxis(truth.astype(np.float32)/255,2,0))
        return np.stack(xs),np.stack(ys)
    xtr,ytr=encode(train);xva,yva=encode(val)
    model=ResidualInterp().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=TRAIN_LEARNING_RATE)
    print(f"OPAL visual training: {len(xtr)} train {len(xva)} validation; {split}; device={device}")
    logs=[]; best=float("inf")
    for ep in range(1,TRAIN_EPOCHS+1):
        model.train(); perm=np.random.permutation(len(xtr)); losses=[]
        for start in range(0,len(perm),TRAIN_BATCH_SIZE):
            inds=perm[start:start+TRAIN_BATCH_SIZE]
            xx=torch.from_numpy(xtr[inds]).to(device);yy=torch.from_numpy(ytr[inds]).to(device)
            opt.zero_grad(set_to_none=True)
            loss=(model(xx)-yy).abs().mean();loss.backward();opt.step()
            losses.append(float(loss.item()))
        model.eval(); ml_vals=[]; base_vals=[]
        with torch.no_grad():
            for start in range(0,len(xva),TRAIN_BATCH_SIZE):
                xx=torch.from_numpy(xva[start:start+TRAIN_BATCH_SIZE]).to(device)
                yy=torch.from_numpy(yva[start:start+TRAIN_BATCH_SIZE]).to(device)
                ml_vals.append(float((model(xx)-yy).abs().mean().item()))
                base_vals.append(float((xx[:,6:9]-yy).abs().mean().item()))
        mv=float(np.mean(ml_vals));bv=float(np.mean(base_vals))
        logs.append({"epoch":ep,"train_mae":np.mean(losses),"ml_validation_mae":mv,
                     "opencv_validation_mae":bv,"split":split,
                     "timestamp_semantics":"MP4 presentation frames NOT telescope exposure times"})
        print(f"Epoch {ep}: train MAE={np.mean(losses):.5f}, validation ML={mv:.5f}, baseline={bv:.5f}")
        if mv<best:
            best=mv
            MODEL_CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model_state":model.state_dict(),"size":TRAIN_IMAGE_SIZE,
                        "split":split,"epoch":ep,"source_type":"OPAL_rendered_animation"}, MODEL_CHECKPOINT)
    write_csv("opal_training_validation.csv",logs)
    return MODEL_CHECKPOINT.is_file()


class V2ML:
    def __init__(self):
        self.ok=False
        if not RENDER_PYTORCH or not MODEL_CHECKPOINT.is_file():return
        import torch
        self.torch=torch
        self.dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck=torch.load(MODEL_CHECKPOINT,map_location=self.dev,weights_only=True)
        self.size=int(ck.get("size",TRAIN_IMAGE_SIZE))
        nn=torch.nn
        class ResidualInterp(nn.Module):
            def __init__(self):
                super().__init__()
                self.net=nn.Sequential(nn.Conv2d(10,24,5,padding=2),nn.ReLU(),
                    nn.Conv2d(24,24,3,padding=1),nn.ReLU(),
                    nn.Conv2d(24,16,3,padding=1),nn.ReLU(),
                    nn.Conv2d(16,3,3,padding=1),nn.Tanh())
            def forward(self,x):return (x[:,6:9]+.15*self.net(x)).clamp(0,1)
        self.model=ResidualInterp().to(self.dev)
        self.model.load_state_dict(ck["model_state"])
        self.model.eval();self.ok=True
        print("PyTorch model loaded:",MODEL_CHECKPOINT,"training size:",self.size)
    def apply(self,a,b,baseline,t):
        if not self.ok or t<=0 or t>=1:return baseline
        tiny=[cv2.resize(im,(self.size,self.size),interpolation=cv2.INTER_AREA) for im in (a,b,baseline)]
        x=np.concatenate(tiny,axis=2).astype(np.float32)/255
        x=np.concatenate([x,np.full((self.size,self.size,1),t,np.float32)],axis=2)
        xx=self.torch.from_numpy(np.moveaxis(x,2,0)[None].copy()).to(self.dev)
        with self.torch.inference_mode():
            y=self.model(xx)[0].cpu().numpy().transpose(1,2,0)
        correction=y-tiny[2].astype(np.float32)/255
        correction=cv2.resize(correction,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
        out=np.clip(baseline.astype(np.float32)+ML_RESIDUAL_STRENGTH*correction*255,0,255).astype(np.uint8)
        out[core.mask_of(baseline)==0]=0
        return out


def approximate_register(anchor,other):
    """Visual similarity only. Uses thumbnail ORB, warp original with full-res matrix."""
    s=min(REGISTRATION_SIZE,SIZE)
    aa=cv2.resize(anchor,(s,s),interpolation=cv2.INTER_AREA)
    bb=cv2.resize(other,(s,s),interpolation=cv2.INTER_AREA)
    ma=core.mask_of(aa);mb=core.mask_of(bb)
    orb=cv2.ORB_create(nfeatures=4500,fastThreshold=10)
    k0,d0=orb.detectAndCompute(cv2.cvtColor(aa,cv2.COLOR_BGR2GRAY),ma)
    k1,d1=orb.detectAndCompute(cv2.cvtColor(bb,cv2.COLOR_BGR2GRAY),mb)
    if d0 is None or d1 is None:return None,{"status":"no_descriptors"}
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d0,k=2)
    matches=[i for pair in pairs if len(pair)==2 for i,j in [pair] if i.distance<.75*j.distance]
    if len(matches)<4:return None,{"status":"insufficient_matches","matches":len(matches)}
    src=np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst=np.float32([k0[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
    mat,inlier=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3,
                                            maxIters=4000,confidence=.99)
    if mat is None or inlier is None:return None,{"status":"ransac_failed"}
    count=int(inlier.sum());ratio=count/len(matches)
    sc=math.hypot(mat[0,0],mat[0,1]); ang=math.degrees(math.atan2(mat[1,0],mat[0,0]))
    info={"status":"transform_rejected","matches":len(matches),"inliers":count,
          "inlier_ratio":round(ratio,3),"scale":round(sc,4),"rotation_deg":round(ang,2)}
    if count<MIN_INLIERS or ratio<MIN_INLIER_RATIO or not(MIN_SCALE<=sc<=MAX_SCALE):
        return None,info
    mat[:,2]*=SIZE/s
    aligned=cv2.warpAffine(other,mat,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    mask=core.mask_of(aligned)>0; refmask=core.mask_of(anchor)>0
    ov=float((mask&refmask).sum()/max(1,refmask.sum()))
    info["mask_overlap"]=round(ov,4)
    if ov<MIN_OVERLAP:
        info["status"]="low_overlap"
        return None,info
    info["status"]="provisional_visual_only_not_geolocated"
    return aligned,info



def affine_homogeneous(mat):
    H=np.eye(3,dtype=np.float64)
    H[:2,:]=np.asarray(mat,dtype=np.float64)
    return H


def mask_pose(image):
    """Principal axis and centroid of valid planetary pixels.

    This is IMAGE MASK geometry, not camera pointing or Jupiter rotation.
    The principal axis is ambiguous by 180 degrees and unreliable for
    approximately symmetric masks; never interpret as true spacecraft roll.
    """
    mask=core.mask_of(image)>0
    ys,xs=np.nonzero(mask)
    if len(xs)<100:return None
    xy=np.column_stack((xs,ys)).astype(np.float64)
    c=xy.mean(axis=0)
    cov=np.cov(xy,rowvar=False)
    vals,vecs=np.linalg.eigh(cov)
    major=vecs[:,int(vals.argmax())]
    theta=math.degrees(math.atan2(major[1],major[0])) % 180
    anisotropy=float(max(vals)/max(1e-12,min(vals)))
    return c,float(theta),anisotropy


def mask_prior(previous,current):
    """Guess current->previous rotation from masks (visual prior only)."""
    p0,p1=mask_pose(previous),mask_pose(current)
    if p0 is None or p1 is None:return None,None
    c0,a0,k0=p0;c1,a1,k1=p1
    if min(k0,k1)<MASK_PRIOR_MIN_ANISOTROPY:return None,None
    delta=((a0-a1+90)%180)-90
    if abs(delta)>MASK_PRIOR_MAX_ROTATION_DEG:return None,None
    scale=1.0 # footprint changes may not be caused by physical zoom
    M=cv2.getRotationMatrix2D(tuple(c1),float(delta),scale).astype(np.float64)
    moved=M[:,:2]@c1+M[:,2]
    M[:,2]+=c0-moved
    H=affine_homogeneous(M)
    return H,{"mask_prior_deg":round(delta,3),"mask_axis_ref_deg":round(a0,3),
              "mask_axis_current_deg":round(a1,3),"mask_anisotropy":round(min(k0,k1),3)}


def estimate_adjacent_camera_transform_orb(previous, current):
    """Map CURRENT raw pixels -> PREVIOUS raw pixels (similarity transform).

    ORB is computed on grayscale masks inside Jupiter, excluding the black sky.
    An optional phase correlation fallback estimates *translation only* when
    cloud feature matching is inconclusive; it is explicitly marked uncertain.
    """
    size=min(REGISTRATION_SIZE,previous.shape[0],previous.shape[1])
    small0=cv2.resize(previous,(size,size),interpolation=cv2.INTER_AREA)
    small1=cv2.resize(current,(size,size),interpolation=cv2.INTER_AREA)
    m0=core.mask_of(small0);m1=core.mask_of(small1)
    orb=cv2.ORB_create(nfeatures=7500,fastThreshold=6,scaleFactor=1.15)
    k0,d0=orb.detectAndCompute(cv2.cvtColor(small0,cv2.COLOR_BGR2GRAY),m0)
    k1,d1=orb.detectAndCompute(cv2.cvtColor(small1,cv2.COLOR_BGR2GRAY),m1)
    stats={"status":"insufficient_matches","matches":0,"inliers":0,"inlier_ratio":0.,
           "rotation_deg":0.,"scale":1.,"dx_px":0.,"dy_px":0.}
    if d0 is not None and d1 is not None and len(d0)>=4 and len(d1)>=4:
        groups=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d0,k=2)
        matches=[p for pair in groups if len(pair)==2 for p,q in [pair] if p.distance<.78*q.distance]
        stats["matches"]=len(matches)
        if len(matches)>=4:
            src=np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
            dst=np.float32([k0[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
            M,inl=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,
                    ransacReprojThreshold=4.,maxIters=5000,confidence=.995)
            if M is not None and inl is not None:
                ni=int(inl.sum());ratio=ni/len(matches)
                sc=float(math.hypot(M[0,0],M[1,0])); ang=float(math.degrees(math.atan2(M[1,0],M[0,0])))
                tx=float(M[0,2])*SIZE/size; ty=float(M[1,2])*SIZE/size
                stats.update({"inliers":ni,"inlier_ratio":round(ratio,4),
                    "scale":round(sc,4),"rotation_deg":round(ang,3),"dx_px":round(tx,2),"dy_px":round(ty,2)})
                accepted=(ni>=STABILIZATION_MIN_INLIERS and ratio>=STABILIZATION_MIN_INLIER_RATIO
                          and STABILIZATION_MIN_SCALE<=sc<=STABILIZATION_MAX_SCALE
                          and abs(ang)<=STABILIZATION_MAX_ROTATION_DEG
                          and max(abs(tx),abs(ty))<=SIZE*STABILIZATION_MAX_SHIFT_FRACTION)
                if accepted:
                    M[:,2]*=SIZE/size
                    stats["status"]="orb_accepted"
                    return affine_homogeneous(M),stats
                stats["status"]="orb_rejected"
    if STABILIZATION_METHOD=="orb":
        # Fallback: use only intersection of visible regions and apodize edges.
        a=cv2.cvtColor(small0,cv2.COLOR_BGR2GRAY).astype(np.float32)
        b=cv2.cvtColor(small1,cv2.COLOR_BGR2GRAY).astype(np.float32)
        common=((m0>0)&(m1>0)).astype(np.float32)
        if float(common.mean())>.12:
            window=cv2.createHanningWindow((size,size),cv2.CV_32F)
            try:
                shift,response=cv2.phaseCorrelate(b*common,a*common,window)
                tx=float(shift[0])*SIZE/size;ty=float(shift[1])*SIZE/size
                if (response>.16 and abs(tx)<SIZE*.22 and abs(ty)<SIZE*.22):
                    M=np.array([[1.,0.,tx],[0.,1.,ty],[0.,0.,1.]])
                    stats.update(status="translation_only_uncertain",dx_px=round(tx,2),dy_px=round(ty,2))
                    return M,stats
            except cv2.error:
                pass
    return None,stats


def estimate_adjacent_camera_transform(previous,current):
    """Prefer texture match, then mask-prior+texture refinement, not bare mask acceptance."""
    H,stats=estimate_adjacent_camera_transform_orb(previous,current)
    prior,prior_stats=mask_prior(previous,current) if ENABLE_MASK_ROTATION_PRIOR else (None,None)
    if prior_stats:stats.update(prior_stats)
    if H is not None and stats.get("status")=="orb_accepted":return H,stats
    if prior is None:return H,stats
    # Apply mask-derived initial pose, then estimate residual texture transform.
    prewarped=cv2.warpAffine(current,prior[:2].astype(np.float32),(SIZE,SIZE),
                             flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    residual,info=estimate_adjacent_camera_transform_orb(previous,prewarped)
    if residual is not None and info.get("status")=="orb_accepted":
        info.update(prior_stats)
        info["status"]="mask_prior_orb_accepted"
        info["total_rotation_deg"]=round(math.degrees(math.atan2((residual@prior)[1,0],(residual@prior)[0,0])),3)
        return residual@prior,info
    # Prior alone is insufficient proof of atmospheric correspondence.
    stats["mask_only_not_accepted"]=True
    return H,stats


class SpacecraftStabilizer:
    """Piecewise accumulation of camera transforms within one perijove.

    Transform T_i maps raw observation i to common output canvas.
    T_i = T_(i-1) @ M_(i -> i-1), with re-anchoring after repeated failures.
    """
    def __init__(self,perijove):
        self.pj=perijove
        self.prev=None
        self.T=None
        self.bad=0
        self.preview_count=0
        self.rows=[]
    def _initial(self):
        scale=STABILIZATION_CANVAS_SCALE
        c=SIZE/2.
        return np.array([[scale,0.,c*(1-scale)],
                         [0.,scale,c*(1-scale)],
                         [0.,0.,1.]],dtype=np.float64)
    def add(self,raw,record):
        if self.prev is None:
            self.T=self._initial()
            st={"status":"anchor","matches":0,"inliers":0,"inlier_ratio":1.,
                "rotation_deg":0.,"scale":1.,"dx_px":0.,"dy_px":0.}
        else:
            M,st=estimate_adjacent_camera_transform(self.prev,raw)
            if M is None:
                self.bad+=1
                # Avoid compounding a suspect transform. A series of failures
                # begins a fresh visual section in the same pass.
                if self.bad>=STABILIZATION_RESET_AFTER_FAILURES:
                    self.T=self._initial();self.bad=0
                    st["status"]="reset_after_failed_registration"
                else:st["status"]="no_camera_correction_"+st["status"]
            else:
                self.T=self.T@M
                # Reset if accumulated roll/translation would push Jupiter off canvas.
                center=self.T@np.array([SIZE/2.,SIZE/2.,1.])
                if not (SIZE*.14<center[0]<SIZE*.86 and SIZE*.14<center[1]<SIZE*.86):
                    self.T=self._initial()
                    st["status"]="reset_canvas_drift"
                self.bad=0
        stable=cv2.warpAffine(raw,self.T[:2].astype(np.float32),(SIZE,SIZE),
                             flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        row={"perijove":self.pj,"image_id":record.get("image_id",""),"utc":record.get("utc",""),**st,
             "cumulative_rotation_deg":round(math.degrees(math.atan2(self.T[1,0],self.T[0,0])),4),
             "canvas_scale":STABILIZATION_CANVAS_SCALE}
        self.rows.append(row)
        if SAVE_STABILIZATION_PREVIEWS and self.preview_count<MAX_STABILIZATION_PREVIEWS:
            if st["status"] not in {"anchor"}:
                thumb=np.hstack([cv2.resize(raw,(400,400)),cv2.resize(stable,(400,400))])
                cv2.putText(thumb,st["status"],(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
                p=OUTPUT_DIR/"spacecraft_stabilization_previews"/(f"PJ_{self.pj}_{self.preview_count:03d}.jpg")
                p.parent.mkdir(parents=True,exist_ok=True)
                cv2.imwrite(str(p),thumb)
                self.preview_count+=1
        if SAVE_EVERY_N_STABILIZED and (len(self.rows)-1)%SAVE_EVERY_N_STABILIZED==0:
            p=OUTPUT_DIR/"spacecraft_stabilized_keyframes"/f"PJ_{self.pj}"/(str(record.get("image_id","frame"))+".png")
            p.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(p),stable)
        self.prev=raw
        return stable,st

class MoviePair:
    def __init__(self,stem,ml):
        self.base=core.MovieWriter(OUTPUT_DIR/(stem+"_baseline.mp4"))
        self.ml=core.MovieWriter(OUTPUT_DIR/(stem+"_pytorch.mp4")) if ml.ok and RENDER_PYTORCH else None
        self.model=ml
        self.stem=stem
        self.i=0;self.diff=[]
    @staticmethod
    def variant_label(frame,text):
        out=frame.copy()
        scale=max(.40,min(.70,SIZE/1800))
        cv2.putText(out,text,(18,60),cv2.FONT_HERSHEY_SIMPLEX,scale,
                    (0,0,0),3,cv2.LINE_AA)
        cv2.putText(out,text,(18,60),cv2.FONT_HERSHEY_SIMPLEX,scale,
                    (220,220,220),1,cv2.LINE_AA)
        return out
    def add(self,base,learned=None,source=None,mode=""):
        if SAVE_INTERPOLATED_FRAME_PNGS:
            folder=OUTPUT_DIR/"rendered_frames"/self.stem
            folder.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(folder/f"baseline_{self.i:07d}.png"),base)
            if self.ml is not None:
                cv2.imwrite(str(folder/f"pytorch_{self.i:07d}.png"),learned if learned is not None else base)
        self.base.add(self.variant_label(base,"OPENCV BASELINE"))
        if self.ml:
            self.ml.add(self.variant_label(learned if learned is not None else base,
                                           "PYTORCH EXPERIMENT"))
        if (self.ml and MAKE_FRAME_COMPARISON_PNGS and len(self.diff)<MAX_COMPARISON_PNGS
            and (self.i%max(1,COMPARISON_EVERY_N_FRAMES)==0 or (mode=="flow" and len(self.diff)<2))):
            test=learned if learned is not None else base
            d=cv2.convertScaleAbs(cv2.absdiff(base,test),alpha=5.0)
            small=[cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA) for im in (base,test,d)]
            p=OUTPUT_DIR/"comparison_previews"/f"{self.stem}_{self.i:07d}.jpg"
            p.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(p),np.hstack(small))
            self.diff.append({"family":self.stem,"frame":self.i,"mae":round(float(np.abs(base.astype(np.float32)-test).mean()),5),
                              "source":source or "","mode":mode,"preview":str(p)})
        self.i+=1
    def title(self,title,subtitle):
        frame=np.zeros((SIZE,SIZE,3),np.uint8)
        scale=max(.44,min(1.1,SIZE/1200))
        cv2.putText(frame,title[:70],(SIZE//16,SIZE//2-35),cv2.FONT_HERSHEY_SIMPLEX,
                    scale,(245,245,245),2,cv2.LINE_AA)
        cv2.putText(frame,subtitle[:85],(SIZE//16,SIZE//2+24),cv2.FONT_HERSHEY_SIMPLEX,
                    scale*.63,(205,205,205),1,cv2.LINE_AA)
        for _ in range(max(1,int(FPS*SECTION_TITLE_SECONDS))):self.add(frame,frame,mode="title")
    def close(self):
        try:self.base.close()
        finally:
            if self.ml:self.ml.close()
        return self.diff


def pair_transition(out,a,b,ra,rb,mode="spacecraft",status="",rotation0=None,rotation1=None,anchor=None):
    ta=core.parse_utc(ra["utc"]);tb=core.parse_utc(rb["utc"])
    hours=(tb-ta).total_seconds()/3600
    safe_camera_status=status in {"orb_accepted", "mask_prior_orb_accepted", "translation_only_uncertain", "disabled"}
    registration_failed=(mode=="spacecraft" and not safe_camera_status)
    use_flow=((mode=="spacecraft" and safe_camera_status) or status.startswith("provisional_visual")) and \
       hours<=MAX_FLOW_GAP_HOURS and SPACECRAFT_SHORT_GAP_MODE=="flow"
    flow=flow_interpolated(a,b,0) if use_flow and INTERMEDIATE_FRAMES>0 else None
    rows=[]
    for j in range(INTERMEDIATE_FRAMES+1):
        t=j/(INTERMEDIATE_FRAMES+1)
        if j==0: base=a
        elif registration_failed:base=a if t<.5 else b
        elif hours>MAX_FLOW_GAP_HOURS and LONG_GAP_MODE=="cut":base=a if t<.5 else b
        elif use_flow:base=flow_render(a,b,t,flow)
        else:base=cv2.addWeighted(a,1-t,b,t,0)
        mlbase=out.model.apply(a,b,base,t) if (out.ml is not None and use_flow) else base
        label=core.frame_clock(ta,tb,t,anchor,rotation0,rotation1)
        if registration_failed:
            label="CAMERA MATCH FAILED / CUT | "+label
        elif hours>MAX_FLOW_GAP_HOURS:
            label="LONG GAP / VISUAL CUT | "+label
        if mode=="location":
            label=("VISUAL ONLY " if status.startswith("provisional") else "UNVERIFIED BIN / ")+label
        section=("VIEW-STAB CHRONOLOGY" if mode=="spacecraft" else "LOCATION CANDIDATE")
        out.add(core.annotation(base,label,j==0,section),core.annotation(mlbase,label,j==0,section),
                source=ra.get("image_id",""),mode="flow" if use_flow else "cut_or_fade")
        rows.append({"family":mode,"section":section,"source_a":ra.get("image_id",""),
                     "source_b":rb.get("image_id",""),"utc_a":ra["utc"],"utc_b":rb["utc"],
                     "t":round(t,6),"output_frame_index":out.i-1,
                     "frame_type":"actual" if j==0 else "synthetic",
                     "mode":"flow" if use_flow else ("cut" if registration_failed or LONG_GAP_MODE=="cut" else "fade"),
                     "registration_status":status})
    return rows


def render_spacecraft(observations,image_index,model):
    groups=defaultdict(list)
    for r in observations:
        k=str(r.get("perijove","")).strip()
        if k and core.resolve_path(r,image_index):groups[k].append(r)
    keys=sorted(groups,key=lambda k:min(a["utc"] for a in groups[k]))
    if SELECT_PERIJOVES:keys=[k for k in keys if k.isdigit() and int(k) in SELECT_PERIJOVES]
    if MAX_SPACECRAFT_PASSES>0:keys=keys[:MAX_SPACECRAFT_PASSES]
    report=[]
    for k in keys:
        selected=core.sample_spread(groups[k],MAX_IMAGES_PER_PASS)
        if selected:
            report.append({"perijove":k,"available_images":len(groups[k]),"selected_images":len(selected),
                           "first_utc":selected[0]["utc"],"last_utc":selected[-1]["utc"]})
    write_csv("spacecraft_pass_inventory_v2_2.csv",report)
    print(f"Spacecraft: {len(keys)} perijoves; {sum(i['selected_images'] for i in report)} images")
    if DRY_RUN or not RENDER_SPACECRAFT or not keys:return
    out=MoviePair("view_stabilized_chronology",model);man=[];stabilization_rows=[]
    try:
        for n,k in enumerate(keys,1):
            selected=core.sample_spread(groups[k],MAX_IMAGES_PER_PASS)
            if not selected:continue
            out.title(f"JUNO PJ {k}: VIEW-STAB CHRONOLOGY",f"Image-mask / texture stabilised | {len(selected)} observations")
            print(f"  PJ {k}: {len(selected)} originals | stabilise={STABILIZE_SPACECRAFT}",flush=True)
            stab=SpacecraftStabilizer(k) if STABILIZE_SPACECRAFT else None
            prev=selected[0];raw=read_frame(prev,image_index)
            a,stats=stab.add(raw,prev) if stab else (raw,{"status":"disabled"})
            if len(selected)==1:
                out.add(core.annotation(a,source_utc(prev["utc"]),True,"VIEW-STAB CHRONOLOGY"),source=prev["image_id"])
            else:
                for r in selected[1:]:
                    braw=read_frame(r,image_index)
                    b,stats=stab.add(braw,r) if stab else (braw,{"status":"disabled"})
                    mode=stats["status"]
                    man.extend(pair_transition(out,a,b,prev,r,"spacecraft",status=mode))
                    prev,a=r,b
                out.add(core.annotation(a,source_utc(prev["utc"]),True,"VIEW-STAB CHRONOLOGY"),source=prev["image_id"])
            if stab:stabilization_rows.extend(stab.rows)
    finally:
        diff=out.close()
        write_csv("spacecraft_frame_manifest_v2_2.csv",man)
        write_csv("spacecraft_ml_differences_v2_2.csv",diff)
        write_csv("spacecraft_stabilization_v2_2.csv",stabilization_rows)

def rank_candidates(bins,image_index):
    ranked=core.rank_bins(bins,image_index)
    if SELECT_BIN_NAMES:
        selected=set(SELECT_BIN_NAMES)
        ranked=[r for r in ranked if r["bin"] in selected]
    write_csv("location_bin_ranked_v2.csv",ranked)
    return ranked[:MAX_BINS_TO_EVALUATE] if MAX_BINS_TO_EVALUATE>0 else ranked


def process_location(name,group,image_index):
    """Attempt direct anchor then nearest already-aligned temporal neighbour.

    Alignment is provisional; reference-mask overlap must be checked after
    chaining and no camera/longitude claim is made.
    """
    unique={core.ident(r):r for r in group}
    rows=list(unique.values())
    if not rows:return [],[],"empty"
    anchor=next((r for r in rows if r.get("role")=="reference"),rows[0])
    selected=core.sample_spread(rows,MAX_IMAGES_PER_BIN,anchor=anchor)
    reference=read_frame(anchor,image_index)
    accepted=[];all_rows=[]
    cache_dir=OUTPUT_DIR/("aligned_keyframes" if SAVE_ALIGNED_KEYFRAMES else "_temporary_aligned")/name
    ordered=[anchor]+sorted((r for r in selected if core.ident(r)!=core.ident(anchor)),
                             key=lambda r:abs((core.parse_utc(r["utc"])-core.parse_utc(anchor["utc"])).total_seconds()))
    for r in ordered:
        if core.ident(r)==core.ident(anchor):
            aligned=reference;stats={"status":"reference","mask_overlap":1.,"anchor_image_id":anchor["image_id"]}
        else:
            candidate=read_frame(r,image_index)
            tests=[(anchor,reference)]
            if LOCATION_MULTI_ANCHOR:
                near=sorted(accepted,key=lambda item:abs((core.parse_utc(item["row"]["utc"])-core.parse_utc(r["utc"])).total_seconds()))
                for item in near[:LOCATION_MAX_ANCHORS]:
                    if core.ident(item["row"])==core.ident(anchor):continue
                    gap=abs((core.parse_utc(item["row"]["utc"])-core.parse_utc(r["utc"])).total_seconds())/86400
                    if gap<=LOCATION_MAX_PAIR_GAP_DAYS:
                        img=cv2.imread(str(item["image_path"]),cv2.IMREAD_COLOR)
                        if img is not None:tests.append((item["row"],img))
            aligned=None;stats={"status":"all_anchors_failed","attempts":0}
            for ar,base in tests:
                tentative,detail=approximate_register(base,candidate)
                detail["anchor_image_id"]=ar["image_id"]
                detail["attempts"]=stats.get("attempts",0)+1
                if tentative is None:
                    stats=detail;continue
                valid=core.mask_of(tentative)>0
                refmask=core.mask_of(reference)>0
                common=float((valid&refmask).sum()/max(1,refmask.sum()))
                detail["reference_overlap"]=round(common,4)
                if LOCATION_REQUIRE_GEOMETRIC_OVERLAP and common<LOCATION_MIN_REFERENCE_OVERLAP:
                    detail["status"]="insufficient_reference_overlap"
                    stats=detail;continue
                aligned=tentative;stats=detail
                stats["status"]="provisional_visual_chain_not_geolocated" if core.ident(ar)!=core.ident(anchor) else "provisional_visual_direct_not_geolocated"
                break
        all_rows.append({"bin":name,"image_id":r["image_id"],"perijove":r.get("perijove",""),
                         "utc":r["utc"],**stats})
        if aligned is None:continue
        cache_dir.mkdir(parents=True,exist_ok=True)
        cached=cache_dir/(r["image_id"]+".png")
        if not cv2.imwrite(str(cached),aligned):raise IOError(f"Could not save {cached}")
        if SAVE_OVERLAY_PREVIEWS and core.ident(r)!=core.ident(anchor):
            p=OUTPUT_DIR/"overlays"/name/(r["image_id"]+".jpg")
            p.parent.mkdir(parents=True,exist_ok=True)
            preview=cv2.addWeighted(reference,.5,aligned,.5,0)
            cv2.imwrite(str(p),cv2.resize(preview,(512,512)))
        accepted.append({"row":r,"image_path":cached,"status":stats["status"]})
    accepted.sort(key=lambda item:item["row"]["utc"])
    distinct=len({a["row"].get("perijove") for a in accepted})
    status="provisional_visual_only_not_geolocated" if distinct>=MIN_DISTINCT_PERIJOVES and len(accepted)>=MIN_VERIFIED_VISUAL_IMAGES else "registration_failed"
    return all_rows,accepted,status


def screening_location(group,image_index):
    # Unverified candidate reel, NOT a same-place atmospheric sequence.
    unique={core.ident(r):r for r in group}
    rows=sorted(unique.values(),key=lambda x:x["utc"])
    rows=core.sample_spread(rows,MAX_SCREENING_IMAGES)
    return [{"row":r,"image_path":None,"status":"unverified_geometric_candidate"} for r in rows]


def location_image(item,image_index):
    p=item.get("image_path")
    if p:
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)
        if im is None:raise IOError(f"Cannot read cached alignment: {p}")
        return im
    return read_frame(item["row"],image_index)


def render_locations(bins,image_index,model):
    candidates=rank_candidates(bins,image_index)
    print(f"Location bins to evaluate: {len(candidates)}")
    aligned_success=[];fallback=[];scores=[];summary=[]
    for i,info in enumerate(candidates,1):
        name=info["bin"]
        print(f"  Checking location {i}/{len(candidates)}: {name}",flush=True)
        if DRY_RUN:
            summary.append({**info,"status":"dry_run"});continue
        m,accepted,status=process_location(name,bins[name],image_index)
        scores.extend(m)
        summary.append({**info,"status":status,"accepted_images":len(accepted),
                        "accepted_perijoves":len({a["row"].get("perijove") for a in accepted})})
        if status.startswith("provisional"):
            if MAX_LOCATION_SEQUENCES==0 or len(aligned_success)<MAX_LOCATION_SEQUENCES:
                aligned_success.append((name,accepted,"PROVISIONAL VISUAL"))
        elif SCREENING_FALLBACK and len(fallback)<MAX_SCREENING_LOCATIONS:
            fallback.append((name,screening_location(bins[name],image_index),"UNVERIFIED CANDIDATES"))
        # If enough good bins found, stop early; still writes all attempted scores.
        if MAX_LOCATION_SEQUENCES>0 and len(aligned_success)>=MAX_LOCATION_SEQUENCES:break
    write_csv("location_alignment_scores_v2.csv",scores)
    write_csv("location_sequences_summary_v2.csv",summary)
    chosen=aligned_success or fallback
    if not aligned_success and fallback:
        print("WARNING: no multi-perijove visual alignments survived; location video is SCREENING ONLY.")
    if DRY_RUN or not RENDER_LOCATIONS or not chosen:return
    out=MoviePair("locations",model);manifest=[]
    try:
        for idx,(name,items,typ) in enumerate(chosen,1):
            if not items:continue
            out.title(f"LOCATION {idx}/{len(chosen)} | {typ}","Chronology and Jupiter rotation reset; not verified footprint")
            print(f"  Rendering {typ}: {name}, {len(items)} images")
            anchor=core.parse_utc(items[0]["row"]["utc"])
            rot0=None
            try:rot0=float(items[0]["row"].get("jupiter_rotations_since_reference",""))
            except (ValueError,TypeError):pass
            if len(items)==1:
                rr=items[0]["row"]; a=location_image(items[0],image_index)
                out.add(core.annotation(a,"LOCATION | "+source_utc(rr["utc"]),True,typ),source=rr["image_id"])
            else:
                for j in range(len(items)-1):
                    i0,i1=items[j],items[j+1]
                    r0,r1=i0["row"],i1["row"]
                    try:
                        n0=float(r0.get("jupiter_rotations_since_reference",""))-rot0 if rot0 is not None else None
                        n1=float(r1.get("jupiter_rotations_since_reference",""))-rot0 if rot0 is not None else None
                    except (ValueError,TypeError):n0=n1=None
                    manifest.extend(pair_transition(out,location_image(i0,image_index),
                        location_image(i1,image_index),r0,r1,
                        "location",i0["status"] if typ.startswith("PROVISIONAL") else "unverified",
                        n0,n1,anchor))
                r=items[-1]["row"]
                out.add(core.annotation(location_image(items[-1],image_index),"LOCATION | "+source_utc(r["utc"]),True,typ),source=r["image_id"])
    finally:
        diff=out.close()
        write_csv("location_frame_manifest_v2.csv",manifest)
        write_csv("location_ml_differences.csv",diff)
        if not SAVE_ALIGNED_KEYFRAMES:
            shutil.rmtree(OUTPUT_DIR/"_temporary_aligned",ignore_errors=True)


def main():
    if SIZE<=0 or SIZE%2:raise ValueError("SIZE must be a positive even number")
    if MAX_FLOW_CALC_SIZE<32:raise ValueError("MAX_FLOW_CALC_SIZE must be >= 32")
    if not DRY_RUN and not shutil.which(FFMPEG):raise FileNotFoundError("FFmpeg not found: "+str(FFMPEG))
    configure_core()
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    print("JunoCam V3 view-stabilised chronological four-video experiment; image-mask prior is NOT camera attitude. Size",SIZE)
    print("MAX_SPACECRAFT_PASSES",MAX_SPACECRAFT_PASSES,"MAX_IMAGES_PER_PASS",MAX_IMAGES_PER_PASS)
    print("MAX_BINS_TO_EVALUATE",MAX_BINS_TO_EVALUATE,"MAX_IMAGES_PER_BIN",MAX_IMAGES_PER_BIN)
    movies,fits,notes=opal_sources()
    inventory_opal(movies,fits,notes)
    if not DRY_RUN:fits_map_previews(fits)
    if RENDER_PYTORCH and not DRY_RUN and (RETRAIN_OPAL or (TRAIN_OPAL_IF_NO_CHECKPOINT and not MODEL_CHECKPOINT.is_file())):
        if TRAIN_OPAL_IF_NO_CHECKPOINT or RETRAIN_OPAL:train_opal_visual_model(movies,fits)
    model=V2ML() if not DRY_RUN else type("NoML",(),{"ok":False})()
    if RENDER_PYTORCH and not model.ok:
        msg="No trained OPAL model: ML videos NOT produced, never silently duplicated."
        if REQUIRE_ML_CHECKPOINT: raise RuntimeError(msg)
        print("WARNING:",msg)
    rows,bins=core.read_inputs()
    indexed=core.scan_images()
    print(f"Available: {len(rows)} timestamped positions, {len(indexed)} unique colour images, {len(bins)} candidate bins")
    if RENDER_SPACECRAFT:render_spacecraft(rows,indexed,model)
    if RENDER_LOCATIONS:render_locations(bins,indexed,model)
    print("Finished V3. Inspect alignment scores, provisional flags and OPAL metrics.")

if __name__=="__main__":main()
