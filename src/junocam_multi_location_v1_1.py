"""JunoCam multi-location and multi-perijove video experiment, v1.1.

Run directly from VS Code. Two movie families:
 - planet_locations_stacked.mp4: successful bin registrations, location 1 then
   location 2, with each bin's elapsed-time / System III cycle count RESET.
 - spacecraft_multi_perijove.mp4: all chosen passes in chronological order,
   with NO cross-pass optical-flow interpolation and no assumed image overlap.

Requires: numpy, opencv-python, FFmpeg on PATH. Optional: PyTorch and an
existing pilot OPAL residual-model checkpoint for a third comparison video.

Scientific caveat: JunoCam mapprojected PNGs are not necessarily on the same
pixel-to-lat/lon grid. ORB similarity registration is visual only. SPICE
Jupiter-fixed spacecraft positions and rotation counts are NOT camera footprints.
"""
from __future__ import annotations

import csv
import math
import re
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

# ============================== EDIT HERE ===============================
PROJECT_DIR = Path.home() / 'JunoCam_study'
IMAGE_DIR = PROJECT_DIR / "images"
SPICE_RESULTS = PROJECT_DIR / "spice" / "results_v3_1"
BINS_CSV = SPICE_RESULTS / "candidate_bins_members.csv"
POSITIONS_CSV = SPICE_RESULTS / "image_positions.csv"
ROTATION_CSV = PROJECT_DIR / "spice" / "results_v4_rotation_alignment" / "jupiter_rotation_cycles.csv"
OUTPUT_DIR = PROJECT_DIR / "spice" / "results_ml_v1_1"

# Each eligible bin is a candidate planet location, NOT verified lat/lon coverage.
SELECT_BIN_NAMES = []  # empty = ranked automatic selection, or put specific bin names
MAX_LOCATION_BINS = 3
MAX_IMAGES_PER_LOCATION = 12  # 0 = unlimited (can consume substantial time)
MIN_DISTINCT_PERIJOVES = 2
MIN_ACCEPTED_LOCATION_IMAGES = 2
SPREAD_IMAGES_ACROSS_DATES = True
PREFER_DISTINCT_PERIJOVES = True  # preserve orbit diversity when a bin has many images

# Separate spacecraft-perspective movie; this is CHRONOLOGICAL, perijove by perijove.
SELECT_PERIJOVES = []  # empty = all available, or e.g. [4, 32, 36]
MAX_SPACECRAFT_PASSES = 5  # 0 = all available; extend after small initial test
MAX_IMAGES_PER_PASS = 0   # 0 = all available

# Video output: high resolution standard baseline. Set 512 for initial debug.
SIZE = 1024  # even number
FPS = 24
INTERMEDIATE_FRAMES = 15
SATURATION = 1.20
CONTRAST = 1.10
CLARITY = 0.12
SHARPEN = 0.50
MASK_THRESHOLD = 12
VIDEO_CRF = 17
FFMPEG = "ffmpeg"  # or full path to ffmpeg.exe

# Planet-location visual registration: ORB + similarity (rotation / shift / zoom).
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.20
MIN_MASK_OVERLAP = 0.15
MIN_SCALE = 0.55
MAX_SCALE = 1.85
MAX_ROTATION_DEG = 180.0
# Do not assume unchanged cloud patterns over months or years.
MAX_FLOW_GAP_HOURS = 8.0
LONG_GAP_MODE = "fade"  # 'fade' or 'cut' (never hallucinate fluid motion)
SPACECRAFT_INTERPOLATION = "flow"  # 'flow' or 'fade' within same perijove

# Outputs
RENDER_LOCATION_VIDEO = True
RENDER_EACH_LOCATION = True
RENDER_SPACECRAFT_VIDEO = True
KEEP_ALIGNED_KEYFRAMES = True
KEEP_PREVIEWS = True
RENDER_DIFFERENCE_VIDEO = False
SECTION_TITLE_SECONDS = 0.75  # title card announces each new location/pass and time reset
OVERWRITE_OUTPUT = True
DRY_RUN = False  # inventory, rank and write manifests only (no images/videos)

# Optional ML comparison. Load existing OPAL animation-residual checkpoint.
# Training is a separate task in junocam_opal_ml_v1.py; model estimates
# VISUAL changes, not physical Jovian atmospheric motion.
ENABLE_PYTORCH_COMPARISON = False
PYTORCH_CHECKPOINT = PROJECT_DIR / "spice" / "results_ml_v1" / "opal_interpolation_student.pt"
ML_RESIDUAL_STRENGTH = 1.0  # 1.0 uses trained residual strength; 0 disables it
# =======================================================================

OBS_RE = re.compile(r"(JNCE_\d{7}_\d{2}C\d{5}_V\d+)", re.IGNORECASE)
VIDEO_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
FIELDS = ["bin", "image_id", "perijove", "utc", "source_path", "role", "status",
          "inliers", "inlier_ratio", "overlap", "correlation", "rotation_deg", "scale",
          "stack_jupiter_rotations", "elapsed_earth_days", "note"]


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else ["status"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("CSV:", path)


def parse_utc(s):
    if not str(s).strip():
        raise ValueError("Missing UTC")
    d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc)


def ident(r):
    return (r.get("image_id", "").strip().upper(), r.get("utc", "").strip())


def resolve_path(r, cache):
    p = Path(r.get("source_path", "")) if r.get("source_path") else None
    if p is not None and p.is_file():
        return p
    return cache.get(r.get("image_id", "").upper())


def scan_images():
    index = {}
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image folder missing: {IMAGE_DIR}")
    for p in sorted(IMAGE_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_IMAGE_EXTS:
            continue
        if "mapprojected" not in p.stem.lower():
            continue
        m = OBS_RE.search(p.name)
        if m:
            index.setdefault(m.group(1).upper(), p)
    return index


def read_inputs():
    pos = read_csv(POSITIONS_CSV)
    rotation = read_csv(ROTATION_CSV) if ROTATION_CSV.exists() else []
    by_key = {ident(r): r for r in pos}
    by_rot = {ident(r): r for r in rotation}
    # Image positions from SPICE already in Jupiter-fixed frame.
    rows=[]; seen=set()
    for r in pos:
        key=ident(r)
        if key in seen:
            continue  # avoid duplicated image product in trajectory and movie
        seen.add(key)
        rr=dict(r)
        rr.update({k:v for k,v in by_rot.get(key, {}).items() if k.startswith("jupiter_") or k.startswith("rotation_")})
        rows.append(rr)
    # Prefer the V4 PCK-derived Jupiter System III cycle catalogue. If absent,
    # use NOMINAL rotation solely to annotate elapsed rotations, never to alter
    # spacecraft XYZ or imply measured cloud/footprint position.
    t0 = min(parse_utc(r["utc"]) for r in rows) if rows else None
    for rr in rows:
        if not str(rr.get("jupiter_rotations_since_reference", "")).strip() and t0:
            rr["jupiter_rotations_since_reference"] = str(
                (parse_utc(rr["utc"]) - t0).total_seconds() / 35729.71)
            rr["rotation_model"] = "NOMINAL_ESTIMATE_NO_PCK_CATALOGUE"
    by_key = {ident(r): r for r in rows}
    bins=defaultdict(list)
    if BINS_CSV.exists():
        for m in read_csv(BINS_CSV):
            row = by_key.get(ident(m))
            if row is None:
                continue
            combined = dict(row)
            combined.update({"bin":m.get("bin", ""), "role":m.get("role", "candidate")})
            bins[m.get("bin", "")].append(combined)
    return rows, bins


def sample_spread(rows, maximum, anchor=None):
    """Keep endpoints and distribute remaining picks in TIME, not first N rows."""
    unique={ident(r):r for r in rows}
    rows=sorted(unique.values(), key=lambda r:r.get("utc",""))
    if maximum <= 0 or len(rows) <= maximum:
        return rows
    # Preserve time span and diverse passes instead of always taking first N.
    if PREFER_DISTINCT_PERIJOVES and SPREAD_IMAGES_ACROSS_DATES:
        groups=defaultdict(list)
        for r in rows:
            groups[str(r.get("perijove", ""))].append(r)
        representatives=[g[len(g)//2] for g in groups.values()]
        representatives.sort(key=lambda r:r["utc"])
        if len(representatives)>maximum:
            indices=np.linspace(0,len(representatives)-1,maximum,dtype=int)
            picked=[representatives[int(i)] for i in indices]
        else:
            picked=representatives[:]
        preferred=[anchor] if anchor else []
        # Anchor is required for registration; its observation is one of the slots.
        picked={ident(r):r for r in [*preferred,*picked]}
        if len(picked)>maximum:
            removable=[k for k in picked if not anchor or k!=ident(anchor)]
            if removable:
                picked.pop(removable[-1])
        # Fill remaining capacity across the entire UTC span.
        if len(picked)<maximum:
            for index in np.linspace(0,len(rows)-1,len(rows),dtype=int):
                if len(picked)>=maximum:break
                candidate=rows[int(index)]
                picked.setdefault(ident(candidate),candidate)
        return sorted(picked.values(),key=lambda r:r["utc"])
    chosen=set(np.linspace(0, len(rows)-1, maximum, dtype=int).tolist()) if SPREAD_IMAGES_ACROSS_DATES else set(range(maximum))
    if anchor:
        matching=[i for i,r in enumerate(rows) if ident(r)==ident(anchor)]
        if matching and matching[0] not in chosen:
            chosen.remove(max(chosen))
            chosen.add(matching[0])
    return [rows[i] for i in sorted(chosen)]


def rank_bins(bins, images):
    output=[]
    for name, group in bins.items():
        valid=[r for r in {ident(r):r for r in group}.values() if resolve_path(r, images) is not None]
        perijoves={str(r.get("perijove", "")) for r in valid if r.get("perijove") not in (None, "")}
        if len(perijoves)<MIN_DISTINCT_PERIJOVES:
            continue
        first,last=min(r["utc"] for r in valid),max(r["utc"] for r in valid)
        span_days=(parse_utc(last)-parse_utc(first)).total_seconds()/86400
        output.append({"bin":name,"distinct_perijoves":len(perijoves),"images":len(valid),
                       "span_days":round(span_days,2),"first_utc":first,"last_utc":last})
    output.sort(key=lambda x:(-x["distinct_perijoves"],-x["span_days"],-x["images"],x["bin"]))
    return output


def read_scaled(path):
    img=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read {path}")
    h,w=img.shape[:2]
    s=min(SIZE/w,SIZE/h)
    nw=max(2,int(round(w*s)));nh=max(2,int(round(h*s)))
    interp=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC
    img=cv2.resize(img,(nw,nh),interpolation=interp)
    canvas=np.zeros((SIZE,SIZE,3),np.uint8)
    x,y=(SIZE-nw)//2,(SIZE-nh)//2
    canvas[y:y+nh,x:x+nw]=img
    return canvas


def mask_of(img):
    m=(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)>MASK_THRESHOLD).astype(np.uint8)*255
    return cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))


def enhance(img,mask):
    # Keep black background black; apply enhancement to valid planet pixels only.
    f=img.astype(np.float32)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,1]=np.clip(hsv[:,:,1]*SATURATION,0,255)
    v=cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2BGR).astype(np.float32)
    v=np.clip((v-127.5)*CONTRAST+127.5,0,255)
    blur=cv2.GaussianBlur(v,(0,0),2.0)
    v=np.clip(v*(1+CLARITY)+blur*(-CLARITY),0,255)
    if SHARPEN:
        blur=cv2.GaussianBlur(v,(0,0),1.2)
        v=np.clip(v*(1+SHARPEN)+blur*(-SHARPEN),0,255)
    final=v.astype(np.uint8)
    final[mask==0]=0
    return final


def register(reference, candidate):
    refmask=mask_of(reference); cmask=mask_of(candidate)
    g0=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    g1=cv2.cvtColor(candidate,cv2.COLOR_BGR2GRAY)
    orb=cv2.ORB_create(nfeatures=5000,fastThreshold=12)
    kp0,d0=orb.detectAndCompute(g0,refmask)
    kp1,d1=orb.detectAndCompute(g1,cmask)
    if d0 is None or d1 is None or len(kp0)<4 or len(kp1)<4:
        return None,None,{"status":"insufficient_features"}
    knn=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d0,k=2)
    matches=[a for pair in knn if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
    if len(matches)<4:
        return None,None,{"status":"insufficient_matches","inliers":0}
    src=np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst=np.float32([kp0[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
    mat,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=4000)
    if mat is None or inliers is None:
        return None,None,{"status":"ransac_failed"}
    n=int(inliers.sum());ratio=n/len(matches)
    scale=math.hypot(float(mat[0,0]),float(mat[0,1]))
    angle=math.degrees(math.atan2(float(mat[1,0]),float(mat[0,0])))
    info={"inliers":n,"inlier_ratio":round(ratio,4),"scale":round(scale,4),
          "rotation_deg":round(angle,3)}
    if n<MIN_INLIERS or ratio<MIN_INLIER_RATIO or not(MIN_SCALE<=scale<=MAX_SCALE) or abs(angle)>MAX_ROTATION_DEG:
        return None,None,{"status":"transform_rejected",**info}
    aligned=cv2.warpAffine(candidate,mat,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    am=cv2.warpAffine(cmask,mat,(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    overlap=((refmask>0)&(am>0))
    info["overlap"]=round(float(overlap.sum()/max(1,(refmask>0).sum())),4)
    if info["overlap"]<MIN_MASK_OVERLAP:
        return None,None,{"status":"mask_overlap_rejected",**info}
    a=g0[overlap].astype(np.float32)
    b=cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)[overlap].astype(np.float32)
    info["correlation"]=round(float(np.corrcoef(a,b)[0,1]),4) if len(a)>100 and a.std()>0.01 and b.std()>0.01 else ""
    return aligned,am,{"status":"provisional_visual_alignment",**info}


def flow_prepare(a,b):
    # Compute ONCE per image pair, not once per interpolated frame.
    g0=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);g1=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    common= (mask_of(a)>0) & (mask_of(b)>0)
    g0=np.where(common,g0,0).astype(np.uint8)
    g1=np.where(common,g1,0).astype(np.uint8)
    args=dict(pyr_scale=.5,levels=4,winsize=25,iterations=3,poly_n=7,poly_sigma=1.5,flags=0)
    return cv2.calcOpticalFlowFarneback(g0,g1,None,**args), cv2.calcOpticalFlowFarneback(g1,g0,None,**args)


def interpolate(a,b,t,flow=None):
    if flow is None:
        return cv2.addWeighted(a,1-t,b,t,0)
    forward,reverse=flow
    h,w=a.shape[:2]
    xx,yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    # For a midpoint frame use inverse maps back to each source frame.
    w0=cv2.remap(a,xx-t*forward[:,:,0],yy-t*forward[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    w1=cv2.remap(b,xx-(1-t)*reverse[:,:,0],yy-(1-t)*reverse[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    m0=cv2.remap(mask_of(a),xx-t*forward[:,:,0],yy-t*forward[:,:,1],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    m1=cv2.remap(mask_of(b),xx-(1-t)*reverse[:,:,0],yy-(1-t)*reverse[:,:,1],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    out=cv2.addWeighted(w0,1-t,w1,t,0)
    out[m0&~m1]=w0[m0&~m1];out[m1&~m0]=w1[m1&~m0]
    out[~(m0|m1)]=0
    return out


def annotation(img,text,original=True,section=None):
    out=img.copy()
    h,w=out.shape[:2]
    text=str(text)[:110]
    scale=max(.34,min(.65,w/1850))
    cv2.putText(out,text,(12,h-17),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(out,text,(12,h-17),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),1,cv2.LINE_AA)
    if section:
        cv2.putText(out,section[:50],(14,30),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),1,cv2.LINE_AA)
    center=(w-25,25);radius=6
    if original:
        halo=out.copy();cv2.circle(halo,center,17,(255,255,255),-1,cv2.LINE_AA)
        out=cv2.addWeighted(halo,.24,out,.76,0)
        cv2.circle(out,center,radius,(255,255,255),-1,cv2.LINE_AA)
    else:
        cv2.circle(out,center,radius,(105,105,105),-1,cv2.LINE_AA)
    return out


class MovieWriter:
    """Streams frames directly to FFmpeg; no multi-GB temp-frame requirement."""
    def __init__(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        if not OVERWRITE_OUTPUT and path.exists():
            raise FileExistsError(path)
        cmd=[FFMPEG,"-hide_banner","-loglevel","error","-y" if OVERWRITE_OUTPUT else "-n",
             "-f","rawvideo","-vcodec","rawvideo","-pix_fmt","bgr24","-s",f"{SIZE}x{SIZE}",
             "-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","medium",
             "-crf",str(VIDEO_CRF),"-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        self.process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        self.path=path;self.n=0
    def add(self,frame):
        if frame.shape!=(SIZE,SIZE,3):raise ValueError(f"Incorrect frame size: {frame.shape}")
        try:
            self.process.stdin.write(np.ascontiguousarray(frame,dtype=np.uint8).tobytes())
            self.n+=1
        except BrokenPipeError:
            raise RuntimeError(f"FFmpeg pipe closed while writing {self.path}") from None
    def close(self):
        self.process.stdin.close()
        err=self.process.stderr.read().decode("utf-8",errors="replace")
        rc=self.process.wait()
        if rc!=0:raise RuntimeError(f"FFmpeg failed for {self.path}: {err[-1500:]}")
        print(f"MP4: {self.path} ({self.n} frames, {self.n/FPS:.1f} s)")


class OptionalML:
    def __init__(self):
        self.ok=False
        if not ENABLE_PYTORCH_COMPARISON:
            return
        if not PYTORCH_CHECKPOINT.exists():
            print("ML checkpoint absent; skipping ML video:",PYTORCH_CHECKPOINT)
            return
        import torch
        self.torch=torch
        self.dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ck=torch.load(PYTORCH_CHECKPOINT,map_location=self.dev,weights_only=True)
        self.size=int(self.ck.get("size",256))
        nn=torch.nn
        # Same network/module attribute names as V1 pilot checkpoint.
        class ResidualInterp(nn.Module):
            def __init__(self):
                super().__init__()
                self.net=nn.Sequential(nn.Conv2d(10,24,5,padding=2),nn.ReLU(),
                    nn.Conv2d(24,24,3,padding=1),nn.ReLU(),
                    nn.Conv2d(24,16,3,padding=1),nn.ReLU(),
                    nn.Conv2d(16,3,3,padding=1),nn.Tanh())
            def forward(self,x):
                return (x[:,6:9]+.15*self.net(x)).clamp(0,1)
        self.model=ResidualInterp().to(self.dev)
        self.model.load_state_dict(self.ck["model_state"])
        self.model.eval();self.ok=True
        print("Loaded PyTorch checkpoint",PYTORCH_CHECKPOINT,"inference size",self.size)
    def apply(self,a,b,baseline,t):
        if not self.ok or t<=0 or t>=1:
            return baseline
        size=self.size
        parts=[cv2.resize(i,(size,size),interpolation=cv2.INTER_AREA) for i in (a,b,baseline)]
        x=np.concatenate(parts,axis=2).astype(np.float32)/255.0
        x=np.concatenate([x,np.full((size,size,1),t,np.float32)],axis=2)
        x=self.torch.from_numpy(np.moveaxis(x,2,0)[None].copy()).to(self.dev)
        with self.torch.no_grad():
            ml=self.model(x)[0].cpu().numpy().transpose(1,2,0)
        delta=(ml-parts[2].astype(np.float32)/255.0)*255.0
        delta=cv2.resize(delta,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
        result=np.clip(baseline.astype(np.float32)+ML_RESIDUAL_STRENGTH*delta,0,255).astype(np.uint8)
        result[mask_of(baseline)==0]=0
        return result


def add_section_title(writers, title, subtitle, manifest=None, family=""):
    """Distinct section boundary, no invented geographic or temporal continuity."""
    n=max(0,int(round(FPS*SECTION_TITLE_SECONDS)))
    if not n:return
    card=np.zeros((SIZE,SIZE,3),np.uint8)
    scale=max(.45,min(1.0,SIZE/1100))
    cv2.putText(card,title[:52],(SIZE//12,SIZE//2-18),cv2.FONT_HERSHEY_SIMPLEX,
                scale,(245,245,245),2,cv2.LINE_AA)
    cv2.putText(card,subtitle[:66],(SIZE//12,SIZE//2+25),cv2.FONT_HERSHEY_SIMPLEX,
                scale*.70,(165,195,215),1,cv2.LINE_AA)
    for _ in range(n):
        for key,w in writers.items():
            if key not in ("baseline","ml","difference"):continue
            w.add(card)
        if manifest is not None:
            manifest.append({"section":title,"kind":family,"frame_type":"section_title",
                             "utc":"","source_start_utc":"","source_end_utc":"","t":"",
                             "interpolation_mode":"none"})


def frame_clock(d0,d1,t,anchor=None,rotation0=None,rotation1=None,section=""):
    from datetime import timedelta
    at=d0+timedelta(seconds=(d1-d0).total_seconds()*t)
    label=at.strftime("%Y-%m-%d %H:%M UTC")
    if anchor:
        elapsed=(at-anchor).total_seconds()/86400
        label+=f" | +{elapsed:.1f} Earth d"
    if rotation0 is not None and rotation1 is not None:
        label+=f" | III {rotation0+(rotation1-rotation0)*t:.1f} rev"
    if 0<t<1:
        label="SYNTHETIC | "+label
    return label


def emit_transition(a,b,da,db,writers,manifest,section,anchor=None,rot0=None,rot1=None,kind="location",mode="flow"):
    elapsed_h=(db-da).total_seconds()/3600
    # A time gap spanning many days/years must not create false optical flow.
    use_flow=mode=="flow" and elapsed_h<=MAX_FLOW_GAP_HOURS
    flow=flow_prepare(a,b) if use_flow and INTERMEDIATE_FRAMES>0 else None
    for j in range(INTERMEDIATE_FRAMES+1):
        t=j/(INTERMEDIATE_FRAMES+1)
        if j==0:
            out=a
        elif not use_flow and LONG_GAP_MODE=="cut":
            out=a if t<0.5 else b
        else:
            out=interpolate(a,b,t,flow)
        label=frame_clock(da,db,t,anchor,rot0,rot1)
        if 0<t<1 and not use_flow:
            label="LONG GAP " + ("CUT" if LONG_GAP_MODE=="cut" else "CROSSFADE") + " | " + label
        baseframe=annotation(out,label,j==0,section)
        if "baseline" in writers:writers["baseline"].add(baseframe)
        if "ml" in writers:
            # ML only for temporally short observed pairs: long-gap model not valid.
            learned=ml.apply(a,b,out,t) if (ml:=writers.get("ml_model")) is not None and use_flow else out
            writers["ml"].add(annotation(learned,label,j==0,section))
        if "difference" in writers:
            learned=writers["ml_model"].apply(a,b,out,t) if ("ml_model" in writers and use_flow) else out
            delta=cv2.convertScaleAbs(cv2.absdiff(out,learned),alpha=4.0)
            writers["difference"].add(annotation(delta,"AMPLIFIED ML-BASELINE DIFF | "+label,j==0,section))
        manifest.append({"section":section,"kind":kind,"utc":label,"source_start_utc":da.isoformat(),
                         "source_end_utc":db.isoformat(),"t":round(t,6),"frame_type":"observation" if j==0 else "synthetic",
                         "interpolation_mode":"flow" if use_flow else LONG_GAP_MODE})


def render_location(name,group,paths,model,output,combined=None):
    unique={ident(r):r for r in group}
    group=list(unique.values())
    anchor=next((r for r in group if r.get("role")=="reference"),group[0])
    selected=sample_spread(group,MAX_IMAGES_PER_LOCATION,anchor)
    reference_path=resolve_path(anchor,paths)
    if reference_path is None:return [],[]
    reference=read_scaled(reference_path)
    anchor_d=parse_utc(anchor["utc"])
    try:anchor_rot=float(anchor.get("jupiter_rotations_since_reference", ""))
    except ValueError:anchor_rot=None
    metrics=[]; accepted=[]
    # Reference must exist in output, even if its UTC is not earliest.
    for r in selected:
        path=resolve_path(r,paths)
        if path is None:
            metrics.append({"bin":name,"image_id":r.get("image_id"),"status":"missing_image"})
            continue
        raw=read_scaled(path)
        if ident(r)==ident(anchor):
            aligned=raw;masked=mask_of(raw);metric={"status":"reference","overlap":1.0}
        else:
            aligned,masked,metric=register(reference,raw)
        output_row={"bin":name,"image_id":r["image_id"],"perijove":r.get("perijove"),
                    "utc":r["utc"],"source_path":str(path),"role":r.get("role", "candidate"),**metric}
        try:
            rot=float(r.get("jupiter_rotations_since_reference",""))
            output_row["stack_jupiter_rotations"]=round(rot-anchor_rot,6) if anchor_rot is not None else ""
        except (TypeError,ValueError):
            output_row["stack_jupiter_rotations"]=""
        output_row["elapsed_earth_days"]=round((parse_utc(r["utc"])-anchor_d).total_seconds()/86400,5)
        metrics.append(output_row)
        if aligned is None:
            continue
        accepted.append((r,enhance(aligned,masked),masked,output_row))
        if KEEP_ALIGNED_KEYFRAMES:
            folder=output/"aligned_keyframes"/name
            folder.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(folder/f"{r['image_id']}.png"),accepted[-1][1])
        if KEEP_PREVIEWS and ident(r)!=ident(anchor):
            folder=output/"overlay_previews"/name
            folder.mkdir(parents=True,exist_ok=True)
            a=enhance(reference,mask_of(reference))
            overlay=cv2.addWeighted(a,.5,accepted[-1][1],.5,0)
            cv2.imwrite(str(folder/f"{r['image_id']}_blend.jpg"),overlay)
    accepted.sort(key=lambda x:x[0]["utc"])
    return metrics,accepted


def choose_location_bins(bins,images):
    ranked=rank_bins(bins,images)
    if SELECT_BIN_NAMES:
        chosen=[r for r in ranked if r["bin"] in set(SELECT_BIN_NAMES)]
    else:
        chosen=ranked[:MAX_LOCATION_BINS] if MAX_LOCATION_BINS>0 else ranked
    return ranked,chosen


def make_location_movies(bins,images,model):
    ranked,chosen=choose_location_bins(bins,images)
    save_csv(OUTPUT_DIR/"location_bin_ranking.csv",ranked)
    print("Multi-perijove location candidates:",len(ranked),"selected:",len(chosen))
    scores=[]; all_manifest=[]; summary=[]
    combined={}
    try:
        for i,info in enumerate(chosen,1):
            name=info["bin"]
            print(f"Location {i}/{len(chosen)}: {name}",flush=True)
            if DRY_RUN:
                summary.append({**info,"status":"dry_run"})
                continue
            m,accepted=render_location(name,bins[name],images,model,OUTPUT_DIR)
            scores.extend(m)
            distinct=len({r[0].get("perijove") for r in accepted})
            if len(accepted)<MIN_ACCEPTED_LOCATION_IMAGES or distinct<MIN_DISTINCT_PERIJOVES:
                summary.append({**info,"status":"insufficient_verified_visual_alignments",
                                "accepted_images":len(accepted),"accepted_perijoves":distinct})
                continue
            # Open stacked streams only after a valid location was accepted.
            if RENDER_LOCATION_VIDEO and not combined:
                combined["baseline"]=MovieWriter(OUTPUT_DIR/"planet_locations_stacked.mp4")
                if model.ok:
                    combined["ml"]=MovieWriter(OUTPUT_DIR/"planet_locations_stacked_ml.mp4")
                    combined["ml_model"]=model
                    if RENDER_DIFFERENCE_VIDEO:
                        combined["difference"]=MovieWriter(OUTPUT_DIR/"planet_locations_difference.mp4")
            # Each location gets independent UTC reference and System III cycle zero.
            anchor=accepted[0];anchor_dt=parse_utc(anchor[0]["utc"])
            try: zero=float(anchor[0]["jupiter_rotations_since_reference"])
            except (TypeError,ValueError,KeyError):zero=None
            section=f"LOCATION {i}/{len(chosen)} {name[:22]} | RESET"
            writers=dict(combined)
            local=[]
            if RENDER_EACH_LOCATION:
                local_writer=MovieWriter(OUTPUT_DIR/"location_videos"/(name+".mp4"))
                writers["baseline"]=local_writer
                # To preserve combined stream AND per-bin stream, forward below.
            if RENDER_EACH_LOCATION and "baseline" in combined:
                class Forward:
                    def add(self, frame):
                        local_writer.add(frame)
                        combined["baseline"].add(frame)
                writers["baseline"] = Forward()
            add_section_title(writers,f"LOCATION {i} / {len(chosen)}",
                              "Timeline reset: earliest accepted UTC = t0",all_manifest,"location")
            for k in range(len(accepted)-1):
                ra,a,_,_ = accepted[k]; rb,b,_,_=accepted[k+1]
                da,db=parse_utc(ra["utc"]),parse_utc(rb["utc"])
                try:
                    rot0=float(ra["jupiter_rotations_since_reference"])-zero if zero is not None else None
                    rot1=float(rb["jupiter_rotations_since_reference"])-zero if zero is not None else None
                except (ValueError,TypeError,KeyError):rot0=rot1=None
                # Stream to both location and combined writers.
                emit_transition(a,b,da,db,writers,all_manifest,section,anchor_dt,rot0,rot1)
            last=accepted[-1];last_time=parse_utc(last[0]["utc"])
            label=last_time.strftime("%Y-%m-%d %H:%M UTC")+f" | +{(last_time-anchor_dt).total_seconds()/86400:.1f} Earth d"
            last_frame=annotation(last[1],label,True,section)
            if "baseline" in writers:writers["baseline"].add(last_frame)
            if "ml" in writers:writers["ml"].add(last_frame)
            if "difference" in writers:writers["difference"].add(np.zeros_like(last_frame))
            all_manifest.append({"section":section,"frame_type":"observation","source_start_utc":last[0]["utc"],"t":1})
            if RENDER_EACH_LOCATION:local_writer.close()
            summary.append({**info,"status":"rendered","accepted_images":len(accepted),
                            "accepted_perijoves":distinct,"first_accepted_utc":accepted[0][0]["utc"]})
    finally:
        for key,w in combined.items():
            if key!="ml_model":w.close()
    save_csv(OUTPUT_DIR/"location_alignment_scores.csv",scores,FIELDS)
    save_csv(OUTPUT_DIR/"location_sequences_summary.csv",summary)
    save_csv(OUTPUT_DIR/"location_frame_manifest.csv",all_manifest)


def make_spacecraft_movie(rows,images):
    # No SPICE re-projection: source photos in actual acquisition-time order.
    groups=defaultdict(list)
    for r in rows:
        p=str(r.get("perijove", "")).strip()
        if p and resolve_path(r,images) is not None:
            groups[p].append(r)
    keys=sorted(groups,key=lambda k:min(r["utc"] for r in groups[k]))
    if SELECT_PERIJOVES:
        keys=[k for k in keys if k.isdigit() and int(k) in SELECT_PERIJOVES]
    if MAX_SPACECRAFT_PASSES>0:keys=keys[:MAX_SPACECRAFT_PASSES]
    print("Selected spacecraft passes:",keys)
    manifest=[];summary=[]
    if DRY_RUN:
        save_csv(OUTPUT_DIR/"spacecraft_pass_selection.csv",[{"perijove":k,"images":len(groups[k])} for k in keys])
        return
    if not RENDER_SPACECRAFT_VIDEO or not keys:
        return
    writer=MovieWriter(OUTPUT_DIR/"spacecraft_multi_perijove.mp4")
    try:
        for n,k in enumerate(keys,1):
            selected=sample_spread(groups[k],MAX_IMAGES_PER_PASS)
            if not selected:continue
            section=f"SPACECRAFT | PJ {k} ({n}/{len(keys)})"
            print(section,"images",len(selected),flush=True)
            add_section_title({"baseline":writer},f"JUNO PJ {k}",
                              "New orbital pass | independent acquisition sequence",manifest,"spacecraft")
            if len(selected)==1:
                p=resolve_path(selected[0],images)
                a=read_scaled(p);a=enhance(a,mask_of(a))
                writer.add(annotation(a,selected[0]["utc"],True,section))
            for j in range(len(selected)-1):
                ra,rb=selected[j],selected[j+1]
                a=read_scaled(resolve_path(ra,images));b=read_scaled(resolve_path(rb,images))
                a=enhance(a,mask_of(a));b=enhance(b,mask_of(b))
                # Preserve spacecraft perspective; DO NOT rotate B to A using cloud match.
                # Local short-gap flow only. Cross-pass transitions are hard cuts.
                da,db=parse_utc(ra["utc"]),parse_utc(rb["utc"])
                emit_transition(a,b,da,db,{"baseline":writer},manifest,section,
                                anchor=parse_utc(selected[0]["utc"]),kind="spacecraft",
                                mode=SPACECRAFT_INTERPOLATION)
            if len(selected)>1:
                r=selected[-1];im=read_scaled(resolve_path(r,images));im=enhance(im,mask_of(im))
                writer.add(annotation(im,r["utc"],True,section))
            summary.append({"perijove":k,"images":len(selected),"first_utc":selected[0]["utc"],
                            "last_utc":selected[-1]["utc"]})
    finally:
        writer.close()
    save_csv(OUTPUT_DIR/"spacecraft_passes_summary.csv",summary)
    save_csv(OUTPUT_DIR/"spacecraft_frame_manifest.csv",manifest)


def main():
    if SIZE%2:raise ValueError("SIZE must be even for yuv420p")
    if shutil.which(FFMPEG) is None and not DRY_RUN:
        raise FileNotFoundError("FFmpeg executable not found; set FFMPEG path")
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    rows,bins=read_inputs()
    image_paths=scan_images()
    print(f"Loaded {len(rows)} unique image positions, {len(image_paths)} mapped images, {len(bins)} candidate bins")
    print("Physical time/rotation from existing SPICE catalogue. Images are not footprint-calibrated.")
    model=OptionalML() if not DRY_RUN else type("Dummy",(),{"ok":False})()
    make_location_movies(bins,image_paths,model)
    make_spacecraft_movie(rows,image_paths)
    print("Finished v1.1. Consult CSVs for acceptance and provenance.")


if __name__=="__main__":
    main()
