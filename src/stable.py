"""R11.1.4 Stable HD geometry for V5.8 R3."""
import hashlib, csv
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from mask_centerline import measure, corrections, wrap
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(n):
    with open(Path(__file__).with_name(n),encoding="utf-8-sig") as f:return list(csv.DictReader(f))
hashes={r['id']:r['sha256'] for r in load('source_hashes.csv')}
reference={r['product_id']:r for r in load('PJ36_reference.csv')}
C={'max_source_pixels': 16000000, 'sequence_working_size': 512, 'sequence_canvas_factor': 2.5, 'centerline_min_pixels': 1500, 'centerline_min_density_separation': 0.12, 'centerline_min_white_offset': 0.05, 'centerline_min_pca_anisotropy': 0.12, 'centerline_roi_radius_factor': 1.05, 'centerline_max_gap_seconds': 900, 'centerline_min_fill': 0.15, 'centerline_max_fill': 0.9, 'centerline_pca_max_disagreement': 40}
def warp(im,mask,M,shape):
 # Identical weighting and cutoff to R11.1.4, but process one channel at a time.
 weight=cv2.warpAffine(mask.astype(np.float32),M,shape,flags=cv2.INTER_LINEAR);ok=weight>.999;den=np.maximum(weight,1e-6);out=np.zeros((*ok.shape,3),np.uint8)
 for k in range(3):
  z=cv2.warpAffine(im[:,:,k].astype(np.float32)*mask,M,shape,flags=cv2.INTER_LINEAR);out[:,:,k]=np.clip(np.rint(z/den),0,255).astype(np.uint8)
 out[~ok]=0;return out,ok

def geom(c):
 w=int(c['sequence_working_size']);p=round(w*float(c['sequence_canvas_factor']));p+=p%2
 return w,p,np.array([[1.,0,(p-w)/2],[0,1.,(p-w)/2],[0,0,1.]])
def read_rgba(path):
 p=Path(path)
 c=C
 with Image.open(p) as im:
  W,H=im.size
  if W*H>c['max_source_pixels']:raise ValueError('source pixel limit')
  rgba=np.asarray(im.convert('RGBA'))
 return rgba

def support_of(rgba):
 H,W=rgba.shape[:2]
 w,pad,P=geom(C)
 s=w/max(W,H);nw,nh=max(1,round(W*s)),max(1,round(H*s));rgb=cv2.resize(rgba[:,:,:3],(nw,nh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)[...,::-1].copy();alpha=cv2.resize(rgba[:,:,3],(nw,nh),interpolation=cv2.INTER_NEAREST)==255;del rgba
 valid=cv2.erode((alpha&(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)>8)).astype(np.uint8),np.ones((3,3),np.uint8))>0
 x,y=(w-nw)//2,(w-nh)//2
 m=np.zeros((w,w),bool)
 m[y:y+nh,x:x+nw]=valid
 return m

def measure_source(path):
 m=support_of(read_rgba(path))
 w,pad,P=geom(C)
 pm=cv2.warpAffine(m.astype(np.float32),P[:2],(pad,pad))>.999
 return measure(pm,C),np.packbits(m)

def native_render(c,row,T,w,pad,size):
 # Compose native pixels -> exact legacy working resize -> padded rotated canvas -> display.
 # Preserve the measured pivot/roll and viewport; no intermediate 512px RGB resampling.
 p=Path(row['resolved_path']);h=sha(p)
 if h!=row['sha256']:raise ValueError('source changed before native render')
 with Image.open(p) as src:
  W,H=src.size
  if W*H>c['max_source_pixels']:raise ValueError('source pixel limit')
  rgba=np.asarray(src.convert('RGBA'))
 sx=w/max(W,H);nw,nh=max(1,round(W*sx)),max(1,round(H*sx));x,y=(w-nw)//2,(w-nh)//2
 A=np.array([[nw/W,0,x+(nw/W-1)/2],[0,nh/H,y+(nh/H-1)/2],[0,0,1.]])
 d=size/pad;D=np.array([[d,0,(d-1)/2],[0,d,(d-1)/2],[0,0,1.]])
 im,opaque=warp(rgba[:,:,:3][...,::-1],rgba[:,:,3]==255,(D@T@A)[:2],(size,size))
 if sha(p)!=h:raise ValueError('source changed during native render')
 m=support_of(rgba)
 valid=cv2.warpAffine(m.astype(np.float32),(D@T)[:2],(size,size),flags=cv2.INTER_LINEAR)>.999
 valid &= opaque
 im[~valid]=0
 return im,valid

def matrix(q,ang):
 w,pad,P=geom(C)
 pivot=(q.get('pivot_x',(pad-1)/2),q.get('pivot_y',(pad-1)/2))
 T=np.vstack([cv2.getRotationMatrix2D(pivot,ang,1.),[0,0,1.]])@P
 pts=cv2.transform(np.array([[[0.,0.],[w-1.,0.],[w-1.,w-1.],[0.,w-1.]]]),T[:2])[0]
 return (T,True) if np.isfinite(pts).all() and (pts>=-1).all() and (pts<=pad).all() else (P,False)

def solve(rows,parse):
 measures=[]
 for i,r in enumerate(rows):
    q,packed=measure_source(r['source_path'])
    q['packed']=packed
    dt=(parse(r['utc'])-parse(rows[i-1]['utc'])).total_seconds() if i else 0
    q.update(gap_seconds=dt,boundary=i>0 and dt<=0)
    measures.append(q)
 for r,q,s in zip(rows,measures,corrections(measures,'canvas',C['centerline_max_gap_seconds'])):
    ang=s['correction_ccw']
    T,ok=matrix(q,ang)
    if not ok:ang=0.;s['correction_status']='UNRESOLVED_CANVAS_LIMIT_RAW'
    key=r['image_id'];ref=reference.get(key)
    mask=cv2.warpAffine(np.unpackbits(q['packed']).reshape(512,512).astype('f'),T[:2],(1280,1280))>.999
    iou=None
    if ref:
        target=np.fromfile(Path(__file__).with_name('reference_masks')/f"{int(ref['frame']):05}.png",dtype=np.uint8)
        target=cv2.imdecode(target,0)>127
        iou=float((mask&target).sum()/max(1,(mask|target).sum()))
    r['stable']=dict(mask_iou=iou,rotation_deg=ang,status=s['correction_status'],segment=s['segment'],
        pivot_x=q.get('pivot_x',639.5),pivot_y=q.get('pivot_y',639.5),pixels=q['pixels'],
        canvas_angle=q['canvas_angle_cw'],matrix=T.tolist(),
        original_hash_match=hashes.get(key)==r['digest'] if key in hashes else None,
        ref_delta_deg=wrap(ang-float(ref['canvas_correction_ccw'])) if ref else None)
def render(r,size):
 s=r['stable']
 return native_render(C,dict(resolved_path=r['source_path'],sha256=r['digest']),np.array(s['matrix']),512,1280,size)
