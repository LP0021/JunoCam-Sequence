"""Binary mask geometry only. Image angles clockwise; applied OpenCV angles CCW.
Local circular ROI is an enclosing-support approximation, NOT a measured planetary limb.
"""
import math
import cv2
import numpy as np

def wrap(a):return (float(a)+180)%360-180

def direction(v):return math.degrees(math.atan2(float(v[1]),float(v[0])))

def measure(mask,c):
    m=np.asarray(mask,dtype=bool);h,w=m.shape;ys,xs=np.where(m);n=len(xs)
    r=dict(pixels=n,area_fraction=n/m.size,status='UNRESOLVED',reason='',local_angle_cw=None,canvas_angle_cw=None,pca_angle_cw=None,pca_valid=False)
    if n< c['centerline_min_pixels']:
        r['reason']='TOO_FEW_WHITE_PIXELS';return r
    pts=np.column_stack((xs,ys)).astype(np.float32);white=pts.mean(axis=0,dtype=np.float64)
    # Enclosing circle from foreground geometry; translation and scale covariant (up to rasterisation).
    hull=cv2.convexHull(pts);(cx,cy),radius=cv2.minEnclosingCircle(hull);radius=float(radius);R=radius*c['centerline_roi_radius_factor'];center=np.array([cx,cy],float)
    yy,xx=np.ogrid[:h,:w];roi=(xx-cx)**2+(yy-cy)**2<=R*R;black=roi&~m;by,bx=np.where(black);N=int(roi.sum());fill=n/max(1,N)
    clip=(cx-R<0 or cy-R<0 or cx+R>w-1 or cy+R>h-1)
    cov=np.cov(pts.T);eig,V=np.linalg.eigh(cov);anis=float((eig[1]-eig[0])/max(eig.sum(),1e-12))
    r.update(white_x=float(white[0]),white_y=float(white[1]),pivot_x=cx,pivot_y=cy,enclosing_radius=radius,roi_radius=R,roi_fill=fill,roi_clipped=bool(clip),pca_anisotropy=anis)
    # Entire canvas black/white centroid difference is a translation-confounded diagnostic control.
    canvas=np.array([(w-1)/2,(h-1)/2]);v=white-canvas
    if np.linalg.norm(v)>1e-6:r['canvas_angle_cw']=direction(v)
    if not len(bx) or radius<1:r['reason']='NO_LOCAL_BLACK_SUPPORT';return r
    blackc=np.array([bx.mean(),by.mean()]);d=white-blackc;sep=float(np.linalg.norm(d)/radius);offset=float(np.linalg.norm(white-center)/radius);mid=(white+blackc)/2
    r.update(black_x=float(blackc[0]),black_y=float(blackc[1]),separator_x=float(mid[0]),separator_y=float(mid[1]),density_separation=sep,white_offset=offset)
    if sep>1e-8:
        a=direction(d);r['local_angle_cw']=a;r['separator_angle_cw']=wrap(a+90)
        # Compare PCA axes (long and short); pick most parallel to the directional axis,
        # then resolve sign using the local black->white vector. Not independent validation.
        unit=d/np.linalg.norm(d);k=int(np.argmax(np.abs(V.T@unit)));axis=V[:,k];axis=axis if np.dot(axis,unit)>=0 else -axis
        pa=direction(axis);diff=abs(wrap(pa-a));r.update(pca_angle_cw=pa,pca_axis='MAJOR' if k==1 else 'MINOR',pca_disagreement_deg=diff,pca_valid=bool(anis>=c['centerline_min_pca_anisotropy'] and diff<=c['centerline_pca_max_disagreement']))
    why=[]
    if clip:why.append('LOCAL_ROI_CLIPPED')
    if not c['centerline_min_fill']<=fill<=c['centerline_max_fill']:why.append('MASK_FILL_OUT_OF_RANGE')
    if sep<c['centerline_min_density_separation'] or offset<c['centerline_min_white_offset']:why.append('WEAK_DIRECTIONAL_ASYMMETRY')
    if r['local_angle_cw'] is None:why.append('NO_DIRECTION')
    r['reason']=';'.join(why);r['status']='UNRESOLVED' if why else 'MASK_AXIS_HYPOTHESIS';r['pca_valid']=bool(r['pca_valid'] and not why)
    return r

def corrections(rows,method,max_gap=900):
    key={'local':'local_angle_cw','pca':'pca_angle_cw','canvas':'canvas_angle_cw'}[method];out=[];ref=last=None;acc=0.;segment=-1
    for i,r in enumerate(rows):
        a=r.get(key);ok=a is not None and (method=='canvas' or r['status']=='MASK_AXIS_HYPOTHESIS') and (method!='pca' or r['pca_valid'])
        boundary=i==0 or bool(r.get('boundary',False)) or r.get('gap_seconds',0)>max_gap
        if not ok:
            out.append(dict(segment=-1,correction_ccw=0.,delta_yaw_cw=None,correction_status='UNRESOLVED_RAW',reference_index=None));ref=last=None;acc=0.;continue
        if boundary or last is None:
            segment+=1;ref=i+1;acc=0.;delta=None;status='SEGMENT_REFERENCE'
        else:
            delta=wrap(a-last);acc+=delta;status='MASK_AXIS_VISUAL_CORRECTION' if method!='canvas' else 'CANVAS_DENSITY_TRANSLATION_CONFOUNDED'
        out.append(dict(segment=segment,correction_ccw=acc,delta_yaw_cw=delta,correction_status=status,reference_index=ref));last=a
    return out

def draw(mask,r):
    im=cv2.cvtColor(mask.astype(np.uint8)*255,cv2.COLOR_GRAY2BGR)
    if 'pivot_x' not in r:return im
    def pt(x,y):return (int(round(x)),int(round(y)))
    p=pt(r['pivot_x'],r['pivot_y']);cv2.circle(im,p,round(r['roi_radius']),(180,180,0),1,cv2.LINE_AA);cv2.circle(im,p,3,(255,200,0),-1)
    if 'black_x' in r:
        w=pt(r['white_x'],r['white_y']);b=pt(r['black_x'],r['black_y']);cv2.arrowedLine(im,b,w,(0,150,255),2,cv2.LINE_AA,tipLength=.15);cv2.circle(im,w,4,(0,80,255),-1);cv2.circle(im,b,4,(255,150,0),-1)
        a=math.radians(r.get('separator_angle_cw',0));x,y=r['separator_x'],r['separator_y'];q=r['roi_radius'];cv2.line(im,pt(x-q*math.cos(a),y-q*math.sin(a)),pt(x+q*math.cos(a),y+q*math.sin(a)),(0,200,70),2,cv2.LINE_AA)
    return im
