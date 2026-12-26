"""Continuous display orientation, bidirectional flow and sampled C2 camera motion."""
import cv2,numpy as np,zipfile,math,json
import junocam_four_videos_v3_2 as old
import v58final as util
v=old.previous;core=v.core
def trajectories():
    with zipfile.ZipFile(util.HERE/'C2_FULL_REFERENCE.zip') as z:
        jobs={x['key']:(x['A'],x['C']) for x in util.zcsv(z,'c1_interval_plan.csv') if x['state']=='READY'}
        data={}
        for x in util.zcsv(z,'c1_trajectory.csv'):
            if x['key'] in jobs:
                data.setdefault(jobs[x['key']],{})[int(x['k'])]=[float(x[c]) for c in ('et','x','y','z')]+list(np.array(json.loads(x['rotation'])).flatten())
    return {k:np.array([a[j] for j in range(10)]) for k,a in data.items() if set(a)==set(range(10))}
def aligned(r,idx,film,size):
    if film=='locations':
        raw=v.read_frame(r,idx)
        angle=-float(r['angle'])
        im,info=old.testing.put_centered(raw,angle,1.,.76)
        if info['status']!='ok':return raw,0.,'source fallback',core.mask_of(raw)>0
        return im,angle,'location ORB',core.mask_of(im)>0
    import stable
    im,m=stable.render(r,size)
    return im,r['stable']['rotation_deg'],r['stable']['status'],m
def camera(im,path,t,strength,global_path=False):
    if path is None:return im
    # Unit line of sight and relative range in the starting camera basis.
    time=path[0,0]+t*(path[-1,0]-path[0,0])
    xyz=np.array([np.interp(time,path[:,0],path[:,i]) for i in range(1,4)])
    x0=path[0,1:4];rot=path[0,4:].reshape(3,3)
    direction=(xyz/np.linalg.norm(xyz)-x0/np.linalg.norm(x0))@rot
    w=len(im);gain=strength if global_path else strength*math.sin(math.pi*t)**2
    dx,dy=np.clip(direction[:2]*gain,-.19,.19)*w
    z=1+np.clip((np.linalg.norm(x0)/np.linalg.norm(xyz)-1)*gain,-.18,.24)
    mat=cv2.getRotationMatrix2D((w/2,w/2),0,float(z));mat[:,2]+=[dx,-dy]
    return cv2.warpAffine(im,mat,(w,w))
class Pair:
    def __init__(self,a,b,allow,ma,mb):
        self.a=a;self.b=b;self.w=len(a)
        self.ma=ma;self.mb=mb
        self.flow=None
        overlap=np.sum(self.ma&self.mb)/max(1,np.sum(self.ma|self.mb))
        if allow and overlap>.18:
            f,g=v.flow_interpolated(a,b,0,flow_size=min(len(a),640))
            y,x=np.indices(a.shape[:2],dtype=np.float32);self.grid=np.stack([x,y],2)
            def reliable(u,rev):
                back=cv2.remap(rev,self.grid+u,None,cv2.INTER_LINEAR)
                ok=(np.linalg.norm(back+u,axis=2)<.009*len(a))&(np.linalg.norm(u,axis=2)<.13*len(a))&self.ma&self.mb
                return u*cv2.GaussianBlur(ok.astype('f'),(0,0),1.5)[:,:,None]
            self.flow=(reliable(f,g),reliable(g,f))
    def frame(self,t,model):
        if self.flow is None:return cv2.addWeighted(self.a,1-t,self.b,t,0)
        f,g=self.flow
        left=cv2.remap(self.a,self.grid-t*f,None,cv2.INTER_LINEAR)
        right=cv2.remap(self.b,self.grid-(1-t)*g,None,cv2.INTER_LINEAR)
        out=cv2.addWeighted(left,1-t,right,t,0)
        holes=(core.mask_of(out)==0)&self.ma&self.mb
        if holes.any():out[holes]=cv2.addWeighted(self.a,1-t,self.b,t,0)[holes]
        if model.ok:
            correction=model.apply(self.a,self.b,out,t)
            mixed=cv2.addWeighted(out,1-math.sin(math.pi*t)**2,correction,math.sin(math.pi*t)**2,0)
            both=self.ma&self.mb;out[both]=mixed[both]
        out[~(self.ma|self.mb)]=0
        return out
