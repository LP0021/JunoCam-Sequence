"""V5.8 R3 mosaic: frozen E presentation-only editorial assembly."""
from __future__ import annotations
from hud import indicator
import argparse,csv,datetime as dt,hashlib,io,json,math,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageEnhance
HERE=Path(__file__).resolve().parent
FPS=24; HOLD=48; FADE=5; BEST=240
FILMS=('chronology','spacecraft','locations')
E_SHA='2803ae87376a39028a48cccb96a6531fa628d2e7debc220be90176d518da6e90'
C_SHA='8be138ea4e43ec953e9fbf4c4df79048bf9721dc6af0f9cdb34c02646a9eaa34'
LSK_SHA='70b11de874911058581cd1f4ca2c3d6662a222d85db727e39a89766ec3ff8093'
S_FIELDS=['film','order','enabled','clip_id','title','start_frame','end_frame']
B_FIELDS=['film','order','clip_id','start_frame','end_frame']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
def js(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x,indent=2,ensure_ascii=True),encoding='utf8');os.replace(t,p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def table(p,rows,fields):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(t,p)
def csvread(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def zcsv(z,n):return list(csv.DictReader(io.StringIO(z.read('review/'+n).decode('utf-8-sig'))))
def zjson(z,n):return json.loads(z.read('review/'+n))
def verify_ref(p,h):
    require(sha(p)==h,'Frozen reference changed: '+str(p))
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'ZIP CRC failure')
        s=zjson(z,'summary.json')
        for n,v in s['hashes'].items():require(hashlib.sha256(z.read('review/'+n)).hexdigest()==v,'Manifest changed '+n)
def catalogue(width):
    verify_ref(HERE/'E_EXPANDED_REFERENCE.zip',E_SHA);verify_ref(HERE/'C2_FULL_REFERENCE.zip',C_SHA)
    with zipfile.ZipFile(HERE/'C2_FULL_REFERENCE.zip') as z:
        epochs={r['pid']:float(r['et']) for r in zcsv(z,'c1_source_results.csv')}
    with zipfile.ZipFile(HERE/'E_EXPANDED_REFERENCE.zip') as z:
        jobs={x['key']:x for x in zjson(z,'v58e_tasks.json')};proto=zjson(z,'protocol.json')
        rows=[r for r in zcsv(z,'v58e_clips.csv') if r['phase']=='full' and int(r['width'])==width and r['state']=='PRESENTATION_REVIEW']
        clips={r['key']:dict(r,job=jobs[r['key']],ledger=[]) for r in rows}
        for f in zcsv(z,'v58e_frames.csv'):
            if f['key'] in clips:clips[f['key']]['ledger'].append(f)
    for k,c in clips.items():
        c['pj']='+'.join(x.removeprefix('PJ') for x in c['pj'].split('+'))
        c['ledger'].sort(key=lambda f:int(f['k']))
        require(len(c['ledger'])==int(c['frames']) and all(int(f['k'])==i for i,f in enumerate(c['ledger'])),'Invalid ledger '+k)
        require(c['job']['fps']==FPS and c['job']['method'] in ('same_cell','observed_cut') and c['method'] in ('same_cell','observed_cut'),'Unqualified method '+k)
        c['playback']=[f for f in c['ledger'] for _ in range(int(f['video_hold_frames'] or 1))]
        require(len(c['playback'])==int(c['decoded']) and len(c['sha256'])==64,'Decode ledger mismatch '+k)
        require(all(f['A'] in epochs and f['C'] in epochs for f in c['ledger']),'Unknown source epoch '+k)
    require(len(clips)==53,'Expected 53 admitted E clips')
    return clips,epochs,proto
def initial_script(clips):
    out=[]
    for film in FILMS:
        sel=[(k,c) for k,c in clips.items() if c['style']==('locations' if film=='locations' else 'chronology')]
        sel.sort(key=lambda t:(min(int(x) for x in t[1]['pj'].split('+')),float(t[1]['ledger'][0]['et']),t[0]))
        for i,(k,c) in enumerate(sel,1):
            title='PJ '+c['pj']+(' | Fixed-location comparison' if '+' in c['pj'] else ' | Sequence '+str(i).zfill(2))
            out.append(dict(film=film,order=i,enabled=1,clip_id=k,title=title,start_frame=0,end_frame=len(c['playback'])))
    return out
def normal_script(rows,clips):
    out=[]; seen=set()
    for r in rows:
        require(r['enabled'] in ('0','1',0,1),'enabled must be 0 or 1')
        if int(r['enabled'])==0:continue
        film,k=r['film'],r['clip_id'];require(film in FILMS and k in clips,'Invalid film/clip: '+str(r))
        c=clips[k];require(c['style']==('locations' if film=='locations' else 'chronology'),'Wrong clip style '+k)
        order,a,b=int(r['order']),int(r['start_frame']),int(r['end_frame'])
        require(order>0 and (film,order) not in seen and 0<=a<b<=len(c['playback']) and b-a>=FADE,'Invalid order/trim '+k)
        seen.add((film,order));out.append(dict(film=film,order=order,enabled=1,clip_id=k,title=r['title'],start_frame=a,end_frame=b))
    require(all(any(r['film']==f for r in out) for f in FILMS),'All three films need at least one enabled clip')
    return sorted(out,key=lambda r:(FILMS.index(r['film']),r['order']))
def best_default(rows,clips):
    out=[]
    for film in FILMS:
        candidates=[]
        for r in rows:
            if r['film']!=film:continue
            k=r['clip_id'];c=clips[k];a,b=r['start_frame'],r['end_frame']
            n=min(48,b-a)
            starts=range(a,b-n+1)
            start=max(starts,key=lambda x:sum(float(f['support']) for f in c['playback'][x:x+n])/n)
            support=sum(float(f['support']) for f in c['playback'][start:start+n])/n
            candidates.append((support,c['pj'],k,start,n))
        candidates.sort(reverse=True);picked=[];used=set();remain=BEST
        while remain:
            # Prefer different single perijoves and full two-second excerpts.
            rank=sorted(candidates,key=lambda x:(x[2] not in picked,x[1] not in used,'+' not in x[1],x[4]==48,x[0]),reverse=True)
            _,pj,k,a,n=rank[0]; n=min(n,remain)
            out.append(dict(film=film,order=1+sum(x['film']==film for x in out),clip_id=k,start_frame=a,end_frame=a+n))
            picked.append(k);used.add(pj);remain-=n
    return out
def normal_best(rows,script):
    result=[];seen=set()
    for r in rows:
        film,k=r['film'],r['clip_id'];o,a,b=map(int,(r['order'],r['start_frame'],r['end_frame']))
        require(film in FILMS and o>0 and (film,o) not in seen and a<b and any(s['film']==film and s['clip_id']==k and s['start_frame']<=a<b<=s['end_frame'] for s in script),'Best-of outside enabled screenplay')
        seen.add((film,o));result.append(dict(film=film,order=o,clip_id=k,start_frame=a,end_frame=b))
    for f in FILMS:require(sum(r['end_frame']-r['start_frame'] for r in result if r['film']==f)==BEST,'Best-of must be 240 frames: '+f)
    return sorted(result,key=lambda r:(FILMS.index(r['film']),r['order']))
def ffmpeg():
    p=os.environ.get('JUNOCAM_FFMPEG') or shutil.which('ffmpeg')
    if not p:
        import imageio_ffmpeg
        p=imageio_ffmpeg.get_ffmpeg_exe()
    return p
def clock(root,epochs,allow_et):
    lsk=root/'spice/data/lsk/naif0012.tls'
    try:
        import spiceypy as sp
        require(lsk.is_file() and sha(lsk)==LSK_SHA,'Missing or changed pinned LSK')
        sp.kclear()
        try:
            sp.furnsh(str(lsk));return {p:sp.et2utc(t,'ISOC',3).replace('T',' ')+' UTC' for p,t in epochs.items()},'UTC'
        finally:sp.kclear()
    except Exception as e:
        if not allow_et:raise ValueError('UTC conversion unavailable; restore SpiceyPy/naif0012.tls or explicitly use --allow-et: '+str(e))
        return {p:f'{t:.3f} ET seconds' for p,t in epochs.items()},'ET'
def source_inventory(clips,e_run,proto,mode):
    inventory={}
    for k,c in clips.items():
        c['pj']='+'.join(x.removeprefix('PJ') for x in c['pj'].split('+'))
        d=e_run/'products'/k;mp=d/'sequence.mp4';rec=d/'receipt.json'
        png_ok=False; hashes={}
        if mode!='mp4' and rec.is_file():
            r=read(rec);require(r['job']==c['job'] and r['script_sha']==proto['script_sha'] and r['state']=='PRESENTATION_REVIEW' and r['video']['sha256']==c['sha256'],'Local receipt differs from E: '+k)
            hashes=r['hashes']
            require(len(r['frame_metrics'])==len(c['ledger']),'Local frame ledger differs: '+k)
            for x,y in zip(r['frame_metrics'],c['ledger']):
                require(all(str(x[f])==y[f] for f in ('k','A','C','frame','mask','provenance')) and all(float(x[f])==float(y[f]) for f in ('et','u','dx','dy','support')),'Local frame ledger differs: '+k)
            png_ok=all((d/f['frame']).is_file() and (d/f['mask']).is_file() and f['frame'] in hashes and f['mask'] in hashes for f in c['ledger'])
        if png_ok:
            inventory[k]=dict(mode='png',directory=str(d),receipt_sha=sha(rec),hashes={n:hashes[n] for f in c['ledger'] for n in (f['frame'],f['mask'])})
        else:
            require(mode!='png','PNG/mask unavailable: '+k)
            require(mp.is_file() and sha(mp)==c['sha256'],'Missing/changed qualified MP4: '+str(mp))
            inventory[k]=dict(mode='mp4',directory=str(d),video_sha=c['sha256'])
    return inventory
def pixels(ff,c,src,a,b):
    d=Path(src['directory']);w=int(c['width']); size=w*w*3
    if src['mode']=='png':
        last=None; im=None
        for f in c['playback'][a:b]:
            if last!=f['frame']:
                for n in (f['frame'],f['mask']):require(sha(d/n)==src['hashes'][n],'Changed source asset '+str(d/n))
                with Image.open(d/f['frame']) as pic:im=pic.convert('RGB')
                require(im.size==(w,w),'Wrong source dimensions');last=f['frame']
            yield im,f
    else:
        p=subprocess.Popen([ff,'-v','error','-threads','2','-i',str(d/'sequence.mp4'),'-an','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
        try:
            for i,f in enumerate(c['playback']):
                raw=p.stdout.read(size);require(len(raw)==size,'Truncated E video '+c['key'])
                if a<=i<b:yield Image.frombytes('RGB',(w,w),raw),f
            require(not p.stdout.read(1) and p.wait()==0,'Unexpected decoded E length')
        finally:
            if p.poll() is None:p.kill();p.wait()
            p.stdout.close()
def layout(w):
    # Outside the native square; even output dimensions for yuv420p.
    return (w, w+2*round(w*.09/2)+2*round(w*.115/2))
def compose(im,f,row,c,times,alpha,highlight):
    w=im.width; h1=2*round(w*.09/2);h2=2*round(w*.115/2)
    if row['film']=='chronology':
        x,y=-int(f['dx']),-int(f['dy'])
        if x or y:
            temp=Image.new('RGB',im.size);temp.paste(im,(x,y));im=temp
    if alpha<1:im=ImageEnhance.Brightness(im).enhance(max(0,alpha))
    canvas=Image.new('RGB',(w,w+h1+h2));canvas.paste(im,(0,h1));d=ImageDraw.Draw(canvas)
    pad=round(w*.025); normal=HERE/'fonts/DejaVuSans.ttf';bold=HERE/'fonts/DejaVuSans-Bold.ttf'
    def line(s,y,size,b=False,col=(245,245,245)):
        size=max(8,round(w*size));font=ImageFont.truetype(str(bold if b else normal),size)
        while d.textlength(s,font=font)>w-2*pad and size>8:
            size-=1;font=ImageFont.truetype(str(bold if b else normal),size)
        d.text((pad,y),s,font=font,fill=col,anchor='lt')
    title=('BEST OF | ' if highlight else '')+row.get('title','PJ '+c['pj'])
    line(title[:31],round(w*.028),.026,True)
    obs=f['provenance'] in ('OBSERVED_MAP_DISPLAY','FIXED_LOCATION_OBSERVATION_CUT_NO_FORECAST')
    perijove=c['pj']
    if '+' in perijove:perijove=str(int(f['A'].split('_')[2][:2]))
    tag='CAMERA / observed geographic map' if obs else 'SYNTHETIC / retrospective same-cell'
    base=w+h1
    line('PJ '+perijove+'  |  '+row['film'].upper()+'  |  '+tag,base+round(w*.008),.028,True)
    line('Last image: '+times[f['A']],base+round(w*.045),.024)
    line('Next image: '+times[f['C']],base+round(w*.078),.024)
    return indicator(canvas,obs,float(f['u']))
def decoded_count(ff,p,w,h):
    cmd=[ff,'-v','error','-i',str(p),'-an','-vf','scale=32:32','-f','rawvideo','-pix_fmt','rgb24','-']
    r=subprocess.run(cmd,stdout=subprocess.PIPE,check=True)
    require(len(r.stdout)%(32*32*3)==0,'Partial decoded frame');return len(r.stdout)//(32*32*3)
def encode_segment(ff,dest,row,c,src,times,threads,crf,highlight,signature):
    dest.parent.mkdir(parents=True,exist_ok=True);receipt=dest.with_suffix('.json')
    a,b=row['start_frame'],row['end_frame'];n=b-a; hold=0 if highlight else HOLD;expected=n+hold
    if dest.is_file() and receipt.is_file():
        r=read(receipt)
        if r.get('signature')==signature and r.get('frames')==expected and r.get('sha256')==sha(dest):return dict(r,reused=True)
    w=int(c['width']);W,H=layout(w);tmp=dest.with_suffix('.part.mp4')
    cmd=[ff,'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-threads',str(threads),'-crf',str(crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE);count=0
    try:
        for i,(im,f) in enumerate(pixels(ff,c,src,a,b)):
            if i==0 and hold:
                full=compose(im,f,row,c,times,1,highlight).tobytes()
                for j in range(hold):
                    p.stdin.write(compose(im,f,row,c,times,j/max(1,FADE-1),highlight).tobytes() if j<FADE else full);count+=1
            alpha=min(1.,(i/max(1,FADE-1)) if highlight else 1.,(n-1-i)/max(1,FADE-1))
            p.stdin.write(compose(im,f,row,c,times,alpha,highlight).tobytes());count+=1
        p.stdin.close();require(p.wait()==0,'FFmpeg encoding failed')
        require(count==expected and decoded_count(ff,tmp,W,H)==expected,'Segment decoded length mismatch')
        os.replace(tmp,dest);r=dict(signature=signature,frames=count,sha256=sha(dest),reused=False);js(receipt,r);return r
    finally:
        if p.poll() is None:p.kill();p.wait()
        if p.stdin and not p.stdin.closed:p.stdin.close()
def concatenate(ff,segments,dest,expected):
    # concat file in segment directory; filenames generated internally, no user interpolation.
    lst=segments[0].parent/'concat.txt'
    lst.write_text(''.join("file '"+p.name+"'\n" for p in segments),encoding='utf8')
    tmp=dest.with_suffix('.part.mp4');dest.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([ff,'-y','-v','error','-f','concat','-safe','1','-i',str(lst),'-c','copy','-movflags','+faststart',str(tmp)],check=True)
    require(decoded_count(ff,tmp,0,0)==expected,'Final movie decoded length mismatch');os.replace(tmp,dest)
def archive(run,summary):
    rev=run/'review'; rev.mkdir(exist_ok=True)
    summary['hashes']={p.name:sha(p) for p in sorted(rev.iterdir()) if p.is_file() and p.name!='summary.json'}
    js(rev/'summary.json',summary)
    with zipfile.ZipFile(run/'review.part.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in rev.iterdir():
            if p.is_file():z.write(p,'review/'+p.name)
    os.replace(run/'review.part.zip',run/'review.zip')
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['check','plan','full','resume'])
    p.add_argument('--root',type=Path,default=Path(os.environ.get('JUNOCAM_PROJECT_ROOT',Path.home()/'JunoCam_study')))
    p.add_argument('--e-run',type=Path);p.add_argument('--width',type=int,choices=[1024,1920,2560,3840],default=1920)
    p.add_argument('--source',choices=['auto','png','mp4'],default='auto');p.add_argument('--plan-run',type=Path);p.add_argument('--from-run',type=Path)
    p.add_argument('--allow-et',action='store_true');p.add_argument('--regenerate-best-of',action='store_true');p.add_argument('--threads',type=int,default=4);p.add_argument('--crf',type=int,default=16)
    p.add_argument('--acknowledge-experimental',action='store_true',help='Compatibility option; presentation only')
    a=p.parse_args(argv);root=a.root.resolve();base=root/'spice/results_ml_v5_8_r3_mosaic';require(1<=a.threads<=32 and 0<=a.crf<=35,'Invalid encoder settings')
    if a.mode=='resume':
        run=a.from_run or next((x.parent.parent for x in sorted(base.glob('run_*/review/config.json'),reverse=True) if read(x).get('mode')=='full'),None)
        require(run is not None,'No FULL run to resume');run=run.resolve();cfg=read(run/'review/config.json');require(cfg['script_sha']==sha(__file__),'Resume code changed')
        a.width=cfg['width'];a.source=cfg['source'];a.e_run=Path(cfg['e_run']);a.allow_et=cfg['allow_et'];a.threads=cfg['threads'];a.crf=cfg['crf']
    else:
        if a.plan_run:
            prior=read(a.plan_run/'review/config.json');a.width=prior['width']
            if a.e_run is None:a.e_run=Path(prior['e_run'])
        run=base/('run_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    clips,epochs,proto=catalogue(a.width);ff=ffmpeg()
    subprocess.run([ff,'-version'],stdout=subprocess.DEVNULL,check=True)
    e_run=(a.e_run or root/'spice/results_ml_v5_8_e/run_20261222T134828_857570Z').resolve()
    print('E SOURCE',e_run,'WIDTH',a.width,'ADMITTED',len(clips),'FFMPEG',ff,flush=True)
    if a.mode=='check':
        print('CHECK passed frozen E and C2 references; checking timestamp conversion and source inventory')
        _,kind=clock(root,epochs,a.allow_et);inv=source_inventory(clips,e_run,proto,a.source);print('CHECK PASS',kind,{m:sum(v['mode']==m for v in inv.values()) for m in ('png','mp4')});return
    rev=run/'review';rev.mkdir(parents=True,exist_ok=True);print('OUTPUT',run,flush=True)
    summ=dict(version='V5.8 R3 mosaic',status='FAILED',width=a.width,publication=False,physical_forecast=False)
    started=time.monotonic()
    try:
        if a.mode=='resume' or a.plan_run:
            src_rev=rev if a.mode=='resume' else a.plan_run/'review';script=normal_script(csvread(src_rev/'screenplay.csv'),clips)
            best=best_default(script,clips) if a.regenerate_best_of else normal_best(csvread(src_rev/'best_of.csv'),script)
        else:
            script=normal_script(initial_script(clips),clips);best=best_default(script,clips)
        best=normal_best(best,script)
        table(rev/'screenplay.csv',script,S_FIELDS);table(rev/'best_of.csv',best,B_FIELDS)
        cfg=dict(mode='full' if a.mode in ('full','resume') else 'plan',width=a.width,source=a.source,e_run=str(e_run),allow_et=a.allow_et,threads=a.threads,crf=a.crf,script_sha=sha(__file__),e_sha=E_SHA,c2_sha=C_SHA)
        js(rev/'config.json',cfg)
        time_labels,kind=clock(root,epochs,a.allow_et)
        inv=source_inventory({k:clips[k] for k in {r['clip_id'] for r in script}},e_run,proto,a.source)
        table(rev/'source_inventory.csv',[dict(clip_id=k,mode=v['mode'],source=v['directory'],min_canvas=clips[k]['min_canvas'],source_mp4_sha=clips[k]['sha256']) for k,v in sorted(inv.items())],['clip_id','mode','source','min_canvas','source_mp4_sha'])
        timeline=[]
        for film in FILMS:
            pos=0
            for r,highlight in [(r,False) for r in script if r['film']==film]+[(r,True) for r in best if r['film']==film]:
                c=clips[r['clip_id']];a0,b0=r['start_frame'],r['end_frame']
                timeline.append(dict(film=film,order=r['order'],section='best_of' if highlight else 'sequence',clip_id=r['clip_id'],film_start_frame=pos,film_end_frame=pos+(b0-a0)+(0 if highlight else HOLD),source_start_frame=a0,source_end_frame=b0,last_image=time_labels[c['playback'][a0]['A']],next_image=time_labels[c['playback'][b0-1]['C']],min_source_canvas=c['min_canvas']))
                pos=timeline[-1]['film_end_frame']
        table(rev/'film_timeline.csv',timeline,['film','order','section','clip_id','film_start_frame','film_end_frame','source_start_frame','source_end_frame','last_image','next_image','min_source_canvas'])
        summ.update(timestamp_type=kind,admitted_E_clips=len(clips),selected_sequences=len(script),source_modes={m:sum(v['mode']==m for v in inv.values()) for m in ('png','mp4')},films={f:dict(sequences=sum(r['film']==f for r in script),frames=sum(HOLD+r['end_frame']-r['start_frame'] for r in script if r['film']==f)+BEST,best_of_frames=BEST) for f in FILMS})
        for v in summ['films'].values():v['seconds']=v['frames']/FPS
        if a.mode=='plan':summ['status']='PLAN_REVIEW_REQUIRED';return
        total=sum(v['frames'] for v in summ['films'].values());done=0;fresh_frames=0;fresh_seconds=0.;receipts=[]
        for film in FILMS:
            segdir=run/'segments'/film;segments=[];expected=0
            jobs=[(r,False) for r in script if r['film']==film]+[(dict(r,title='PJ '+clips[r['clip_id']]['pj']+' | Highlights'),True) for r in best if r['film']==film]
            for i,(r,highlight) in enumerate(jobs,1):
                k=r['clip_id'];dest=segdir/f'{i:04d}.mp4'
                sig=digest([cfg,r,highlight,inv[k],time_labels,sha(HERE/'fonts/DejaVuSans.ttf'),sha(HERE/'fonts/DejaVuSans-Bold.ttf')])
                tick=time.monotonic();result=encode_segment(ff,dest,r,clips[k],inv[k],time_labels,a.threads,a.crf,highlight,sig)
                if not result['reused']:fresh_frames+=result['frames'];fresh_seconds+=time.monotonic()-tick
                segments.append(dest);expected+=result['frames'];done+=result['frames'];receipts.append(dict(film=film,index=i,clip_id=k,highlight=highlight,**result))
                table(rev/'segments.csv',receipts,['film','index','clip_id','highlight','signature','frames','sha256','reused'])
                elapsed=time.monotonic()-started;eta=fresh_seconds/fresh_frames*(total-done)/60 if fresh_frames else None;estimate=f'{eta:.1f} min' if eta is not None else 'pending first new segment'
                print(f'FINAL {film} {i}/{len(jobs)} | {done}/{total} frames ({done/total:.1%}) | elapsed {elapsed/60:.1f} min | remaining ~{estimate} | reused={result["reused"]}',flush=True)
            dest=run/'films'/f'JunoCam_V58R3_{film}_mosaic.mp4';concatenate(ff,segments,dest,expected)
            summ['films'][film].update(path=str(dest),sha256=sha(dest),decoded_frames=expected,bytes=dest.stat().st_size)
        summ['status']='FINAL_PRESENTATION_REVIEW_REQUIRED'
    finally:
        summ['elapsed_seconds']=time.monotonic()-started;archive(run,summ);print('STATUS',summ['status'],'REVIEW',run/'review.zip',flush=True)
if __name__=='__main__':main()
