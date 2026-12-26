"""V5.8 Final R3. Complete passes in original image space."""
import sys,os,time,datetime,argparse,subprocess,shutil,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cv2,numpy as np
from PIL import Image,ImageDraw
from collections import defaultdict,Counter
import motion,stable
import source_recovery as recovery
import junocam_four_videos_v3_2 as old
import v58final as util
from hud import font,indicator
v=old.previous; core=v.core
def stamp(row):
    return core.parse_utc(row['utc']).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]+' UTC'
def draw(im,title,film,r,s,t,alpha=1,mode='actual'):
    w=len(im); c=Image.new('RGB',(w,w+2*round(.103*w)))
    pic=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    if alpha<1:pic=pic.point(lambda i:i*alpha)
    c.paste(pic,(0,round(w*.09)));d=ImageDraw.Draw(c)
    def label(text,x,y,size,limit=.95):
        sz=round(w*size)
        while sz>8 and d.textlength(text,font=font(sz))>w*limit:sz-=1
        d.text((round(x*w),round(y*w)),text,font=font(sz),fill='#f3f6fa',anchor='lt')
    label(title,.022,.026,.034,.625)
    label('PJ '+r['perijove']+'   /   '+film.upper()+('   /   VISUAL MATCH' if film=='locations' else ''),.022,1.095,.025)
    label('Last image    '+stamp(r),.022,1.132,.022)
    label('Next image   '+(stamp(s) if s else 'End of sequence'),.022,1.165,.022)
    if mode=='visual dissolve':label('DISSOLVE',.788,1.096,.019,.19)
    return indicator(c,t==0,t)
def prepare(a,run):
    old.PROJECT_DIR=a.root;old.OUTPUT_DIR=run/'work';old.SIZE=a.width
    old.SELECT_PERIJOVES=[];old.SAVE_ALL_STABILIZED_FRAMES=False;old.MAX_LOCATION_ANCHORS=12
    old.configure_previous();v.SAVE_OVERLAY_PREVIEWS=False
    core.ROTATION_CSV=a.root/'spice/results_v4_rotation_alignment/jupiter_rotation_cycles.csv'
    cv2.setNumThreads(a.threads)
    # Match the same product and UTC even if the historical CSV includes a filename suffix.
    def identity(r):
        key=recovery.product(r.get('image_id')) or recovery.product(r.get('source_path'))
        try:utc=core.parse_utc(r['utc']).isoformat()
        except (ValueError,TypeError,KeyError):utc=str(r.get('utc') or '').strip()
        return (key or str(r.get('image_id','')).strip().upper(),utc)
    core.ident=identity
    rows,bins=core.read_inputs()
    index,roots=recovery.scan(a.root,a.image_root)
    idx={}
    util.table(run/'review/image_roots.csv',roots,['root','exists','mapprojected_files','raw_files_excluded','scan_errors'])
    # Use the frozen catalogue only for missing/unparseable pass identifiers.
    import csv,io,zipfile
    ref=Path(__file__).parent/'C2_FULL_REFERENCE.zip'
    if util.sha(ref)!=util.C_SHA:raise ValueError('Frozen catalogue hash mismatch')
    with zipfile.ZipFile(ref) as z:
        lookup={r['product_id']:(recovery.pj_number(r['group']),r['catalogue_utc']) for r in csv.DictReader(io.StringIO(z.read('review/c1_catalogue_inventory.csv').decode('utf-8-sig')))}

    groups=defaultdict(list);audit=[];byid={}
    for r in sorted(rows,key=lambda x:core.parse_utc(x['utc'])):
        original_pj=str(r.get('perijove',''))
        key=identity(r)[0]
        pj=recovery.pj_number(original_pj) or recovery.pj_number(r.get('group'))
        pj_origin='catalogue'
        if not pj and key in lookup:
            fpj,utc=lookup[key]
            if utc and abs((core.parse_utc(r['utc'])-core.parse_utc(utc)).total_seconds())<=1:
                pj=fpj;pj_origin='frozen catalogue ID/UTC'
        if a.pj and pj not in [recovery.pj_number(x) for x in a.pj]:continue
        original_path=str(r.get('source_path') or '')
        original_id=str(r.get('image_id') or '')
        if recovery.product(key):r['image_id']=key
        r['perijove']=pj
        paths,reason=recovery.candidates(r,a.root,index)
        path=None;problems=[]
        if not pj:reason='missing or unrecognised perijove'
        else:
            for candidate in sorted(paths,key=lambda f:key in stable.hashes and util.sha(f)!=stable.hashes[key]):
                try:
                    r['source_path']=str(candidate)
                    img=v.read_frame(r,idx)
                    measure=old.testing.mask_measure(img)
                    if not measure['valid']:
                        problems.append(f'{candidate}: invalid mask ({measure["area_fraction"]:.4f})');continue
                    r['digest']=util.sha(candidate);path=candidate;reason='ready';break
                except Exception as e:problems.append(f'{candidate}: {e}')
            if path is None and problems:reason='image unreadable or invalid mask'
        if reason=='ready':groups[pj].append(r);byid[core.ident(r)]=r
        audit.append(dict(pj=pj,original_pj=original_pj,pj_origin=pj_origin,id=r['image_id'],original_id=original_id,utc=r['utc'],state=reason,original_path=original_path,path=str(path or ''),candidate_count=len(paths),candidate_paths=' | '.join(map(str,paths)),details=' | '.join(problems),sha256=r.get('digest','')))
        if len(audit)%50==0:print('Source inventory',len(audit),'/',len(rows),flush=True)
    util.table(run/'review/sources.csv',audit,['pj','original_pj','pj_origin','id','original_id','utc','state','original_path','path','candidate_count','candidate_paths','details','sha256'])
    counts=Counter(r['state'] for r in audit)
    print('SOURCE ADMISSION',dict(counts),flush=True)
    perijoves=sorted({r['pj'] for r in audit},key=lambda p:int(p) if p.isdigit() else 99999)
    util.table(run/'review/perijove_inventory.csv',[dict(pj=p,expected=sum(r['pj']==p for r in audit),ready=len(groups.get(p,[]))) for p in perijoves],['pj','expected','ready'])
    util.require(groups,'No usable V3 images. See review/image_roots.csv, sources.csv and perijove_inventory.csv. If the images moved, supply --image-root.')
    loc=[]
    for name,items in bins.items():
        subset=[dict(byid[core.ident(x)],role=x.get('role','')) for x in items if core.ident(x) in byid]
        if len({x['perijove'] for x in subset})>=2:loc.append((name,subset))
    return groups,sorted(loc,key=lambda x:-len({r['perijove'] for r in x[1]})),idx,audit
def locations(bins,idx,run):
    chosen=[];log=[];seen=set()
    for i,(name,items) in enumerate(bins,1):
        # Try several geographically grouped references, including the temporal extremes.
        items=sorted(items,key=lambda r:core.parse_utc(r['utc']))
        first=next((x for x in items if x['role']=='reference'),items[0])
        best=[];score=(0,0,0)
        anchors=[]
        for anchor in (first,items[0],items[-1],items[len(items)//2]):
            if core.ident(anchor) in anchors:continue
            anchors.append(core.ident(anchor))
            rows=[dict(x,role='reference' if core.ident(x)==core.ident(anchor) else 'candidate') for x in items]
            folder=f'loc{i:04}_{len(anchors)}'
            _,accepted,state=old.location_process(folder,rows,idx)
            pjs={x['row']['perijove'] for x in accepted}
            merit=(len(pjs),max(map(int,pjs))-min(map(int,pjs)),len(accepted))
            log.append(dict(bin=name,anchor=anchor['image_id'],pjs=','.join(sorted(pjs)),accepted=len(accepted),state=state))
            if len(pjs)>=2 and merit>score:best=accepted;score=merit
            if len(accepted)==len(items):break
        ids=tuple(x['row']['image_id'] for x in best)
        if best and ids not in seen:
            seen.add(ids);chosen.append((name,[dict(x['row'],angle=x['angle']) for x in best]))
        print('Location bin',i,'/',len(bins),'accepted groups',len(chosen),flush=True)
        for j in range(1,len(anchors)+1):shutil.rmtree(run/'work/aligned_keyframes'/f'loc{i:04}_{j}',ignore_errors=True)
        util.table(run/'review/location_trials.csv',log,['bin','anchor','pjs','accepted','state'])
    return chosen
def same_segment(r,s):
    a,b=r['stable'],s['stable']
    return a['segment']==b['segment']>=0 and not any(x['status'].startswith('UNRESOLVED') for x in (a,b))

def sequence(film,title,rows,idx,model,a,events):
    im,angle,status,ma=motion.aligned(rows[0],idx,film,a.width)
    count=0;total=(len(rows)-1)*(a.between+1)+1
    def show(image,r,s,t,number,mode):
        fade=min(1.,(number+1)/5,(total-number)/5) if total>=12 else 1.
        head=title if number<48 else ('Location comparison' if film=='locations' else 'PJ '+r['perijove']+'   /   '+film.title())
        return draw(image,head,film,r,s,t,fade,mode)
    for i,r in enumerate(rows):
        s=rows[i+1] if i+1<len(rows) else None
        mode='end';path=None
        if s:
            nxt,na,ns,mb=motion.aligned(s,idx,film,a.width)
            gap=(core.parse_utc(s['utc'])-core.parse_utc(r['utc'])).total_seconds()
            allow=r['perijove']==s['perijove'] and 0<gap<=28800 and (ns==status=='location ORB' if film=='locations' else same_segment(r,s))
            pair=motion.Pair(im,nxt,allow,ma,mb)
            mode='flow' if pair.flow is not None else 'visual dissolve'
            if film=='spacecraft':path=a.paths.get((r['image_id'],s['image_id']))
        events.append(dict(id=r['image_id'],pj=r['perijove'],utc=r['utc'],offset=count,actual_frames=1,transition=mode,registration=status,rotation_deg=round(angle,4),synthetic_frames=a.between if s else 0,c2_path=path is not None))
        yield show(im,r,s,0,count,mode);count+=1
        if s:
            for j in range(1,a.between+1):
                t=j/(a.between+1);out=pair.frame(t,model)
                if path is not None:out=motion.camera(out,path,t,.07)
                yield show(out,r,s,t,count,mode);count+=1
            im,angle,status,ma=nxt,na,ns,mb
            del pair
    assert count==total
def encode(ff,path,frames,a):
    tmp=path.with_suffix('.part.mp4');p=None;n=0
    try:
        for pic in frames:
            if p is None:
                p=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{pic.width}x{pic.height}','-r','24','-i','-','-an','-c:v','libx264','-threads',str(a.threads),'-preset','veryfast','-crf','16','-pix_fmt','yuv420p',str(tmp)],stdin=subprocess.PIPE)
            p.stdin.write(pic.tobytes());n+=1
        util.require(n>0,'Empty segment');p.stdin.close()
        util.require(p.wait()==0 and util.decoded_count(ff,tmp,0,0)==n,'Encode/decode mismatch')
        os.replace(tmp,path);return n
    finally:
        if p and p.poll() is None:p.kill();p.wait()
def replay(files,stats,a):
    ranked=sorted(range(len(files)),key=lambda i:len(stats[i]['events']),reverse=True)
    total=0
    while total<240:
        for i in ranked:
            n=stats[i]['frames'];take=min(n,48,240-total)
            cap=cv2.VideoCapture(str(files[i]))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,(n-take)//2))
                for k in range(take):
                    ok,b=cap.read();util.require(ok,'Replay decoding failed')
                    pic=Image.fromarray(cv2.cvtColor(b,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(pic);w=a.width
                    d.rectangle((0,0,int(.65*w),int(.087*w)),fill='black')
                    d.text((.022*w,.025*w),'BEST OF',font=font(round(.033*w)),anchor='lt',fill='white')
                    yield pic;total+=1
            finally:cap.release()
            if total==240:break

def finale(groups,idx,a,model,report):
    triples=[]
    for group in groups.values():
        for r,b,s in zip(group,group[1:],group[2:]):
            dt=(core.parse_utc(s['utc'])-core.parse_utc(r['utc'])).total_seconds()
            mid=(core.parse_utc(b['utc'])-core.parse_utc(r['utc'])).total_seconds()
            if not 0<mid<dt<=900 or not same_segment(r,s):continue
            u=a.paths.get((r['image_id'],b['image_id']));w=a.paths.get((b['image_id'],s['image_id']))
            path=np.vstack((u,w[1:])) if u is not None and w is not None else None
            score=(path is not None,float(np.linalg.norm(path[0,1:4]-path[-1,1:4])) if path is not None else 0)
            triples.append((score,r,b,s,mid/dt,path))
    if not triples:return
    # Select by trajectory and temporal availability only. Keep the middle image out of synthesis.
    for _,r,b,s,tb,path in sorted(triples,key=lambda x:x[0],reverse=True):
        left,ma=stable.render(r,a.width)
        right,mb=stable.render(s,a.width)
        if (ma&mb).mean()>=.05:break
    else:return
    pair=motion.Pair(left,right,True,ma,mb)
    pred=pair.frame(tb,model);base=cv2.addWeighted(left,1-tb,right,tb,0)
    truth,mt=stable.render(b,a.width)
    mask=ma&mb&mt
    def mae(x):return round(float(cv2.absdiff(x,truth)[mask].mean()),2)
    metric='Insufficient overlap'
    report.update(A=r['image_id'],withheld=b['image_id'],C=s['image_id'],fraction=tb,common_fraction=float(mask.mean()),trajectory='C2 sampled' if path is not None else 'illustrative',method='consistent flow' if pair.flow is not None else 'dissolve')
    if mask.mean()>=.05:
        report.update(mae_dn=mae(pred),blend_mae_dn=mae(base))
        metric=f"MAE {mae(pred):.1f} DN  /  Blend {mae(base):.1f} DN"
    for j in range(240):
        t=(j+.5)/240;out=pair.frame(t,model)
        if path is not None:out=motion.camera(out,path,t,1.35,True)
        else:
            w=len(out);mat=cv2.getRotationMatrix2D((w/2,w/2),0,1+.12*t);mat[0,2]+=.08*w*t
            out=cv2.warpAffine(out,mat,(w,w))
        pic=draw(out,'SYNTHETIC   /   PJ '+r['perijove'],'path',r,s,t,min(1,(j+1)/5,(240-j)/5),'finale')
        dr=ImageDraw.Draw(pic);w=a.width
        dr.rectangle((0,0,w,int(.088*w)),fill='black')
        dr.text((.02*w,.013*w),'SYNTHETIC   /   PJ '+r['perijove']+'   /   '+report['trajectory']+' view',font=font(round(.027*w)),anchor='lt',fill='#ffdb74')
        dr.text((.02*w,.053*w),'Withheld image   /   '+metric,font=font(round(.020*w)),anchor='lt',fill='white')
        yield pic
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['full','plan','resume','check','mosaic'])
    p.add_argument('--root',type=Path,default=Path(os.environ.get('JUNOCAM_PROJECT_ROOT',Path.home()/'JunoCam_study')))
    p.add_argument('--width',type=int,default=1024,choices=[320,512,1024,1920,2560,3840]);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--chronology-only',action='store_true')
    p.add_argument('--pj',nargs='+');p.add_argument('--between',type=int,default=21)
    p.add_argument('--image-root',action='append',default=[],help='Additional original mapprojected image directory (repeatable)');p.add_argument('--no-ml',action='store_true');p.add_argument('--from-run',type=Path)
    p.add_argument('--e-run',type=Path);p.add_argument('--allow-et',action='store_true')
    a=p.parse_args();a.root=a.root.resolve()
    if a.mode=='mosaic':
        return util.main(['full','--root',str(a.root),'--width',str(a.width),'--threads',str(a.threads)]+(['--e-run',str(a.e_run)] if a.e_run else [])+(['--allow-et'] if a.allow_et else []))
    base=a.root/'spice/results_ml_v5_8_final_r3'
    if a.mode=='resume':
        run=a.from_run or next((x.parent.parent for x in sorted(base.glob('run_*/review/config.json'),reverse=True) if util.read(x)['mode']=='full'),None)
        util.require(run is not None,'No full run found')
        cfg=util.read(run/'review/config.json')
        util.require(cfg.get('geometry')=='stable_hd_r3_mask' and cfg['mode']=='full','Select a FULL run from this R3 build')
        for k in ('width','threads','between','pj','chronology_only','no_ml'):setattr(a,k,cfg[k])
        if not a.image_root:a.image_root=cfg.get('image_root',[])
    else:run=base/('run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    util.require(9<=a.between<=120 and 1<=a.threads<=32,'Invalid timing/thread settings')
    rev=run/'review';rev.mkdir(parents=True,exist_ok=True);print('OUTPUT',run,flush=True)
    cfg={k:getattr(a,k) for k in ('width','threads','between','pj','chronology_only','no_ml','image_root')};cfg['geometry']='stable_hd_r3_mask';cfg['mode']='full' if a.mode=='resume' else a.mode
    util.js(rev/'config.json',cfg);summ=dict(status='FAILED',films={},version='V5.8 Final R3');start=time.monotonic()
    try:
        ff=util.ffmpeg();groups,bins,idx,audit=prepare(a,run)
        summ.update(usable={p:len(g) for p,g in groups.items()},unusable=sum(x['state']!='ready' for x in audit),candidate_bins=len(bins))
        print('PASS INVENTORY',summ['usable'],'candidate bins',len(bins))
        audit_rows=[]
        for pj,group in groups.items():
            stable.solve(group,core.parse_utc)
            for r in group:audit_rows.append(dict(id=r['image_id'],pj=pj,**r['stable']))
        util.table(rev/'stable_hd.csv',audit_rows,list(audit_rows[0]))
        if '36' in groups:
            hits={x['id'] for x in audit_rows if x['pj']=='36' and x['original_hash_match'] and x['ref_delta_deg'] is not None and abs(x['ref_delta_deg'])<.01 and x['mask_iou']>=.99}
            summ['pj36_verified']=len(hits)
            print('PJ36 verified source, angle and mask',len(hits),'/ 48')
        if a.mode=='check':summ['status']='INVENTORY_COMPLETE';return
        loc=[] if a.chronology_only else locations(bins,idx,run)
        summ['locations']=[dict(name=n,pjs=sorted({r['perijove'] for r in rows}),images=len(rows)) for n,rows in loc]
        if a.mode=='plan':summ['status']='PLAN_COMPLETE';return
        v.MODEL_CHECKPOINT=a.root/'spice/results_ml_v3_2/opal_visual_interpolation_v2.pt';v.RENDER_PYTORCH=not a.no_ml
        try:model=v.V2ML()
        except Exception as exc:
            print('PyTorch unavailable, using OpenCV:',exc);summ['model_error']=str(exc);v.RENDER_PYTORCH=False;model=v.V2ML()
        summ['backend']=str(model.dev) if model.ok else 'OpenCV CPU'
        print('Interpolation',summ['backend'])
        a.paths=motion.trajectories()
        summ.update(c2_intervals=len(a.paths),fps=24,between=a.between,actual_frames=1)
        end=run/'synthetic_path.mp4';performance={}
        generator=finale(groups,idx,a,model,performance)
        first=None if a.chronology_only else next(generator,None)
        if first is not None:
            import itertools
            print('Synthetic finale',performance,flush=True)
            assert_count=encode(ff,end,itertools.chain([first],generator),a)
            util.require(assert_count==240,'Finale duration')
            summ['finale']=performance
            util.js(rev/'heldout.json',performance)
        else:summ['finale']='No usable same-pass triplet'
        fingerprint=util.digest([cfg,[util.sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))],util.sha(v.MODEL_CHECKPOINT) if model.ok else None,summ['backend']])
        jobs={'chronology':list(groups.items()),'spacecraft':list(groups.items()),'locations':loc}
        if a.chronology_only:jobs={'chronology':list(groups.items())};summ['finale']='Disabled'
        total=sum(len(g) for tasks in jobs.values() for _,g in tasks);done=0;elapsed=0;new=0
        for film,tasks in jobs.items():
            if not tasks:
                summ['films'][film]={'status':'NO_CROSS_PASS_MATCHES'};continue
            folder=run/'segments'/film;folder.mkdir(parents=True,exist_ok=True);files=[];stats=[]
            for i,(name,rows) in enumerate(tasks,1):
                title=('Location '+str(name) if film=='locations' else 'PJ '+name+'   /   '+str(len(rows))+' observations')
                sig=util.digest([fingerprint,film,title,rows]);file=folder/f'{i:05}.mp4';rc=file.with_suffix('.json')
                rec=util.read(rc) if rc.exists() else {};tick=time.monotonic()
                reused=rec.get('sig')==sig and file.exists() and util.sha(file)==rec['sha']
                if not reused:
                    events=[];n=encode(ff,file,sequence(film,title,rows,idx,model,a,events),a)
                    rec=dict(sig=sig,sha=util.sha(file),frames=n,events=events);util.js(rc,rec)
                    new+=len(rows);elapsed+=time.monotonic()-tick
                files.append(file);stats.append(rec);done+=len(rows)
                eta=f'{elapsed*(total-done)/new/60:.1f} min' if new else 'pending'
                print(f'{film} {title} | {done}/{total} | elapsed {(time.monotonic()-start)/60:.1f} min | ETA {eta} | reused {reused}',flush=True)
            events=[];pos=0
            for i,rec in enumerate(stats):
                events.extend(dict(sequence=i+1,film_frame=pos+x['offset'],**x) for x in rec['events']);pos+=rec['frames']
            util.table(rev/(film+'.csv'),events,list(events[0]))
            if a.chronology_only:
                dest=run/'films'/'JunoCam_V58R3_chronology.mp4'
                util.concatenate(ff,files,dest,pos)
                summ['films'][film]=dict(observations=len(events),sequences=len(files),frames=pos,seconds=pos/24,sha256=util.sha(dest))
                continue
            best=folder/'best.mp4';util.require(encode(ff,best,replay(files,stats,a),a)==240,'Replay length')
            dest=run/'films'/('JunoCam_V58R3_'+film+'.mp4');parts=files+[best];length=pos+240
            if first is not None:
                closing=folder/'closing.mp4';shutil.copyfile(end,closing);parts.append(closing);length+=240
            util.concatenate(ff,parts,dest,length)
            summ['films'][film]=dict(observations=len(events),sequences=len(files),frames=length,seconds=length/24,sha256=util.sha(dest))
        summ['status']='PRESENTATION_REVIEW_REQUIRED'
    except Exception:
        (rev/'error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        summ['elapsed_seconds']=time.monotonic()-start;util.archive(run,summ);print(summ['status'],run/'review.zip')
if __name__=='__main__':main()
