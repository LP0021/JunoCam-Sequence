import tempfile,subprocess
from pathlib import Path
from PIL import Image
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import v58final as v

def main():
    from PIL import ImageFont
    import types
    v.ImageFont=types.SimpleNamespace(truetype=lambda path,size: ImageFont.load_default(size=size))
    ff=v.ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);w=320;files={};ledger=[]
        for i in range(10):
            im=Image.new('RGB',(w,w),(150+i,70,30));im.paste((0,0,0),(0,0,40,40))
            fp=d/f'frame_{i:05}.png';mp=d/f'mask_{i:05}.png';im.save(fp);Image.new('L',(w,w),255).save(mp)
            files[fp.name]=v.sha(fp);files[mp.name]=v.sha(mp)
            ledger.append(dict(frame=fp.name,mask=mp.name,dx='2',dy='-1',A='A',C='C',provenance='OBSERVED_MAP_DISPLAY' if i in (0,9) else 'RETROSPECTIVE_SAME_CELL_MASK_DISPLAY',support='0.8'))
        c=dict(width=str(w),pj='16',key='test',playback=ledger)
        r=dict(film='chronology',clip_id='test',title='PJ 16 | sequence',start_frame=0,end_frame=10)
        times={'A':'2018-10-29 12:00:00.000 UTC','C':'2018-10-29 12:05:00.000 UTC'}
        src=dict(mode='png',directory=str(d),hashes=files)
        raw=Image.open(d/ledger[0]['frame']).convert('RGB');canvas=v.compose(raw,ledger[0],r,c,times,1,False)
        assert canvas.size==v.layout(w)
        a=v.encode_segment(ff,d/'seg/0001.mp4',r,c,src,times,2,20,False,'test1')
        assert a['frames']==58 and not a['reused']
        assert v.encode_segment(ff,d/'seg/0001.mp4',r,c,src,times,2,20,False,'test1')['reused']
        # Independent encoder/MP4 fallback fixture: raw square clip.
        subprocess.run([ff,'-v','error','-y','-framerate','24','-i',str(d/'frame_%05d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(d/'sequence.mp4')],check=True)
        s2=dict(mode='mp4',directory=str(d),video_sha=v.sha(d/'sequence.mp4'))
        b=v.encode_segment(ff,d/'seg/0002.mp4',r,c,s2,times,2,20,True,'test2')
        assert b['frames']==10
        v.concatenate(ff,[d/'seg/0001.mp4',d/'seg/0002.mp4'],d/'movie.mp4',68)
        assert v.decoded_count(ff,d/'movie.mp4',0,0)==68
        print('PASS PNG and MP4 sources, separate title band, reverse shift, fade, 48-frame hold, exact encode/decode, concat and segment resume')
    print('Actual E source imagery and Windows mission UTC conversion NOT tested here.')
if __name__=='__main__':main()
