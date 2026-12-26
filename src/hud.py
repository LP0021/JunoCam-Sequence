from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
@lru_cache(60)
def font(size):
    return ImageFont.truetype(str(Path(__file__).parent/'fonts/DejaVuSans-Bold.ttf'),size)
def indicator(canvas,actual,phase):
    import math
    w=canvas.width;d=ImageDraw.Draw(canvas)
    # Position is temporal distance to the nearest observation, eased for display.
    u=0. if actual else math.sin(math.pi*phase)**2
    def pt(x,y):return round(w*x),round(w*y)
    x,y=pt(.958,.032)
    for radius,k in [(.024,.13),(.017,.34),(.012,.65),(.009,1)]:
        r=round(radius*w)
        d.ellipse((x-r,y-r,x+r,y+r),fill=tuple(round(i*k*(1-.88*u)) for i in (255,245,190)))
    for i,name in enumerate(('ACTUAL','SYNTHETIC')):
        weight=u if i else 1-u
        color=tuple(round(a+(b-a)*weight) for a,b in zip((148,161,177),(255,240,176)))
        d.text(pt(.70,.012+.041*i),name,font=font(round(.021*w)),anchor='lt',fill=color)
    h=.020+.041*u
    d.polygon([pt(.669,h-.009),pt(.686,h),pt(.669,h+.009)],fill='#ffdb74')
    d.text(pt(.952,.069),f'{round(100*u)}%',font=font(round(.016*w)),anchor='mm',fill='#e8dfcb')
    return canvas
