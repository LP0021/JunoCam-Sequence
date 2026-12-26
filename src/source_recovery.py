"""Find exact observation products in the original and relocated image trees."""
import re,os
from pathlib import Path,PureWindowsPath
from collections import defaultdict,Counter
PRODUCT=re.compile(r'JNCE_\d{7}_\d{2}C\d{5}_V\d+',re.I)
EXTS={'.png','.jpg','.jpeg','.tif','.tiff'}
def product(value):
    m=PRODUCT.search(str(value or ''))
    return m.group(0).upper() if m else ''
def pj_number(value):
    m=re.fullmatch(r'(?:(?:JUNOCAM[ _-]+)?PJ[ _-]*)?(\d+)(?:\.0+)?',str(value or '').strip(),re.I)
    return str(int(m.group(1))) if m else ''
def map_product(p):
    stem=re.sub(r'[^a-z0-9]','',p.stem.lower())
    return p.suffix.lower() in EXTS and 'mapprojected' in stem and 'preview' not in stem and 'thumbnail' not in stem and 'raw' not in stem
def scan(root,extra):
    roots=[root/'images',root/'Juno_images',*map(Path,extra)]
    roots=list(dict.fromkeys(p.expanduser().resolve() for p in roots))
    index=defaultdict(list);report=[]
    for base in roots:
        found=0;raw=0;errors=[]
        if base.is_dir():
            for d,dirs,files in os.walk(base,onerror=lambda e:errors.append(str(e)),followlinks=False):
                dirs.sort(key=str.casefold)
                for name in sorted(files,key=str.casefold):
                    p=Path(d)/name;key=product(name)
                    if not key:continue
                    if map_product(p):
                        if p not in index[key]:index[key].append(p);found+=1
                    elif p.suffix.lower() in EXTS and 'raw' in p.stem.lower():raw+=1
        report.append(dict(root=str(base),exists=base.is_dir(),mapprojected_files=found,raw_files_excluded=raw,scan_errors=' | '.join(errors)))
        print('IMAGE ROOT',base,'exists',base.is_dir(),'mapprojected',found,'raw excluded',raw,flush=True)
    return index,report
def candidates(row,root,index):
    source=str(row.get('source_path') or '').strip().strip('"')
    key=product(row.get('image_id')) or product(source)
    if not key:return [],'invalid product identity'
    paths=[]
    if source:
        direct=Path(source)
        # Rebase historical absolute Windows paths onto the active project root.
        parts=PureWindowsPath(source).parts
        tail=next((parts[i:] for i,x in enumerate(parts) if x.lower() in ('images','juno_images')),())
        options=[direct,root/direct] if not direct.is_absolute() else [direct]
        if tail:options.append(root.joinpath(*tail))
        for p in options:
            if p.is_file() and map_product(p) and product(p.name)==key:paths.append(p.resolve())
    paths.extend(index.get(key,[]))
    return list(dict.fromkeys(paths)), 'no exact mapprojected image'
