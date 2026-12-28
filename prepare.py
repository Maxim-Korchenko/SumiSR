"""Build a manifest of high resolution sources BEFORE any random crops."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import random
import re
import subprocess
import zipfile
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
URL = 'https://huggingface.co/datasets/XYETHER/LUCID-SOILevante/resolve/main/tiles.zip?download=true'


def get_zip():
    dest = DATA/'tiles.zip'
    if not dest.exists():
        part = DATA/'tiles.zip.part'
        print('Downloading Sol Levante (3.94 GB) from XYETHER on Hugging Face...',flush=True)
        subprocess.run(['curl','--disable','-fL','--retry','4','-C','-','-o',str(part),URL],check=True)
        if not zipfile.is_zipfile(part):
            raise SystemExit('Incomplete download. Check data/tiles.zip.part.')
        part.replace(dest)
    return dest


def cache(source):
    with Image.open(source) as raw:
        if raw.width*raw.height > 64_000_000 or min(raw.size)<192:
            return None
        rgba = ImageOps.exif_transpose(raw).convert('RGBA')
        rgb = Image.new("RGB",rgba.size,"white")
        rgb.paste(rgba,mask=rgba.getchannel("A"))
    rgb.thumbnail((1536,1536),Image.Resampling.LANCZOS)
    if min(rgb.size)<192:
        return None
    h=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
    dst=DATA/'hr'/(h+'.png')
    if not dst.exists():
        tmp=dst.with_suffix('.part')
        rgb.save(tmp,'PNG',compress_level=2)
        tmp.replace(dst)
    return dst.relative_to(ROOT).as_posix()


def add_local(parts, seen):
    images=ROOT/'images'
    groups={}
    for path in sorted(images.rglob('*')):
        if path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp') or not path.is_file():
            continue
        try:
            item=cache(path)
        except (OSError,ValueError,Image.DecompressionBombError) as e:
            print('Skipped',path,e)
            continue
        if not item or item in seen:
            print('Skipped (size or duplicate):',path.name)
            continue
        seen.add(item)
        # One file in the root = one group. Put all frames of a scene in a common folder.
        group=path.relative_to(images).parts[0]
        groups.setdefault(group,[]).append(item)
    keys=sorted(groups)
    if len(keys)<3:
        raise SystemExit('Need >=3 different source groups in images/. See README_RU.md.')
    random.Random(42).shuffle(keys)
    n=max(1,round(.1*len(keys)))
    for i,k in enumerate(keys):
        parts['val' if i<n else 'test' if i<2*n else 'train'].extend(groups[k])


def add_sol(parts, seen, limit):
    pattern=re.compile(r'_frame_.*?(\d+)\.png$',re.I)
    with zipfile.ZipFile(get_zip()) as archive:
        by_frame={}
        for m in archive.infolist():
            match=pattern.search(m.filename)
            if match and m.file_size < 40_000_000:
                by_frame.setdefault(int(match[1]),[]).append(m)
        if len(by_frame)<50:
            raise SystemExit('Unexpected tiles.zip layout. Use --source images for a local dataset.')
        candidates={key:[] for key in parts}
        for i,k in enumerate(sorted(by_frame)):
            pos=i/len(by_frame)
            if .28<=pos<.34:
                split='val'
            elif .68<=pos<.74:
                split='test'
            elif .26<=pos<.36 or .66<=pos<.76:
                continue
            else:
                split='train'
            candidates[split].extend(by_frame[k])
        for split, files in candidates.items():
            random.Random(42).shuffle(files)
            count=0
            for member in files:
                item=cache(io.BytesIO(archive.read(member)))
                if not item or item in seen:
                    continue
                seen.add(item)
                parts[split].append(item)
                count+=1
                if count%200==0:
                    print(split,count,flush=True)
                if count>=(limit if split=='train' else 64):
                    break
            if count==0:
                raise SystemExit(f'Empty split {split}. Check the source files.')


def add_demo(parts):
    """Generate an offline practice set of synthetic line art, without downloading anything."""
    from train_lite import clean_hr
    import numpy as np
    rng=np.random.default_rng(42)
    for i in range(160):
        mono=clean_hr(rng,64)
        dark=tuple(int(x) for x in rng.integers(0,55,3))
        mid=tuple(int(x) for x in rng.integers(60,200,3))
        bright=tuple(int(x) for x in rng.integers(213,256,3))
        color=ImageOps.colorize(mono,black=dark,white=bright,mid=mid)
        f=io.BytesIO()
        color.save(f,'PNG')
        f.seek(0)
        item=cache(f)
        parts['train' if i<128 else 'val' if i<144 else 'test'].append(item)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source', choices=['images','sol','both','demo'],default='images')
    parser.add_argument('--limit',type=int,default=3000,help='max training tiles from Sol Levante')
    a=parser.parse_args()
    (DATA/'hr').mkdir(parents=True,exist_ok=True)
    parts={'train':[], 'val':[], 'test':[]}
    seen=set()
    if a.source=='demo':
        add_demo(parts)
    if a.source in ('sol','both'):
        add_sol(parts,seen,a.limit)
    if a.source in ('images','both'):
        add_local(parts,seen)
    for k,v in parts.items():
        print(f'{k}: {len(v)} sources')
        if not v:
            raise SystemExit('Empty split.')
    tmp=DATA/'split.tmp'
    tmp.write_text(json.dumps(parts,indent=2),encoding='utf-8')
    tmp.replace(DATA/'split.json')
    print('Saved data/split.json. Copies in data/hr. Originals are unchanged.')


if __name__=='__main__':
    main()
