"""SumiSR command line prediction."""
import argparse
import os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from PIL import Image,ImageOps
from sumi.engine import ROOT, available, upscale
from sumi.lineart import finish


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("--model",choices=list(available()),default="lite")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--scale",type=float,default=2)
    group.add_argument("--height",type=int)
    parser.add_argument("--clean",type=int,default=40)
    parser.add_argument("--sharp",type=int,default=50)
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    if not (0<=a.clean<=100 and 0<=a.sharp<=100):
        parser.error('clean, sharp: 0...100')
    with Image.open(a.input) as src:
        if src.width*src.height>12_000_000:
            parser.error('Input above 12 MP')
        im=ImageOps.exif_transpose(src).convert("RGBA")
    w,h=im.size
    scale=a.scale if a.height is None else a.height/h
    if not 1<=scale<=4:
        parser.error('Scale outside 1...4')
    size=round(w*scale),round(h*scale)
    path=a.out or ROOT/'output'/f'{a.input.stem}_{a.model}_{size[0]}x{size[1]}_c{a.clean}_s{a.sharp}.png'
    if path.exists() or path.suffix.lower()!='.png':
        parser.error('Choose an unused .png file via --out')
    print(available()[a.model][0],im.size,'->',size,flush=True)
    raw=upscale(np.array(im.convert("RGB")),a.model,size)
    out=Image.fromarray(finish(raw,scale,a.clean,a.sharp))
    alpha=im.getchannel('A')
    if alpha.getextrema()[0]<255:
        out.putalpha(alpha.resize(size,Image.Resampling.LANCZOS))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        out.save(f,'PNG')
    print(path)


if __name__=="__main__":
    main()
