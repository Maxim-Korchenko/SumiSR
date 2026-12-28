from pathlib import Path
import json
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
cv2.setNumThreads(1)


def split_files(split):
    path=ROOT/'data/split.json'
    if not path.exists():
        raise SystemExit('Run prepare.py first.')
    files=json.loads(path.read_text(encoding="utf-8"))[split]
    if not files:
        raise SystemExit('Empty '+split)
    return files


@lru_cache(maxsize=6)
def read_image(relative):
    with Image.open(ROOT / relative) as im:
        return np.array(im.convert('RGB'))


def degrade(hr,rng):
    """Simulate downscaling, mild or compound blur, noisy channels and codec errors."""
    u=rng.uniform
    n=hr.shape[0]//4
    x=hr.copy()
    def resize(img, side):
        method=int(rng.choice([cv2.INTER_AREA,cv2.INTER_LANCZOS4,cv2.INTER_CUBIC,cv2.INTER_LINEAR]))
        return cv2.resize(img,(side,side),interpolation=method)
    def jpeg(img):
        ok, data=cv2.imencode('.jpg',img[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(48,97))])
        return cv2.imdecode(data,cv2.IMREAD_COLOR)[:,:,::-1].copy() if ok else img
    if u()<.12:
        return resize(x,n)
    if u()<.78:
        x=cv2.GaussianBlur(x,(0,0),u(.3,2.1))
    if u()<.42:
        x=resize(x,int(n*u(1.05,2.5)))
        if u()<.65:
            x=jpeg(x)
        if u()<.6:
            x=cv2.GaussianBlur(x,(0,0),u(.28,.95))
    x=resize(x,n)
    if u()<.72:
        noise=rng.normal(0,u(.3,8.5),(n,n,1 if u()<.6 else 3))
        x=np.clip(np.rint(x+noise),0,255).astype('uint8')
    return jpeg(x) if u()<.7 else x


def tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1))).float()/255


class Pairs(Dataset):
    """Index-based RNG allows resuming a stream even when workers prefetch batches."""
    def __init__(self, split, side=48, count=None, offset=0, seed=42):
        self.files=split_files(split)
        self.train=split=='train'
        self.count=count if count is not None else len(self.files)
        self.side=side*4
        self.offset=offset
        self.seed=seed if self.train else (500001 if split=='val' else 900001)

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        idx=i+self.offset
        rng=np.random.default_rng([self.seed,idx])
        src=read_image(self.files[int(rng.integers(len(self.files))) if self.train else idx])
        s=self.side
        h,w=src.shape[:2]
        cuts=[]
        for _ in range(3 if self.train else 1):
            y=int(rng.integers(h-s+1))
            x=int(rng.integers(w-s+1))
            cuts.append(src[y:y+s,x:x+s])
        hr=max(cuts,key=lambda a: a[::5,::5].std(axis=(0,1)).mean())
        if self.train:
            if rng.random()<.5:
                hr=hr[:,::-1]
            if rng.random()<.3:
                hr=hr[::-1]
            if rng.random()<.15:
                hr=hr.transpose(1,0,2)
        hr=np.ascontiguousarray(hr)
        return tensor(degrade(hr,rng)),tensor(hr)
