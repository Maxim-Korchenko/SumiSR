"""Reproduce the included starter weights entirely on CPU. No external weights/data."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import io
import csv
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from sumi.lite import ROOT, DIMS, features, forward


def clean_hr(r, size=48):
    # Synthetic clean curves, shadows, outline strokes and fills, oversampled x2.
    s = size * 8
    u, n = r.uniform, r.integers
    im = Image.new("L", (s, s), int(n(85, 256)))
    d = ImageDraw.Draw(im)
    for _ in range(int(n(4, 14))):
        x, y = n(-s//4, s+s//4, 2).tolist()
        a, b = n(12, s, 2).tolist()
        col = int(n(10, 256))
        pen = int(n(4, 95)) if u() < .58 else None
        k = int(round(8*u(.25, 2.4)))
        if u() < .66:
            d.ellipse((x-a//2, y-b//2, x+a//2, y+b//2), fill=col, outline=pen, width=k)
        else:
            pts = [tuple(z) for z in n(-s//3, 4*s//3, (3, 2)).tolist()]
            d.polygon(pts, fill=col, outline=pen, width=k)
    for _ in range(int(n(3, 15))):
        pts = n(-s//2, 3*s//2, (3, 2))
        t = np.linspace(0, 1, 40)[:, None]
        curve = ((1-t)**2*pts[0] + 2*t*(1-t)*pts[1] + t*t*pts[2]).round().astype(int)
        col = int(n(3, 95) if u() < .7 else n(150, 256))
        d.line(list(map(tuple, curve.tolist())), fill=col, width=int(n(3, 18)), joint="curve")
    hr = im.resize((size*4, size*4), Image.Resampling.LANCZOS)
    if u() < .55:
        arr = np.asarray(hr).astype(np.float32)
        arr += np.linspace(-1, 1, len(arr))*u(-28, 28)
        hr = Image.fromarray(arr.clip(0,255).astype('uint8'))
    return hr


def pair(r, size=48, images=False):
    u, n = r.uniform, r.integers
    hr = clean_hr(r, size)
    lr = hr.filter(ImageFilter.GaussianBlur(u(.3, 2.9))) if u() < .65 else hr
    lr = lr.resize((size, size), [Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX][n(3)])
    if u() < .68:
        lr = Image.fromarray((np.asarray(lr) + r.normal(0,u(.35,6.5),(size,size))).round().clip(0,255).astype('uint8'))
    if u() < .63:
        f=io.BytesIO()
        lr.save(f, "JPEG", quality=int(n(50,96)))
        f.seek(0)
        lr=Image.open(f)
    if images:
        return np.asarray(lr), np.asarray(hr)
    x, center = features(np.asarray(lr))
    y = np.asarray(hr).reshape(size,4,size,4).transpose(0,2,1,3)[3:-3,3:-3]
    return x, (y.reshape(-1,16) - center)*(2.5/255)


def stream(r):
    while True:
        chunks=[pair(r) for _ in range(64)]
        x,y=[np.concatenate(v) for v in zip(*chunks)]
        order=r.permutation(len(x))
        for i in range(0,len(x)-767,768):
            j=order[i:i+768]
            yield x[j], y[j]


def train(steps, folder):
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'lite.npz').exists() or (folder/'history.csv').exists():
        raise SystemExit("Use a new --out folder to preserve existing weights.")
    r=np.random.default_rng(2026)
    params=[]
    for i,(a,b) in enumerate(zip(DIMS,DIMS[1:])):
        sigma=(.1 if b==16 else 1.2)/np.sqrt(a)
        params.append([r.normal(0,sigma,(a,b)).astype('f'), np.zeros(b,'f')])
    weights=[v for pair_ in params for v in pair_]
    m,v=([np.zeros_like(p) for p in weights] for _ in range(2))
    batches=stream(r)
    start=time.monotonic()
    with (folder/'history.csv').open('w',newline='') as f:
        csvout=csv.writer(f)
        csvout.writerow(['step','mean_train_mae_0_255','seconds'])
        tot=0.;last=0
        for step in range(1,steps+1):
            x,y=next(batches)
            tape=[]
            err=forward(x,params,tape)-y
            tot+=float(np.abs(err).mean())*255/2.5
            # Smooth L1 with a small quadratic term.
            grad=(np.clip(err/.022,-1.,1.)+.38*err)/err.size
            grads=[]
            for j in reversed(range(len(params))):
                a=tape[j]
                grads[0:0]=[a.T@grad, grad.sum(axis=0)]
                if j:
                    grad=grad@params[j][0].T
                    grad[a<0]*=.08
            lr=float(.00007+.00085*(1+np.cos(np.pi*step/steps)))
            for w,g,mt,vt in zip(weights,grads,m,v):
                mt*=.9
                mt+=.1*g
                vt*=.999
                vt+=.001*g*g
                w-=lr*(mt/(1-.9**step))/(np.sqrt(vt/(1-.999**step))+1.e-8)
            if step in (1,100,500) or step%1000==0 or step==steps:
                row=[step,round(tot/(step-last),5),round(time.monotonic()-start,2)]
                print(row,flush=True)
                csvout.writerow(row)
                f.flush()
                last,tot=step,0.
                values={f'{k}{i}':a for i,pair_ in enumerate(params) for k,a in zip('wb',pair_)}
                np.savez(folder/'part.npz',**values,step=step)
                (folder/'part.npz').replace(folder/'lite.npz')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--out',type=Path,default=ROOT/'runs/lite')
    a=p.parse_args()
    train(a.steps,a.out)
