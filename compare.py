"""Write a quality report on held-out sources. Post-filters are intentionally off."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sumi.data import Pairs, ROOT
from sumi.engine import available, upscale


def scores(pred,ref):
    def edges(a):
        return cv2.Canny(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),60,120)>0
    def overlap(a,b):
        near=cv2.dilate(b.astype('uint8'),np.ones((3,3),'uint8'))
        return float(near[a].mean()) if a.any() else float(not b.any())
    a,b=edges(pred),edges(ref)
    p,r=overlap(a,b),overlap(b,a)
    return dict(psnr_db=float(peak_signal_noise_ratio(ref,pred,data_range=255)),
                ssim=float(structural_similarity(ref,pred,channel_axis=2,data_range=255)),
                edge_f1=2*p*r/max(p+r,1.e-10))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='+',choices=list(available()))
    parser.add_argument('--limit',type=int,default=0,help='zero means all held-out images')
    a=parser.parse_args()
    pairs=Pairs('test')
    n=len(pairs) if a.limit<=0 else min(len(pairs),a.limit)
    split=hashlib.sha256((ROOT/'data/split.json').read_bytes()).hexdigest()
    for model in a.models:
        path=available()[model][1]
        if path.suffix=='.pt':
            cfg=json.loads((path.parent/'config.json').read_text(encoding='utf-8'))
            if cfg['split']!=split:
                raise SystemExit('Split does not match training. Restore the original data/split.json.')
    folder=ROOT/'output'/datetime.now().strftime('report_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    records=[]
    names=['bicubic']+list(dict.fromkeys(a.models))
    for i in range(n):
        low,high=pairs[i]
        lr,hr=[x.permute(1,2,0).mul(255).round().byte().numpy() for x in (low,high)]
        size=hr.shape[1],hr.shape[0]
        tiles=[]
        for name in names:
            pred=(cv2.resize(lr,size,interpolation=cv2.INTER_CUBIC) if name=='bicubic'
                  else upscale(lr,name,size))
            records.append(dict(image=i,method=name,**scores(pred,hr)))
            tiles.append(pred)
        if i<8:
            Image.fromarray(np.concatenate(tiles+[hr],axis=1)).save(folder/f'example_{i:02d}.png')
        if (i+1)%10==0:
            print(f'{i+1}/{n}',flush=True)
    result={'images':n,'columns':names+['target'],'split':split,'results':{}}
    with (folder/'scores.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for name in names:
        rows=[r for r in records if r['method']==name]
        result['results'][name]={k:float(np.mean([r[k] for r in rows])) for k in ('psnr_db','ssim','edge_f1')}
    data=json.dumps(result,indent=2)
    (folder/'summary.json').write_text(data,encoding='utf-8')
    print(data,folder,sep='\n')


if __name__=='__main__':
    main()
