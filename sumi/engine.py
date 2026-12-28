"""Common inference engine for the local web app and the CLI."""
from functools import lru_cache
import re
import numpy as np
from PIL import Image
from . import lite
from .lite import ROOT
from .versions import ARCH, NAME, checked_step, numbered

try:
    import torch
except ImportError:
    torch=None

DEVICE='cuda' if torch is not None and torch.cuda.is_available() else 'cpu'


def available():
    found={'lite':('Sumi Lite · CPU',ROOT/'weights/lite.npz')}
    for folder in sorted((ROOT/'runs').glob('*')):
        if not re.fullmatch(r'[A-Za-z0-9_-]+',folder.name):
            continue
        if (folder/'lite.npz').is_file():
            found[folder.name+'.lite']=(folder.name+' · Lite CPU',folder/'lite.npz')
        if torch is None:
            continue
        for step, path in numbered(folder):
            number = f'{step:,}'.replace(',', ' ')
            unit = ('шагов' if 11 <= step % 100 <= 14 else
                    {1: 'шаг', 2: 'шага', 3: 'шага', 4: 'шага'}.get(step % 10, 'шагов'))
            found[f'{folder.name}.{step}'] = (f'Sumi-6 · {folder.name} · {number} {unit}', path)
        for tag in ('best','latest'):
            path=folder/(tag+'.pt')
            if path.is_file():
                label=f'Sumi-6 · {folder.name} · {tag} ({DEVICE.upper()})'
                found[folder.name+'.'+tag]=(label,path)
    return {k:v for k,v in found.items() if v[1].is_file()}


def model_key(name):
    if name not in (found:=available()):
        raise ValueError('Нет такой модели. Обновите список.')
    path=found[name][1]
    return (path,path.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _load(path, stamp):
    if path.suffix=='.npz':
        return lite.load(path)
    from .model import Sumi6
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['arch']!=ARCH:
        raise ValueError('Неверный формат весов.')
    match = NAME.fullmatch(path.name)
    if match and checked_step(state) != int(match[1]):
        raise ValueError('Номер шага в файле не совпадает с его именем. Проверьте копию весов.')
    net=Sumi6()
    net.load_state_dict(state['ema'])
    return net.to(DEVICE).eval()


def _gpu_block(net,patch):
    with torch.inference_mode():
        inp=torch.from_numpy(np.ascontiguousarray(patch)).permute(2,0,1)[None].to(DEVICE).float()/255
        with torch.autocast(DEVICE,dtype=torch.bfloat16,enabled=DEVICE=='cuda' and torch.cuda.is_bf16_supported()):
            out=net(inp)
        return out[0].float().clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()


def upscale(rgb, name, size):
    h,w=rgb.shape[:2]
    dw,dh=size
    if not (w<=dw<=w*4 and h<=dh<=h*4):
        raise ValueError('Увеличение должно быть от ×1 до ×4.')
    if w*h>12_000_000 or dw*dh>40_000_000 or max(size)>30000:
        raise ValueError('Максимум 12 Мп на входе, 40 Мп и 30 000 пикселей по стороне на выходе.')
    key=model_key(name)
    net=_load(*key)
    small=key[0].suffix=='.npz'
    block,pad=(112,3) if small else (160,48)
    image=np.pad(rgb,((pad,pad),(pad,pad),(0,0)),mode='edge')
    raw=np.empty((4*h,4*w,3),np.uint8)
    for y in range(0,h,block):
        y1=min(h,y+block)
        for x in range(0,w,block):
            x1=min(w,x+block)
            patch=image[y:y1+2*pad,x:x1+2*pad]
            if small:
                pred=lite.tile(patch,net)
            else:
                border=pad*4
                pred=_gpu_block(net,patch)[border:-border,border:-border,:]
            raw[4*y:4*y1,4*x:4*x1]=pred
    if size==(4*w,4*h):
        return raw
    return np.array(Image.fromarray(raw).resize(size,Image.Resampling.LANCZOS))
