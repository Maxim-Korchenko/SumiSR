# -*- coding: utf-8 -*-
r"""Обновление SumiSR для выбора и сравнения версий сети.

Сохраните этот файл рядом со start.cmd. Остановите обучение и локальный
сервер. Откройте CMD в папке проекта и выполните

    .venv\Scripts\python.exe SumiSR_versions.py

Далее запустите start.cmd. Снимки модели находятся в runs/<имя>/step_<шаг>.pt.
Старые веса остаются в своих файлах. Откат исходников возможен из backups.
Ниже приведены полные тексты обновляемых модулей. Никаких загрузок из сети.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
import hashlib
import os
import sys

ROOT = Path(__file__).resolve().parent


def fingerprint(raw):
    return hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()


def write_file(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix='.partial') as h:
        tmp = Path(h.name)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def install():
    if not all((ROOT / x).is_file() for x in ('start.cmd','app.py','sumi/model.py','train.py','web/index.html')):
        raise SystemExit('Поместите файл обновления в папку SumiSR, рядом со start.cmd и train.py.')
    changes = {}
    for rel, text in SOURCES.items():
        path = ROOT / rel
        if path.is_symlink() or path.parent.is_symlink() or path.resolve().parent != path.parent:
            raise SystemExit(f'Проверьте путь к файлу {rel}. Изменения не внесены.')
        raw = path.read_bytes() if path.exists() else None
        new = text.encode('utf-8')
        if raw is not None and fingerprint(raw) == fingerprint(new):
            continue
        if (fingerprint(raw) if raw is not None else None) != ORIGINAL[rel]:
            raise SystemExit(f'Файл {rel} отличается от исходной версии. Обновление остановлено до записи.')
        if rel.endswith('.py'):
            compile(text, str(path), 'exec')
        changes[rel] = (raw, new)

    if not changes:
        print('Код уже обновлён. Проверяю файлы весов.')
        return
    backups = ROOT / 'backups'
    backups.mkdir(exist_ok=True)
    backup = Path(mkdtemp(prefix='before_steps_', dir=backups))
    for rel, (raw, _) in changes.items():
        if raw is not None:
            dest = backup / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            if dest.read_bytes() != raw:
                raise OSError('Не удалось проверить резервную копию.')
    print('Резервная копия исходников:', backup, flush=True)
    applied = []
    try:
        for rel, (raw, new) in changes.items():
            dest = ROOT / rel
            if (dest.read_bytes() if dest.exists() else None) != raw:
                raise OSError(f'Файл {rel} изменился во время установки.')
            write_file(dest, new)
            applied.append(rel)
            if dest.read_bytes() != new:
                raise OSError(f'Ошибка записи {rel}.')
    except BaseException:
        for rel in reversed(applied):
            old = changes[rel][0]
            if old is not None:
                write_file(ROOT / rel, old)
            else:
                (ROOT / rel).unlink(missing_ok=True)
        raise


def main():
    if sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    try:
        import torch
    except ImportError:
        raise SystemExit(r'Используйте Python из папки проекта. Команда для CMD — .venv\Scripts\python.exe SumiSR_versions.py')
    install()
    from sumi.versions import import_existing, numbered
    print('Проверяю шаги в latest.pt, best.pt и last.pt...', flush=True)
    errors = import_existing(ROOT)
    anime = ROOT / 'runs' / 'anime'
    if anime.is_dir():
        if any(step == 1000 for step, _ in numbered(anime)):
            print('Версия anime на 1 000 шагах сохранена отдельно.')
        else:
            print('Версия anime на 1 000 шагах не найдена. Если у вас есть копия старых весов, сохраните её.')
            print('История обучения и обработанные картинки не содержат весов.')
    if errors:
        print('Не удалось перенести некоторые файлы. Оригиналы оставлены на месте.')
        for error in errors:
            print(error)
        raise SystemExit('Не продолжайте обучение до проверки этих ошибок.')
    print('Готово. Запустите start.cmd. В открытом браузере нажмите Ctrl+F5.')


# Файлы исходного проекта сверяются до любых изменений.
ORIGINAL = {'sumi/versions.py': None, 'sumi/engine.py': 'e56b17b9a1efb507c79f6c6e98791988f19508bc9e58c582761833b00248e18a', 'train.py': '3afb4603f9271094ce093ebc083f2d5282ab372cf0d5a249150f5eaa9ec234c4', 'web/index.html': '868115b1121a38398c6267e392bfd7dd78ad35b4a7c0c46087db2015384417c6', 'web/app.js': '83696ac1bf313eb82ea59c2f1107c7b90c1bfe3fb6f5f99b3ee1303e69cc5aa9', 'web/style.css': 'd1abda202dfb165fb4018811752e6942d5aa3959eb4d0435bd6b37b3140addff'}

# Новые исходники проекта.
SOURCES = {
    'sumi/versions.py': r'''"""Numbered, inference-only EMA snapshots of Sumi-6 alongside rolling checkpoints."""
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ARCH = 'sumi6-v1'
FIELDS = ('arch', 'step', 'ema', 'split', 'stage', 'val')
NAME = re.compile(r'step_([1-9][0-9]{0,15})\.pt')


def due(step, target):
    """Keep 1,000, each multiple of 5,000, and every explicit training target."""
    return step == 1000 or step % 5000 == 0 or step == target


def numbered(folder):
    """Only final snapshot files are discoverable, sorted by integer step."""
    files = []
    for path in folder.glob('step_*.pt'):
        match = NAME.fullmatch(path.name)
        if match and path.is_file() and not path.is_symlink() and path.stat().st_size:
            files.append((int(match[1]), path))
    return sorted(files)


def checked_step(state):
    if not isinstance(state, dict) or state.get('arch') != ARCH:
        raise ValueError('Expected Sumi-6 weights')
    step = state.get('step')
    if type(step) is not int or not (1 <= step < 10**16):
        raise ValueError('Missing or invalid step')
    if not all(key in state for key in FIELDS) or not isinstance(state['ema'], dict) or not state['ema']:
        raise ValueError('Missing EMA weights or metadata')
    return step


def snapshot(folder, state):
    """Publish a complete file exactly once. Never modify best/latest/last."""
    import torch

    step = checked_step(state)
    dest = folder / f'step_{step}.pt'
    if dest.exists():
        if dest.is_symlink() or not dest.is_file() or dest.stat().st_size == 0:
            raise OSError(f'Invalid snapshot file: {dest}')
        return dest
    with NamedTemporaryFile(dir=folder, suffix='.partial', delete=False) as handle:
        temp = Path(handle.name)
    try:
        # Keep inference weights only. Full training states stay in last.pt.
        torch.save({k: state[k] for k in FIELDS}, temp)
        try:
            if os.name == 'nt':
                # On Windows rename fails when dest already exists.
                os.rename(temp, dest)
            else:
                os.link(temp, dest)
        except FileExistsError:
            if not dest.is_file() or dest.is_symlink() or not dest.stat().st_size:
                raise
    finally:
        temp.unlink(missing_ok=True)
    return dest


def import_existing(root):
    """Recover EMA weights using the actual step from each pre-update file."""
    import torch

    errors = []
    for folder in sorted((root / 'runs').glob('*')):
        if folder.is_symlink() or not folder.is_dir() or not re.fullmatch('[A-Za-z0-9_-]+', folder.name):
            continue
        found = set()
        for filename in ('latest.pt', 'best.pt', 'last.pt'):
            source = folder / filename
            if not source.is_file() or source.is_symlink():
                continue
            try:
                state = torch.load(source, map_location='cpu', weights_only=True)
                step = checked_step(state)
                target = snapshot(folder, state)
                del state
                if step not in found:
                    verified = torch.load(target, map_location='cpu', weights_only=True)
                    if checked_step(verified) != step:
                        raise ValueError('Step in snapshot does not match filename')
                    del verified
                    found.add(step)
                print(f'  {folder.name}/{filename} -> {target.name}', flush=True)
            except Exception as error:
                errors.append(f'{source}: {error}')
        if found:
            print(f'  {folder.name} | ' + ', '.join(str(n) for n, _ in numbered(folder)))
    return errors
''',
    'sumi/engine.py': r'''"""Common inference engine for the local web app and the CLI."""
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
''',
    'train.py': r'''"""Train an x4 generator from scratch. Optional second stage uses your own weights only."""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import time

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from sumi.model import Sumi6, Critic, reconstruction
from sumi.data import ROOT, Pairs, split_files

from sumi.versions import ARCH, due, snapshot


def run_dir(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',name):
        raise SystemExit('Use a short run name such as anime or anime_gan.')
    return ROOT/'runs'/name


def save(state, dest):
    tmp=dest.with_suffix('.partial')
    torch.save(state,tmp)
    os.replace(tmp,dest)


def read(path):
    if not path.is_file():
        raise SystemExit(f'File not found: {path}')
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['arch']!=ARCH:
        raise SystemExit('Incompatible checkpoint')
    return obj


@torch.no_grad()
def validate(net,loader):
    total=0.
    psnr=0.
    n=0
    for lr,hr in loader:
        x,y=lr.cuda(),hr.cuda()
        result=net(x).clamp(0,1)
        total+=float(reconstruction(result,y))*len(lr)
        mse=(result-y).square().mean((1,2,3))
        psnr+=float((-10*torch.log10(mse.clamp_min(1.e-12))).sum())
        n+=len(lr)
    return total/n,psnr/n


def options():
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--steps',type=int,help='total steps, including any resumed steps')
    p.add_argument('--batch',type=int)
    p.add_argument('--side',type=int,choices=[24,32,40,48])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--every',type=int,default=500)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--gan-from',metavar='NAME',help='optional adversarial stage from a previous reconstruction run')
    return p.parse_args()


def main():
    a=options()
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA. Run setup.cmd and nvidia-smi. The Lite model can run on CPU.')
    if a.workers<0 or a.every<1:
        raise SystemExit('Invalid --workers or --every')
    folder=run_dir(a.name)
    resume=None
    if a.resume:
        if a.gan_from:
            raise SystemExit('When resuming stage B, specify only its own --name and --resume.')
        resume=read(folder/'last.pt')
    elif folder.exists() and any(folder.iterdir()):
        raise SystemExit('Run name in use. Pick another name or add --resume.')
    cfg=resume['cfg'] if resume else {}
    parent=cfg.get('parent',a.gan_from)
    gan=bool(parent)
    steps=a.steps if a.steps is not None else cfg.get('steps',10000 if gan else 50000)
    batch=a.batch if a.batch is not None else cfg.get('batch',2 if gan else 4)
    side=a.side or cfg.get('side',48)
    if batch<1 or steps<1:
        raise SystemExit('Use positive --steps and --batch.')
    if resume and side!=cfg['side']:
        raise SystemExit('Keep --side unchanged when resuming.')
    ntrain=len(split_files('train'))
    nval=len(split_files('val'))
    digest=hashlib.sha256((ROOT/'data/split.json').read_bytes()).hexdigest()
    if resume and digest!=cfg['split']:
        raise SystemExit('Source split changed. Use a new --name or restore data/split.json.')
    if resume:
        # Preserve the exact EMA that produced previews before resuming.
        snapshot(folder, resume)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    bf16=torch.cuda.is_bf16_supported()
    device=torch.cuda.get_device_name(0)
    startstep=resume['step'] if resume else 0
    offset=resume['examples'] if resume else 0
    elapsed=resume['elapsed'] if resume else 0.
    best=resume['best'] if resume else float('inf')
    if steps<=startstep:
        raise SystemExit('Already at target. Set --steps to a higher total.')
    net=Sumi6()
    if resume:
        net.load_state_dict(resume['net'])
    elif gan:
        init=read(run_dir(parent)/'best.pt')
        if init['split']!=digest or init['stage']!='A':
            raise SystemExit('Stage B requires stage A trained with the same data/split.json.')
        net.load_state_dict(init['ema'])
    net.cuda()
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-4,betas=(.9,.99),weight_decay=1.e-4)
    if gan:
        disc=Critic().cuda()
        opt_d=torch.optim.Adam(disc.parameters(),lr=8.e-5,betas=(.9,.99))
    if resume:
        ema.load_state_dict(resume['ema'])
        opt.load_state_dict(resume['optim'])
        if gan:
            disc.load_state_dict(resume['disc'])
            opt_d.load_state_dict(resume['optim_d'])
        del resume
    config=dict(arch=ARCH,steps=steps,batch=batch,side=side,stage='B' if gan else 'A',
                parent=parent,split=digest,seed=42,train_sources=ntrain,val_sources=nval,
                gpu=device,torch=str(torch.__version__),cuda=str(torch.version.cuda),bf16=bf16)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (folder/'split.json').write_bytes((ROOT/'data/split.json').read_bytes())
    print(json.dumps(config,indent=2),flush=True)
    print('Generator parameters:',sum(p.numel() for p in net.parameters()),flush=True)
    train=Pairs('train',side,(steps-startstep)*batch,offset=offset,seed=142 if gan else 42)
    loader=DataLoader(train,batch_size=batch,num_workers=a.workers,pin_memory=True)
    val=DataLoader(Pairs('val',48,count=min(64,nval)),batch_size=min(2,batch))
    log=folder/'history.csv'
    if not log.exists():
        log.write_text('step,train_recon,val_recon,val_psnr_db,elapsed_seconds,peak_vram_mb,train_gan,train_disc\n',encoding='utf-8')
    since=time.monotonic()
    running=torch.zeros(3,device='cuda')
    last=startstep
    zeros=torch.zeros((),device='cuda')
    for step,(lr,hr) in enumerate(loader,startstep+1):
        x=lr.cuda(non_blocking=True)
        y=hr.cuda(non_blocking=True)
        base_lr=3.e-5 if gan else 1.5e-4
        period=10000 if gan else 50000
        opt.param_groups[0]['lr']=base_lr*(.15+.85*(1+math.cos(math.pi*min(step/period,1)))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
            pred=net(x)
        pred=pred.float()
        rec=reconstruction(pred,y)
        dloss=gloss=zeros
        objective=rec
        if gan:
            # Hinge PatchGAN. The critic sees bounded values and trains from scratch.
            fake=pred.clamp(0,1)
            disc.train().requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            logits,_=disc(torch.cat([y,fake.detach()],dim=0))
            real_d,fake_d=logits.chunk(2)
            dloss=F.relu(1-real_d).mean()+F.relu(1+fake_d).mean()
            dloss.backward()
            opt_d.step()
            disc.eval().requires_grad_(False)
            with torch.no_grad():
                _,target_feats=disc(y)
            out,features=disc(fake)
            match=sum(F.l1_loss(af,bf) for af,bf in zip(features,target_feats))/len(features)
            gloss=-out.mean()
            objective=rec+.08*match+.004*gloss
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            alpha=max(.002,2/(step+1))
            for avg,par in zip(ema.parameters(),net.parameters()):
                avg.lerp_(par,alpha)
            running+=torch.stack([rec.detach(),gloss.detach(),dloss.detach()])
        keep = due(step, steps)
        if step==100 or step%a.every==0 or keep:
            score,quality=validate(ema,val)
            elapsed_now=elapsed+(time.monotonic()-since)
            peak=round(torch.cuda.max_memory_allocated()/2**20)
            mean,g,d=(running/(step-last)).tolist()
            if not all(map(math.isfinite,(mean,g,d,score,quality))):
                raise SystemExit('Non-finite training loss. Last saved files kept.')
            lightweight=dict(arch=ARCH,step=step,ema=ema.state_dict(),split=digest,stage=config['stage'],val=score)
            if keep:
                archived = snapshot(folder, lightweight)
                print('Snapshot:', archived.name, flush=True)
            if score<best:
                best=score
                save(lightweight,folder/'best.pt')
            save(lightweight,folder/'latest.pt')
            state=dict(**lightweight,cfg=config,best=best,net=net.state_dict(),
                       examples=offset+(step-startstep)*batch,optim=opt.state_dict(),elapsed=elapsed_now)
            if gan:
                state.update(disc=disc.state_dict(),optim_d=opt_d.state_dict())
            save(state,folder/'last.pt')
            with log.open('a',encoding='utf-8',newline='') as f:
                csv.writer(f).writerow([step,mean,score,quality,round(elapsed_now,2),peak,g,d])
            eta=(elapsed_now-elapsed)/(step-startstep)*(steps-step)/60
            print(f'{step}/{steps}  recon={mean:.5f}  val={score:.5f}  PSNR={quality:.2f} dB  '
                  f'peak={peak} MiB  remaining ~{eta:.1f} min  saved',flush=True)
            last=step
            running.zero_()
        elif step%25==0 or step==startstep+1:
            print(f'{step}/{steps}  recon={float(rec.detach()):.5f}',flush=True)
    print('Done:',folder/'best.pt')


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped. Resume from the last saved step using --resume if last.pt exists.')
    except torch.cuda.OutOfMemoryError:
        raise SystemExit('Out of VRAM. Lower --batch to 2 or 1. To change --side start a new run.')
''',
    'web/index.html': r'''<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SumiSR · Версии моделей</title><link rel="stylesheet" href="/style.css?v=steps1">
<script src="/app.js?v=steps1" defer></script></head>
<body>
<header><svg width="37" height="37" viewBox="0 0 36 36" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round"><path d="M3 13 18 5l15 8-15 8zM3 19l15 8 15-8M3 25l15 8 15-8"/></svg>
<h1>Sumi<span>SR</span></h1></header>
<main><section><fieldset id="settings">
<div class="row"><strong>Исходник</strong><button class="link" id="pick">Выбрать файл</button></div>
<input type="file" id="file" accept="image/png,image/jpeg,image/webp" hidden>
<button id="drop">Перетащите изображение<br>или вставьте через Ctrl + V</button>
<p id="source">PNG, JPEG или WebP · до 12 Мп</p>
<div class="row"><label for="model">Модель</label><button type="button" class="link" id="help">Какую выбрать?</button></div>
<div class="row modelPicker">
  <select id="model" disabled></select>
  <button type="button" id="refreshModels" aria-label="Обновить список моделей" title="Обновить список моделей">
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 5v6h-6M4 19v-6h6M20 11a8 8 0 0 0-14-4M4 13a8 8 0 0 0 14 4"/></svg>
  </button>
</div>
<p id="modelNotice" role="status" hidden></p>
<div class="switch" id="modes"><button class="on" id="scale">Масштаб</button><button id="pixels">Разрешение</button></div>
<div id="factors"><div class="row"><label for="factor">Увеличение</label><output id="times">×2</output></div>
<input type="range" min="1" max="4" value="2" step="0.1" id="factor"></div>
<div id="sizes" hidden><div class="row">
<label>Ширина, px<input type="number" id="width" min="1"></label>
<label>Высота, px<input type="number" id="height" min="1"></label></div>
<label class="lock"><input type="checkbox" checked id="lock">Сохранять пропорции</label></div>
<div class="finish">
  <div class="row"><label class="lock"><input id="enhance" type="checkbox" checked><strong>Чистые линии</strong></label>
  <button class="link" id="defaults">Сбросить</button></div>
  <div class="control"><div class="row"><label for="clean">Очистка от шума</label><output id="cleanValue" for="clean">40%</output></div>
  <input id="clean" type="range" min="0" max="100" value="40"></div>
  <div class="control"><div class="row"><label for="sharp">Чёткость линий</label><output id="sharpValue" for="sharp">50%</output></div>
  <input id="sharp" type="range" min="0" max="100" value="50"></div>
</div>
<div id="target">Загрузите изображение</div>
<button class="primary" id="run" disabled>Обработать</button>
</fieldset></section>
<section class="right">
<div class="row head"><strong id="pairTitle">До / После</strong>
<label id="compare" hidden>Слева <select id="left"><option value="source">Исходник</option></select></label>
<div class="tools">
<button id="less" aria-label="Уменьшить">−</button><button id="reset" title="По размеру окна">Вписать</button>
<button id="actual" title="Один пиксель результата на один пиксель экрана">1:1</button>
<button id="more" aria-label="Увеличить">+</button><button id="full" aria-label="На весь экран">⛶</button>
</div></div>
<div id="view">
<div id="blank">Здесь появится изображение</div>
<div id="original" class="layer"><img alt="" draggable="false"></div>
<div id="result" class="layer" hidden><img alt="" draggable="false"></div>
<div id="divider" role="slider" aria-label="Разделитель" tabindex="0" hidden><b>‹ ›</b></div>
<div id="tags" hidden><span id="leftTag">Исходник</span><span id="rightTag">Результат</span></div>
<button id="exit">Выйти из полноэкранного режима</button>
<div id="wait" hidden><i></i><span id="timer"></span></div>
</div>
<p id="status" role="status">Колесо мыши — масштаб · ЛКМ — перемещение · Двойной щелчок — сброс</p>
<div class="row download">
<div id="formats" class="switch"><button data-ext="png" class="on">PNG</button><button data-ext="jpg">JPEG</button><button data-ext="webp">WebP</button></div>
<button id="save" class="primary" disabled>Скачать результат</button></div>
<p id="hint">PNG сохраняет прозрачность и детали без потерь.</p>
</section></main>
<dialog id="guide"><div class="row"><h2>Какую модель выбрать?</h2><button id="close" aria-label="Закрыть">×</button></div>
<h3>Sumi Lite</h3>
<p>Компактная модель, обученная на синтетических штрихах и заливках. Работает на процессоре. Попробуйте её сразу на небольшом рисунке.</p>
<h3>Sumi-6 по шагам</h3>
<p>Число рядом с именем запуска показывает, сколько шагов прошла сеть. Копии сохраняются на шаге 1 000, каждые 5 000 шагов и при достижении цели обучения. Нажмите кнопку обновления рядом со списком, чтобы увидеть новые версии.</p>
<p>У варианта best наименьшая ошибка на проверочных примерах. Вариант latest показывает последнее сохранение. Оба меняются по мере обучения.</p>
<p>Обе модели строят результат ×4. Для меньшего масштаба он уменьшается до выбранного размера.</p>
<h3>Как сравнить версии</h3>
<p>Обработайте картинку, выберите другую модель и примените изменения. Оставьте размер и фильтры прежними. Потяните разделитель, чтобы сравнить предыдущий и новый результат. В меню «Слева» можно вернуть исходник.</p>
<h3>Чистые линии</h3>
<p>Очистка сглаживает шум и неровности вдоль штрихов. Чёткость усиливает границы. Если пропала штриховка, уменьшите очистку. Если края выглядят грубо, уменьшите чёткость.</p>
<p>При ×1 размер сохранится. Для сравнения после обработки выберите слева «Без фильтров». Справа останется результат с вашими настройками.</p>
</dialog>
</body></html>
''',
    'web/app.js': r''''use strict';
const $ = id => document.getElementById(id);
const view = $('view'), before = $('original').firstElementChild, after = $('result').firstElementChild;
const statusLine = $('status'), tips = statusLine.textContent;
let src, sourceUrl, w=0, h=0, current, previous, busy=false, refreshing=false, ext='png', exact=false;
let zoom=1, dx=0, dy=0, cut=50, drag;
const clamp = (n,l,r) => Math.min(r,Math.max(l,n));
function message(s, error=false){
  statusLine.textContent=s;
  statusLine.classList.toggle('error',error);
}
async function request(url, options){
  const res=await fetch(url,options);
  if(!res.ok){
    const body=await res.json().catch(()=>({}));
    throw Error(typeof body.detail==='string'?body.detail:'Ошибка сервера. Проверьте размер и формат.');
  }
  return res;
}
async function loadModels(manual=false){
  if(busy||refreshing)return;
  const picker=$('model'), button=$('refreshModels'), info=$('modelNotice');
  const selected=picker.value;
  refreshing=button.disabled=picker.disabled=true;
  update();
  try{
    const data=await (await request('/api/models',{cache:'no-store'})).json();
    const groups=['Sumi Lite','Сохранённые шаги','Лучшая и последняя'].map(label=>{
      const el=document.createElement('optgroup');el.label=label;return el;
    });
    for(const [key,label] of Object.entries(data.models)){
      const i=key==='lite'||key.endsWith('.lite')?0:/\.[0-9]+$/.test(key)?1:2;
      groups[i].append(new Option(label,key));
    }
    picker.replaceChildren(...groups.filter(group=>group.childElementCount));
    if(Object.hasOwn(data.models,selected))picker.value=selected;
    const count=groups[1].childElementCount;
    info.hidden=!manual;
    info.classList.remove('error');
    info.textContent=count?'Список обновлён. Версий по шагам — '+count+'.':'Сохранённых шагов пока нет.';
    if(!picker.options.length)throw Error('Не найдены модели. Проверьте папки runs и weights.');
  }catch(e){
    info.textContent=e.message;info.hidden=false;info.classList.add('error');
  }finally{
    refreshing=button.disabled=false;
    picker.disabled=!picker.options.length;
    update();
  }
}
$('refreshModels').onclick=()=>loadModels(true);
function filters(){
  const on=$('enhance').checked;
  return {clean:on?+$('clean').value:0,sharp:on?+$('sharp').value:0};
}
function update(){
  for(const name of ['clean','sharp']){
    $(name).disabled=!$('enhance').checked;
    $(name+'Value').value=$(name).disabled?'Выкл.':$(name).value+'%';
  }
  const {clean,sharp}=filters();
  const f=+$('factor').value;
  $('times').value=f===1?'×1 · исходный размер':'×'+f;
  if(!exact && w){
    $('width').value=Math.round(w*f);
    $('height').value=Math.round(h*f);
  }
  const a=+$('width').value,b=+$('height').value;
  let error='';
  if(!Number.isInteger(a)||!Number.isInteger(b)||a<w||b<h)
    error='Минимум '+w+' × '+h+' px.';
  else if(a>w*4||b>h*4) error='Максимум ×4 по каждой стороне.';
  else if(a*b>40000000||Math.max(a,b)>30000) error='Максимум 40 Мп и 30 000 px по длинной стороне.';
  $('target').textContent=!w?'Загрузите изображение':error||w+' × '+h+' → '+a+' × '+b+' px';
  $('target').classList.toggle('error',!!w&&!!error);
  const changed=current&&(current.width!==a||current.height!==b||current.model!==$('model').value||
    current.clean!==clean||current.sharp!==sharp);
  $('run').textContent=changed?'Применить изменения':'Обработать';
  $('save').textContent=changed?'Скачать предыдущий результат':'Скачать результат';
  $('run').disabled=!w||!!error||!$('model').value||busy||refreshing;
  $('model').title=$('model').selectedOptions[0]?.text||'';
  return {width:a,height:b};
}
function mode(on){
  exact=on;
  $('sizes').hidden=!on; $('factors').hidden=on;
  $('scale').classList.toggle('on',!on); $('pixels').classList.toggle('on',on);
  update();
}
$('pixels').onclick=()=>mode(true);
$('scale').onclick=()=>mode(false);
$('factor').oninput=update;
$('model').onchange=$('enhance').onchange=$('clean').oninput=$('sharp').oninput=update;
$('defaults').onclick=()=>{
  $('enhance').checked=true;
  for(const name of ['clean','sharp']) $(name).value=$(name).defaultValue;
  update();
};
function sync(fromWidth){
  if($('lock').checked&&w){
    if(fromWidth) $('height').value=Math.round($('width').value*h/w);
    else $('width').value=Math.round($('height').value*w/h);
  }
  update();
}
$('width').oninput=()=>sync(true);
$('height').oninput=()=>sync(false);
$('lock').onchange=()=>sync(true);
$('help').onclick=()=>$('guide').showModal();
$('close').onclick=()=>$('guide').close();

function split(n){
  cut=clamp(n,0,100);
  view.style.setProperty('--cut',cut+'%');
  $('divider').setAttribute('aria-valuenow',Math.round(cut));
}
function draw(){
  if(!w)return;
  const W=view.clientWidth,H=view.clientHeight;
  const ratio=current?current.width/current.height:w/h;
  const width=Math.min(W,H*ratio)*zoom,height=width/ratio;
  const mx=Math.max(0,(width-W)/2),my=Math.max(0,(height-H)/2);
  dx=clamp(dx,-mx,mx); dy=clamp(dy,-my,my);
  for(const img of [before,after]){
    img.style.width=width+'px';img.style.height=height+'px';
    img.style.transform='translate('+((W-width)/2+dx)+'px,'+((H-height)/2+dy)+'px)';
  }
  $('reset').title='Вписать в окно · сейчас '+Math.round(width*(window.devicePixelRatio||1)*100/(current?current.width:w))+'%';
}
function reset(){zoom=1; dx=dy=0;split(50);draw()}
function magnify(mult,x=0,y=0){
  if(!w)return;
  const next=clamp(zoom*mult,Math.min(1,zoom),Math.max(32,zoom));
  dx=x-(x-dx)*next/zoom; dy=y-(y-dy)*next/zoom;
  zoom=next;draw();
}
view.addEventListener('wheel',e=>{
  if(!w)return;
  e.preventDefault();
  const r=view.getBoundingClientRect();
  magnify(Math.exp(-clamp(e.deltaY,-200,200)*.002),e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2);
},{passive:false});
view.onpointerdown=e=>{
  if(!w||e.button!==0||e.target.closest('button'))return;
  view.setPointerCapture(e.pointerId);
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,dx,dy,split:e.target.closest('#divider')};
};
view.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  if(drag.split)split((e.clientX-view.getBoundingClientRect().left)*100/view.clientWidth);
  else {dx=drag.dx+e.clientX-drag.x;dy=drag.dy+e.clientY-drag.y;draw()}
};
view.onlostpointercapture=()=>drag=null;
$('divider').onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)) {e.preventDefault();split(cut+(e.key==='ArrowRight'?2:-2))}
};
view.ondblclick=$('reset').onclick=reset;
$('more').onclick=()=>magnify(1.4);
$('less').onclick=()=>magnify(1/1.4);
$('actual').onclick=()=>{
  if(!w)return;
  const fit=Math.min(view.clientWidth/(current?current.width:w),view.clientHeight/(current?current.height:h));
  const next=1/(fit*(window.devicePixelRatio||1));
  dx*=next/zoom;dy*=next/zoom;zoom=next;draw();
};
$('full').onclick=()=>view.requestFullscreen();
$('exit').onclick=()=>document.exitFullscreen();
new ResizeObserver(draw).observe(view);

function setLeft(){
  const mode=$('left').value;
  const base=current&&current.baseUrl!==current.url&&mode==='base';
  const other=previous&&mode==='previous';
  before.src=other?previous.url+'png':base?current.baseUrl+'png':sourceUrl;
  $('leftTag').textContent=other?previous.label:base?'Без фильтров':'Исходник';
  $('rightTag').textContent=other?current.label:base?'Чистые линии':current?.label||'Результат';
}
$('left').onchange=setLeft;
function showPair(on){
  for(const id of ['divider','tags','result'])$(id).hidden=!on;
  $('original').classList.toggle('split',on);
  $('save').disabled=!on;
  const enhanced=on&&current.baseUrl!==current.url;
  const left=$('left'), old=left.value;
  left.replaceChildren(new Option('Исходник','source'));
  if(enhanced)left.add(new Option('Без фильтров','base'));
  if(previous)left.add(new Option(previous.label,'previous'));
  left.value=previous?'previous':enhanced&&old==='base'?'base':'source';
  $('compare').hidden=left.options.length<2;
  $('pairTitle').hidden=!$('compare').hidden;
  setLeft();
}
async function choose(file){
  if(!file||busy)return;
  const url=URL.createObjectURL(file),img=new Image();
  img.src=url;
  try{
    await img.decode();
    if(img.naturalWidth*img.naturalHeight>12000000)throw Error('Максимальный размер исходника — 12 Мп.');
  }catch(e){URL.revokeObjectURL(url);message(e.name==='EncodingError'?'Не удалось прочитать изображение.':e.message,true);return}
  if(sourceUrl)URL.revokeObjectURL(sourceUrl);
  sourceUrl=url;$('left').value='source';
  src=file;w=img.naturalWidth;h=img.naturalHeight;
  current=null;previous=null;showPair(false);after.removeAttribute('src');
  $('blank').hidden=true;$('drop').textContent='';$('drop').style.backgroundImage='url('+url+')';
  $('source').textContent='Исходник · '+w+' × '+h+' px';
  $('width').value=Math.round(w*$('factor').value);$('height').value=Math.round(h*$('factor').value);
  message(tips);update();reset();
}
$('pick').onclick=$('drop').onclick=()=>$('file').click();
$('file').onchange=e=>{choose(e.target.files[0]);e.target.value=''};
document.ondragover=e=>e.preventDefault();
document.ondrop=e=>{e.preventDefault();choose(e.dataTransfer.files[0])};
document.onpaste=e=>choose(e.clipboardData.files[0]);

$('run').onclick=async()=>{
  const size=update(),model=$('model').value,form=new FormData();
  const {clean,sharp}=filters();
  form.set('file',src);form.set('model',model);
  form.set('width',size.width); form.set('height',size.height);
  form.set('clean',clean);form.set('sharp',sharp);
  busy=$('settings').disabled=$('save').disabled=true;
  $('wait').hidden=false;
  const start=Date.now();
  const tick=()=>$('timer').textContent='Обработка · '+Math.floor((Date.now()-start)/1000)+' с';
  tick();const clock=setInterval(tick,1000);
  try{
    const data=await (await request('/api/restore',{method:'POST',body:form})).json();
    const url='/api/image/'+data.id+'/';
    const img=new Image();img.src=url+'png';await img.decode();
    const sameSize=current&&current.width===size.width&&current.height===size.height;
    const baseUrl='/api/image/'+data.base_id+'/';
    const sameSettings=sameSize&&current.clean===clean&&current.sharp===sharp;
    previous=sameSettings&&current.model!==model?current:null;
    const label=$('model').selectedOptions[0].text.replace(/ \((CPU|CUDA)\)$/,'').replace(/^Sumi-6 · /,'');
    current={...size,url,model,clean,sharp,baseUrl,label};after.src=img.src;
    showPair(true);
    if(sameSize)draw();else reset();
    const settings=(clean||sharp)?' · Очистка '+clean+'% · Чёткость '+sharp+'%':' · Без фильтров';
    message(size.width+' × '+size.height+' px · '+$('model').selectedOptions[0].text+settings+' · '+data.seconds+' с');
  }catch(e){message(e.message,true)}
  finally{
    clearInterval(clock);$('wait').hidden=true;busy=$('settings').disabled=false;
    $('save').disabled=!current;update();
  }
};
const hints={png:$('hint').textContent,jpg:'JPEG · качество 95%. Прозрачные участки станут белыми.',webp:'WebP без потерь · сохраняет прозрачность.'};
for(const btn of $('formats').children)btn.onclick=()=>{
  ext=btn.dataset.ext;
  for(const b of $('formats').children)b.classList.toggle('on',b===btn);
  $('hint').textContent=hints[ext];
};
$('save').onclick=async()=>{
  const item=current,format=ext;
  $('save').disabled=true;$('save').textContent='Подготовка…';
  try{
    const blob=await (await request(item.url+format)).blob();
    const link=document.createElement('a');
    link.href=URL.createObjectURL(blob);
    const suffix=item.clean||item.sharp?'_c'+item.clean+'_s'+item.sharp:'';
    link.download=item.model+'_'+item.width+'x'+item.height+suffix+'.'+format;
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  }catch(e){message(e.message,true)}
  finally{$('save').disabled=busy||!current;update()}
};
loadModels();
''',
    'web/style.css': r'''*{box-sizing:border-box}
[hidden]{display:none!important}
:root{color-scheme:dark;--green:#62e1bc;--border:#303d50;font:15px/1.45 "Segoe UI",Arial,sans-serif;background:#0d131e;color:#edf3fa}
body{margin:auto;padding:0 24px 24px;max-width:1320px}
header,.row,.tools,.switch,.lock{display:flex;align-items:center;gap:12px}
header{height:82px;color:var(--green)}
h1{font-size:25px;letter-spacing:-.7px;color:white}h1 span,.link,output,h3{color:var(--green)}

main{display:grid;grid-template-columns:355px minmax(0,1fr);gap:18px}
section,dialog{background:#161f2e;border:1px solid var(--border);border-radius:18px;padding:20px;min-width:0}
fieldset,.right{margin:0;display:flex;flex-direction:column;gap:14px}
fieldset{padding:0;border:none;min-width:0}
.row{justify-content:space-between}
button,select,input,option,output{font:inherit;accent-color:var(--green)}
button,select,input[type=number]{background:#222e40;color:inherit;border:1px solid var(--border);border-radius:9px;padding:10px 12px;min-width:0}
button,select,input[type=range],.lock{cursor:pointer}
button:hover:not(:disabled),select:hover{border-color:var(--green);filter:brightness(1.09)}
button:disabled,fieldset:disabled{opacity:.55;cursor:default}
.primary{color:#092820;font-weight:650;background:var(--green);border:none;min-height:46px}
.link{background:none;border:none;padding:0;font-size:14px}
#drop{height:134px;border:1px dashed #516681;background:#101926 center/contain no-repeat;color:#aabed2;overflow:hidden}
p{margin:0;color:#b1c1d5;font-size:14px;overflow-wrap:anywhere}
#source{border-bottom:1px solid var(--border);padding-bottom:14px}
.modelPicker{gap:7px;min-width:0}
#model{flex:1;min-width:0;text-overflow:ellipsis;font-size:14px;padding:10px 6px}
#refreshModels{flex:none;padding:0;width:39px;height:40px;color:var(--green);display:grid;place-items:center}
#refreshModels svg{width:19px;height:19px}
#modelNotice{font-size:13px;margin-top:-5px}
.modelPicker optgroup{background:#161f2e;color:#aabed2}
.modelPicker option{background:#222e40;color:#edf3fa}
.switch{background:#0d1522;padding:4px;gap:3px;border-radius:10px}
.switch button{background:none;border:none;flex:1;padding:8px;color:#b1c1d5}
.switch .on{background:#2b3d51;color:white}
input:not([type=checkbox]){width:100%;margin:7px 0 0}
.lock{gap:7px;margin-top:8px;font-size:14px}
#target{background:#102a2a;color:#a7f4df;padding:11px;border-radius:8px;font-variant-numeric:tabular-nums}
.error,#target.error{color:#ffb19b;background:#402429}
.head{flex-wrap:wrap}
.tools{gap:5px}.tools button{padding:3px 10px;height:34px}.tools #reset{min-width:74px}
.finish{border-block:1px solid var(--border);padding:12px 0;display:grid;gap:10px}
.finish .lock{margin:0;font-size:15px;cursor:pointer}
.finish input[type=checkbox]{margin:0;width:17px;height:17px}
.control{font-size:14px}
.control output{font-variant-numeric:tabular-nums}
.control input[type=range]{display:block;margin:4px 0 0}
.control:has(:disabled){opacity:.55}
#compare{display:flex;align-items:center;gap:8px;font-size:14px;color:#b1c1d5}
#left{padding:5px 8px;color:#edf3fa;max-width:min(275px,57vw);text-overflow:ellipsis}
#view{flex:1;min-height:390px;position:relative;overflow:hidden;border-radius:10px;display:grid;place-items:center;user-select:none;touch-action:none;background:#0a101a;color:#93a6c1;cursor:grab;--cut:50%}
#view:active{cursor:grabbing}
.layer,#wait,#tags{position:absolute;inset:0;pointer-events:none}
.layer img{display:block;position:absolute;transform-origin:0 0}
#original.split{clip-path:inset(0 calc(100% - var(--cut)) 0 0)}
#result{clip-path:inset(0 0 0 var(--cut))}
#divider{position:absolute;left:var(--cut);top:0;bottom:0;transform:translateX(-50%);width:32px;cursor:ew-resize;display:grid;place-items:center;background:linear-gradient(to right,transparent calc(50% - 1px),white calc(50% - 1px) calc(50% + 1px),transparent calc(50% + 1px))}
#divider b{background:#186557;color:white;box-shadow:0 0 0 2px white;border-radius:50%;width:32px;height:32px;text-align:center;line-height:30px;font-size:20px}
#tags{display:flex;justify-content:space-between;align-items:start;padding:12px}
#tags span,#timer{background:#080f1dd9;color:white;border-radius:7px;padding:4px 11px}
#tags span{max-width:48%;overflow-wrap:anywhere;font-size:13px}
#rightTag{text-align:right}
#wait{display:flex;align-items:center;justify-content:center;gap:10px;background:#0a101aaa}
i{border:3px solid #ffffff50;border-top-color:var(--green);height:26px;width:26px;border-radius:50%;animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
#exit{display:none;position:absolute;bottom:12px;right:12px;color:white}
#view:fullscreen #exit{display:block}
#save{flex:1}
dialog{max-width:min(520px,96vw);padding:26px}dialog::backdrop{background:#020811b8}
h2{font-size:20px;margin:0}h3{font-size:16px;margin:18px 0 4px}dialog p{line-height:1.55;color:#c5d3e6}
@media(min-width:771px) and (max-height:900px){
  header{height:60px}section{padding:16px}
  fieldset,.right{gap:10px}#drop{height:90px}#source{padding-bottom:9px}
  .finish{padding:9px 0;gap:7px}
}
@media(max-width:980px){.download{align-items:stretch;flex-direction:column}main{grid-template-columns:315px minmax(0,1fr)}}
@media(max-width:770px){main{grid-template-columns:1fr}body{padding:0 10px 15px}header{height:65px}section{padding:14px}.tools button{padding:3px 7px}#view{min-height:340px}}
''',
}

if __name__ == '__main__':
    main()
