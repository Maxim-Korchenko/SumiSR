"""Train an x4 generator from scratch. Optional second stage uses your own weights only."""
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
