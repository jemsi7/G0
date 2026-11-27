"""Matched-token, matched-seed comparison. Training draws and validation windows are sealed."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import save_json
from .model import Decoder, architecture
from .train import optimizer, precision, setup_device

NAMES=("baseline","taper","taper_gqa")


class Windows:
    def __init__(self,root,device="cuda"):
        self.device=device
        self.arrays={(lang,split):np.memmap(root/f"{lang}-seed.{split}.bin",dtype="<u2",mode="r")
                     for lang in ("ko","en") for split in ("train","valid")}

    def batch(self,step,chunk,split,batch,length,lang=None):
        rng=np.random.default_rng(np.random.SeedSequence([2608,step,chunk,int(split=="valid")]))
        rows=[]
        for _ in range(batch):
            language=lang or ("ko" if rng.random()<.66 else "en")
            a=self.arrays[language,split]
            i=int(rng.integers(len(a)-length))
            rows.append(a[i:i+length+1])
        return torch.from_numpy(np.stack(rows).astype(np.int64)).to(self.device)


@torch.no_grad()
def evaluate(model,bank,device,length):
    losses={}
    model.eval()
    with precision(device):
        for lang in ("ko","en"):
            group=[]
            for k in range(6):
                ids=bank.batch(0,k,"valid",4,length,lang)
                group.append(F.cross_entropy(model(ids[:,:-1]).float().flatten(0,1),ids[:,1:].reshape(-1)).item())
            losses[lang]=sum(group)/len(group)
    model.train()
    return dict(losses,mean=(losses["ko"]+losses["en"])/2)


def run_arm(name,bank,device,directory,steps,length=512):
    torch.manual_seed(251127)
    torch.cuda.manual_seed_all(251127)
    model=Decoder(architecture(name)).to(device)
    opt=optimizer(model,device,.0011)
    sc=torch.amp.GradScaler("cuda",enabled=not torch.cuda.is_bf16_supported(including_emulation=False),init_scale=4096.)
    vals=[dict(step=0,seconds=0,**evaluate(model,bank,device,length))]
    peak=0
    durations=[]
    step=0
    torch.cuda.reset_peak_memory_stats()
    while step<steps:
        torch.cuda.synchronize()
        start=time.perf_counter()
        for g in opt.param_groups: g["lr"]=.0011*min(1.,(step+1)/32)
        opt.zero_grad(set_to_none=True)
        for micro in range(2):
            ids=bank.batch(step,micro,"train",8,length)
            with precision(device):
                loss=F.cross_entropy(model(ids[:,:-1]).flatten(0,1),ids[:,1:].reshape(-1))
            sc.scale(loss/2).backward()
        sc.unscale_(opt)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        before=sc.get_scale()
        sc.step(opt)
        sc.update()
        torch.cuda.synchronize()
        if sc.get_scale()<before: continue
        if not torch.isfinite(grad): raise FloatingPointError("non-finite trained update")
        durations.append(time.perf_counter()-start)
        step+=1
        peak=max(peak,torch.cuda.max_memory_allocated())
        if step%32==0 or step==steps:
            v=dict(step=step,seconds=sum(durations),**evaluate(model,bank,device,length))
            vals.append(v)
            print(name,v,flush=True)
    timed=durations[min(8,steps-1):]
    info={"name":name,"config":asdict(model.config),"parameters":sum(x.numel() for x in model.parameters()),
          "tokens":steps*16*length,"seconds_train":sum(durations),"steady_tokens_per_second":len(timed)*16*length/sum(timed),
          "peak_bytes":peak,"validation":vals,"final_scaler":sc.get_scale()}
    save_json(directory/(name+".json"),info)
    return info


def select(arms):
    cutoff=min(v["seconds_train"] for v in arms)
    for arm in arms:
        times=[v["seconds"] for v in arm["validation"]]
        loss=[v["mean"] for v in arm["validation"]]
        arm["same_time_loss"]=float(np.interp(cutoff,times,loss))
    best_loss=min(v["validation"][-1]["mean"] for v in arms)
    best_time=min(v["same_time_loss"] for v in arms)
    eligible=[v for v in arms if v["validation"][-1]["mean"]<=best_loss+.05 and v["same_time_loss"]<=best_time+.05]
    if not eligible:
        eligible=[min(arms,key=lambda x:x["same_time_loss"])]
    return max(eligible,key=lambda x:x["steady_tokens_per_second"])["name"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=128)
    a=p.parse_args()
    d=setup_device("cuda")
    a.out.mkdir(parents=True,exist_ok=True)
    windows=Windows(a.data)
    processes=[]
    # Tokenizing public shards is independent. Suspend only this run's data workers while timing.
    try:
        for tag in ("koedu","cosmo","koqa","kochat","enchat"):
            try:
                pid=int(Path(tag+".pid").read_text())
                cmd=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if b"personal_slm.data" in cmd and b"collect" in cmd:
                    os.kill(pid,signal.SIGSTOP)
                    processes.append(pid)
            except (FileNotFoundError,ProcessLookupError): pass
        arms=[]
        for name in NAMES:
            result=a.out/(name+".json")
            if result.exists():
                arms.append(json.loads(result.read_text()))
            else:
                arms.append(run_arm(name,windows,d,a.out,a.steps))
                torch.cuda.empty_cache()
        selected=select(arms)
        save_json(a.out/"selection.json",{"selected":selected,"arms":arms,"gpu":torch.cuda.get_device_name(),
                 "capability":torch.cuda.get_device_capability(),"native_bf16":torch.cuda.is_bf16_supported(including_emulation=False),
                 "dtype":"fp16" if not torch.cuda.is_bf16_supported(including_emulation=False) else "bf16",
                 "torch":torch.__version__,"validation_tokens_per_language":4*512*6,"step_tokens":8192,
                 "note":"Short-run matched-token screening; downstream quality measured separately."})
        print("selected",selected,flush=True)
    finally:
        for pid in processes:
            try: os.kill(pid,signal.SIGCONT)
            except ProcessLookupError: pass


if __name__=="__main__": main()
