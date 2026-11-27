"""Time-budgeted pretraining, isolated RNGs for evaluation, and resumable optimizer state."""
import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import save_json, sha
from .model import Config, Decoder, architecture


class PackedOrder:
    """Visit each nonoverlapping target block once per shard pass."""
    def __init__(self,seed,length,start_step,saved=None):
        if length<=0 or start_step<0: raise ValueError("invalid sampling dimensions")
        self.seed,self.length,self.start_step=seed,length,start_step
        self.shards={}
        self.cache={}
        if saved is None: return
        if (saved.get("version"),saved.get("seed"),saved.get("length"))!=(1,seed,length):
            raise ValueError("incompatible training sample order")
        if not 0<=saved["start_step"]<=start_step: raise ValueError("invalid starting sample step")
        self.start_step=saved["start_step"]
        for name,position in saved["shards"].items():
            size,draws=position["size"],position["draws"]
            if type(size) is not int or size<=length or type(draws) is not int or draws<0:
                raise ValueError("invalid saved shard cursor")
            self.shards[name]=dict(size=size,draws=draws)

    def _seed_for(self,name,size,cycle):
        text=f"{self.seed}/{self.length}/{name}/{size}/{cycle}".encode()
        return int.from_bytes(hashlib.blake2s(text,digest_size=4).digest(),"little")

    def next(self,name,size):
        size=int(size)
        count,remainder=divmod(size-1,self.length)
        if not 0<count<2**32: raise ValueError("shard does not fit the sample index")
        cursor=self.shards.setdefault(name,dict(size=size,draws=0))
        if cursor["size"]!=size: raise ValueError("previously sampled shard changed size: "+name)
        cycle,index=divmod(cursor["draws"],count)
        cached=self.cache.get(name)
        if cached is None or cached[0]!=cycle:
            order=np.arange(count,dtype=np.uint32)
            np.random.RandomState(self._seed_for(name,size,cycle)).shuffle(order)
            offset=self._seed_for(name,size,"offset")%(remainder+1)
            cached=self.cache[name]=(cycle,order,offset)
        cursor["draws"]+=1
        return cached[2]+int(cached[1][index])*self.length

    def state_dict(self):
        return dict(version=1,seed=self.seed,length=self.length,start_step=self.start_step,
                    shards={name:s.copy() for name,s in self.shards.items()})

    def summary(self):
        distinct=sum(min(s["draws"],(s["size"]-1)//self.length) for s in self.shards.values())
        drawn=sum(s["draws"] for s in self.shards.values())
        return dict(version=1,start_step=self.start_step,block_tokens=self.length,shards=len(self.shards),
                    distinct_target_positions=distinct*self.length,sampled_target_positions=drawn*self.length)


class TextBank:
    def __init__(self, root, split, seed):
        self.root = Path(root)
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.maps = {}
        self.groups = {}
        self.weights = {}
        self.order = None
        self.refresh()

    def refresh(self):
        for f in sorted(self.root.glob(f"*.{self.split}.bin")):
            if self.split=="valid" and f.name not in ("ko-seed.valid.bin","en-seed.valid.bin"): continue
            if f not in self.maps and f.stat().st_size > 4096:
                self.maps[f] = np.memmap(f, dtype="<u2", mode="r")
        for language in ("ko", "en"):
            self.groups[language] = [(p.name,self.maps[p]) for p in sorted(self.maps) if p.name.startswith(language + "-")]
            if not self.groups[language]:
                raise ValueError("missing " + language + " corpus")
            lengths=np.array([len(a) for _,a in self.groups[language]],dtype=np.float64)
            self.weights[language]=lengths/lengths.sum()

    def batch(self, batch_size, length, device):
        if self.order is not None and self.order.length!=length:
            raise ValueError("batch length differs from the saved sample order")
        result = np.empty((batch_size, length+1), dtype=np.int64)
        for j in range(batch_size):
            lang="ko" if self.rng.random()<.66 else "en"
            group=self.groups[lang]
            name,a=group[self.rng.choice(len(group),p=self.weights[lang])]
            start=self.order.next(name,len(a)) if self.order is not None else self.rng.integers(len(a)-length)
            result[j] = a[start:start+length+1]
        tensor = torch.from_numpy(result).to(device)
        return tensor[:, :-1], tensor[:, 1:]


def precision(device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def log(directory, event, **values):
    record = dict(time=time.time(), event=event, **values)
    with (directory/"metrics.jsonl").open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


def validate(model, data, device, length, batch):
    model.eval()
    rng = data.rng
    data.rng = np.random.default_rng(51939)
    losses = []
    with torch.no_grad(), precision(device):
        for _ in range(6):
            x,y = data.batch(min(4,batch),length,device)
            losses.append(F.cross_entropy(model(x).float().flatten(0,1),y.reshape(-1)).item())
    model.train()
    data.rng = rng
    return sum(losses) / len(losses)


def save_state(path, payload):
    temp = path.with_suffix(".partial")
    torch.save(payload, temp)
    temp.replace(path)


def optimizer(model, device, rate):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    scaled = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params":decay,"weight_decay":.08},{"params":scaled,"weight_decay":0.0}],
                             lr=rate, betas=(.9,.95), fused=device.type=="cuda")


def setup_device(mode):
    if mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device(mode)
    if mode == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return device


def train_base(args):
    from tokenizers import Tokenizer
    d, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    (out/"base").mkdir(exist_ok=True)
    device = setup_device(args.device)
    tok = Tokenizer.from_file(str(d/"tokenizer.json"))
    cfg = architecture(args.arch) if not args.fixture else Config(vocab=tok.get_vocab_size(),width=32,hidden=80,layers=2,heads=2,context=128)
    if cfg.vocab != tok.get_vocab_size():
        raise ValueError("tokenizer vocabulary mismatch")
    torch.manual_seed(cfg.seed)
    model = Decoder(cfg).to(device)
    rate = .0011
    opt = optimizer(model,device,rate)
    scaler = torch.amp.GradScaler(device.type,enabled=device.type=="cuda" and not torch.cuda.is_bf16_supported(including_emulation=False))
    train, valid = TextBank(d,"train",cfg.seed), TextBank(d,"valid",132)
    state_path = out/"base-state.pt"
    consumed, step, tokens, warm_loss = 0.,0,0,None
    sample_order=None
    token_hash = sha(d/"tokenizer.json")
    if state_path.exists():
        prev = torch.load(state_path,map_location=device,weights_only=True)
        if prev["tokenizer"] != token_hash or Config(**prev["config"]) != cfg:
            raise ValueError("incompatible tokenizer or architecture")
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        scaler.load_state_dict(prev["scaler"])
        consumed, step, tokens, warm_loss = (prev[k] for k in ("consumed","step","tokens","initial_valid_loss"))
        train.rng.bit_generator.state = prev["rng"]
        sample_order=prev.get("data_order")
        del prev
    mem = torch.cuda.get_device_properties(0).total_memory/2**30 if device.type=="cuda" else 1.
    batch = args.batch or (48 if mem >= 70 else 24 if mem >= 38 else 12 if mem>=20 else 8)
    length = min(cfg.context, args.length)
    train.order=PackedOrder(cfg.seed,length,step,sample_order)
    started = time.monotonic()
    last_save = last_refresh = last_eval = started
    valid_loss = validate(model, valid, device,length,batch)
    if warm_loss is None:
        warm_loss = valid_loss
    log(out,"base_start",step=step,device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",
        torch=torch.__version__,memory_gib=mem,config=asdict(cfg),initial_valid_loss=warm_loss,valid_loss=valid_loss,
        resumed_step=step,sampling=train.order.summary())
    def checkpoint(done):
        duration = consumed + time.monotonic()-started
        meta = {"stage":"pretraining", "step":step, "tokens":tokens, "consumed":duration,
                "initial_valid_loss":warm_loss, "valid_loss":valid_loss, "completed":done, "tokenizer":token_hash,
                "token_banks":{p.name:len(arr) for p,arr in train.maps.items()},"sampling":train.order.summary()}
        save_state(state_path,dict(meta,model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                                   rng=train.rng.bit_generator.state,data_order=train.order.state_dict(),config=asdict(cfg)))
        model.export(out/"base",d/"tokenizer.json",meta)
        save_json(out/"base-progress.json",meta)
        log(out,"base_checkpoint",**meta)
    while (consumed+time.monotonic()-started < args.seconds or step==0) and (not args.steps or step < args.steps):
        if (out/"stop").exists():
            checkpoint(False)
            return
        if step and (out/"finish-base").is_file():
            break
        elapsed = consumed + time.monotonic()-started
        progress = min(1.,elapsed/max(1.,args.seconds))
        lr = rate * min(1.,(step+1)/32) * (.12 + .88*(1+math.cos(math.pi*progress))/2)
        for g in opt.param_groups:
            g["lr"] = lr
        accum = max(1, math.ceil(args.batch_tokens/(batch*length)))
        before_rng=train.rng.bit_generator.state
        before_order=train.order.state_dict()
        try:
            opt.zero_grad(set_to_none=True)
            losses = []
            for _ in range(accum):
                x,y = train.batch(batch,length,device)
                with precision(device):
                    loss = F.cross_entropy(model(x).flatten(0,1),y.reshape(-1))
                scaler.scale(loss/accum).backward()
                losses.append(loss.detach())
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            before_scale = scaler.get_scale()
            if not scaler.is_enabled() and not torch.isfinite(norm):
                raise FloatingPointError("nonfinite gradient")
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before_scale:
                train.rng.bit_generator.state=before_rng
                train.order=PackedOrder(cfg.seed,length,step,before_order)
                log(out,"skipped_overflow",step=step)
                continue
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            train.rng.bit_generator.state=before_rng
            train.order=PackedOrder(cfg.seed,length,step,before_order)
            if batch == 1:
                raise
            batch = max(1,batch//2)
            torch.cuda.empty_cache()
            log(out,"smaller_batch",batch=batch)
            continue
        step += 1
        tokens += accum*batch*length
        now = time.monotonic()
        if step<=3 or step%20==0:
            log(out,"base_update",step=step,tokens=tokens,loss=torch.stack(losses).mean().item(),lr=lr)
        if now-last_refresh>45:
            train.refresh()
            last_refresh=now
        if now-last_eval>240:
            valid_loss=validate(model,valid,device,length,batch)
            log(out,"base_validation",step=step,loss=valid_loss)
            last_eval=now
        if step==1 or now-last_save>420:
            checkpoint(False)
            last_save=now
    valid_loss=validate(model,valid,device,length,batch)
    checkpoint(True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--length",type=int,default=512)
    p.add_argument("--batch",type=int)
    p.add_argument("--batch-tokens",type=int,default=24576)
    p.add_argument("--steps",type=int)
    p.add_argument("--arch",choices=["baseline","taper","taper_gqa"],default="baseline")
    p.add_argument("--fixture",action="store_true")
    train_base(p.parse_args())


if __name__=="__main__":
    main()
