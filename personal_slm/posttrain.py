"""Assistant-only instruction tuning, verifiable reasoning, and on-policy long-horizon RL."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import torch
from tokenizers import Tokenizer

from .agent import Policy
from .data import save_json, sha
from .lessons import ChatBank, conversation, demonstration, response_loss
from .model import Config, Decoder
from .rollout import Difficulty,evaluate_tools, policy_update
from .schema_call import assess,train_choices
from .schema_data import read_rows as schema_rows,sample_training,synthetic
from .train import log, optimizer, precision, save_state, setup_device


def selection_score(metrics):
    return (.88*metrics["average"]+.12*metrics["schema_exact"]-.01*min(12.,metrics["response_nll"])
            -.03*metrics["unexpected_change_rate"])


def stage_progress(elapsed,planned,deadline,now):
    if deadline is None:
        return min(1.,elapsed/max(1.,planned))
    if deadline<=now:
        return 1.
    return elapsed/(elapsed+deadline-now)


def train(args):
    device=setup_device(args.device)
    stage=args.stage
    dest=args.out
    dest.mkdir(parents=True,exist_ok=True)
    expected={"sft":"pretraining","reason":"sft","rl":"reason"}[stage]
    tok=Tokenizer.from_file(str(args.data/"tokenizer.json"))
    tokenizer_hash=sha(args.data/"tokenizer.json")
    state_path=dest/(stage+"-state.pt")
    state=None
    if state_path.is_file():
        state=torch.load(state_path,map_location="cpu",weights_only=True,mmap=True)
        if state["tokenizer"]!=tokenizer_hash or state["stage"]!=stage or state["parent_stage"]!=expected:
            raise ValueError("incompatible training state")
        model=Decoder(Config(**state["config"])).to(device)
        model.load_state_dict(state["model"])
    else:
        parent = json.loads((args.init/"stage.json").read_text())
        if parent["stage"]!=expected or not parent["completed"]:
            raise ValueError("input checkpoint is not the completed previous stage")
        if sha(args.init/"tokenizer.json")!=tokenizer_hash:
            raise ValueError("tokenizer differs from input weights")
        model=Decoder.load(args.init,device)
    model.train()
    policy=Policy(model,tok)
    bank=ChatBank(args.data,"train")
    if device.type=="cuda" and stage=="rl" and bank.reading is None:
        raise ValueError("the grounded Korean reading train bank is missing")
    if device.type=="cuda" and not bank.worked:
        raise ValueError("the public training-only GSM8K file is missing")
    public_tools=schema_rows(args.data,"train") if (args.data/"schemas-train.jsonl.gz").exists() else []
    if device.type=="cuda" and not public_tools: raise ValueError("the public training-only function examples are missing")
    valid=ChatBank(args.data,"valid")
    rate={"sft":.00028,"reason":.00014,"rl":.000035}[stage]
    opt=optimizer(model,device,rate)
    dtype_half=device.type=="cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
    scaler=torch.amp.GradScaler(device.type,enabled=dtype_half,init_scale=4096)
    seed={"sft":5211,"reason":6123,"rl":7341}[stage]
    rng=random.Random(seed)
    torch.manual_seed(seed)
    step=0
    consumed=0.
    counts=dict(target_tokens=0,policy_examples=0,rollouts=0,rl_decisions=0,policy_gradient_steps=0)
    best=-1.
    progress=0.
    difficulty=Difficulty()
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type=="cuda": torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        step,consumed,counts,best=(state[k] for k in ("step","consumed","counts","best"))
        progress=state.get("curriculum_progress",0.)
        difficulty=Difficulty(**state.get("rl_difficulty",{}))
        if stage=="rl" and state.get("best_weights") and not (dest/"rl-best"/"stage.json").is_file():
            from safetensors.torch import save_file
            from shutil import copyfile
            best_dir=dest/"rl-best"
            best_dir.mkdir(exist_ok=True)
            save_file(state["best_weights"],str(best_dir/"model.safetensors"))
            save_json(best_dir/"config.json",asdict(model.config))
            save_json(best_dir/"stage.json",state["best_metadata"])
            copyfile(args.data/"tokenizer.json",best_dir/"tokenizer.json")
        del state
    counts.setdefault("schema_examples",0)
    counts.setdefault("schema_decisions",0)
    counts.setdefault("goal_rollouts",0)
    counts.setdefault("grounded_reading_examples",0)
    length_counters=("long_rollouts","extended_rollouts","long_successes","extended_successes")
    if stage=="rl":
        for key in length_counters: counts.setdefault(key,0)
        for key in ("rl_forward_frames","rl_backward_decisions"): counts.setdefault(key,counts["rl_decisions"])
    batch=args.batch or (12 if device.type=="cuda" else 3)
    length=min(args.length,model.config.context)
    started=time.monotonic()
    last_save=last_eval=started
    recent={}
    def validate():
        model.eval()
        fixed=random.Random(9852)
        with torch.no_grad(),precision(device):
            losses=[float(response_loss(model,[valid.sample(fixed,length) for _ in range(min(batch,4))],device)[0]) for _ in range(4)]
        scores,_=evaluate_tools(policy,"dev",args.dev_cases)
        fixed_schemas=random.Random(38217)
        schema_eval=[synthetic("dev",fixed_schemas) for _ in range(min(args.dev_cases,24))]
        with precision(device):
            measured,_=assess(policy,schema_eval)
        scores["schema_exact"]=measured["exact_rate"]
        model.train()
        scores["response_nll"]=sum(losses)/len(losses)
        return scores
    def checkpoint(done):
        meta=dict(stage=stage,step=step,consumed=consumed+time.monotonic()-started,counts=counts.copy(),
                  completed=done,best=best,tokenizer=tokenizer_hash,parent_stage=expected,validation=recent,
                  curriculum_progress=progress)
        if stage=="rl": meta["rl_difficulty"]=asdict(difficulty)
        saved=dict(meta,config=asdict(model.config),model=model.state_dict(),optimizer=opt.state_dict(),
                   scaler=scaler.state_dict(),python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None)
        if stage=="rl" and (dest/"rl-best"/"stage.json").is_file():
            from safetensors.torch import load_file
            saved.update(best_weights=load_file(str(dest/"rl-best"/"model.safetensors")),
                         best_metadata=json.loads((dest/"rl-best"/"stage.json").read_text()))
        save_state(state_path,saved)
        model.export(dest/stage,args.data/"tokenizer.json",meta)
        save_json(dest/(stage+"-progress.json"),meta)
        log(dest,stage+"_checkpoint",**meta)
    recent=validate()
    log(dest,stage+"_start",step=step,validation=recent,device=str(device),excluded_public_questions=bank.excluded)
    deadline_file=dest/"rl-budget.json"
    def time_left():
        if stage=="rl" and deadline_file.is_file():
            return time.time()<json.loads(deadline_file.read_text())["until"]
        return consumed+time.monotonic()-started<args.seconds

    def gradients(batch_size,progress):
        text_weight,native_weight,schema_weight={"sft":(.50,.32,.18),"reason":(.50,.38,.12),"rl":(.29,.23,.13)}[stage]
        policy_items=max(2,batch_size*2)
        initial_reading_count=bank.reading_draws
        texts=[conversation(tok,bank,rng,length,{"sft":.05,"reason":.58,"rl":.24}[stage]) for _ in range(batch_size)]
        readings=bank.reading_draws-initial_reading_count
        examples=[demonstration(tok,rng,model.config.context,level=8 if stage=="sft" else 16,bank=bank) for _ in range(policy_items)]
        fs,cs=zip(*examples)
        with precision(device):
            ll,n=response_loss(model,texts,device)
        scaler.scale(ll*text_weight).backward()
        with precision(device):
            imitation=policy.teach(fs,cs)
        scaler.scale(imitation*native_weight).backward()
        schema_examples=[sample_training(rng,public_tools) for _ in range(max(1,min(4,batch_size//3)))]
        with precision(device):
            schema_ll,decisions=train_choices(policy,schema_examples,scaler,schema_weight,min(6,batch_size))
        rlstats=policy_update(policy,rng,scaler,progress,backward_batch=min(8,batch_size),min_band=difficulty.floor) if stage=="rl" else {}
        return ll.detach(),imitation.detach(),n,policy_items,schema_ll,len(schema_examples),decisions,rlstats,readings
    while time_left() or step==0:
        if args.steps and step>=args.steps: break
        if (dest/"stop").is_file():
            checkpoint(False)
            return
        if step and (dest/("finish-"+stage)).is_file():
            break
        elapsed=consumed+time.monotonic()-started
        deadline=None
        if stage in ("reason","rl") and deadline_file.is_file():
            key="until" if stage=="rl" else "reason_until"
            deadline=json.loads(deadline_file.read_text()).get(key)
        progress=max(progress,stage_progress(elapsed,args.seconds,deadline,time.time()))
        lr=rate*min(1.,(step+1)/20)*(.22+.78*(1+math.cos(math.pi*progress))/2)
        for g in opt.param_groups: g["lr"]=lr
        opt.zero_grad(set_to_none=True)
        try:
            ll,imitation,n,policy_items,schema_ll,num_schemas,decisions,rlstats,readings=gradients(batch,progress)
        except torch.OutOfMemoryError:
            if batch<=1: raise
            batch=max(1,batch//2)
            opt.zero_grad(set_to_none=True)
            log(dest,"smaller_batch",stage=stage,batch=batch)
            retry=True
        else: retry=False
        if retry:
            torch.cuda.empty_cache()
            continue
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        old=scaler.get_scale()
        if not scaler.is_enabled() and not torch.isfinite(norm): raise FloatingPointError("nonfinite posttraining gradient")
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<old:
            log(dest,"skipped_overflow",stage=stage,step=step)
            continue
        step+=1
        counts["target_tokens"]+=n
        counts["grounded_reading_examples"]+=readings
        counts["policy_examples"]+=policy_items
        counts["schema_examples"]+=num_schemas
        counts["schema_decisions"]+=decisions
        if rlstats:
            difficulty.observe(rlstats["curriculum_band"],rlstats["success"],rlstats["variance"])
            counts["rollouts"]+=rlstats["rollouts"]
            counts["goal_rollouts"]+=rlstats["goal_rollouts"]
            for key in length_counters: counts[key]+=rlstats[key]
            counts["rl_decisions"]+=rlstats["decisions"]
            counts["rl_forward_frames"]+=rlstats["forward_frames"]
            counts["rl_backward_decisions"]+=rlstats["backward_decisions"]
            counts["policy_gradient_steps"]+=int(rlstats["variance"]>1e-9)
        if step<=3 or step%40==0:
            log(dest,stage+"_update",step=step,answer_loss=ll.item(),imitation=imitation.item(),schema_loss=schema_ll.item(),**rlstats)
        now=time.monotonic()
        if step==1 or now-last_eval>600:
            recent=validate()
            log(dest,stage+"_validation",step=step,**recent)
            if stage=="rl":
                score=selection_score(recent)
                if score>best and counts["policy_gradient_steps"]:
                    best=score
                    model.export(dest/"rl-best",args.data/"tokenizer.json",dict(stage="rl",step=step,counts=counts.copy(),completed=False,
                                 validation=recent,tokenizer=tokenizer_hash,score=score))
            last_eval=now
        if step==1 or now-last_save>420:
            checkpoint(False)
            last_save=now
    recent=validate()
    if stage=="rl" and not counts["policy_gradient_steps"]:
        raise RuntimeError("no group had reward variation during RL")
    if stage=="rl":
        score=selection_score(recent)
        if score>=best or not (dest/"rl-best"/"stage.json").exists():
            best=score
            model.export(dest/"rl-best",args.data/"tokenizer.json",dict(stage="rl",step=step,counts=counts.copy(),completed=True,
                         validation=recent,tokenizer=tokenizer_hash,score=score))
    checkpoint(True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["sft","reason","rl"],required=True)
    p.add_argument("--init",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--seconds",type=float,required=True)
    p.add_argument("--steps",type=int)
    p.add_argument("--dev-cases",type=int,default=24)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--batch",type=int)
    p.add_argument("--length",type=int,default=512)
    train(p.parse_args())


if __name__=="__main__": main()
