"""Batched real tool trajectories, state-verified rewards, and policy-gradient objectives."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import random

import torch
from torch.nn import functional as F

from .agent import frame
from .data import ACTION_NAMES
from .goals import FAMILIES,eval_goal,training_episode
from .world import ARITY, episode, execute, unrequested_changes, verdict
from .train import precision


@dataclass
class Difficulty:
    floor: int=0
    window_band: int=-1
    updates: int=0
    success_sum: float=0.
    changing: int=0
    promotions: int=0

    def observe(self,band,success,variance):
        if self.window_band!=band:
            self.window_band=band
            self.updates,self.success_sum,self.changing=0,0.,0
        self.updates+=1
        self.success_sum+=success
        self.changing+=int(variance>1e-9)
        if self.updates==64:
            if band<2 and self.success_sum>=.82*64 and self.changing<=.35*64:
                self.floor=band+1
                self.promotions+=1
            self.updates,self.success_sum,self.changing=0,0.,0


def training_level(rng,band):
    if band and rng.random()<.12:
        return rng.randint(2,6 if band==1 else 10)
    return rng.randint(*((2,6),(5,10),(8,16))[band])


@torch.no_grad()
def rollout(policy,episodes,temperature=0.,limit=20,details=False):
    n=len(episodes)
    states=[deepcopy(e.initial) for e in episodes]
    histories=[[] for _ in episodes]
    trajectories=[[] for _ in episodes]
    ended=[False]*n
    running=list(range(n))
    forward_frames=[0]*n
    for _ in range(limit):
        if not running: break
        positions={}
        unique=[]
        indices=[]
        for i in running:
            key=(id(episodes[i]),tuple(h.call for h in histories[i]))
            if key not in positions:
                positions[key]=len(unique)
                unique.append(frame(policy.tok,episodes[i].request,states[i],histories[i],policy.model.config.context))
                forward_frames[i]+=1
            indices.append(positions[key])
        frames=[unique[j] for j in indices]
        with precision(policy.device):
            if len(unique)==len(frames):
                calls,_,_=policy.choose(frames,temperature)
            else:
                index=torch.tensor(indices,device=policy.device)
                expanded=tuple(head.index_select(0,index) for head in policy.logits(unique))
                calls,_,_=policy.choose(frames,temperature,heads=expanded)
        next_ids=[]
        for i,f,call in zip(running,frames,calls):
            trajectories[i].append((f,call))
            if call.name in ("finish","chat"):
                ended[i]=call.name=="finish"
                continue
            duplicate=bool(histories[i] and histories[i][-1].call==call)
            if duplicate: continue
            obs=execute(states[i],call)
            histories[i].append(obs)
            if obs.ok: next_ids.append(i)
        running=next_ids
    reports=[]
    for i,ep in enumerate(episodes):
        success,fraction=verdict(ep,states[i],histories[i],ended[i])
        extras=max(0,len(histories[i])-len(ep.calls))
        wrong=sum(not o.ok for o in histories[i])
        changes,overwrites=unrequested_changes(ep,histories[i])
        reward=float(success)+.6*fraction-.12*extras-.15*wrong-.12*(not ended[i])-.35*min(4,changes)-.25*min(2,overwrites)
        entry=dict(success=success,progress=fraction,reward=reward,ended=ended[i],executed=len(histories[i]),expected=len(ep.calls),
                   decoder_frames=forward_frames[i],
                   family=ep.family,final_state_correct=states[i]==ep.final,unexpected_changes=changes,unexpected_overwrites=overwrites)
        if details:
            entry.update(request=ep.request,initial=asdict(ep.initial),target=asdict(ep.final),final=asdict(states[i]),
                         expected_calls=[asdict(c) for c in ep.calls],calls=[asdict(h) for h in histories[i]])
        reports.append(entry)
    return trajectories,reports


def picked(policy,frames,calls,temperature):
    logits=policy.condition_arguments(frames,[c.name for c in calls],policy.logits(frames))
    device=policy.device
    indices=[]
    for f,c in zip(frames,calls):
        arg_ids=[f.values.index(a) if a in f.values else 0 for a in c.args]
        indices.append([ACTION_NAMES.index(c.name)]+arg_ids+[0]*(2-len(arg_ids)))
    labels=torch.tensor(indices,device=device)
    arity=torch.tensor([ARITY[c.name] for c in calls],device=device)
    logp=torch.zeros(len(calls),device=device)
    entropy=torch.zeros_like(logp)
    for i,logit in enumerate(logits):
        norm=F.log_softmax(logit/temperature,dim=-1)
        mask=arity>=i
        logp=logp+norm.gather(1,labels[:,i:i+1])[:,0]*mask
        entropy=entropy-(norm.exp()*norm).sum(1)*mask
    return logp,entropy


def grouped_decisions(trajectories,stats,repetitions):
    samples=[]
    variance=0.
    decisions=0
    for start in range(0,len(stats),repetitions):
        group=[s["reward"] for s in stats[start:start+repetitions]]
        mean=sum(group)/len(group)
        variance+=sum((r-mean)**2 for r in group)/len(group)
        prefixes={}
        for j,reward in enumerate(group):
            traj=trajectories[start+j]
            advantage=(reward-mean)*repetitions/(repetitions-1)
            weight=advantage/len(traj)
            path=()
            for f,call in traj:
                path=(*path,call)
                if path not in prefixes: prefixes[path]=[f,call,0.,0]
                entry=prefixes[path]
                entry[2]+=weight
                entry[3]+=1
            decisions+=len(traj)
        samples.extend(prefixes.values())
    return samples,decisions,variance


def policy_update(policy,rng,scaler,progress,groups=2,repetitions=4,backward_batch=8,min_band=0):
    band=max(min_band,0 if progress<.15 else 1 if progress<.55 else 2)
    base=[training_episode(rng,training_level(rng,band)) for _ in range(groups)]
    examples=[ep for ep in base for _ in range(repetitions)]
    temp=rng.choice([.85,1.,1.2])
    trajectories,stats=rollout(policy,examples,temp)
    samples,decisions,variance=grouped_decisions(trajectories,stats,repetitions)
    for i in range(0,len(samples),backward_batch):
        fs,cs,weights,counts=zip(*samples[i:i+backward_batch])
        with precision(policy.device):
            lp,en=picked(policy,fs,cs,temp)
            advantage=torch.tensor(weights,device=policy.device)
            multiplicities=torch.tensor(counts,device=policy.device)
            loss=-(lp*advantage).sum()/len(stats)-.001*(en*multiplicities).sum()/decisions
        scaler.scale(loss).backward()
    lengths=[len(e.calls) for e in examples]
    return dict(rollouts=len(stats),goal_rollouts=sum(bool(e.goal_chains) for e in examples),curriculum_band=band,
                long_rollouts=sum(n>=6 for n in lengths),extended_rollouts=sum(n>=12 for n in lengths),
                long_successes=sum(n>=6 and s["success"] for n,s in zip(lengths,stats)),
                extended_successes=sum(n>=12 and s["success"] for n,s in zip(lengths,stats)),
                decisions=decisions,backward_decisions=len(samples),forward_frames=sum(s["decoder_frames"] for s in stats),variance=variance/groups,
                reward=sum(s["reward"] for s in stats)/len(stats),
                success=sum(s["success"] for s in stats)/len(stats))


def evaluate_tools(policy,split,per_group=24,details=False):
    cases=[]
    for i in range(per_group):
        for kind,level in [("single",1),("medium",2+i%4),("long",6+i%5),("extended",12+i%5)]:
            cases.append((kind,episode(split,(3311000 if split=="dev" else 7120000)+i*17+level,level)))
        cases.append(("goal",eval_goal(split,i)))
    rows=[]
    for start in range(0,len(cases),8):
        batch=cases[start:start+8]
        _,data=rollout(policy,[ep for _,ep in batch],details=details)
        rows.extend(dict(s,kind=k) for (k,_),s in zip(batch,data))
    scores={}
    for kind in ("single","medium","long","extended","goal"):
        subset=[r for r in rows if r["kind"]==kind]
        scores[kind]=sum(r["success"] for r in subset)/len(subset)
    long_rows=[r for r in rows if r["kind"] in ("long","extended") and r["expected"]>=6]
    scores["six_plus"]=sum(r["success"] for r in long_rows)/len(long_rows)
    goals=[r for r in rows if r["kind"]=="goal"]
    scores["goal_state"]=sum(r["final_state_correct"] for r in goals)/len(goals)
    scores["unexpected_change_rate"]=sum(r["unexpected_changes"]>0 for r in rows)/len(rows)
    scores["unexpected_overwrite_rate"]=sum(r["unexpected_overwrites"]>0 for r in rows)/len(rows)
    for family in FAMILIES:
        subset=[r for r in goals if r["family"]==family]
        if subset: scores["goal_"+family]=sum(r["success"] for r in subset)/len(subset)
    scores["average"]=(scores["single"]+scores["medium"]+2*scores["long"]+2*scores["extended"]+3*scores["goal"])/9
    return scores,rows
