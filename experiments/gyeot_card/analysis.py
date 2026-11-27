"""Aggregate paired, item-level results. Intervals apply to items/episodes, not training seeds."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

from .bench import MODELS, stream, write_json
from .fixtures import SEED, cases, judge
from personal_slm import MODEL_NAME

PUBLIC = ["haerae_knowledge","haerae_reading","arc_easy","arc_challenge","hellaswag","winogrande"]
ENDPOINTS = PUBLIC + ["tool_select","tool_json_valid","tool_json","math"]
DISPLAY_NAMES = {"gyeot":MODEL_NAME, "pythia":"Pythia-70M-deduped", "kogpt":"KoGPT2-base-v2",
                 "smol":"SmolLM2-135M", "smol-i":"SmolLM2-135M-Instruct"}


def wilson(hits, total):
    if not total:
        raise ValueError("empty denominator")
    z = 1.959963984540054
    p = hits / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total)) / denom
    radius = z * math.sqrt((p*(1-p) + z*z/(4*total))/total) / denom
    return [max(0., center-radius), min(1., center+radius)]


def rate(values):
    n, k = len(values), sum(bool(v) for v in values)
    return dict(k=k, n=n, rate=k/n, ci=wilson(k,n))


def holm(values):
    out = [1.] * len(values)
    bound = 0.
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        bound = max(bound, (len(values)-rank)*values[i])
        out[i] = min(1., bound)
    return out


def paired(a, b):
    if set(a) != set(b):
        raise ValueError("unpaired question sets")
    win = sum(a[k] and not b[k] for k in a)
    lose = sum(b[k] and not a[k] for k in a)
    return dict(n=len(a), wins=win, losses=lose, delta=(win-lose)/len(a),
                p=float(binomtest(win, win+lose, .5).pvalue) if win+lose else 1.)


def lm_metrics(rows):
    b = sum(r["bytes"] for r in rows)
    t = sum(r["tokens"] for r in rows)
    ell = sum(r["nll"] for r in rows)
    return dict(n=len(rows),bytes=b,tokens=t,sum_nll=ell,log_ppl=ell/t,ppl=math.exp(ell/t),
                bpb=ell/(math.log(2)*b),tokens_per_100bytes=100*t/b,
                unknown=sum(r["unknown"] for r in rows),roundtrip=sum(r["exact_roundtrip"] for r in rows))


def lm_pair(a, b):
    keys = sorted(a)
    if set(a)!=set(b) or any(a[k]["bytes"] != b[k]["bytes"] for k in keys):
        raise ValueError("corpus mismatch")
    rng = np.random.default_rng(SEED)
    sizes = np.array([a[k]["bytes"] for k in keys], dtype=float) * math.log(2)
    deltas = np.array([a[k]["nll"] - b[k]["nll"] for k in keys])
    ix = rng.integers(len(keys), size=(2000,len(keys)))
    estimates = deltas[ix].sum(axis=1)/sizes[ix].sum(axis=1)
    return dict(delta_bpb=deltas.sum()/sizes.sum(), ci=np.quantile(estimates,[.025,.975]).tolist(),
                n=len(keys), bootstrap=2000)


def perf(rows):
    if len(rows)!=20 or {r["rep"] for r in rows}!=set(range(20)) or not all(r["output_tokens"]==32 and r["first_ms"]>0 and r["decode_ms"]>0 for r in rows):
        raise ValueError("invalid performance observations")
    metrics = dict(first_ms=[r["first_ms"] for r in rows], tpot_ms=[r["decode_ms"]/31 for r in rows],
                   decode_tps=[31000/r["decode_ms"] for r in rows], e2e_tps=[32000/r["total_ms"] for r in rows],
                   total_ms=[r["total_ms"] for r in rows], live_mib=[r["live_tensor_bytes"]/2**20 for r in rows])
    return {k:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),p05=float(np.quantile(v,.05))) for k,v in metrics.items()}


def save_table(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def index(rows):
    indexed={r["id"]: r for r in rows}
    if len(indexed)!=len(rows):
        raise ValueError("duplicate IDs")
    return indexed


def main():
    import json
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base-only",action="store_true")
    a=p.parse_args()
    models,answers,docs={}, {}, {}
    tasks=ENDPOINTS if a.base_only else ENDPOINTS+["workflow"]
    expected=dict(haerae_knowledge=176,haerae_reading=447,arc_easy=160,arc_challenge=160,hellaswag=160,
                  winogrande=160,tool_select=64,tool_json_valid=64,tool_json=64,math=40,workflow=40)
    accuracies, lm_rows, speeds = [],[],[]
    fixed_cases={r["id"]:r for r in cases()}
    for m in MODELS:
        root=a.data/"raw"/m
        env=json.loads((root/"env.json").read_text())
        env["model_name"]=DISPLAY_NAMES[m]
        if env["device"]!="mps" or env["dtype"]!="float32":
            raise ValueError("different inference setting")
        choices=stream(root/"choice.jsonl")
        free=stream(root/"gen.jsonl")
        for r in free:
            r.update(judge(r["output"],fixed_cases[r["id"]]))
        raw=choices+free+[dict(r,task="tool_json_valid",correct=r["valid"]) for r in free if r["task"]=="tool_json"]
        workflow=[] if a.base_only else stream(root/"workflow.jsonl")
        raw.extend(dict(r,task="workflow") for r in workflow)
        lm=stream(root/"lm.jsonl")
        latency=stream(root/"perf.jsonl")
        measures={}
        answers[m]={}
        for task in tasks:
            selected=[r for r in raw if r["task"]==task]
            if len(selected)!=expected[task]:
                raise ValueError((m,task,len(selected)))
            answers[m][task]={k:r["correct"] for k,r in index(selected).items()}
            t=rate(list(answers[m][task].values()))
            t["languages"]={lang:rate([r["correct"] for r in selected if r["lang"]==lang])
                            for lang in sorted({r["lang"] for r in selected})}
            if "scores" in selected[0]:
                t["chance"]=sum(1/len(r["scores"]) for r in selected)/len(selected)
                t["cut"]=sum(r["cut"]>0 for r in selected)
                t["max_cut"]=max(r["cut"] for r in selected)
            measures[task]=t
            accuracies.append(dict(model_name=DISPLAY_NAMES[m],model=m,task=task,k=t["k"],n=t["n"],accuracy=t["rate"],wilson_low=t["ci"][0],wilson_high=t["ci"][1]))
        docs[m]={}
        language_scores={}
        for lang in ("ko","en"):
            s=[r for r in lm if r["lang"]==lang]
            if len(s)!=256:
                raise ValueError("incomplete LM corpus")
            docs[m][lang]=index(s)
            language_scores[lang]=lm_metrics(s)
            lm_rows.append(dict(model_name=DISPLAY_NAMES[m],model=m,lang=lang,**language_scores[lang]))
        if len(latency)!=60:
            raise ValueError("incomplete timing suite")
        timings={str(n):perf([r for r in latency if r["input_tokens"]==n]) for n in (32,128,512)}
        for n,parts in timings.items():
            speeds.append(dict(model_name=DISPLAY_NAMES[m],model=m,input_tokens=n,**{metric+"_"+q:value for metric,quant in parts.items() for q,value in quant.items()}))
        extra={}
        if workflow:
            if not all(len(r["guide"])==6 and 1<=r["steps"]<=8 for r in workflow):
                raise ValueError("incomplete workflow trace")
            extra=dict(side_effects=sum(bool(r["side_effect"]) for r in workflow),mean_steps=np.mean([r["steps"] for r in workflow]),
                       guide=[rate([r["guide"][i] for r in workflow]) for i in range(6)])
        models[m]=dict(env=env,accuracy=measures,lm=language_scores,latency=timings,
                       macro_public=np.mean([measures[k]["rate"] for k in PUBLIC]),workflow_detail=extra)
    contrasts=[]
    for family in [ENDPOINTS]+([] if a.base_only else [["workflow"]]):
        parts=[dict(peer=m,task=task,**paired(answers["gyeot"][task],answers[m][task])) for m in MODELS[1:] for task in family]
        for r, value in zip(parts,holm([r["p"] for r in parts])):
            r.update(p_holm=value,family_tests=len(parts),reference_model_name=MODEL_NAME,peer_name=DISPLAY_NAMES[r["peer"]])
        contrasts.extend(parts)
    paired_lm={m:{lang:lm_pair(docs["gyeot"][lang],docs[m][lang]) for lang in ("ko","en")} for m in MODELS[1:]}
    reversible={}
    for lang in ("ko","en"):
        ids=[k for k in sorted(docs["gyeot"][lang]) if all(docs[m][lang][k]["exact_roundtrip"] and not docs[m][lang][k]["unknown"] for m in MODELS)]
        reversible[lang]={m:lm_metrics([docs[m][lang][k] for k in ids]) for m in MODELS} if ids else {}
    summary=dict(seed=SEED,models=models,comparisons=contrasts,lm_paired=paired_lm,common_reversible=reversible)
    if not a.base_only:
        choice_rows={m:index(stream(a.data/"raw"/m/"choice.jsonl")) for m in MODELS}
        whole=[k for k,v in choice_rows["gyeot"].items() if v["task"]=="haerae_reading" and all(choice_rows[m][k]["cut"]==0 for m in MODELS)]
        diagnostic=dict(reading_untruncated={m:rate([choice_rows[m][k]["correct"] for k in whole]) for m in MODELS},text_latency={},chat={})
        for m in MODELS:
            path=a.data/"raw"/m
            timings=stream(path/"textlat.jsonl")
            by_lang={}
            for lang in ("ko","en"):
                obs=[r for r in timings if r["lang"]==lang]
                if len(obs)!=20 or {r["rep"] for r in obs}!=set(range(20)) or len({(r["chars"],r["tokens"]) for r in obs})!=1:
                    raise ValueError("unmatched text latency repetitions")
                by_lang[lang]=dict(tokens=obs[0]["tokens"],chars=obs[0]["chars"],bytes=obs[0]["bytes"],
                    first_p50=float(np.median([r["first_ms"] for r in obs])),first_p95=float(np.quantile([r["first_ms"] for r in obs],.95)),
                    encode_p50=float(np.median([r["encode_ms"] for r in obs])))
            diagnostic["text_latency"][m]=by_lang
            if m in ("gyeot","smol-i"):
                native=stream(path/"chat.jsonl")
                if set(index(native))!=set(fixed_cases):
                    raise ValueError("native template sample mismatch")
                fields={}
                for task in ("math","tool_json","tool_json_valid"):
                    selected=[r for r in native if r["task"]==("tool_json" if task=="tool_json_valid" else task)]
                    fields[task]=rate([judge(r["output"],fixed_cases[r["id"]])["valid" if task=="tool_json_valid" else "correct"] for r in selected])
                diagnostic["chat"][m]=fields
        summary["exploratory"]=diagnostic
    write_json(a.data/("summary-core.json" if a.base_only else "summary.json"),summary)
    if not a.base_only:
        for filename, rows in [("accuracy.csv",accuracies),("lm.csv",lm_rows),("latency.csv",speeds),("paired.csv",contrasts)]:
            save_table(a.data/filename,rows)
    print([(m,models[m]["macro_public"]) for m in MODELS])


if __name__=="__main__":
    main()
