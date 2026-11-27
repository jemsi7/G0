"""Prepare local KLUE MRC train passages for short, source-grounded Korean answers."""
from array import array
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
from tokenizers import Tokenizer

from .data import encode_chat, escape, question_fingerprint, save_json, sha

REVISION="349481ec73fff722f88e0453ca05c77a447d967c"
URL=f"https://huggingface.co/datasets/klue/klue/resolve/{REVISION}/mrc/train-00000-of-00001.parquet"
BANK="grounded-reading-v1.npz"
SOURCE="grounded-reading-source.json"
SHORT=("다음 글을 읽고 질문에 짧게 답해 줘.","아래 자료에서 질문의 답을 찾아 줘.",
       "글에 나오는 정보로만 답해 줘.","내용을 보고 질문에 답해 주세요.")
WITH_EVIDENCE=("답과 함께 근거가 되는 문장 하나를 글에서 인용해 줘.",
               "먼저 짧게 답한 뒤, 원문에서 그 근거를 한 문장 찾아 줘.")
MISSING=("주어진 글에서는 확인할 수 없습니다.","본문에 답을 판단할 정보가 없습니다.")


def sentences(text):
    boundaries=[0,*[m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+",text)],len(text)]
    result=[]
    for left,right in zip(boundaries,boundaries[1:]):
        while left<right and text[left].isspace(): left+=1
        while right>left and text[right-1].isspace(): right-=1
        if left<right: result.append((left,right))
    return result


def example(row,tok,rng,limit=512):
    question,context=row["question"].strip(),row["context"]
    spans=sentences(context)
    if not question or not spans: return None
    cite_requested=rng.random()<.40
    if row["is_impossible"]:
        anchor=rng.randrange(len(spans))
        answer=rng.choice(MISSING)
        evidence=False
    else:
        valid=[]
        for text,start in zip(row["answers"]["text"],row["answers"]["answer_start"]):
            if not text.strip() or start<0 or context[start:start+len(text)]!=text: continue
            for i,(left,right) in enumerate(spans):
                if left<=start and start+len(text)<=right:
                    valid.append((text,i))
                    break
        if not valid: return None
        answer,anchor=rng.choice(valid)
        evidence=cite_requested
        if evidence:
            left,right=spans[anchor]
            answer=answer+"\n\n"+context[left:right]
    instruction=rng.choice(WITH_EVIDENCE if cite_requested else SHORT)
    first=max(0,anchor-rng.randint(1,4))
    last=min(len(spans)-1,anchor+rng.randint(1,4))
    put_question_first=rng.random()<.42
    while True:
        passage=context[spans[first][0]:spans[last][1]]
        parts=(question,passage) if put_question_first else (passage,question)
        prompt=instruction+"\n\n"+"\n\n".join(parts)
        ids,mask=encode_chat(tok,[("user",prompt),("assistant",answer)],limit+1)
        if len(ids)<=limit: return ids,mask,evidence,prompt,answer
        if first==last: return None
        if anchor-first>last-anchor: first+=1
        else: last-=1


def prepare(raw,out,extra_sealed=()):
    import pyarrow.parquet as pq
    tok=Tokenizer.from_file(str(out/"tokenizer.json"))
    sealed=set(json.loads((out/"sealed-questions.json").read_text())["fingerprints"])|set(extra_sealed)
    ids,mask,offsets=array("H"),bytearray(),[0]
    seen=set()
    counts={"official_rows":0,"answerable":0,"unanswerable":0,"with_evidence":0,"sealed":0,"filtered":0}
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            counts["official_rows"]+=1
            if not row["guid"].startswith("klue-mrc-v1_train_"): raise ValueError("unexpected KLUE split")
            fingerprint=question_fingerprint(tok.encode(escape(row["question"].strip())).ids)
            if fingerprint in sealed:
                counts["sealed"]+=1
                continue
            seed=int.from_bytes(hashlib.blake2b(row["guid"].encode(),digest_size=8).digest(),"little")
            item=example(row,tok,random.Random(seed))
            if not item:
                counts["filtered"]+=1
                continue
            it,target,evidence,prompt,_=item
            key=hashlib.sha256(np.asarray(it,dtype="<u2").tobytes()).digest()
            if key in seen:
                counts["filtered"]+=1
                continue
            if question_fingerprint(tok.encode(escape(prompt)).ids) in sealed:
                counts["sealed"]+=1
                continue
            seen.add(key)
            counts["unanswerable" if row["is_impossible"] else "answerable"]+=1
            counts["with_evidence"]+=int(evidence)
            ids.extend(it); mask.extend(target); offsets.append(len(ids))
    if not counts["answerable"] or not counts["unanswerable"] or not counts["with_evidence"]:
        raise ValueError("incomplete reading training data")
    dest=out/BANK
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,ids=np.asarray(ids,dtype="u2"),mask=np.frombuffer(mask,dtype="u1"),
                            offsets=np.asarray(offsets,dtype="u4"))
    dest.with_suffix(".partial").replace(dest)
    manifest=dict(repository="klue/klue",subset="mrc",split="train",revision=REVISION,source=URL,
                  license="CC BY-SA 4.0",attribution="KLUE contributors, KLUE Korean Language Understanding Evaluation",
                  modification="Answer-bearing passages shortened. Korean question, answer and optional exact evidence formatted as chat.",
                  raw_sha256=sha(raw),data_sha256=sha(dest),tokenizer_sha256=sha(out/"tokenizer.json"),
                  counts=counts,max_tokens=int(max(np.diff(offsets))),examples=len(offsets)-1)
    save_json(out/SOURCE,manifest)
    return manifest
