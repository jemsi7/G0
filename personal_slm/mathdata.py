"""Prepare public GSM8K solutions. The original test split stays on the evaluation machine."""
import argparse
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import re

from .data import save_json,sha

REPO="openai/gsm8k"
REVISION="740312add88f781978c0658806c59bc2815b9866"
NUMBER=re.compile(r"[-+]?(?:\d[\d,]*)(?:\.\d+)?")


def last_number(text):
    found=NUMBER.findall(text)
    return Decimal(found[-1].replace(",","")) if found else None


def rows(root,split):
    with gzip.open(Path(root)/f"gsm8k-{split}.jsonl.gz","rt",encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prepare(root,cache):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/"gsm8k-source.json"
    if receipt.exists():
        data=json.loads(receipt.read_text())
        if data["revision"]==REVISION and all(sha(root/meta["file"])==meta["sha256"] for meta in data["splits"].values()):
            return data
    splits={}
    test_questions=set()
    for split,expected in (("test",1319),("train",7473)):
        source=f"main/{split}-00000-of-00001.parquet"
        original=Path(hf_hub_download(REPO,source,repo_type="dataset",revision=REVISION,token=False,cache_dir=str(cache)))
        table=pq.read_table(original,columns=["question","answer"])
        if len(table)!=expected: raise ValueError("unexpected public split size")
        path=root/f"gsm8k-{split}.jsonl.gz"
        temp=path.with_suffix(".partial")
        kept=0
        with gzip.open(temp,"wt",encoding="utf-8") as f:
            for row in table.to_pylist():
                q=row["question"].strip()
                key=hashlib.sha256(" ".join(q.casefold().split()).encode()).digest()
                if split=="test": test_questions.add(key)
                elif key in test_questions: continue
                explanation,marker,number=row["answer"].rpartition("####")
                number=number.strip()
                if not marker or not NUMBER.fullmatch(number): raise ValueError("non-numeric or missing gold answer")
                solution=re.sub(r"<<[^<>]+>>","",explanation).strip()
                sample=dict(question=q,answer=solution+"\nThe final answer is "+number+".",gold=number)
                f.write(json.dumps(sample,ensure_ascii=False)+"\n")
                kept+=1
        temp.replace(path)
        splits[split]=dict(count=kept,source=source,source_sha256=sha(original),file=path.name,sha256=sha(path))
    result=dict(repository=REPO,revision=REVISION,license="MIT",splits=splits)
    save_json(receipt,result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(prepare(args.data,args.cache)))
