"""Public corpus preparation. Only sealed, document-split token files reach the trainer."""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL = ["<|pad|>", "<|end|>", "<|user|>", "<|assistant|>", "<|state|>", "<|choose|>", "<|system|>"]
ACTION_NAMES = ["chat", "finish", "calc", "note.read", "note.write", "note.list", "task.add", "task.done", "task.list"]
ACT = [f"<|do{i}|>" for i in range(len(ACTION_NAMES))]
REF = [f"<|v{i}|>" for i in range(32)]
TOKENS = SPECIAL + ACT + REF
EOS = SPECIAL[1]
MASK = -100
SOURCES = {
    "koedu": ("minpeter/fineweb-2-edu-korean", "560fc9cfa883391230f26f4f3430d6abceefd905", "data/train-", "ko"),
    "cosmo": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f", "cosmopedia-v2/train-", "en"),
    "kochat": ("channelcorp/KoMagpie-raw", "62198fb91661d81719d8524dec2c64911757f67b", "data/train-", "ko"),
    "koqa": ("beomi/KoAlpaca-v1.1a", "03d3122c530b1e47195c08a3d851eeadddad9689", "data/train-", "ko"),
    "enchat": ("HuggingFaceTB/smol-smoltalk", "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc", "data/train-", "en"),
}
TEXT_SOURCES = ("koedu", "cosmo")
CHAT_SOURCES = ("koqa", "kochat", "enchat")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def holdout(text):
    return int.from_bytes(hashlib.blake2b(text.strip().encode(), digest_size=8).digest(), "little") % 127 == 0


def escape(text):
    return str(text).replace("<|", "‹|")


def question_fingerprint(ids):
    return hashlib.blake2b(np.asarray(ids[:64],dtype="<u2").tobytes(),digest_size=16).hexdigest()


def seed_documents(raw, language):
    with gzip.open(raw / (language + ".jsonl.gz"), "rt") as f:
        for line in f:
            _, split, text = json.loads(line)
            yield split == "heldout" or holdout(text), text.strip()


def make_tokenizer(raw, dest):
    # Equal numbers of Korean and English segments, with byte fallback for arbitrary names.
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    pairs = [itertools.islice((text[:1900] for h, text in seed_documents(raw, lang) if not h), 15000) for lang in ("ko", "en")]
    rows = (doc for pair in zip(*pairs) for doc in pair)
    tok.train_from_iterator(rows, trainers.BpeTrainer(vocab_size=24576, min_frequency=2,
                            show_progress=False, special_tokens=TOKENS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    target = dest / "tokenizer.json"
    tok.save(str(target))
    for s in ("메모 ‘출장비’에 18,500원 ✨", "한글과 English, 0.25\n"):
        assert tok.decode(tok.encode(s).ids) == s
    return tok


def chunks(it, size):
    it = iter(it)
    while batch := list(itertools.islice(it, size)):
        yield batch


def pack_text(rows, out, stem, tok, limit=None):
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / (stem + ".json")
    if receipt.exists():
        return json.loads(receipt.read_text())
    totals = [0, 0]
    docs = [0, 0]
    parts = [out / f"{stem}.{s}.partial" for s in ("train", "valid")]
    handles = [p.open("wb") for p in parts]
    end = tok.token_to_id(EOS)
    try:
        for batch in chunks(rows, 96):
            texts = [escape(text[:24000]) for _, text in batch]
            enc = tok.encode_batch(texts)
            for (held, _), item in zip(batch, enc):
                index = int(held)
                if index and totals[1] > 100000:
                    continue
                ids = item.ids + [end]
                if len(ids) < 12:
                    continue
                np.asarray(ids, dtype="<u2").tofile(handles[index])
                totals[index] += len(ids)
                docs[index] += 1
            if limit and totals[0] >= limit:
                break
    finally:
        for f in handles:
            f.close()
    for p in parts:
        p.replace(p.with_suffix(".bin"))
    info = {"tokens": totals, "documents": docs, "stem": stem, "tokenizer_sha256": sha(out / "tokenizer.json")}
    save_json(receipt, info)
    print(stem, totals, flush=True)
    return info


def seed(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    token = make_tokenizer(raw, out)
    for lang in ("ko","en"):
        pack_text(seed_documents(raw,lang), out, lang + "-seed", token, 8000000)
    # These identifiers refer to the actual sampled files, even if later shards are unavailable.
    save_json(out / "seed-sources.json", {"sources": json.loads((raw / "sources.json").read_text()),
              "tokenizer_sha256": sha(out / "tokenizer.json")})


def file_list(key):
    from huggingface_hub import HfApi
    repo, revision, prefix, _ = SOURCES[key]
    return sorted(p for p in HfApi(token=False).list_repo_files(repo, repo_type="dataset", revision=revision)
                  if p.startswith(prefix) and p.endswith(".parquet"))


def public_shard(key, file, cache):
    from huggingface_hub import hf_hub_download
    repo, rev, _, _ = SOURCES[key]
    return Path(hf_hub_download(repo, file, repo_type="dataset", revision=rev, token=False, cache_dir=str(cache)))


def messages(row):
    if "messages" in row:
        return [(r["role"], str(r["content"])) for r in row["messages"] if r["role"] in ("user", "assistant","system") and r["content"]]
    return [("user",row["instruction"]), ("assistant",row["output"])]


def encode_chat(tok, turns, max_len=1024):
    ids, supervise = [], []
    for role, text in turns:
        tokens = [tok.token_to_id(f"<|{role}|>")] + tok.encode(escape(text.strip())).ids + [tok.token_to_id(EOS)]
        ids.extend(tokens)
        supervise.extend([False] + [role == "assistant"] * (len(tokens)-1))
    return ids[:max_len], supervise[:max_len]


def pack_chat(key, path, stem, out, tok):
    import pyarrow.parquet as pq
    bins = [[array("H"),bytearray(),[0]] for _ in range(2)]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            turns = messages(row)
            if not turns or not any(r == "user" for r,_ in turns):
                continue
            question = next(t for r,t in turns if r=="user")
            index = int(holdout(question))
            buf, mask, offsets = bins[index]
            if index and len(offsets)>550 or not index and len(offsets)>55000:
                continue
            ids, sup = encode_chat(tok, turns)
            if len(ids)<8 or not any(sup):
                continue
            buf.extend(ids)
            mask.extend(sup)
            offsets.append(len(buf))
    for name,(buf,mask,offsets) in zip(("train","valid"),bins):
        dest = out/f"{stem}.{name}.npz"
        with dest.with_suffix(".partial").open("wb") as f:
            np.savez(f,ids=np.asarray(buf,dtype="<u2"),mask=np.frombuffer(mask,dtype=np.uint8),offsets=np.array(offsets,dtype=np.int64))
        dest.with_suffix(".partial").replace(dest)
    return {"examples":[len(b[2])-1 for b in bins],"tokens":[len(b[0]) for b in bins]}


def collect(key, out, cache, cap, first_shard=0):
    import pyarrow.parquet as pq
    tok = Tokenizer.from_file(str(out/"tokenizer.json"))
    repo,revision,_,lang = SOURCES[key]
    files=file_list(key)[:cap]
    if not files: raise ValueError("no public shards found for "+key)
    first_shard%=len(files)
    for offset in range(len(files)):
        i=(first_shard+offset)%len(files)
        file=files[i]
        stem = f"{lang}-{key}-{i:03d}"
        receipt = out/(stem+".source.json")
        if receipt.exists():
            continue
        path = public_shard(key,file,cache)
        if key in TEXT_SOURCES:
            pf = pq.ParquetFile(path)
            rows = ((holdout(t),t) for batch in pf.iter_batches(batch_size=256,columns=["text"])
                    for t in batch.column(0).to_pylist() if isinstance(t,str) and len(t)>80)
            result = pack_text(rows,out,stem,tok)
        else:
            result = pack_chat(key,path,stem,out,tok)
        save_json(receipt,dict(result, repository=repo,revision=revision,file=file,sha256=sha(path)))
        print("ready",stem,flush=True)
    save_json(out/("."+key+"-complete.json"),dict(revision=revision,requested=cap,available=len(files)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["seed","collect"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--raw",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--source",choices=list(SOURCES))
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--first-shard",type=int,default=0)
    a=p.parse_args()
    if a.mode=="seed":
        seed(a.raw,a.out)
    else:
        collect(a.source,a.out,a.cache,a.shards,a.first_shard)


if __name__=="__main__":
    main()
