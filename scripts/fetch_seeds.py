"""Fetch immutable public shards and keep a measured sample of real documents."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


SOURCES = {
    "en": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/10BT"),
    "ko": ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/kor_Hang/train"),
}


def matches_gpu(label, accelerator):
    label = label.upper()
    if accelerator == "G4":
        return "RTX PRO 6000" in label and "BLACKWELL" in label
    if accelerator == "A100":
        return "A100" in label and "NVIDIA" in label
    if accelerator == "L4":
        return "NVIDIA" in label.split() and "L4" in label.split()
    if accelerator == "T4":
        words = set(label.split())
        return bool(words & {"TESLA","NVIDIA"}) and "T4" in words
    return False


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def fetch(language, cache, out, n_docs):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    repo, rev, directory = SOURCES[language]
    dest = out / (language + ".jsonl.gz")
    receipt = out / (language + ".source.json")
    if receipt.exists() and dest.exists():
        saved = json.loads(receipt.read_text())
        if saved["documents"] >= n_docs and digest(dest) == saved["sample_sha256"]:
            return saved
    paths = sorted(x.path for x in HfApi(token=False).list_repo_tree(
        repo, directory, repo_type="dataset", revision=rev, recursive=True
    ) if x.path.endswith(".parquet"))
    if not paths:
        raise RuntimeError(f"No Parquet in {repo}/{directory}")
    keep = set()
    shards = []
    tmp = dest.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as target:
        for name in paths:
            local = Path(hf_hub_download(repo, name, repo_type="dataset", revision=rev,
                                         token=False, cache_dir=str(cache)))
            shards.append({"path": name, "sha256": digest(local), "bytes": local.stat().st_size})
            for batch in pq.ParquetFile(local).iter_batches(batch_size=512, columns=["text"]):
                for raw in batch.column(0).to_pylist():
                    if not isinstance(raw, str) or len(raw.strip()) < 120:
                        continue
                    key = hashlib.sha256(raw.strip().encode()).hexdigest()
                    if key in keep:
                        continue
                    keep.add(key)
                    split = "heldout" if int(key[:8], 16) % 37 == 0 else "train"
                    target.write(json.dumps([key, split, raw], ensure_ascii=False) + "\n")
                    if len(keep) >= n_docs:
                        break
                if len(keep) >= n_docs:
                    break
            if len(keep) >= n_docs:
                break
    if len(keep) < n_docs:
        raise RuntimeError(f"Only {len(keep)} distinct documents")
    tmp.replace(dest)
    info = dict(language=language, repository=repo, revision=rev, shards=shards,
                documents=len(keep), sample_sha256=digest(dest), path=dest.name)
    atomic_json(receipt, info)
    print(language, len(keep), "documents", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--en", type=int, default=90000)
    ap.add_argument("--ko", type=int, default=22000)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(fetch, lang, args.cache, args.output, n)
                   for lang, n in [("en", args.en), ("ko", args.ko)]]
        result = [f.result() for f in futures]
    atomic_json(args.output / "sources.json", result)


if __name__ == "__main__":
    main()
