"""Prepare the frozen KLUE MRC training shard with the G0 tokenizer and evaluation exclusion list."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from huggingface_hub import hf_hub_download

from personal_slm.data import sha
from personal_slm.grounded_reading import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--parquet", type=Path, help="Use a previously downloaded copy of the pinned shard")
    args = parser.parse_args()
    receipts = Path(__file__).resolve().parents[1] / "docs/receipts"
    record = json.loads((receipts / "klue.json").read_text())
    seal = receipts / "sealed-questions.json"
    if sha(args.data / "tokenizer.json") != record["tokenizer_sha256"]:
        raise ValueError("The reference question fingerprints require G0's released tokenizer")
    parquet = args.parquet or Path(hf_hub_download(
        "klue/klue", "mrc/train-00000-of-00001.parquet", repo_type="dataset",
        revision=record["revision"], cache_dir=args.cache, token=False,
    ))
    if sha(parquet) != record["raw_sha256"]:
        raise ValueError("KLUE source digest differs from the recorded revision")
    target = args.data / seal.name
    if target.exists() and sha(target) != sha(seal):
        raise ValueError("The active G0 evaluation exclusion list has a different digest")
    if not target.exists():
        copyfile(seal, target)
    result = prepare(parquet, args.data)
    if result["counts"] != record["counts"] or result["examples"] != record["examples"]:
        raise ValueError("Prepared KLUE counts differ from the reference")
    print(f"Prepared {result['examples']:,} training examples.")


if __name__ == "__main__":
    main()
