"""Fetch only public, revision-pinned inference files. Keep third-party weights out of distribution."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess

REPOS = {"pythia": "EleutherAI/pythia-70m-deduped", "kogpt": "skt/kogpt2-base-v2",
         "smol": "HuggingFaceTB/SmolLM2-135M", "smol-i": "HuggingFaceTB/SmolLM2-135M-Instruct"}
SMALL = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "merges.txt", "vocab.json", "added_tokens.json"}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(url, path):
    temp = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "12", "--max-time", "480",
                    "-o", str(temp), url], check=True)
    temp.replace(path)


def load_one(spec):
    key, repo, root, pinned = spec
    dest = root / key
    dest.mkdir(parents=True, exist_ok=True)
    mpath = dest / "source.json"
    if mpath.exists():
        cached = json.loads(mpath.read_text())
        if (not pinned or cached["revision"] == pinned) and all(
            (dest / name).is_file() and sha(dest / name) == digest for name, digest in cached["files"].items()
        ):
            return key, cached
    api = dest / "remote.json"
    fetch(f"https://huggingface.co/api/models/{repo}" + (f"/revision/{pinned}" if pinned else ""), api)
    meta = json.loads(api.read_text())
    revision = meta["sha"]
    names = {row["rfilename"] for row in meta["siblings"]}
    weight = next(f for f in ("model.safetensors", "pytorch_model.bin") if f in names)
    files = {}
    for name in sorted((SMALL & names) | {weight}):
        fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true", dest / name)
        files[name] = sha(dest / name)
    result = dict(repo=repo, revision=revision, files=files)
    mpath.write_text(json.dumps(result, indent=2))
    print(key, revision, weight, flush=True)
    return key, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pinned", type=Path, help="Use revisions in a previously published model-sources.json")
    a = p.parse_args()
    pinned = json.loads(a.pinned.read_text()) if a.pinned else {}
    args = [(k, repo, a.cache, pinned.get(k, {}).get("revision")) for k, repo in REPOS.items()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        result = dict(pool.map(load_one, args))
    if pinned and result != pinned:
        raise ValueError("downloaded revisions or file digests differ from the published manifest")
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
