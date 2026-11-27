"""Run synchronized local inference on the exact same frozen inputs for five decoders."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .fixtures import SEED, cases, judge

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("gyeot", "pythia", "kogpt", "smol", "smol-i")
WINDOW = 512


def stream(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, obj, lines=False):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", encoding="utf8") as output:
        if lines:
            for row in obj:
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(obj, output, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(path)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


class Backend:
    def __init__(self, name, root, device, gyeot_path=None):
        self.name, self.device = name, device
        folder = (gyeot_path or ROOT / "artifacts/personal-slm-20261125/final") if name == "gyeot" else root / name
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        c = json.loads((folder / "config.json").read_text())
        self.unk = self.tokenizer.token_to_id("<unk>")
        if name == "gyeot":
            from personal_slm.model import Decoder
            self.model = Decoder.load(folder, device)
            self.bos = self.eos = self.tokenizer.token_to_id("<|end|>")
            self.pad = self.tokenizer.token_to_id("<|pad|>")
            self.head = lambda h: F.linear(h, self.model.embed.weight)
            self.sha = digest(folder / "model.safetensors")
            if self.sha != "a42ec8064eacfe2fc034dbe230e5726a67cb2d0b0a121f486b1f2ccc286ab930":
                raise ValueError("different G0 release")
        else:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, local_files_only=True,
                           trust_remote_code=False, weights_only=True, attn_implementation="sdpa").eval().to(device)
            self.head = self.model.get_output_embeddings()
            self.eos = c["eos_token_id"]
            self.bos = c["bos_token_id"] if c.get("bos_token_id") is not None else self.eos
            self.pad = c.get("pad_token_id") if c.get("pad_token_id") is not None else self.eos
            weights = next(p for p in (folder / "model.safetensors", folder / "pytorch_model.bin") if p.is_file())
            self.sha = digest(weights)
            if self.sha != json.loads((folder / "source.json").read_text())["files"][weights.name]:
                raise ValueError(f"source mismatch {name}")
        self.model.eval()
        self.params = sum(p.numel() for p in self.model.parameters())
        self.model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def features(self, ids):
        if self.name == "gyeot":
            return self.model.features(ids)
        return self.model.base_model(input_ids=ids, use_cache=False).last_hidden_state

    def decode(self, ids, cache=None):
        if self.name == "gyeot":
            return self.model.decode(ids, cache)
        out = self.model.base_model(input_ids=ids, past_key_values=cache, use_cache=True)
        return self.head(out.last_hidden_state[:, -1]), out.past_key_values


def doc_windows(ids, boundary, window=WINDOW):
    """Each target occurs once. Long sentences retain up to window preceding tokens."""
    seq = [boundary, *ids]
    end = 1
    while end < len(seq):
        stop = min(len(seq), end + (window if end == 1 else window // 2))
        left = max(0, stop - window - 1)
        yield seq[left:stop], end - left
        end = stop


def chunks_by_length(entries):
    batch = []
    for e in sorted(entries, key=lambda e: len(e[1])):
        if batch and (len(batch) >= 24 or (len(e[1]) - 1) * (len(batch) + 1) > 3600):
            yield batch
            batch = []
        batch.append(e)
    if batch:
        yield batch


def losses(engine, entries):
    result = {}
    for batch in chunks_by_length(entries):
        lengths = [len(seq) - start for _, seq, start in batch]
        width = max(len(seq) - 1 for _, seq, _ in batch)
        inputs = np.full((len(batch), width), engine.pad, dtype=np.int64)
        rows, pos, targets = [], [], []
        for i, (_, seq, start) in enumerate(batch):
            if not (0 < start < len(seq) <= WINDOW + 1):
                raise ValueError((start, len(seq)))
            inputs[i, :len(seq) - 1] = seq[:-1]
            rows.extend([i] * (len(seq) - start))
            pos.extend(range(start - 1, len(seq) - 1))
            targets.extend(seq[start:])
        to_device = lambda v: torch.as_tensor(v, device=engine.device, dtype=torch.long)
        hidden = engine.features(to_device(inputs))[to_device(rows), to_device(pos)]
        target_tensor = to_device(targets)
        vals = torch.cat([F.cross_entropy(engine.head(h).float(), t, reduction="none")
                          for h, t in zip(hidden.split(256), target_tensor.split(256))]).cpu().numpy()
        if not np.isfinite(vals).all():
            raise ValueError("non-finite loss")
        for row, values in zip(batch, np.split(vals, np.cumsum(lengths)[:-1])):
            result[row[0]] = float(values.sum(dtype=np.float64))
    return result


def question(row):
    if row["task"] in ("hellaswag", "tool_select"):
        return row["prompt"].rstrip()
    if row["lang"] == "ko":
        return "질문: " + row["prompt"].strip() + "\n답:"
    return "Question: " + row["prompt"].strip() + "\nAnswer:"


def eval_choices(engine, rows):
    encoded, records = [], []
    for row in rows:
        q = [engine.bos, *engine.encode(question(row))]
        choices = [engine.encode(" " + s.strip()) for s in row["choices"]]
        max_len = max(map(len, choices))
        if not min(map(len, choices)) or max_len > WINDOW:
            raise ValueError("invalid candidate length " + row["id"])
        keep = WINDOW + 1 - max_len
        prefix = q[-keep:]
        for i, ans in enumerate(choices):
            encoded.append(((row["id"], i), prefix + ans, len(prefix)))
        records.append(dict(id=row["id"], task=row["task"], lang=row["lang"], gold=row["gold"],
                            cut=max(0, len(q) - keep), lengths=list(map(len, choices))))
    scores = losses(engine, encoded)
    for r in records:
        r["scores"] = [-scores[r["id"], j] / n for j, n in enumerate(r["lengths"])]
        r["pred"] = int(np.argmax(r["scores"]))
        r["correct"] = r["gold"] == r["pred"]
    return records


def eval_text(engine, rows):
    seqs, records = [], []
    for r in rows:
        ids = engine.encode(r["text"])
        if not ids:
            raise ValueError("empty document tokenization")
        windows = list(doc_windows(ids, engine.bos))
        for j, (seq, start) in enumerate(windows):
            seqs.append(((r["id"], j), seq, start))
        records.append(dict(id=r["id"], lang=r["lang"], task="lm", bytes=len(r["text"].encode()),
                            tokens=len(ids), unknown=ids.count(engine.unk), windows=len(windows),
                            exact_roundtrip=engine.tokenizer.decode(ids, skip_special_tokens=False) == r["text"]))
    vals = losses(engine, seqs)
    for r in records:
        r["nll"] = sum(vals[r["id"], j] for j in range(r["windows"]))
    return records


def eval_generate(engine, rows, prompt_encoder=None):
    batches = defaultdict(list)
    for row in rows:
        prompt = ([engine.bos, *engine.encode(row["prompt"])] if prompt_encoder is None
                  else prompt_encoder(row["prompt"]))
        cap = 48 if row["task"] == "math" else 64
        batches[(len(prompt), cap)].append((row, prompt))
    records = []
    for (_, cap), group in batches.items():
        for start in range(0, len(group), 8):
            sub = group[start:start+8]
            ids = torch.tensor([seq for _, seq in sub], device=engine.device)
            out, cache = engine.decode(ids)
            generated = []
            # No host synchronization is necessary between steps. Trim at each row's first EOS.
            for i in range(cap):
                token = out.argmax(-1, keepdim=True)
                generated.append(token)
                if i + 1 < cap:
                    out, cache = engine.decode(token, cache)
            for (r, _), tokens in zip(sub, torch.cat(generated, dim=1).cpu().tolist()):
                if engine.eos in tokens:
                    tokens = tokens[:tokens.index(engine.eos)]
                s = engine.tokenizer.decode(tokens, skip_special_tokens=False)
                records.append(dict(id=r["id"], task="math" if r["task"] == "math" else "tool_json",
                                    lang=r["lang"], output=s, output_tokens=len(tokens), **judge(s, r)))
            del cache
    return records


def cache_check(engine):
    seq = [engine.bos, *engine.encode("Paper table 7")]
    x = torch.tensor([seq], device=engine.device)
    dense = engine.head(engine.features(x)[:, -1])
    _, cache = engine.decode(x[:, :-1])
    inc, _ = engine.decode(x[:, -1:], cache)
    delta = (inc - dense).abs().max().item()
    if dense.argmax().item() != inc.argmax().item() or delta > .01:
        raise ValueError(f"cache mismatch {delta}")
    # The same token inputs must receive identical mean teacher-forced losses in a padded batch.
    rows = [(0, seq, 1), (1, seq[:-1], 2)]
    batched = losses(engine, rows)
    ref = sum(F.cross_entropy(engine.head(engine.features(x[:, :-1]))[0].float(), x[0, 1:], reduction="none").cpu().tolist())
    if abs(batched[0] - ref) > 5e-3 or abs(batched[1] - losses(engine, rows[1:])[1]) > 5e-3:
        raise ValueError("batch or answer alignment mismatch")
    return dict(cache_max_abs=delta, batched_reference_abs=abs(batched[0] - ref))


def performance(engine):
    rng = random.Random(SEED)
    seed_tokens = engine.encode("서울에서 연구 결과를 정리했다. We recorded the same numbers in our lab. ")
    inputs = {}
    for n in (32, 128, 512):
        row = ([engine.bos] + seed_tokens * (n // len(seed_tokens) + 2))[:n]
        inputs[n] = torch.tensor([row], device=engine.device)
    raw = []
    for rep in range(-3, 20):
        lengths = list(inputs)
        rng.shuffle(lengths)
        for n in lengths:
            sync(engine.device)
            start = time.perf_counter_ns()
            logits, cache = engine.decode(inputs[n])
            token = logits.argmax(-1, keepdim=True)
            sync(engine.device)
            first = time.perf_counter_ns()
            for _ in range(31):
                logits, cache = engine.decode(token, cache)
                token = logits.argmax(-1, keepdim=True)
            sync(engine.device)
            end = time.perf_counter_ns()
            if rep >= 0:
                raw.append(dict(rep=rep, input_tokens=n, output_tokens=32, first_ms=(first-start)/1e6,
                                decode_ms=(end-first)/1e6, total_ms=(end-start)/1e6,
                                live_tensor_bytes=torch.mps.current_allocated_memory() if engine.device == "mps" else None))
            del logits, cache, token
    return raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gyeot-path", type=Path)
    p.add_argument("--phase", nargs="+", choices=("choice","lm","gen","perf"), default=["choice","lm","gen","perf"])
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    from transformers import __version__ as hf_version
    sync(a.device)
    t = time.perf_counter()
    engine = Backend(a.model, a.cache, a.device, a.gyeot_path)
    sync(a.device)
    load_ms = (time.perf_counter() - t) * 1000
    out = a.data / "raw" / a.model
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        check = cache_check(engine)
        social = cases()
        hardware = subprocess.run(["sysctl","-n","machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() if sys.platform=="darwin" else platform.machine()
        meta = dict(model=a.model, sha256=engine.sha, parameters=engine.params, parameter_bytes=engine.model_bytes,
                    load_ms=load_ms, device=a.device, chip=hardware, dtype="float32", os=platform.platform(),
                    python=platform.python_version(), torch=torch.__version__, transformers=hf_version,
                    bos=engine.bos, eos=engine.eos, pad=engine.pad, tokenizer_vocab=engine.tokenizer.get_vocab_size(), **check)
        write_json(out / "env.json", meta)
        print(a.model, engine.params, "checks", check, flush=True)
        for phase in a.phase:
            if phase == "choice":
                result = eval_choices(engine, stream(a.data/"mcq.jsonl") + [r for r in social if r["task"] == "tool_select"])
            elif phase == "lm":
                result = eval_text(engine, stream(a.data/"text.jsonl"))
            elif phase == "gen":
                result = eval_generate(engine, social)
            else:
                result = performance(engine)
            for r in result:
                r["model"] = a.model
            write_json(out / (phase + ".jsonl"), result, lines=True)
            print(a.model, phase, len(result), round(time.perf_counter()-t,1), flush=True)


if __name__ == "__main__":
    main()
