"""Rebuild the pinned, evaluator-local question and raw-text inputs."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as parquet


SEED = 271126
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "artifacts/g0-system-card-20261127"
LEGACY_HAERAE = REPO / "artifacts/personal-slm-20261125/evaluation-inputs/haerae"
HF = "https://huggingface.co/datasets"
RAW = "https://raw.githubusercontent.com/UniversalDependencies"


@dataclass(frozen=True)
class Source:
    group: str
    filename: str
    url: str
    digest: str
    split: str
    total: int
    take: int
    lang: str
    license: str
    authority: str


HAE_REV = "d5082e9b46bdd7012471d60ee1851e734606af72"
ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
HELLA_REV = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
WINO_REV = "01e74176c63542e6b0bcb004dcdea22d94fb67b5"
KO_REV = "e2f8773ea4c778157621e977155c8cf9c2298fc5"
EN_REV = "491be069d36e378f67c29f183699eea88308ea42"
HAE = HF + "/HAERAE-HUB/HAE_RAE_BENCH_1.0"
ARC = HF + "/allenai/ai2_arc"

SOURCES = (
    Source("haerae_knowledge", "HAERAE-Bench-v1-KGK.csv",
           f"{HAE}/resolve/{HAE_REV}/data/HAERAE-Bench-v1-KGK.csv",
           "5158081cf97b4f2f89677be5b274c9ef5cd9f1bbba505c04bf245c8d9e1847c3",
           "v1.0-KGK", 176, 176, "ko", "CC BY-NC-ND (paper); rights retained by source",
           "https://aclanthology.org/2024.lrec-main.704/"),
    Source("haerae_reading", "HAERAE-Bench-v1-RC.csv",
           f"{HAE}/resolve/{HAE_REV}/data/HAERAE-Bench-v1-RC.csv",
           "25b7bbb0edd400e543405c63feb0b26e90ea5de7a7053e18fed979825639d025",
           "v1.0-RC", 447, 447, "ko",
           "CC BY-NC-ND (paper); this KLAT section was removed in v1.1 for copyright reasons",
           HF + "/HAERAE-HUB/HAE_RAE_BENCH_1.1/blob/main/README.md"),
    Source("arc_easy", "arc_easy.parquet", f"{ARC}/resolve/{ARC_REV}/ARC-Easy/test-00000-of-00001.parquet",
           "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
           "ARC-Easy/test", 2376, 160, "en", "CC BY-SA 4.0", ARC),
    Source("arc_challenge", "arc_challenge.parquet", f"{ARC}/resolve/{ARC_REV}/ARC-Challenge/test-00000-of-00001.parquet",
           "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
           "ARC-Challenge/test", 1172, 160, "en", "CC BY-SA 4.0", ARC),
    Source("hellaswag", "hellaswag.parquet",
           f"{HF}/Rowan/hellaswag/resolve/{HELLA_REV}/data/validation-00000-of-00001.parquet",
           "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
           "validation", 10042, 160, "en", "card cites MIT; corpus contains ActivityNet and WikiHow material",
           HF + "/Rowan/hellaswag#licensing-information"),
    Source("winogrande", "winogrande.parquet",
           f"{HF}/allenai/winogrande/resolve/{WINO_REV}/winogrande_xl/validation-00000-of-00001.parquet",
           "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
           "winogrande_xl/validation", 1267, 160, "en", "CC BY (dataset, author README)",
           "https://github.com/allenai/winogrande#license"),
    Source("ud_ko", "ko.conllu", f"{RAW}/UD_Korean-GSD/{KO_REV}/ko_gsd-ud-test.conllu",
           "02c79cddb809a35fc29cc5205e73d07775ade76dda05904f1b580e9cba2f26f4",
           "test", 989, 256, "ko", "CC BY-SA 4.0", "https://universaldependencies.org/treebanks/ko_gsd/"),
    Source("ud_en", "en.conllu", f"{RAW}/UD_English-EWT/{EN_REV}/en_ewt-ud-test.conllu",
           "5b5df91ca23677345b941dc58d81617753e0d2d8bee12094e2a25cead3c18973",
           "test", 2077, 256, "en", "CC BY-SA 4.0", "https://universaldependencies.org/treebanks/en_ewt/"),
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_path(source, cache, legacy, offline):
    target = cache / source.filename
    for path in (target, legacy / source.filename):
        if path.is_file():
            if file_hash(path) != source.digest:
                raise ValueError(f"Digest mismatch for {path}. Expected {source.digest}")
            return path
    if offline:
        raise FileNotFoundError(f"Source unavailable offline: {source.filename}")
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        new_file = Path(directory) / source.filename
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                        "--connect-timeout", "10", "--max-time", "180", "--output", str(new_file),
                        source.url], check=True)
        if file_hash(new_file) != source.digest:
            raise ValueError(f"Unexpected bytes from {source.url}")
        new_file.replace(target)
    return target


def hae_choices(source, path):
    letters = "abcde" if source.group == "haerae_knowledge" else "abcd"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            options = [row[letter].strip() for letter in letters]
            if any(row[key].strip() for key in "abcde"[len(letters):]):
                raise ValueError(f"Extra choice at {source.group} row {index}")
            yield f"{index:04}", row["question"].strip(), options, letters.index(row["answer"].strip())


def english_choices(source, path):
    for index, row in enumerate(parquet.read_table(path).to_pylist()):
        if source.group.startswith("arc_"):
            options = row["choices"]
            if len(options["label"]) != len(options["text"]):
                raise ValueError(f"Choice label count mismatch at {row['id']}")
            yield row["id"], row["question"], options["text"], options["label"].index(row["answerKey"])
        elif source.group == "hellaswag":
            # The author's ind repeats across source material. The pinned file index disambiguates it.
            yield f"{row['ind']:05}-{index:05}", row["ctx"], row["endings"], int(row["label"])
        else:
            if row["sentence"].count("_") != 1 or row["answer"] not in {"1", "2"}:
                raise ValueError(f"Invalid WinoGrande challenge at {index}")
            yield f"{index:04}", row["sentence"], [row["option1"], row["option2"]], int(row["answer"]) - 1


def mcq_rows(source, path):
    raw = hae_choices(source, path) if source.group.startswith("haerae_") else english_choices(source, path)
    for index, question, raw_options, gold in raw:
        options = [value.strip() for value in raw_options]
        if not question.strip() or len(options) < 2 or not all(options) or not 0 <= gold < len(options):
            raise ValueError(f"Invalid MCQ {source.group} {index}")
        yield dict(id=f"{source.group}:{index}", task=source.group, lang=source.lang,
                   prompt=question.strip(), choices=options, gold=gold)


def ud_sentences(source, path):
    for block in path.read_text(encoding="utf-8").strip("\n").split("\n\n"):
        lines = block.split("\n")
        ids = [line.removeprefix("# sent_id = ") for line in lines if line.startswith("# sent_id = ")]
        texts = [line.removeprefix("# text = ") for line in lines if line.startswith("# text = ")]
        if len(ids) != 1 or len(texts) != 1 or not texts[0].strip():
            raise ValueError(f"Malformed sentence annotation in {source.filename}")
        yield dict(id=f"{source.group}:{ids[0]}", lang=source.lang, text=texts[0])


def choose(rows, total, size):
    ordered = sorted(rows, key=lambda row: row["id"])
    if len(ordered) != total or len({row["id"] for row in ordered}) != total:
        raise ValueError(f"Invalid split count or duplicated IDs; expected {total}")
    if size == total:
        return ordered
    positions = sorted(random.Random(SEED).sample(range(total), size))
    return [ordered[index] for index in positions]


def write_lines(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare(out, cache, legacy, offline):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    questions, sentences = [], []
    for source in SOURCES:
        filename = source_path(source, cache, legacy, offline)
        is_text = source.group.startswith("ud_")
        parser = ud_sentences if is_text else mcq_rows
        chosen = choose(parser(source, filename), source.total, source.take)
        (sentences if is_text else questions).extend(chosen)
        record = dict(group=source.group, lang=source.lang, split=source.split,
                      url=source.url, raw_sha256=source.digest, raw_bytes=filename.stat().st_size,
                      license=source.license, authority=source.authority, available=source.total,
                      selected=len(chosen), ids=[row["id"] for row in chosen])
        if is_text:
            record["utf8_bytes"] = sum(len(row["text"].encode("utf-8")) for row in chosen)
        else:
            record["choice_counts"] = dict(sorted(Counter(len(row["choices"]) for row in chosen).items()))
            record["chance"] = sum(1 / len(row["choices"]) for row in chosen) / len(chosen)
        sources.append(record)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        staging = Path(directory)
        write_lines(staging / "mcq.jsonl", questions)
        write_lines(staging / "text.jsonl", sentences)
        manifest = dict(
            schema=1, seed=SEED, sampling="Per split: lexicographic ID sort, independent random.Random(seed)"
            ".sample(range(n), k), restore sorted order; complete splits use all rows.",
            id_notes="HAE and WinoGrande use zero-based pinned source row. HellaSwag combines ind with "
            "zero-based pinned source row. ARC uses original id. UD uses CoNLL-U sent_id.",
            data_handling="Prepared raw prompts, choices, sentences and raw downloads are evaluator-local. "
            "The shareable package contains IDs, scores, source links and a reproducer.",
            sources=sources, prepared={name: file_hash(staging / name) for name in ("mcq.jsonl", "text.jsonl")},
        )
        (staging / "data-sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
        # Never publish partial staged files after a download or validation failure.
        for name in ("mcq.jsonl", "text.jsonl", "data-sources.json"):
            if (out / name).exists() and file_hash(out / name) != file_hash(staging / name):
                raise FileExistsError(f"Different frozen output exists: {out / name}")
        for name in ("mcq.jsonl", "text.jsonl", "data-sources.json"):
            if not (out / name).exists():
                shutil.move(staging / name, out / name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "gyeot-card-data")
    parser.add_argument("--haerae-dir", type=Path, default=LEGACY_HAERAE)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = prepare(args.out, args.cache, args.haerae_dir, args.offline)
    print(json.dumps(result["prepared"], indent=2))


if __name__ == "__main__":
    main()
