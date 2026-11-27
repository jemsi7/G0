"""Exercise data packing, optimization and checkpoint export on small synthetic inputs."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from personal_slm.data import seed


def run(directory):
    raw, data, output = (directory / name for name in ("raw", "data", "run"))
    raw.mkdir()
    sentences = {
        "ko": "회의 자료 {i}를 정리하고 수요일 오후에 도서관에서 검토한다. 참가자는 문서의 날짜와 확인 여부를 적었다.",
        "en": "Meeting record {i} describes a Wednesday afternoon review at the library. The group recorded its date, the page number and the decision.",
    }
    (raw / "sources.json").write_text('[]\n')
    for lang, pattern in sentences.items():
        with gzip.open(raw / (lang + ".jsonl.gz"), "wt", encoding="utf-8") as handle:
            for i in range(1200):
                split = "heldout" if i % 4 == 0 else "train"
                row = [f"{lang}-{i}", split, pattern.format(i=i)]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    seed(raw, data)
    subprocess.run([
        sys.executable, "-m", "personal_slm.train", "--fixture", "--device", "cpu",
        "--data", str(data), "--out", str(output), "--steps", "2", "--seconds", "120",
        "--batch", "2", "--length", "64", "--batch-tokens", "128",
    ], check=True)
    receipt = json.loads((output / "base-progress.json").read_text())
    if not (receipt["completed"] and receipt["step"] == 2 and receipt["tokens"] == 256):
        raise RuntimeError("Unexpected synthetic training receipt")
    if not (output / "base/model.safetensors").is_file():
        raise RuntimeError("Expected a local checkpoint")
    print("CPU example completed 2 updates and 256 target tokens.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Create a new directory to keep the small checkpoint")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        run(args.out.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="g0-cpu-example-") as directory:
            run(Path(directory))
