# G0 실험 재현 · Reproducing G0

저장소 루트에서 실행합니다. 1절은 의존성 설치 후 인터넷과 배포 가중치 없이 실행할 수 있습니다. 2~4절은 기록된 자료의 준비 방법과 실제 학습기 진입점입니다. 다운로드는 공개 원천의 해당 개정본을 사용합니다.

Run the commands from the repository root. Section 1 works offline once its dependencies are installed. Sections 2–4 give the original preparation methods and trainer entry points. A new run’s hardware, corpus authorization, shard availability and time budgets determine the resulting checkpoint.

## 1. CPU 실행 확인 · Offline CPU check

```sh
python -m pip install -r requirements.txt
python -m examples.smoke_pretrain
```

이 예제는 생성한 한·영 문서, 새 BPE, 2층 × 폭 32 모델로 다음 토큰 목표 256개를 두 번의 업데이트에 처리합니다. 원래 G0 가중치나 CUDA를 사용하지 않습니다. 결과를 보관하려면 새 경로를 지정합니다.

The example builds a tokenizer and a two-layer, width-32 decoder from synthetic bilingual documents. It checks the two-update receipt and exported weights. An optional new directory retains the example checkpoint.

```sh
python -m examples.smoke_pretrain --out scratch/first-example
```

## 2. 시드와 토크나이저 · Seed data and tokenizer

원 훈련 환경은 Linux, NVIDIA Tesla T4 15,360 MiB, Python 3.13.16, PyTorch 2.14.1+cu130, NumPy 2.4.6, tokenizers 0.23.3, safetensors 0.8.0, PyArrow 23.0.1, huggingface-hub 1.33.0입니다. 고정된 비교 평가와 로컬 하니스 검증에는 별도 환경인 Apple M5 Pro와 PyTorch 2.12.0을 썼습니다.

The 90,000 English and 22,000 Korean seed documents came from pinned Parquet shards. The sampler keeps unique stripped texts of at least 120 characters, hashes each document and writes its split. The packer also applies its document-level holdout. The BPE trainer alternates equal numbers of Korean and English training excerpts, keeps the full byte alphabet and learns up to 24,576 entries. Source file digests and the reference tokenizer digest are in the receipt. [Seed receipt](receipts/seed-sources.json) · [Frozen training environment](training-record.json)

```sh
python scripts/fetch_seeds.py --cache cache --output raw --en 90000 --ko 22000
python -m personal_slm.data seed --raw raw --out data
```

원 가중치의 토크나이저 SHA-256은 `279ec2c15c761090aedc3d01fcd64a10308e813ff606f46a31d6a3311459d906`입니다. 재학습한 BPE의 해시가 다르면 새 토크나이저로 처리한 뱅크와 원래 지문 목록을 섞어 쓰면 안 됩니다. 아래 코드는 배포 토크나이저를 사용해 **새 디렉터리**에 시드 뱅크를 다시 만듭니다. `weights/`에는 Hub 카드에서 설명한 배포 파일이 있어야 합니다.

The original exclusion fingerprints depend on the released tokenizer. To reproduce the seed banks with that exact tokenizer, use the published snapshot in `weights/` and a new output directory. Use the same `data_dir` for all later steps. A refitted tokenizer with the same digest can use `data_dir=data`.

```sh
python - <<'PY'
import json
from pathlib import Path
from shutil import copyfile
from tokenizers import Tokenizer
from personal_slm.data import pack_text, save_json, seed_documents, sha

raw = Path("raw")
out = Path("data-frozen")
out.mkdir(exist_ok=False)
token = out / "tokenizer.json"
copyfile("weights/tokenizer.json", token)
expected = json.loads(Path("docs/receipts/seed-sources.json").read_text())
if sha(token) != expected["tokenizer_sha256"]:
    raise ValueError("Unexpected tokenizer")
tok = Tokenizer.from_file(str(token))
for lang in ("ko", "en"):
    pack_text(seed_documents(raw, lang), out, lang + "-seed", tok, 8_000_000)
save_json(out / "seed-sources.json", {"sources": json.loads((raw / "sources.json").read_text()), "tokenizer_sha256": sha(token)})
PY
data_dir=data-frozen
```

## 3. 샤드와 지도 자료 · Pretraining and post-training inputs

학습기는 언어를 66%/34% 확률로 고른 다음 그 언어 안에서 토큰 수에 비례해 샤드를 택했습니다. 기록된 학습에는 새 샤드가 계속 추가되었습니다. 원본 개정본과 각 데이터의 사용 조건은 별도 목록에 있습니다. [데이터 명세 · Source manifest](data-sources.json) · [샤드 범위 · Shard indices](receipts/source-coverage.json)

| Historical bank | Source key | Prepared shard files |
|---|---|---:|
| Korean education-filtered pretraining text | `koedu` | 120 |
| English Cosmopedia v2 pretraining text | `cosmo` | 5 |
| English smol-smoltalk dialogue | `enchat` | 2 |
| Korean KoMagpie dialogue | `kochat` | 3 |
| Korean KoAlpaca question answering | `koqa` | 1 |

```sh
python -m personal_slm.data collect --source koedu --out "$data_dir" --cache cache --shards 120
python -m personal_slm.data collect --source cosmo --out "$data_dir" --cache cache --shards 5
python -m personal_slm.data collect --source enchat --out "$data_dir" --cache cache --shards 2
```

한국어 대화 두 원천은 가중치 재배포 조건이 미확인입니다. 대체 실험에서는 권한이 있는 한·영 Parquet의 `messages` 열에 `role`과 `content`를 담고, 대화 뱅크를 만들 수 있습니다. 아래 예시는 직접 준비한 한국어 데이터 파일을 사용합니다. 서로 다른 질문을 충분히 준비해야 해시 분할 뒤 학습·검증 양쪽에 응답 예제가 생깁니다. 다른 문서를 사용한 실행은 별도 모델 실험입니다.

The historical Korean dialogue inputs have unresolved redistribution terms. To run an alternative recipe, supply authorized dialogue in Parquet format. Each row contains `messages`, a list of role/content pairs. The example below packs a locally provided Korean file and expects enough distinct questions for both train and held-out splits. Changing the corpus changes the experiment.

```sh
python - "$data_dir" authorized-korean-dialogue.parquet <<'PY'
import sys
from pathlib import Path
from tokenizers import Tokenizer
from personal_slm.data import pack_chat
out, source = map(Path, sys.argv[1:])
tok = Tokenizer.from_file(str(out / "tokenizer.json"))
pack_chat("kochat", source, "ko-local-000000", out, tok)
PY
python -m personal_slm.mathdata --data "$data_dir" --cache cache
python -m personal_slm.schema_data --data "$data_dir" --cache cache
python -m scripts.prepare_reading --data "$data_dir" --cache cache
```

KLUE 처리는 train 샤드와 토크나이저 해시를 대조하고 평가 질문 지문을 적용합니다. 원래 17,554행 중 17,532개가 남았습니다. 함수 지도는 smoltalk의 APIGen에서 실제 사용한 train 3,077개를 기록했습니다. 준비된 GSM8K test와 함수 test 자료는 평가용으로 분리합니다.

The KLUE adapter requires the pinned train-file digest and tokenizer, applies the shipped question-exclusion list and checks the resulting counts. To use a cached shard, pass `--parquet /path/to/shard.parquet`. GSM8K and APIGen retain separate train and test files. [KLUE record](receipts/klue.json) · [APIGen record](receipts/schemas.json)

## 4. GPU 학습 진입점 · GPU training entry points

| 훈련 시간 · Training time | G0 세션 사용량 · Estimated session use | 미국 선불 가격 · U.S. prepaid price | 환산액 · Estimated compute cost |
|---|---|---|---|
| NVIDIA T4 · 38.15 h | 49.59 CU | US$9.99 / 100 CU | **US$4.95** |

네 단계의 학습 시간은 사전학습 22.58시간, 대화 SFT 5.79시간, 풀이 지도학습 3.02시간, RL 6.76시간입니다. 2026년 11월 27일 가격을 G0 세션 전체의 선불 사용량에 적용했습니다. The dollar estimate values the session’s prepaid units at the U.S. Colab Pay As You Go price on 27 November 2026. The original purchase amount is unknown. [사용 기록 · Training record](training-record.json) · [Google Colab pricing](https://colab.research.google.com/signup?hl=en&gl=US)

원 실험은 세 구조의 처리량과 손실을 먼저 비교했습니다. 아래는 준비된 입력에 대해 같은 단계·상한을 적용하는 예입니다. 시간 인자는 실제로 기록된 초를 반올림한 값입니다. 실행 도중 샤드 추가, 작업 재시작, 시간 배분 조정이 있었고 코사인 진행률은 경과시간에 의존합니다. 새 실행은 시간·스텝 중 먼저 도달한 상한에서 종료될 수 있습니다.

The pilot compares all three architectures on the same seed banks. The example below uses the historical step counts as ceilings and rounded logged stage times in seconds. Data availability and the elapsed-time schedule make a fresh run hardware-dependent. Start in a new `runs/` directory. Each stage checks its parent checkpoint and tokenizer, and the RL stage uses the prepared reading and public function banks.

```sh
python -m personal_slm.compare --data "$data_dir" --out runs/pilot --steps 128
python -m personal_slm.train --data "$data_dir" --out runs/g0 --arch taper --device cuda --length 512 --batch 8 --batch-tokens 24576 --seconds 81296 --steps 76568
python -m personal_slm.posttrain --data "$data_dir" --out runs/g0 --stage sft --init runs/g0/base --device cuda --length 512 --batch 12 --seconds 20854 --steps 41841
python -m personal_slm.posttrain --data "$data_dir" --out runs/g0 --stage reason --init runs/g0/sft --device cuda --length 512 --batch 12 --seconds 10871 --steps 20074
python -m personal_slm.posttrain --data "$data_dir" --out runs/g0 --stage rl --init runs/g0/reason --device cuda --length 512 --batch 12 --seconds 24319 --steps 22304
```

각 실행은 현재 가중치와 옵티마이저 상태 및 검증 기록을 남깁니다. `rl-best/`는 해당 실행에서 선정한 값입니다. G0의 선택 지점은 RL 2,467번째이며 마지막 갱신과 다릅니다. [선정 근거 · Selected checkpoint](receipts/released-stage.json) · [RL 종료 · Terminal RL receipt](receipts/rl.json)

## 5. 비교 평가 · Running the benchmarks

동결된 다섯 모델의 집계 결과는 [평가 요약](../evaluation/summary.json)에 있습니다. 새 측정은 아래 명령으로 생성한 문항별 결과를 사용합니다. 비교 대상과 문항은 각각의 원천에서 내려받습니다. Hugging Face에서 G0 접근을 신청하면 즉시 다운로드할 수 있습니다. 같은 계정으로 [설치와 사용](../README.md#설치와-사용)의 명령을 실행합니다.

The [published tables](../evaluation/) contain aggregate results. To reproduce the measurements, run all five models into a new directory, then aggregate those runs. The original hardware was an Apple M5 Pro at FP32. The key `gyeot` identifies G0.

```sh
python -m pip install -r requirements-eval.txt
python -m unittest personal_slm.test_sampling experiments.gyeot_card.test_analysis experiments.gyeot_card.test_bench experiments.gyeot_card.test_workflow
mkdir -p runs/evaluation cache/models
python experiments/gyeot_card/fetch_models.py --cache cache/models --pinned evaluation/model-sources.json --out runs/evaluation/model-sources.json
python experiments/gyeot_card/prepare_data.py --cache cache/eval-data --out runs/evaluation
for phase in bench workflow sensitivity
do
  for model in gyeot pythia kogpt smol smol-i
  do
    python -m "experiments.gyeot_card.$phase" --model "$model" --device mps --cache cache/models --data runs/evaluation --gyeot-path weights || exit 1
  done
done
python -m experiments.gyeot_card.analysis --data runs/evaluation
python -m unittest personal_slm.test_rl_reuse
```

The last test checks that grouped decisions preserve the training gradient and independent sampling. It reads the tokenizer from `weights/` or the directory named in `G0_WEIGHTS`. See the [Korean paper](G0-System-Card-KO.pdf) or [English paper](G0-System-Card-EN.pdf) for the statistical methods, limitations and confidence intervals.
