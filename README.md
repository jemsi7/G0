<div align="center">

<h1>G0</h1>

<p><b>6,653만 파라미터의 한국어·영어 소형 언어 모델(SLM)과 개인 비서용 로컬 도구 실행기</b></p>

<p>한국어 · <a href="README.en.md">English</a></p>

<p><a href="https://huggingface.co/jemsi7/G0">Hugging Face 모델</a> · <a href="#glance">실행 예</a> · <a href="#training">구축 방법</a> · <a href="docs/REPRODUCE.md">실험 재현</a> · <a href="docs/G0-System-Card-KO.pdf">시스템 카드</a></p>

</div>

> **Hugging Face에 로그인하고 G0 모델 페이지에서 처음 한 번 접근을 신청하면 가중치와 토크나이저를 바로 받을 수 있습니다.** 운영자 승인은 필요 없습니다. [모델 접근 신청](https://huggingface.co/jemsi7/G0) · [가중치 파일(133 MB)](https://huggingface.co/jemsi7/G0/resolve/6c2159e60914d845f752316cbfc0ff9a88cd4bd0/model.safetensors?download=true) · [전체 체크포인트 파일](https://huggingface.co/jemsi7/G0/tree/47d362cb98644d9e882dd817aebe5c4432e976f8) · [국문 시스템 카드](docs/G0-System-Card-KO.pdf)

G0는 10층 디코더 전용 Transformer로 다음 토큰을 예측합니다. 도구 선택기에서도 같은 가중치로 함수와 인자 후보를 평가합니다. NVIDIA T4 한 대에서 무작위 초기화, 사전학습, 대화·풀이 지도학습, 검증 가능한 보상 학습까지 수행했습니다. 두 가지 결과를 함께 봐야 합니다. 기존 도구 환경에서 목표만 주었을 때는 49/60을 완료했고, 새 정산 장부에서는 0/40을 완료했습니다. 아래 예제와 학습 기록은 이 차이가 어디서 생겼는지 살펴보는 출발점입니다.

<a id="glance"></a>

## 한눈에 보기

![G0가 곱셈 결과 216을 다음 계산의 인자로 넘기고 최종값 219를 표시한 실행 화면](docs/figures/agent.png)

사용자가 “18 × 12를 계산하고 그 값에 3을 더해 줘”라고 요청했습니다. 첫 계산이 반환한 216이 두 번째 호출의 인자로 전달되어 219가 표시됩니다. 화면에서 실제 호출 인자와 반환값을 열어볼 수 있습니다. 측정에서는 이런 실행기의 결과, 모델이 후보를 고르는 능력, 모델이 JSON 전체를 직접 쓰는 능력을 각각 채점했습니다.

| 같은 모델로 한 일 | 결과 | 결과가 의미하는 것 |
|---|---:|---|
| 공개 6과목, 1,263문항 | 매크로 평균 29.1% | 한국어 2과목과 영어 4과목을 같은 비중으로 평균. 무작위 기대값 28.3%. |
| 후보 4개 중 호출 선택 / 후보 없이 정확한 JSON 생성 | 17/64 · 0/64 | 같은 한·영 요청을 두 가지 입력 형식으로 평가 |
| 네이티브 스키마와 인자 후보 제공 | 공개 41/60 · 한국어 37/60 | 전용 선택기에서 함수명과 모든 인자가 일치한 건수 |
| 입력 128·출력 32토큰 | 첫 토큰 5.84ms · 후속 418.1 tok/s | Apple M5 Pro, MPS FP32, 배치 1, 20회 중앙값 |

한국어 텍스트 예측 비용은 2.307 bits/byte로 Pythia-70M과 SmolLM2-Instruct보다 낮았습니다. KoGPT2는 1.168, SmolLM2 기본형은 2.246이었습니다. 보정된 공개 정확도 비교에서 G0의 우위가 확인된 과목은 없었습니다. [모델별 측정치](evaluation/summary.json) · [짝 비교](evaluation/paired.csv)

<a id="training"></a>

## 모델을 어떻게 만들었나

### 1. 같은 연산 조건에서 디코더를 골랐다

세 후보 모두 같은 T4·FP16·초기 시드로 128회, 목표 1,048,576토큰씩 학습했습니다. 8회 예열 이후 처리량을 측정하고, 한국어와 영어 각 12,288 검증 토큰으로 평균 음의 로그우도(NLL)를 구했습니다. 동일 토큰과 동일 시간 조건에서 각각 최저 평균 손실의 0.05 nat 이내에 든 후보 중 가장 빠른 모델을 골랐습니다.

| 구조 후보 | 파라미터 | 학습 tok/s | 평균 NLL |
|---|---:|---:|---:|
| 균일 FFN + MHA | 66.53M | 20,697 | 7.321 |
| 층별 FFN + MHA · 채택 | 66.53M | 22,246 | 7.246 |
| 층별 FFN + GQA, KV 헤드 5개 | 62.44M | 22,917 | 7.299 |

채택한 모델은 동일 파라미터의 균일형보다 이 파일럿에서 7.5% 빨랐습니다. GQA는 가장 빨랐지만 동일 토큰 손실 기준을 넘었습니다. 최종 디코더는 10층·폭 640·헤드 10개·헤드 차원 64, RoPE θ=10,000, pre-RMSNorm, bias-free SwiGLU입니다. FFN 폭은 입력에 가까운 층부터 `2688, 2624, 2496, 2240, 1920, 1664, 1344, 1088, 960, 896`입니다. 임베딩과 출력층은 가중치를 공유합니다. 이 파일럿으로 최종 지능의 구조별 차이까지 추정할 수는 없습니다. [디코더](personal_slm/model.py) · [후보 선택 코드](personal_slm/compare.py) · [Bayat 등의 층별 폭 연구](https://arxiv.org/abs/2606.23670) · [Mudarisov 등의 비교 실험](https://arxiv.org/abs/2608.02064)

![층별 FFN 폭과 세 구조 후보의 실측 효율](docs/figures/architecture-ko.svg)

### 2. 토크나이저와 학습 데이터를 고정했다

한국어 FineWeb2와 영어 FineWeb-Edu에서 고정한 시드로 **24,576개 바이트 BPE**를 학습했습니다. 양 언어의 학습 문서 조각을 번갈아 넣고 전체 바이트 알파벳, 역할 토큰, 도구 행동 및 값 참조 토큰을 보존했습니다. 문서 경계를 붙여 언어별 토큰 파일을 만들었습니다. 문서 해시로 나눈 검증 자료는 BPE 학습에서 제외했습니다. [시드 원본과 SHA-256](docs/receipts/seed-sources.json) · [토크나이저·분할 코드](personal_slm/data.py)

| 단계 | 한국어 | 영어·공통 |
|---|---|---|
| 사전학습 | FineWeb2 한국어, 교육 품질 선별 한국어 | FineWeb-Edu, Cosmopedia v2 |
| 대화 지도 | KoMagpie 165,000개, 별도 KoAlpaca QA 20,975개 준비 | smol-smoltalk 110,000개 준비, 합성 비서 요청 |
| 풀이·근거 지도 | 합성 산술·절차, KLUE MRC train 17,532개 가공 | GSM8K train 7,473개 풀이, 합성 문제 |
| 도구 지도·RL | 합성 함수 스키마, 메모·할 일 상태 세계 | smoltalk의 APIGen 하위 자료 3,077개, 한·영 상태 과제 |

사전학습 종료 시점에 읽을 수 있던 자료는 한국어 2,275,706,544토큰, 영어 1,593,314,469토큰이었습니다. 언어 선택 확률은 66%와 34%였습니다. 이 확률이나 준비된 예시 수로 실제 언어별 소비량을 역산하지 않았습니다. [10개 원천·개정본·이용 조건](docs/data-sources.json)

### 3. 1,881,735,168개 다음 토큰을 예측했다

길이 512, 업데이트당 목표 24,576토큰으로 76,568회 갱신했습니다. T4의 FP16 연산에 gradient scaling을 사용했습니다. Fused AdamW의 β는 (0.9, 0.95), 행렬 가중치 감쇠는 0.08, gradient norm 상한은 1입니다. 최대 학습률은 0.0011이며 32회 워밍업 후 단계 경과시간에 따라 코사인으로 감쇠했습니다. 최저 비율은 최대 학습률의 0.12입니다.

고정 혼합 검증 NLL은 10.256에서 4.212 nat/토큰으로 내려갔습니다. 13,268번째 갱신 이후 추적한 1,555,660,800개 목표 위치 중 같은 샤드 안에서 서로 다른 위치는 1,513,832,960개였습니다. 문서 단위 중복이나 평가자료 노출은 별도의 문제입니다. [학습 루프와 샘플러](personal_slm/train.py) · [종료 기록](docs/receipts/base.json) · [언어별 검증 관측](docs/receipts/base-language-checks.json)

### 4. 대화와 중간 풀이를 지도했다

대화 SFT는 사용자·시스템 프롬프트를 손실에서 마스킹하고 어시스턴트 답변과 종료 기호를 예측합니다. 동시에 상태에서 다음 행동과 값 참조를 모방하고, 함수 스키마에 맞는 이름과 인자를 고르게 했습니다. 풀이 단계는 GSM8K 훈련 풀이와 한·영 합성 예제를 사용했습니다. 이후 KLUE의 답변·근거 문장·답 없음 사례를 추가했습니다. 고정된 평가 질문의 토크나이저 지문을 훈련 은행에서 대조했습니다.

최종 커리큘럼에서 텍스트·행동·스키마 손실 계수는 SFT에서 (0.50, 0.32, 0.18), 풀이에서 (0.50, 0.38, 0.12), RL에서 (0.29, 0.23, 0.13)입니다. 단계별 최대 학습률은 2.8×10⁻⁴, 1.4×10⁻⁴, 3.5×10⁻⁵, 배치 12, 길이 512였습니다. 커리큘럼은 실행 도중 확장되었고 이 계수는 예시별 실제 소비 비중과 다른 값입니다. [응답 마스킹·풀이](personal_slm/lessons.py) · [단계별 손실](personal_slm/posttrain.py) · [함수 및 인자 선택](personal_slm/schema_call.py)

| 단계 | 업데이트 | 응답 목표 토큰 | 누적 RL 롤아웃 | 6회 이상 개발 성공 |
|---|---:|---:|---:|---:|
| 대화 SFT | 41,841 | 105,953,050 | 0 | 6/48 |
| 풀이 지도 | 20,074 | 19,674,343 | 0 | 44/48 |
| 선택한 RL | 2,467 | 3,008,271 | 19,736 | 45/48 |
| RL 종료 | 22,304 | 26,999,838 | 178,432 | 11/48 |

### 5. 도구 실행의 최종 상태로 RLVR을 구성했다

모의 환경은 초기 장부, 지시, 가능한 값 참조와 목표 상태를 제공합니다. 같은 문제에서 독립 궤적 4개를 뽑고 한 업데이트에 문제 2개를 사용합니다. 궤적당 최대 정책 결정은 20회입니다. 도구는 상태를 실제로 바꾸고 검증기는 성공 여부·진행률·잘못된 쓰기를 채점합니다.

```text
R = success + 0.6 × progress
    − 0.12 × extra_steps − 0.15 × invalid_calls − 0.12 × unfinished
    − 0.35 × min(4, unrequested_changes) − 0.25 × min(2, overwrites)
```

각 궤적의 보상에서 같은 그룹의 나머지 세 궤적 보상 평균을 빼고 궤적 길이로 나눠 행동별 가중치를 얻습니다. 엔트로피 계수는 0.001이며 지도 예제도 함께 학습합니다. 선택 시점까지 19,736개 롤아웃에서 156,757번 정책 결정을 했고, 그룹 안에서 보상 차이가 난 업데이트는 182회였습니다. [모의 세계와 판정](personal_slm/world.py) · [롤아웃·정책 경사](personal_slm/rollout.py)

### 6. 종료 시점과 배포 시점을 구분했다

개발 목적함수는 장기·목표형 완료에 큰 가중치를 주고, 스키마 일치·응답 손실·요청 밖 변경을 함께 반영했습니다.

```text
tools = (single + medium + 2 × long + 2 × extended + 3 × goal) / 9
selection = 0.88 × tools + 0.12 × schema_exact
            − 0.01 × min(12, response_nll) − 0.03 × unrequested_change_rate
```

2,467번째 RL 갱신에서 점수 0.83264를 기록한 가중치를 선택했습니다. 개발에서 45/48이었던 명시형 장기는 독립 평가에서 23/120이었습니다. 다른 분포의 새 장부에서는 요청 밖 변경 40/40, 성공 0/40이었습니다. 개발 점수에는 체크포인트 선택 효과가 있습니다. [선택 시점](docs/receipts/released-stage.json) · [종료 시점](docs/receipts/rl.json) · [독립 평가](evaluation/summary.json)

![대화·풀이·RL에서 명시형 및 목표형 과제의 개발 성능 추이](docs/figures/posttrain-ko.svg)

## 설치와 사용

CLI로 받을 때는 먼저 브라우저에서 접근을 신청한 뒤, 같은 Hugging Face 계정으로 CLI에 로그인합니다.

```sh
git clone https://github.com/jemsi7/G0.git
cd G0
python -m pip install -r requirements.txt
hf auth login
hf download jemsi7/G0 config.json tokenizer.json model.safetensors stage.json release.json --revision 6c2159e60914d845f752316cbfc0ff9a88cd4bd0 --local-dir weights
python -m personal_slm.harness info --weights weights
python -m personal_slm.harness tool calc '{"expression":"18 * 12 + 3"}' --weights weights
```

`python -m personal_slm.harness chat`으로 대화하고 `python -m personal_slm.harness gui --open`으로 로컬 화면을 엽니다. `--device cpu`를 지정하면 GPU 없이 시험할 수 있습니다. 기본 설정은 40,000토큰이며 입력·초안·출력에 함께 적용됩니다. 학습 블록은 512, 원래 모델 설정은 1,024입니다. 긴 문맥의 4지선다 회수는 256토큰 8/8, 40,000토큰 2/8이었습니다. `--thinking-budget 64`는 추가 초안 토큰의 상한입니다. [CLI 명령과 사용법](docs/HARNESS.ko.md)

## 검증과 재현

**훈련 컴퓨팅 비용은 약 US$4.95였습니다.** 사전학습부터 RL 종료까지 네 단계의 NVIDIA T4 학습 시간은 38.15시간이고, G0 세션의 선불 잔액 사용량은 약 49.59 CU입니다. 2026년 11월 27일 미국 Colab Pay As You Go 가격인 100 CU당 US$9.99를 적용했습니다(49.59 × US$9.99 ÷ 100). 선불 잔액의 실제 구매가는 훈련 기록에 없습니다. [단계별 시간과 환산 근거](docs/training-record.json) · [Google Colab 요금표](https://colab.research.google.com/signup?hl=en&gl=US)

다음 명령은 네트워크나 모델 가중치 없이 합성 문서로 토크나이저 학습, 패킹, CPU 최적화 두 번과 체크포인트 내보내기를 확인합니다. 자료가 도착한 순서, 재시작, 경과시간 기반 학습률에 따라 새 실행의 가중치는 달라질 수 있습니다.

```sh
python -m examples.smoke_pretrain
```

| 확인할 항목 | 자료 |
|---|---|
| 시드·샤드 준비, 단계별 훈련 명령, 비교 평가 실행과 집계 | [실험 재현 안내](docs/REPRODUCE.md) |
| 사전학습·후학습 하이퍼파라미터, 원천 목록, 분야별 결과와 비용 | [훈련 기록](docs/training-record.json) · [데이터 출처](docs/data-sources.json) |
| 정답률·PPL·지연 분포·짝 통계 | [정답률](evaluation/accuracy.csv) · [언어 모델링](evaluation/lm.csv) · [속도](evaluation/latency.csv) · [짝 비교](evaluation/paired.csv) |
| 평가 설계와 모든 그림 | [한국어 시스템 카드](docs/G0-System-Card-KO.pdf) · [English system card](docs/G0-System-Card-EN.pdf) |

## 라이선스와 가중치 접근

프로젝트가 작성한 실행·학습·평가 코드는 [Apache-2.0](LICENSE)으로 공개합니다. 가중치와 제3자 자료에는 각자의 이용 조건이 적용됩니다. [서체 고지](docs/notices)

**체크포인트 공유 검토 (2026-11-28).** G0의 한국어 대화 지도학습용으로 KoMagpie-raw 파일 3개에서 예시 165,000개를 준비했습니다. 데이터 제작자에 따르면 질문은 EXAONE 3.0-7.8B-Instruct가, 답변은 Qwen2-72B-Instruct가 생성했습니다. [학습 파일 기록](docs/receipts/source-coverage.json) · [사용한 버전의 KoMagpie 카드](https://huggingface.co/datasets/channelcorp/KoMagpie-raw/blob/62198fb91661d81719d8524dec2c64911757f67b/README.md)

EXAONE 3.0 약관 제4.2조는 연구 목적으로 출력물을 배포할 수 있도록 합니다. 같은 약관 제3.1조는 그 출력으로 다른 모델을 개발하거나 개선하는 용도를 제한합니다. Qwen2-72B 약관 제5조 (b)도 출력으로 Qwen과 그 파생 모델 이외의 대형 언어 모델을 개선하는 용도를 제한합니다. 프로젝트는 이 자료로 학습한 G0 가중치의 상업적 이용과 추가 재배포에 관한 별도 허가를 확인하지 못했습니다. [EXAONE 3.0 약관](https://github.com/LG-AI-EXAONE/EXAONE-3.0/blob/144dba848dd3f044065fa57c5d7b3fc1c25abe9f/LICENSE#L52-L91) · [Qwen2-72B 약관](https://huggingface.co/Qwen/Qwen2-72B-Instruct/blob/c867f763ef53f2ea9d9b31ee8501273dedd391eb/LICENSE)

권리자가 공개 중단을 요청하면 Hugging Face에서 체크포인트 다운로드를 중단합니다. [공개 중단 요청](https://github.com/jemsi7/G0/issues)

KoAlpaca 제작자는 상업 이용에 관한 문의에 자체 제작 데이터는 사용할 수 있다고 답했습니다. KLUE는 CC BY-SA 4.0을 명시하며, 한국어 교육 자료를 선별한 데이터셋의 해당 버전에는 별도 라이선스 표기가 없습니다. 이 저장소에서 집계 결과와 평가 코드를 확인할 수 있습니다. [KoAlpaca 제작자 답변](https://github.com/Beomi/KoAlpaca/issues/97#issuecomment-1690862501) · [데이터별 출처와 이용 조건](docs/data-sources.json)
