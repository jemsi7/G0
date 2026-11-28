<div align="center">

<h1>G0</h1>

<p><b>A 66.53M-parameter Korean–English small language model (SLM) with a local tool runtime for personal assistants</b></p>

<p><a href="README.md">한국어</a> · English</p>

<p><a href="https://huggingface.co/jemsi7/G0">Hugging Face model</a> · <a href="#glance">Example</a> · <a href="#training">Training method</a> · <a href="docs/REPRODUCE.md">Reproduce the experiments</a> · <a href="docs/G0-System-Card-EN.pdf">System card</a></p>

</div>

> **Sign in to Hugging Face and request access once on the G0 model page to download the weights and tokenizer immediately.** Access is granted automatically. [Get model access](https://huggingface.co/jemsi7/G0) · [Download weights (133 MB)](https://huggingface.co/jemsi7/G0/resolve/6c2159e60914d845f752316cbfc0ff9a88cd4bd0/model.safetensors?download=true) · [All checkpoint files](https://huggingface.co/jemsi7/G0/tree/47d362cb98644d9e882dd817aebe5c4432e976f8) · [English system card](docs/G0-System-Card-EN.pdf)

G0 uses a 10-layer decoder-only Transformer to predict the next token. Its tool-selection policy uses the same weights to score candidate functions and arguments. Its training run on an NVIDIA T4 started with random weights and progressed through pretraining, dialogue and reasoning supervision, and reinforcement learning with verifiable rewards. G0 completed 49/60 goal-only tasks in its native tool environment and 0/40 settlements in a new ledger environment. The examples and training records below describe the systems used for each measurement.

<a id="glance"></a>

## An example you can inspect

![G0 passes the first calculator result, 216, into its next call and displays 219](docs/figures/agent.png)

The Korean request asks G0 to multiply 18 by 12, then add 3. The first calculator invocation returned 216. The second received that value and returned 219. The interface exposes both calls, their arguments and their observed results. The evaluation scores tool execution, candidate selection and unconstrained text generation separately.

| Task | Result | Measurement |
|---|---:|---|
| Six public subjects, 1,263 questions | 29.1% macro accuracy | Equal weight for two Korean and four English subjects. Chance expectation is 28.3%. |
| Pick one of four calls / write an exact JSON call | 17/64 · 0/64 | The same bilingual requests in two response formats |
| Native selector with schemas and candidate arguments | 41/60 public · 37/60 Korean | Correct function name and every argument |
| 128 input and 32 output tokens | 5.84 ms to first token · 418.1 cached tok/s | Apple M5 Pro, MPS FP32, batch one, medians over 20 runs |

G0’s Korean prediction cost of 2.307 bits/byte was lower than Pythia-70M and SmolLM2-Instruct. KoGPT2 scored 1.168 and base SmolLM2 scored 2.246. None of the corrected public accuracy comparisons established an advantage for G0. [Per-model measurements](evaluation/summary.json) · [Paired comparisons](evaluation/paired.csv)

<a id="training"></a>

## How G0 was built

### 1. Select a decoder under matched conditions

Each candidate trained for 128 updates on the same T4 with FP16, the same initialization seed and 1,048,576 target tokens. We measured steady throughput after eight warmup updates and mean negative log-likelihood (NLL) on 12,288 held-out tokens per language. A candidate had to be within 0.05 nat of the best mean loss under both token and time matching. We selected the fastest qualifying candidate.

| Pilot design | Parameters | Training tok/s | Mean NLL |
|---|---:|---:|---:|
| Uniform FFN with multi-head attention | 66.53M | 20,697 | 7.321 |
| Tapered FFN with multi-head attention, selected | 66.53M | 22,246 | 7.246 |
| Tapered FFN with grouped-query attention, five KV heads | 62.44M | 22,917 | 7.299 |

The selected design trained 7.5% faster than the equal-parameter uniform baseline in this pilot. GQA had the highest throughput and missed the matched-token loss threshold. G0 uses ten decoder layers, width 640, ten attention heads of dimension 64, RoPE θ = 10,000, pre-RMSNorm and bias-free SwiGLU. FFN widths from first to last layer are `2688, 2624, 2496, 2240, 1920, 1664, 1344, 1088, 960, 896`. Input and output embeddings share weights. A full-budget control would be needed to attribute final benchmark quality to this choice. [Decoder](personal_slm/model.py) · [Selection code](personal_slm/compare.py) · [Bayat et al.](https://arxiv.org/abs/2606.23670) · [Mudarisov et al.](https://arxiv.org/abs/2608.02064)

![Feed-forward widths by layer and the matched T4 pilot](docs/figures/architecture-en.svg)

### 2. Build the tokenizer and training banks

We trained a **24,576-entry byte-level BPE** on pinned Korean FineWeb2 and English FineWeb-Edu seeds. The trainer alternated training excerpts by language and retained the complete byte alphabet plus role, tool-action and value-reference tokens. The packer inserted a document boundary before writing per-language token files. Document hashes assigned validation examples, which the tokenizer trainer excluded. [Seed sources and digests](docs/receipts/seed-sources.json) · [Tokenizer and splits](personal_slm/data.py)

| Stage | Korean | English and shared |
|---|---|---|
| Pretraining | Korean FineWeb2 and education-filtered Korean text | FineWeb-Edu and Cosmopedia v2 |
| Dialogue | 165,000 prepared KoMagpie examples and a separate 20,975-example KoAlpaca QA bank | 110,000 prepared smol-smoltalk examples and synthetic requests |
| Reasoning and evidence | Synthetic arithmetic and procedures, 17,532 processed KLUE MRC training examples | 7,473 GSM8K training solutions and synthetic problems |
| Tool supervision and RL | Synthetic schemas, notes and task-state environments | 3,077 APIGen examples from smoltalk and bilingual stateful tasks |

At the end of pretraining the available banks held 2,275,706,544 Korean and 1,593,314,469 English tokens. The sampler chose Korean with probability 0.66 and English with 0.34. Full-run consumption by language was not logged. Prepared bank sizes and sampling probabilities measure different quantities. [Ten source revisions and terms](docs/data-sources.json)

### 3. Predict 1,881,735,168 next-token targets

G0 trained for 76,568 updates with 512-token blocks and 24,576 targets per update. The T4 used FP16 with gradient scaling. Fused AdamW used β = (0.9, 0.95), matrix weight decay 0.08 and a gradient-norm limit of 1. The learning rate peaked at 0.0011 after 32 warmup updates and followed a cosine schedule driven by elapsed stage time, with a floor of 0.12 of peak.

Fixed mixed-validation NLL fell from 10.256 to 4.212 nats/token. Beginning at update 13,268, the sampler tracked 1,555,660,800 draws covering 1,513,832,960 distinct within-shard target positions. This coverage measure cannot identify document duplication across shards or overlap with evaluation data. [Training loop and sampler](personal_slm/train.py) · [End-of-stage record](docs/receipts/base.json) · [Bilingual validation observations](docs/receipts/base-language-checks.json)

### 4. Supervise dialogue, worked solutions and tool actions

Dialogue SFT masked system and user text and predicted assistant responses and their end tokens. Two additional objectives taught the policy to imitate actions and argument references from state, and to select valid names and arguments from a function schema. The reasoning stage used GSM8K training solutions and synthetic bilingual examples. Later updates included KLUE answers, evidence sentences and unanswerable questions. Tokenized question fingerprints were checked against the held-out list.

In the final curriculum, coefficients on text, native actions and schema loss were (0.50, 0.32, 0.18) for dialogue, (0.50, 0.38, 0.12) for reasoning and (0.29, 0.23, 0.13) for RL. Peak learning rates were 2.8×10⁻⁴, 1.4×10⁻⁴ and 3.5×10⁻⁵ respectively, with batch size 12 and length 512. The curriculum expanded during the run, so the final loss weights alone cannot recover the mix of examples the model saw. [Masking and worked examples](personal_slm/lessons.py) · [Stage losses](personal_slm/posttrain.py) · [Schema selection](personal_slm/schema_call.py)

| Stage | Updates | Response target tokens | Cumulative RL rollouts | Dev success, 6+ calls |
|---|---:|---:|---:|---:|
| Dialogue SFT | 41,841 | 105,953,050 | 0 | 6/48 |
| Reasoning SFT | 20,074 | 19,674,343 | 0 | 44/48 |
| Selected RL | 2,467 | 3,008,271 | 19,736 | 45/48 |
| End of RL | 22,304 | 26,999,838 | 178,432 | 11/48 |

### 5. Reinforce verified state changes

The native simulator provides an initial state, a request, possible value references and a goal state. Each update sampled two problems and four independent trajectories per problem, allowing up to 20 decisions per trajectory. A verifier scored the resulting state, partial progress and side effects after the tools ran.

```text
R = success + 0.6 × progress
    − 0.12 × extra_steps − 0.15 × invalid_calls − 0.12 × unfinished
    − 0.35 × min(4, unrequested_changes) − 0.25 × min(2, overwrites)
```

For each trajectory we subtracted the other three rewards’ mean from its reward and divided by trajectory length to weight each action. The objective used an entropy coefficient of 0.001 and supervised replay. At release selection, 19,736 rollouts had produced 156,757 decisions. Within-group rewards varied on 182 updates. [Simulator and verifier](personal_slm/world.py) · [Rollouts and policy gradient](personal_slm/rollout.py)

### 6. Select the checkpoint against a development objective

Development selection weighted long and goal-only completion more heavily. It also rewarded exact schema calls and penalized response loss and unrequested changes.

```text
tools = (single + medium + 2 × long + 2 × extended + 3 × goal) / 9
selection = 0.88 × tools + 0.12 × schema_exact
            − 0.01 × min(12, response_nll) − 0.03 × unrequested_change_rate
```

We selected update 2,467 with a score of 0.83264. The selected model completed 45/48 longer explicit development tasks and 23/120 on independent held-out explicit tasks. In the new ledger environment it caused unrequested changes on 40/40 episodes and completed 0/40. Development performance includes the effect of selecting a checkpoint on those tasks. [Selected checkpoint](docs/receipts/released-stage.json) · [Final checkpoint record](docs/receipts/rl.json) · [Independent comparison](evaluation/summary.json)

![Observed development trajectories during dialogue SFT, reasoning supervision and reinforcement learning](docs/figures/posttrain-en.svg)

## Install and run

For CLI downloads, complete the one-time access request in your browser, then sign in to the CLI with the same Hugging Face account.

```sh
git clone https://github.com/jemsi7/G0.git
cd G0
python -m pip install -r requirements.txt
hf auth login
hf download jemsi7/G0 config.json tokenizer.json model.safetensors stage.json release.json --revision 6c2159e60914d845f752316cbfc0ff9a88cd4bd0 --local-dir weights
python -m personal_slm.harness info --weights weights
python -m personal_slm.harness tool calc '{"expression":"18 * 12 + 3"}' --weights weights
```

Run `python -m personal_slm.harness chat` for a terminal conversation or `python -m personal_slm.harness gui --open` for the local browser interface. Add `--device cpu` on a machine without a GPU. The default 40,000-token limit covers input, drafts and output. Training used 512-token blocks and the stored configuration is 1,024. Four-choice retrieval was 8/8 at 256 tokens and 2/8 at 40,000. For a 64-token cap on extra drafts, use `--thinking-budget 64`. [Harness commands and settings, in Korean](docs/HARNESS.ko.md)

## Verification and reproduction

**Estimated training compute cost was US$4.95.** The four stages from pretraining through the end of RL logged 38.15 hours on an NVIDIA T4. The G0 session used an estimated 49.59 prepaid Colab compute units (CU). The U.S. Pay As You Go pack cost US$9.99 per 100 CU on 27 November 2026, giving 49.59 × US$9.99 ÷ 100. The training record does not include the purchase price of the prepaid balance. [Stage hours and cost calculation](docs/training-record.json) · [Google Colab pricing](https://colab.research.google.com/signup?hl=en&gl=US)

The following example uses synthetic text to exercise tokenization, packing, two CPU optimizer updates and checkpoint export. It runs offline with the installed dependencies. New runs can differ due to the arrival of streaming shards, restarts and the elapsed-time schedule.

```sh
python -m examples.smoke_pretrain
```

| What to inspect | Files |
|---|---|
| Seed and shard preparation, training commands, fresh benchmark runs and aggregation | [Reproduction guide](docs/REPRODUCE.md) |
| Hyperparameters, training sources, held-out results and resource accounting | [Training record](docs/training-record.json) · [Data provenance](docs/data-sources.json) |
| Accuracy, perplexity, latency distributions and paired tests | [Accuracy](evaluation/accuracy.csv) · [Language modeling](evaluation/lm.csv) · [Latency](evaluation/latency.csv) · [Paired tests](evaluation/paired.csv) |
| Full evaluation design and figures | [English system card](docs/G0-System-Card-EN.pdf) · [Korean system card](docs/G0-System-Card-KO.pdf) |

## License and checkpoint access

The project’s inference, training and evaluation code is licensed under [Apache-2.0](LICENSE). The weights and third-party materials have separate terms. [Typeface notices](docs/notices)

**Checkpoint sharing review (2026-11-28).** We prepared 165,000 examples from three KoMagpie-raw shards for Korean dialogue supervision. The dataset publisher identifies EXAONE 3.0-7.8B-Instruct as the model that generated the questions and Qwen2-72B-Instruct as the model that answered them. [Training shard record](docs/receipts/source-coverage.json) · [KoMagpie card at the revision used](https://huggingface.co/datasets/channelcorp/KoMagpie-raw/blob/62198fb91661d81719d8524dec2c64911757f67b/README.md)

Section 4.2 of the EXAONE 3.0 license permits sharing outputs for research. Section 3.1 restricts using those outputs to develop or improve other models. Section 5(b) of the Qwen2-72B license also restricts using its outputs to improve other large language models outside the Qwen family. The project found no separate permission for commercial use or further redistribution of the G0 weights trained on these data. [EXAONE 3.0 license](https://github.com/LG-AI-EXAONE/EXAONE-3.0/blob/144dba848dd3f044065fa57c5d7b3fc1c25abe9f/LICENSE#L52-L91) · [Qwen2-72B license](https://huggingface.co/Qwen/Qwen2-72B-Instruct/blob/c867f763ef53f2ea9d9b31ee8501273dedd391eb/LICENSE)

If a rights holder requests removal, the maintainer will disable checkpoint downloads on Hugging Face. [Request removal](https://github.com/jemsi7/G0/issues)

In response to a question about commercial use, the KoAlpaca maintainer said the data they created may be used. KLUE specifies CC BY-SA 4.0. The pinned card for the Korean education-filtered corpus gives no separate license. This repository includes aggregate results and evaluation code. [KoAlpaca maintainer’s response](https://github.com/Beomi/KoAlpaca/issues/97#issuecomment-1690862501) · [Training data sources and terms](docs/data-sources.json)
