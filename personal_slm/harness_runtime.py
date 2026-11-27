"""GPU inference for the released decoder with explicit context and generation budgets."""
from dataclasses import replace
import json
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
import torch
from torch.nn import functional as F

from .agent import Policy, next_text_token, token_bytes
from .data import ACT, EOS, REF, escape
from . import MODEL_NAME
from .model import Config, Decoder
from .serve import verify_release

MAX_CONTEXT = 40_000
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "weights" if (ROOT / "weights").is_dir() else ROOT / "artifacts/personal-slm-20261125/final"


def device_for(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise ValueError("GPU를 찾지 못했습니다. CPU 실행은 --device cpu로 선택할 수 있습니다.")
    if name not in ("cpu", "mps", "cuda"):
        raise ValueError("지원 장치는 auto, mps, cuda, cpu입니다.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("이 환경에서 CUDA GPU를 사용할 수 없습니다.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("이 환경에서 Apple Metal GPU를 사용할 수 없습니다.")
    return torch.device(name)


class KVCache:
    """One request owns these buffers. Past positions are never overwritten."""
    def __init__(self, model, capacity):
        if not 1 <= capacity <= model.config.context:
            raise ValueError("KV 캐시 용량이 문맥 범위를 벗어났습니다.")
        self.capacity = capacity
        self.used = 0
        self.owner = model
        weight = model.embed.weight
        self.layers = []
        for block in model.blocks:
            shape = (1, block.kv_heads, capacity, block.head_width)
            self.layers.append((weight.new_empty(shape), weight.new_empty(shape)))


def tiled_attention(q, keys, values, start, tile=4096):
    """Accumulate full causal softmax without materializing the whole score matrix."""
    if q.size(1) != keys.size(1):
        repeat = q.size(1) // keys.size(1)
        keys = keys.repeat_interleave(repeat, dim=1)
        values = values.repeat_interleave(repeat, dim=1)
    rows = torch.arange(start, start+q.size(2), device=q.device)
    previous_max = None
    for offset in range(0, keys.size(2), tile):
        end = min(offset+tile, keys.size(2))
        key = keys[:, :, offset:end].contiguous()
        value = values[:, :, offset:end].contiguous()
        scores = torch.matmul(q, key.transpose(-1,-2)) * (q.size(-1) ** -.5)
        if end > start+1:
            cols = torch.arange(offset,end,device=q.device)
            scores.masked_fill_(cols[None,:] > rows[:,None], -float("inf"))
        local_max = scores.amax(dim=-1,keepdim=True)
        new_max = local_max if previous_max is None else torch.maximum(previous_max,local_max)
        probs = (scores-new_max).exp_()
        local_sum = probs.sum(dim=-1,keepdim=True)
        local_value = torch.matmul(probs,value)
        if previous_max is None:
            denominator, numerator = local_sum, local_value
        else:
            factor = (previous_max-new_max).exp_()
            denominator = denominator * factor + local_sum
            numerator = numerator * factor + local_value
        previous_max = new_max
    return numerator / denominator


@torch.inference_mode()
def prefill(model, ids, cache, chunk_size=256):
    if cache.owner is not model or ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
        raise ValueError("모델과 일치하는 캐시 및 비어 있지 않은 한 시퀀스가 필요합니다.")
    if chunk_size < 1 or cache.used + ids.size(1) > cache.capacity:
        raise ValueError("KV 캐시의 문맥 한도를 초과했습니다.")
    for chunk in ids.split(chunk_size, dim=1):
        start = cache.used
        end = start + chunk.size(1)
        x = model.embed(chunk)
        cos = model.cos[start:end].to(x.dtype)
        sin = model.sin[start:end].to(x.dtype)
        mask = None
        tiled = x.device.type == "mps" and end > 2048
        if not tiled and start and chunk.size(1) > 1:
            queries = torch.arange(start, end, device=x.device)
            keys = torch.arange(end, device=x.device)
            mask = keys[None, :] <= queries[:, None]
        for block, (key_store, value_store) in zip(model.blocks, cache.layers):
            q, k, v = block.project(x, cos, sin)
            key_store[:, :, start:end].copy_(k)
            value_store[:, :, start:end].copy_(v)
            keys, values = key_store[:, :, :end], value_store[:, :, :end]
            if tiled:
                attention = tiled_attention(q,keys,values,start)
            else:
                attention = F.scaled_dot_product_attention(
                    q, keys, values, attn_mask=mask, is_causal=start == 0 and chunk.size(1) > 1,
                    enable_gqa=block.heads != block.kv_heads,
                )
            x = block.finish(x, attention)
        cache.used = end
        if tiled and chunk.size(1) > 1:
            torch.mps.synchronize()
    return F.linear(model.norm(x[:, -1]), model.embed.weight)


class Runtime:
    def __init__(self, weights=DEFAULT_WEIGHTS, device="auto", context=MAX_CONTEXT):
        if not 128 <= context <= MAX_CONTEXT:
            raise ValueError("문맥은 128~40,000토큰 범위입니다.")
        weights = Path(weights)
        verify_release(weights)
        self.device = device_for(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.trained_config = Config(**json.loads((weights / "config.json").read_text()))
        self.context = context
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = Decoder(replace(self.trained_config, context=context))
        self.model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True)
        self.model.to(device=self.device, dtype=dtype).eval()
        self.tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
        self.policy = Policy(self.model, self.tok)
        self.stops = {self.tok.token_to_id(t) for t in (EOS, "<|user|>", "<|assistant|>", "<|system|>", "<|state|>", "<|choose|>", "<|pad|>")}
        self.blocked = [self.tok.token_to_id(t) for t in ACT + REF]
        self.raw = token_bytes(self.tok)
        release = json.loads((weights / "release.json").read_text())
        self.model_name = release.get("model_name", MODEL_NAME)
        self.weight_sha256 = release["sha256"]["model.safetensors"]

    def info(self):
        config = self.model.config
        bytes_per = self.model.embed.weight.element_size()
        kv_size = 2 * config.layers * (config.kv_heads or config.heads) * (config.width // config.heads) * self.context * bytes_per
        return dict(model_name=self.model_name, device=self.device.type, dtype=str(self.model.embed.weight.dtype), context=self.context,
                    original_context=self.trained_config.context, max_kv_bytes=kv_size, weight_sha256=self.weight_sha256,
                    thinking_mode="bounded_draft", native_reasoning_budget=False)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def input(self, turns, question, document, observations, thinking, max_new):
        if type(thinking) is not int or thinking < 0 or type(max_new) is not int or max_new < 1:
            raise ValueError("사고 예산은 0 이상, 답변 예산은 1 이상이어야 합니다.")
        if not question.strip():
            raise ValueError("질문을 입력해 주세요.")
        start = self.encode("<|user|>")
        doc = self.encode("참고 문서\n" + escape(document) + "\n\n") if document else []
        boundary = self.encode(EOS+"<|user|>위 요청에 도구 결과와 자료를 근거로 최종 답만 작성해 주세요."+EOS+"<|assistant|>") if thinking else []
        prompt = self.encode(escape(question)+(("\n답을 쓰기 전에 필요한 근거와 계산을 짧게 정리하세요.") if thinking else "")+EOS+"<|assistant|>")
        fixed = len(start)+len(doc)+len(prompt)+len(boundary)+thinking+max_new
        if fixed > self.context:
            raise ValueError(f"질문·문서·생성 예산이 {fixed:,}토큰으로 문맥 {self.context:,}을 넘습니다.")
        allowance = self.context - fixed
        notes = self.encode("도구 관측 자료\n"+escape(observations)+"\n\n") if observations else []
        omitted_notes = max(0,len(notes)-allowance)
        notes = notes[:allowance]
        allowance -= len(notes)
        recent = []
        for q, a in reversed(turns):
            pair = self.encode("<|user|>"+escape(q)+EOS+"<|assistant|>"+escape(a)+EOS)
            if len(pair) > allowance:
                break
            recent.append(pair)
            allowance -= len(pair)
        history = [i for pair in reversed(recent) for i in pair]
        return history+start+doc+notes+prompt, boundary, dict(omitted_old_turns=len(turns)-len(recent),
                                                                omitted_observation_tokens=omitted_notes, document_tokens=len(doc))

    def _read(self, tokens, cache):
        ids = torch.as_tensor([tokens], device=self.device, dtype=torch.long)
        return prefill(self.model, ids, cache)[0].float()

    def _generate(self, logits, budget, cache, on_text=None):
        pending = b""
        answer = []
        sampled = 0
        stream = DecodeStream() if on_text else None
        for i in range(budget):
            scores = logits.clone()
            scores[self.blocked] = -float("inf")
            if len(answer) >= 3 and not pending:
                blocked = [answer[j+2] for j in range(len(answer)-2) if answer[j:j+2] == answer[-2:]]
                if blocked:
                    scores[blocked] = -float("inf")
            token, pending = next_text_token(scores, self.raw, pending, self.stops, budget-i-1)
            sampled += 1
            if token in self.stops:
                break
            answer.append(token)
            if stream is not None:
                delta = stream.step(self.tok, token)
                if delta:
                    on_text(delta)
            logits = self._read([token], cache)
        return answer, sampled

    @torch.inference_mode()
    def answer(self, turns, question, document="", observations="", thinking=0, max_new=128, *, on_text=None):
        tokens, bridge, meta = self.input(turns,question,document,observations,thinking,max_new)
        capacity = len(tokens)+len(bridge)+thinking+max_new
        cache = KVCache(self.model, capacity)
        logits = self._read(tokens, cache)
        used = 0
        if thinking:
            _, used = self._generate(logits, thinking, cache)
            logits = self._read(bridge, cache)
        answer, drawn = self._generate(logits, max_new, cache, on_text)
        usage = dict(input_tokens=len(tokens), thinking_budget=thinking, thinking_tokens=used,
                     max_new_tokens=max_new, output_tokens=len(answer), output_samples=drawn,
                     context=self.context, cache_tokens=cache.used, device=self.device.type, **meta)
        return self.tok.decode(answer).strip(), usage

