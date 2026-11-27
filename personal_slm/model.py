"""A compact causal decoder, shared by the trainer and the desktop assistant."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 24576
    width: int = 640
    layers: int = 10
    heads: int = 10
    hidden: int = 1792
    context: int = 1024
    seed: int = 251127
    kv_heads: int | None = None
    ffn_widths: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "ffn_widths", tuple(self.ffn_widths))
        kv = self.heads if self.kv_heads is None else self.kv_heads
        if kv < 1 or self.heads % kv:
            raise ValueError("query heads must be divisible by key/value heads")
        if self.ffn_widths and (len(self.ffn_widths) != self.layers or min(self.ffn_widths) <= 0):
            raise ValueError("one positive feed-forward size per layer is required")


TAPER = (2688, 2624, 2496, 2240, 1920, 1664, 1344, 1088, 960, 896)


def architecture(name):
    if name == "baseline":
        return Config()
    if name == "taper":
        return Config(ffn_widths=TAPER)
    if name == "taper_gqa":
        return Config(ffn_widths=TAPER, kv_heads=5)
    raise ValueError("unknown decoder configuration")


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.heads = c.heads
        self.kv_heads = c.kv_heads or c.heads
        self.head_width = c.width // self.heads
        hidden = c.ffn_widths[layer] if c.ffn_widths else c.hidden
        self.attn_norm = nn.RMSNorm(c.width, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(c.width, eps=1e-5)
        self.qkv = nn.Linear(c.width, c.width + 2 * self.kv_heads * self.head_width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)
        self.gate_up = nn.Linear(c.width, hidden * 2, bias=False)
        self.down = nn.Linear(hidden, c.width, bias=False)

    def project(self, x, cos, sin):
        b, t, d = x.shape
        packed = self.qkv(self.attn_norm(x))
        kv_width = self.kv_heads * self.head_width
        q, k, v = packed.split((d, kv_width, kv_width), dim=-1)
        q, k, v = (s.reshape(b, t, -1, self.head_width).transpose(1, 2) for s in (q, k, v))
        def rotate(h):
            a, b_ = h.chunk(2, dim=-1)
            return torch.cat((a * cos - b_ * sin, b_ * cos + a * sin), dim=-1)
        return rotate(q), rotate(k), v

    def finish(self, x, attention):
        x = x + self.proj(attention.transpose(1, 2).reshape_as(x))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)

    def forward(self, x, cos, sin, past=None, use_cache=False):
        q, k, v = self.project(x, cos, sin)
        if past is not None:
            if q.size(2) != 1:
                raise ValueError("incremental decoding accepts one new token")
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=past is None, enable_gqa=self.kv_heads != self.heads)
        output = self.finish(x, o)
        return (output, (k, v)) if use_cache else output


class Decoder(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        if config.width % config.heads or config.width // config.heads % 2:
            raise ValueError("head dimension must be even")
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.blocks = nn.ModuleList(Block(config, i) for i in range(config.layers))
        self.norm = nn.RMSNorm(config.width, eps=1e-5)
        dim = config.width // config.heads
        frequency = 10000 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angle = torch.outer(torch.arange(config.context, dtype=torch.float32), frequency)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=.02)
        for block in self.blocks:
            for layer in (block.proj, block.down):
                nn.init.normal_(layer.weight, std=.02 / math.sqrt(2 * config.layers))

    def features(self, ids):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.config.context:
            raise ValueError("invalid input length")
        x = self.embed(ids)
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        cos, sin = self.cos[:ids.size(1)].to(dtype), self.sin[:ids.size(1)].to(dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)

    def forward(self, ids, *, last_only=False):
        x = self.features(ids)
        return F.linear(x[:, -1] if last_only else x, self.embed.weight)

    def decode(self, ids, past=None):
        offset = 0 if past is None else past[0][0].size(2)
        end = offset + ids.size(1)
        if end > self.config.context:
            raise ValueError("cached tokens exceed context length")
        x = self.embed(ids)
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        cos, sin = self.cos[offset:end].to(dtype), self.sin[offset:end].to(dtype)
        cache = []
        for i, block in enumerate(self.blocks):
            x, pair = block(x, cos, sin, None if past is None else past[i], use_cache=True)
            cache.append(pair)
        return F.linear(self.norm(x[:, -1]), self.embed.weight), cache

    def export(self, directory, tokenizer, metadata):
        import os
        from .data import sha,save_json
        import shutil
        from safetensors.torch import save_file
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "model.safetensors"
        temp = directory / "model.partial"
        save_file({k: v.detach().to("cpu", torch.float16).contiguous() for k, v in self.state_dict().items()}, str(temp))
        os.replace(temp, target)
        token_temp=directory/"tokenizer.partial"
        shutil.copyfile(tokenizer,token_temp)
        token_temp.replace(directory/"tokenizer.json")
        save_json(directory/"config.json",asdict(self.config))
        save_json(directory/"stage.json",dict(metadata,weight_sha256=sha(target)))

    @classmethod
    def load(cls, directory, device="cpu"):
        from safetensors.torch import load_file
        directory = Path(directory)
        config = Config(**json.loads((directory / "config.json").read_text()))
        result = cls(config)
        result.load_state_dict(load_file(str(directory / "model.safetensors")))
        return result.to(device).eval()
