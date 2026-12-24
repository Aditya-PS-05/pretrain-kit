"""A small decoder-only transformer. Plain on purpose: this is the file to change.

Pre-norm blocks, tied input and output embeddings. Positions are a learned
table by default, or rotary (`positions="rotary"`): each pair of dimensions of
a query and a key is turned by an angle that grows with the token's position,
so attention sees how far apart two tokens are and no table is needed.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    context: int = 128
    d_model: int = 96
    n_layer: int = 3
    n_head: int = 4
    dropout: float = 0.0
    positions: str = "learned"        # or "rotary"


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.d_model % config.n_head:
            raise ValueError("d_model must be a multiple of n_head")
        self.n_head = config.n_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout
        self.rotary = config.positions == "rotary"
        if self.rotary:
            head = config.d_model // config.n_head
            if head % 2:
                raise ValueError("rotary positions need an even number of dimensions a head")
            rate = 10000.0 ** (-torch.arange(0, head, 2, dtype=torch.float32) / head)
            angle = torch.outer(torch.arange(config.context, dtype=torch.float32), rate)
            self.register_buffer("cos", angle.cos(), persistent=False)      # (context, head // 2)
            self.register_buffer("sin", angle.sin(), persistent=False)

    def turn(self, t):
        """Rotate each pair (t[..., i], t[..., i + half]) by its position's angle."""
        length = t.shape[-2]
        a, b = t.float().chunk(2, dim=-1)
        cos, sin = self.cos[:length], self.sin[:length]
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).to(t.dtype)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).split(width, dim=2)
        shape = (batch, length, self.n_head, width // self.n_head)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        if self.rotary:
            q, k = self.turn(q), self.turn(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = Attention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(nn.Linear(config.d_model, 4 * config.d_model), nn.GELU(),
                                 nn.Linear(4 * config.d_model, config.d_model))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.mlp(self.norm2(x)))


class LM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.d_model)
        if config.positions not in ("learned", "rotary"):
            raise ValueError("positions must be 'learned' or 'rotary'")
        self.positions = nn.Embedding(config.context, config.d_model) if config.positions == "learned" else None
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.tokens.weight                 # tied
        self.apply(self._init)
        for name, parameter in self.named_parameters():
            if name.endswith("out.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(parameter, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        """Logits of shape (batch, length, vocab_size) for ids of shape (batch, length)."""
        length = ids.shape[1]
        if length > self.config.context:
            raise ValueError("sequence of %d tokens is longer than the context of %d" % (length, self.config.context))
        x = self.tokens(ids)
        if self.positions is not None:
            x = x + self.positions(torch.arange(length, device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())
