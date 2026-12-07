"""Aria-AMT network (EleutherAI, Apache-2.0), adapted from github.com/EleutherAI/aria-amt
(amt/model.py, itself based on OpenAI Whisper, MIT).

Parameter names match the published checkpoint. On top of the original full forward pass this
module adds an incremental decoder with a key/value cache so that greedy decoding runs in
linear time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ModelConfig:
    n_mels: int = 512
    n_audio_ctx: int = 1500
    n_audio_state: int = 768
    n_audio_head: int = 12
    n_audio_layer: int = 6
    n_text_ctx: int = 4096
    n_text_state: int = 768
    n_text_head: int = 12
    n_text_layer: int = 6
    n_vocab: int = 3419


def sinusoids(length: int, channels: int, max_timescale: float = 10000) -> Tensor:
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length).view(-1, 1) * inv_timescales.view(1, -1)
    return torch.cat([scaled_time.sin(), scaled_time.cos()], dim=1)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.d_head = n_state // n_head
        self.query = nn.Linear(n_state, n_state, bias=False)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state, bias=False)
        self.out = nn.Linear(n_state, n_state, bias=False)

    def _split(self, t: Tensor) -> Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_head, self.d_head).transpose(1, 2)

    def _merge(self, t: Tensor) -> Tensor:
        b, h, n, d = t.shape
        return self.out(t.transpose(1, 2).reshape(b, n, h * d))

    def forward(self, x: Tensor, xa: Tensor | None = None, causal: bool = False):
        src = x if xa is None else xa
        q, k, v = self._split(self.query(x)), self._split(self.key(src)), self._split(self.value(src))
        return self._merge(F.scaled_dot_product_attention(q, k, v, is_causal=causal))


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)
        self.cross_attn = MultiHeadAttention(n_state, n_head) if cross_attention else None
        self.cross_attn_ln = nn.LayerNorm(n_state) if cross_attention else None
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(nn.Linear(n_state, n_mlp, bias=False), nn.GELU(), nn.Linear(n_mlp, n_state, bias=False))
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x: Tensor, xa: Tensor | None = None, causal: bool = False):
        x = x + self.attn(self.attn_ln(x), causal=causal)
        if self.cross_attn is not None:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa)
        return x + self.mlp(self.mlp_ln(x))


class AudioEncoder(nn.Module):
    def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
        self.blocks = nn.ModuleList([ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)])
        self.ln_post = nn.LayerNorm(n_state)

    def forward(self, x: Tensor) -> Tensor:
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x)).permute(0, 2, 1)
        x = (x + self.positional_embedding).to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return self.ln_post(x)


class TextDecoder(nn.Module):
    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))
        self.blocks = nn.ModuleList([ResidualAttentionBlock(n_state, n_head, cross_attention=True)
                                     for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_state)
        self.output = nn.Linear(n_state, n_vocab, bias=False)

    def forward(self, x: Tensor, xa: Tensor) -> Tensor:
        """Full (non-incremental) forward pass, as used in training."""
        x = self.token_embedding(x) + self.positional_embedding[: x.shape[-1]]
        x = x.to(xa.dtype)
        for block in self.blocks:
            x = block(x, xa, causal=True)
        return self.output(self.ln(x))


class AmtEncoderDecoder(nn.Module):
    def __init__(self, dims: ModelConfig):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(dims.n_mels, dims.n_audio_ctx, dims.n_audio_state, dims.n_audio_head,
                                    dims.n_audio_layer)
        self.decoder = TextDecoder(dims.n_vocab, dims.n_text_ctx, dims.n_text_state, dims.n_text_head,
                                   dims.n_text_layer)

    def forward(self, mel: Tensor, tokens: Tensor) -> Tensor:
        return self.decoder(tokens, self.encoder(mel))


class IncrementalDecoder:
    """Greedy-decoding helper: caches self-attention keys/values and the cross-attention
    projections of the audio features, so each new token costs one small forward pass."""

    def __init__(self, decoder: TextDecoder, xa: Tensor, max_len: int):
        self.dec = decoder
        b = xa.shape[0]
        self.cross = []
        for block in decoder.blocks:
            ca = block.cross_attn
            self.cross.append((ca._split(ca.key(xa)), ca._split(ca.value(xa))))
        first = decoder.blocks[0].attn
        shape = (b, first.n_head, max_len, first.d_head)
        dtype = self.cross[0][0].dtype
        self.k = [torch.zeros(shape, dtype=dtype, device=xa.device) for _ in decoder.blocks]
        self.v = [torch.zeros(shape, dtype=dtype, device=xa.device) for _ in decoder.blocks]
        self.pos = 0
        self.max_len = max_len

    @torch.inference_mode()
    def step(self, tokens: Tensor) -> Tensor:
        """tokens: [B, n] continuing the sequence. Returns logits of the last position [B, vocab]."""
        n = tokens.shape[1]
        p0, p1 = self.pos, self.pos + n
        if p1 > self.max_len:
            raise ValueError("context full")
        dec = self.dec
        x = dec.token_embedding(tokens) + dec.positional_embedding[p0:p1]
        x = x.to(self.cross[0][0].dtype)
        # queries at positions p0..p1-1 attend to keys 0..q (causal)
        mask = None
        if n > 1:
            mask = torch.ones(n, p1, dtype=torch.bool, device=tokens.device).tril(diagonal=p0)
        for i, block in enumerate(dec.blocks):
            at = block.attn
            h = block.attn_ln(x)
            q, k, v = at._split(at.query(h)), at._split(at.key(h)), at._split(at.value(h))
            self.k[i][:, :, p0:p1] = k
            self.v[i][:, :, p0:p1] = v
            o = F.scaled_dot_product_attention(q, self.k[i][:, :, :p1], self.v[i][:, :, :p1], attn_mask=mask)
            x = x + at._merge(o)
            ca = block.cross_attn
            hq = ca._split(ca.query(block.cross_attn_ln(x)))
            ck, cv = self.cross[i]
            x = x + ca._merge(F.scaled_dot_product_attention(hq, ck, cv))
            x = x + block.mlp(block.mlp_ln(x))
        self.pos = p1
        return dec.output(dec.ln(x[:, -1]))


def count_parameters(model: nn.Module) -> int:
    return int(sum(np.prod(p.shape) for p in model.parameters()))
