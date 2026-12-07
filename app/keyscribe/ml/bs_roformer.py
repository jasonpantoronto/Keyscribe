"""Band-Split RoPE Transformer (BS-RoFormer) — inference-only implementation.

Adapted from the MIT-licensed implementations by Phil Wang (lucidrains/BS-RoFormer)
and Roman Solovyev (ZFTurbo/Music-Source-Separation-Training). Training/loss code
removed; parameter names kept identical so public checkpoints load unchanged.
"""
from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from rotary_embedding_torch import RotaryEmbedding
from torch import nn


def _pack_one(t, pattern):
    return pack([t], pattern)


def _unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, inner), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(inner, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, rotary_embed=None):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, *, dim, depth, dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0,
                 ff_mult=4, norm_output=True, rotary_embed=None):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim=dim, dim_head=dim_head, heads=heads, dropout=attn_dropout,
                          rotary_embed=rotary_embed),
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
            ]))
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = tuple(dim_inputs)
        self.to_features = nn.ModuleList(
            [nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in self.dim_inputs]
        )

    def forward(self, x):
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([f(p) for p, f in zip(parts, self.to_features)], dim=-2)


def _mlp(dim_in, dim_out, dim_hidden=None, depth=1, activation=nn.Tanh):
    dim_hidden = dim_hidden or dim_in
    dims = (dim_in, *((dim_hidden,) * (depth - 1)), dim_out)
    net = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        net.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            net.append(activation())
    return nn.Sequential(*net)


class MaskEstimator(nn.Module):
    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4):
        super().__init__()
        self.dim_inputs = tuple(dim_inputs)
        hidden = dim * mlp_expansion_factor
        self.to_freqs = nn.ModuleList([
            nn.Sequential(_mlp(dim, d * 2, dim_hidden=hidden, depth=depth), nn.GLU(dim=-1))
            for d in self.dim_inputs
        ])

    def forward(self, x):
        bands = x.unbind(dim=-2)
        return torch.cat([mlp(b) for b, mlp in zip(bands, self.to_freqs)], dim=-1)


class BSRoformer(nn.Module):
    def __init__(self, dim, *, depth, stereo=False, num_stems=1, time_transformer_depth=2,
                 freq_transformer_depth=2, linear_transformer_depth=0, freqs_per_bands=(),
                 dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, flash_attn=True,
                 dim_freqs_in=1025, stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048,
                 stft_normalized=False, zero_dc=True, mask_estimator_depth=2,
                 mlp_expansion_factor=4, **_ignored):
        super().__init__()
        if linear_transformer_depth:
            raise ValueError("linear transformer variant is not supported")
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.zero_dc = zero_dc

        kw = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout,
                  ff_dropout=ff_dropout, norm_output=False)
        time_rot = RotaryEmbedding(dim=dim_head)
        freq_rot = RotaryEmbedding(dim=dim_head)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Transformer(depth=time_transformer_depth, rotary_embed=time_rot, **kw),
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rot, **kw),
            ]))
        self.final_norm = RMSNorm(dim)

        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length,
                                win_length=stft_win_length, normalized=stft_normalized)
        self.stft_window_fn = partial(torch.hann_window, stft_win_length)
        n_freqs = stft_n_fft // 2 + 1
        if sum(freqs_per_bands) != n_freqs:
            raise ValueError("band configuration does not match STFT size")
        with_complex = tuple(2 * f * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim=dim, dim_inputs=with_complex)
        self.mask_estimators = nn.ModuleList([
            MaskEstimator(dim=dim, dim_inputs=with_complex, depth=mask_estimator_depth,
                          mlp_expansion_factor=mlp_expansion_factor)
            for _ in range(num_stems)
        ])

    def forward(self, raw_audio):
        device = raw_audio.device
        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, "b t -> b 1 t")
        raw_audio, packed = _pack_one(raw_audio, "* t")
        window = self.stft_window_fn(device=device)
        # STFT always in float32 for numerical stability
        stft = torch.stft(raw_audio.float(), **self.stft_kwargs, window=window, return_complex=True)
        stft = torch.view_as_real(stft)
        stft = _unpack_one(stft, packed, "* f t c")
        stft = rearrange(stft, "b s f t c -> b (f s) t c")
        x = rearrange(stft, "b f t c -> b t (f c)")

        x = x.to(self.final_norm.gamma.dtype)
        x = self.band_split(x)
        for time_t, freq_t in self.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_t(x)
            (x,) = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_t(x)
            (x,) = unpack(x, ps, "* f d")
        x = self.final_norm(x)

        mask = torch.stack([fn(x) for fn in self.mask_estimators], dim=1).float()
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)
        stft = rearrange(stft, "b f t c -> b 1 f t c")
        spec = torch.view_as_complex(stft.contiguous()) * torch.view_as_complex(mask.contiguous())
        spec = rearrange(spec, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
        if self.zero_dc:
            spec[:, 0] = 0.0
        audio = torch.istft(spec, **self.stft_kwargs, window=window, return_complex=False,
                            length=raw_audio.shape[-1])
        return rearrange(audio, "(b n s) t -> b n s t", s=self.audio_channels, n=len(self.mask_estimators))
