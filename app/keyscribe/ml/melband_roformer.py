"""Mel-Band RoFormer — inference-only implementation (used for the second vocal-separation model).

Adapted from the MIT-licensed implementations by Phil Wang (lucidrains/BS-RoFormer) and
Roman Solovyev (ZFTurbo/Music-Source-Separation-Training, models/bs_roformer/mel_band_roformer.py).
Training/loss code removed; parameter names kept identical so public checkpoints load unchanged.
"""
from __future__ import annotations

from functools import partial

import torch
from einops import pack, rearrange, repeat, unpack
from rotary_embedding_torch import RotaryEmbedding
from torch import nn

from .bs_roformer import BandSplit, RMSNorm, Transformer


def _mlp(dim_in, dim_out, dim_hidden, depth, activation=nn.Tanh):
    # note: here `depth` counts hidden layers (depth + 1 linear layers), unlike BS-RoFormer
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)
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
            nn.Sequential(_mlp(dim, d * 2, hidden, depth), nn.GLU(dim=-1)) for d in self.dim_inputs
        ])

    def forward(self, x):
        bands = x.unbind(dim=-2)
        return torch.cat([mlp(b) for b, mlp in zip(bands, self.to_freqs)], dim=-1)


class MelBandRoformer(nn.Module):
    def __init__(self, dim, *, depth, stereo=False, num_stems=1, time_transformer_depth=2,
                 freq_transformer_depth=2, linear_transformer_depth=0, num_bands=60, dim_head=64, heads=8,
                 attn_dropout=0.0, ff_dropout=0.0, flash_attn=True, dim_freqs_in=1025, sample_rate=44100,
                 stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048, stft_normalized=False,
                 zero_dc=True, mask_estimator_depth=1, mlp_expansion_factor=4, **_ignored):
        super().__init__()
        if linear_transformer_depth:
            raise ValueError("linear transformer variant is not supported")
        from librosa import filters

        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.zero_dc = zero_dc
        kw = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout, ff_dropout=ff_dropout,
                  norm_output=True)
        time_rot = RotaryEmbedding(dim=dim_head)
        freq_rot = RotaryEmbedding(dim=dim_head)
        self.layers = nn.ModuleList([
            nn.ModuleList([Transformer(depth=time_transformer_depth, rotary_embed=time_rot, **kw),
                           Transformer(depth=freq_transformer_depth, rotary_embed=freq_rot, **kw)])
            for _ in range(depth)
        ])
        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length, win_length=stft_win_length,
                                normalized=stft_normalized)
        self.stft_window_fn = partial(torch.hann_window, stft_win_length)
        n_freqs = stft_n_fft // 2 + 1

        mel = torch.from_numpy(filters.mel(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands))
        mel[0][0] = 1.0
        mel[-1, -1] = 1.0
        freqs_per_band = mel > 0
        if not bool(freqs_per_band.any(dim=0).all()):
            raise ValueError("mel bands do not cover every frequency")
        freq_indices = repeat(torch.arange(n_freqs), "f -> b f", b=num_bands)[freqs_per_band]
        if stereo:
            freq_indices = repeat(freq_indices, "f -> f s", s=2) * 2 + torch.arange(2)
            freq_indices = rearrange(freq_indices, "f s -> (f s)")
        self.register_buffer("freq_indices", freq_indices, persistent=False)
        num_freqs_per_band = freqs_per_band.sum(dim=1)
        self.register_buffer("num_bands_per_freq", freqs_per_band.sum(dim=0), persistent=False)

        with_complex = tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist())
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
        batch, channels, length = raw_audio.shape
        flat, packed = pack([raw_audio], "* t")
        window = self.stft_window_fn(device=device)
        stft = torch.view_as_real(torch.stft(flat.float(), **self.stft_kwargs, window=window, return_complex=True))
        stft = unpack(stft, packed, "* f t c")[0]
        stft = rearrange(stft, "b s f t c -> b (f s) t c")

        x = stft[torch.arange(batch, device=device)[..., None], self.freq_indices]
        x = rearrange(x, "b f t c -> b t (f c)").to(self.band_split.to_features[0][0].gamma.dtype)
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

        n = len(self.mask_estimators)
        masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1).float()
        masks = torch.view_as_complex(rearrange(masks, "b n t (f c) -> b n f t c", c=2).contiguous())
        spec = torch.view_as_complex(rearrange(stft, "b f t c -> b 1 f t c").contiguous())
        idx = repeat(self.freq_indices, "f -> b n f t", b=batch, n=n, t=spec.shape[-1])
        summed = torch.zeros_like(repeat(spec, "b 1 ... -> b n ...", n=n)).scatter_add_(2, idx, masks)
        denom = repeat(self.num_bands_per_freq, "f -> (f r) 1", r=channels).clamp(min=1e-8)
        spec = spec * (summed / denom)
        spec = rearrange(spec, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
        if self.zero_dc:
            spec[:, 0] = 0.0
        audio = torch.istft(spec, **self.stft_kwargs, window=window, return_complex=False, length=length)
        return rearrange(audio, "(b n s) t -> b n s t", s=self.audio_channels, n=n)
