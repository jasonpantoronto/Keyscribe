"""Source separation: vocals vs. accompaniment (BS-RoFormer) and piano isolation (HT-Demucs 6-stem, BS-RoFormer SW)."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from .runtime import ModelLoadError, free_memory, get_device, is_oom

log = logging.getLogger("keyscribe.separation")

SR = 44100

# Configuration of "model_bs_roformer_ep_317_sdr_12.9755" (viperx), see
# ZFTurbo/Music-Source-Separation-Training configs/viperx.
BS_ROFORMER_CONFIG = dict(
    dim=512, depth=12, stereo=True, num_stems=1, time_transformer_depth=1,
    freq_transformer_depth=1, linear_transformer_depth=0,
    freqs_per_bands=(2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129),
    dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, flash_attn=True,
    dim_freqs_in=1025, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
    stft_normalized=False, mask_estimator_depth=2,
)
BS_ROFORMER_CHUNK = 352800  # 8 s at 44.1 kHz

# Configuration of Kimberley Jensen's vocal Mel-Band RoFormer ("vocals_mel_band_roformer.ckpt").
MELBAND_KIM_CONFIG = dict(
    dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
    num_bands=60, dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, flash_attn=True,
    dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
    stft_normalized=False, mask_estimator_depth=2,
)
MELBAND_CHUNK = 352800


def _window(n: int) -> np.ndarray:
    """Overlap-add window: flat centre with raised-cosine fades (never zero)."""
    fade = n // 4
    w = np.ones(n, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, fade, dtype=np.float32))
    w[:fade] = np.maximum(ramp, 1e-3)
    w[-fade:] = np.maximum(ramp[::-1], 1e-3)
    return w


def chunked_apply(fn, audio: np.ndarray, chunk: int, overlap: int = 2, batch: int = 1,
                  progress=None, out_channels: int | None = None) -> np.ndarray:
    """Apply `fn` (np [B, C, chunk] -> np [B, C_out, chunk]) over long audio with overlap-add.

    audio: [C, N] float32. Returns [C_out, N] (C_out defaults to C).
    """
    channels, n = audio.shape
    hop = chunk // overlap
    pad_front = chunk - hop
    total = n + pad_front
    n_chunks = max(1, math.ceil((total - pad_front) / hop))
    padded_len = pad_front + n_chunks * hop + (chunk - hop)
    x = np.zeros((channels, padded_len), dtype=np.float32)
    x[:, pad_front:pad_front + n] = audio
    out = np.zeros((out_channels or channels, padded_len), dtype=np.float32)
    weight = np.zeros(padded_len, dtype=np.float32)
    win = _window(chunk)

    starts = [i * hop for i in range(n_chunks + 1) if i * hop + chunk <= padded_len]
    for bi in range(0, len(starts), batch):
        group = starts[bi:bi + batch]
        batch_in = np.stack([x[:, s:s + chunk] for s in group])
        batch_out = fn(batch_in)
        for s, y in zip(group, batch_out):
            out[:, s:s + chunk] += y * win
            weight[s:s + chunk] += win
        if progress:
            progress(min(1.0, (bi + len(group)) / len(starts)))
    weight = np.maximum(weight, 1e-4)
    out /= weight
    return out[:, pad_front:pad_front + n]


class VocalSeparator:
    """Splits a stereo mix into vocals and accompaniment with a RoFormer model.

    kind: "bs" (BS-RoFormer, viperx 12.97) or "mel" (Mel-Band RoFormer, Kim).
    overlap: how many overlapping windows cover each sample (2 = fast, 4 = smoother/more accurate)."""

    def __init__(self, checkpoint: Path, device_pref: str = "auto", kind: str = "bs", overlap: int = 2):
        import torch

        self.device = get_device(device_pref)
        self.overlap = max(1, int(overlap))
        if kind == "mel":
            from .melband_roformer import MelBandRoformer

            model = MelBandRoformer(**MELBAND_KIM_CONFIG)
            self.chunk = MELBAND_CHUNK
        else:
            from .bs_roformer import BSRoformer

            model = BSRoformer(**BS_ROFORMER_CONFIG)
            self.chunk = BS_ROFORMER_CHUNK
        try:
            state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing, unexpected = model.load_state_dict(state, strict=False)
        except Exception as exc:
            raise ModelLoadError("The vocal separation model is damaged or incomplete.") from exc
        bad = [k for k in missing if "rotary" not in k]
        if bad or unexpected:
            raise ModelLoadError("The vocal separation model doesn't match this version of Keyscribe.")
        model.eval()
        self.use_half = self.device.type == "cuda"
        self.model = model.to(self.device)
        if self.device.type == "cuda":
            mem = torch.cuda.get_device_properties(0).total_memory / 2**30
            self.batch = 4 if mem >= 10 else 2 if mem >= 6 else 1
        else:
            self.batch = 1

    def _run(self, chunk_batch: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(chunk_batch).to(self.device)
            if self.use_half:
                with torch.autocast("cuda", dtype=torch.float16):
                    y = self.model(x)
            else:
                y = self.model(x)
            return y[:, 0].float().cpu().numpy()

    def separate(self, mix: np.ndarray, progress=None) -> tuple[np.ndarray, np.ndarray]:
        """mix: [2, N] float32 at 44.1 kHz. Returns (vocals, accompaniment)."""
        if mix.shape[0] == 1:
            mix = np.repeat(mix, 2, axis=0)
        peak = float(np.max(np.abs(mix))) or 1.0
        norm = mix / peak if peak > 1.0 else mix
        while True:
            try:
                vocals = chunked_apply(self._run, norm.astype(np.float32), self.chunk,
                                       overlap=self.overlap, batch=self.batch, progress=progress)
                break
            except Exception as exc:  # retry with a smaller batch on OOM
                if is_oom(exc) and self.batch > 1:
                    free_memory()
                    self.batch = max(1, self.batch // 2)
                    log.warning("Out of GPU memory, retrying with batch=%d", self.batch)
                    continue
                raise
        if peak > 1.0:
            vocals = vocals * peak
        accompaniment = mix - vocals
        return vocals.astype(np.float32), accompaniment.astype(np.float32)

    def close(self):
        self.model = None
        free_memory()


DEMUCS_6S_SOURCES = ["drums", "bass", "other", "vocals", "guitar", "piano"]

# BS-RoFormer SW (6 stems, by jarredou; MVSep multisong piano SDR 7.83 vs 2.23 for HT-Demucs 6s)
SW_CONFIG = dict(
    dim=256, depth=12, stereo=True, num_stems=6, time_transformer_depth=1, freq_transformer_depth=1,
    linear_transformer_depth=0, freqs_per_bands=(2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129),
    dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, flash_attn=True, dim_freqs_in=1025,
    stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2,
    mlp_expansion_factor=4,
)
SW_CHUNK = 588800
SW_SOURCES = ["bass", "drums", "other", "vocals", "guitar", "piano"]


class StemSeparator:
    """Six-stem separation (bass, drums, other, vocals, guitar, piano) with BS-RoFormer SW."""

    def __init__(self, checkpoint: Path, device_pref: str = "auto", overlap: int = 2):
        import torch

        from .bs_roformer import BSRoformer

        self.device = get_device(device_pref)
        self.overlap = max(1, int(overlap))
        model = BSRoformer(**SW_CONFIG)
        try:
            state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing, unexpected = model.load_state_dict(state, strict=False)
        except Exception as exc:
            raise ModelLoadError("The six-stem separation model is damaged or incomplete.") from exc
        bad = [k for k in missing if "rotary" not in k]
        if bad or unexpected:
            raise ModelLoadError("The six-stem separation model doesn't match this version of Keyscribe.")
        self.model = model.eval().to(self.device)
        self.use_half = self.device.type == "cuda"
        self.batch = 1
        if self.device.type == "cuda":
            mem = torch.cuda.get_device_properties(0).total_memory / 2**30
            self.batch = 4 if mem >= 12 else 2 if mem >= 6 else 1

    def _run(self, chunk_batch: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(chunk_batch).to(self.device)
            if self.use_half:
                with torch.autocast("cuda", dtype=torch.float16):
                    y = self.model(x)
            else:
                y = self.model(x)
            y = y.float()                      # [B, stems, channels, T]
            return y.reshape(y.shape[0], -1, y.shape[-1]).cpu().numpy()

    def separate(self, audio: np.ndarray, progress=None) -> dict[str, np.ndarray]:
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        peak = float(np.max(np.abs(audio))) or 1.0
        norm = (audio / peak if peak > 1.0 else audio).astype(np.float32)
        n_out = len(SW_SOURCES) * 2
        while True:
            try:
                out = chunked_apply(self._run, norm, SW_CHUNK, overlap=self.overlap, batch=self.batch,
                                    progress=progress, out_channels=n_out)
                break
            except Exception as exc:
                if is_oom(exc) and self.batch > 1:
                    free_memory()
                    self.batch = max(1, self.batch // 2)
                    continue
                raise
        out = out[:n_out] * (peak if peak > 1.0 else 1.0)
        return {name: out[2 * i:2 * i + 2].astype(np.float32) for i, name in enumerate(SW_SOURCES)}

    def close(self):
        self.model = None
        free_memory()


def check_stems(audio: np.ndarray, stems: dict[str, np.ndarray], reference: dict[str, np.ndarray] | None) -> tuple[bool, str]:
    """Sanity check of a new separator's output: its stems must add up to the input, and its
    piano must resemble the reference model's piano (when either finds a real piano part)."""
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    total = sum(stems.values())
    snr = 10 * np.log10(rms(audio) ** 2 / max(rms(audio - total) ** 2, 1e-12))
    if snr < 6.0:
        return False, f"stems do not add up to the input ({snr:.1f} dB)"
    if reference is not None and "piano" in reference:
        a, b = stems["piano"].mean(0), reference["piano"].mean(0)
        n = min(len(a), len(b))
        share_a = rms(a) / max(rms(audio), 1e-9)
        share_b = rms(b) / max(rms(audio), 1e-9)
        if max(share_a, share_b) > 0.15:
            corr = float(np.corrcoef(a[:n], b[:n])[0, 1]) if n > 10 else 0.0
            if not np.isfinite(corr) or corr < 0.25:
                return False, f"piano stem disagrees with HT-Demucs (correlation {corr:.2f})"
    return True, f"ok ({snr:.1f} dB)"


class PianoIsolator:
    """Separates the accompaniment into drums/bass/guitar/piano/other with HT-Demucs 6-stem."""

    def __init__(self, checkpoint: Path, device_pref: str = "auto", shifts: int = 1, overlap: float = 0.25):
        import torch
        from demucs.states import load_model

        self.device = get_device(device_pref)
        self.shifts = max(1, int(shifts))
        self.overlap = float(overlap)
        try:
            pkg = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
            self.model = load_model(pkg)
        except Exception as exc:
            raise ModelLoadError("The piano isolation model is damaged or incomplete.") from exc
        self.model.eval()

    def separate(self, audio: np.ndarray, progress=None) -> dict[str, np.ndarray]:
        import torch
        from demucs.apply import apply_model

        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        x = torch.from_numpy(audio.astype(np.float32))
        ref = x.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        x = (x - mean) / std
        length = x.shape[-1]

        def cb(d):
            if progress and d.get("state") == "end":
                progress(min(0.99, d.get("segment_offset", 0) / max(1, length)))

        with torch.inference_mode():
            out = apply_model(self.model, x[None], shifts=self.shifts, split=True, overlap=self.overlap,
                              progress=False, device=self.device, callback=cb)[0]
        out = out * std + mean
        sources = list(getattr(self.model, "sources", DEMUCS_6S_SOURCES))
        stems = {name: out[i].cpu().numpy().astype(np.float32) for i, name in enumerate(sources)}
        if progress:
            progress(1.0)
        return stems

    def close(self):
        self.model = None
        free_memory()


def separate_vocals_ensemble(mix: np.ndarray, factories: list, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Average the vocal estimates of several separators. ``factories`` build one VocalSeparator
    each; they are loaded one at a time so only one model occupies memory."""
    if mix.shape[0] == 1:
        mix = np.repeat(mix, 2, axis=0)
    vocals = np.zeros_like(mix, dtype=np.float32)
    n = len(factories)
    for i, make in enumerate(factories):
        def prog(f, _i=i):
            if progress:
                progress((_i + f) / n)
        sep = make()
        try:
            v, _ = sep.separate(mix, progress=prog)
        finally:
            sep.close()
        vocals += v / n
    return vocals, (mix - vocals).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def choose_piano_source(accompaniment: np.ndarray, stems: dict[str, np.ndarray], mode: str = "auto"):
    """Decide which signal to transcribe.

    Returns (signal, decision dict). Decision keys: source ('accompaniment' | 'piano' | 'mix_no_drums'),
    piano_share (0..1), note (human readable).
    """
    energies = {k: rms(v) ** 2 for k, v in stems.items() if k != "vocals"}
    total = sum(energies.values()) + 1e-12
    piano_share = energies.get("piano", 0.0) / total
    pitched = {k: e for k, e in energies.items() if k != "drums"}
    pitched_total = sum(pitched.values()) + 1e-12
    piano_share_pitched = energies.get("piano", 0.0) / pitched_total
    drums_share = energies.get("drums", 0.0) / total

    def no_drums():
        sig = accompaniment - stems.get("drums", 0.0)
        return sig.astype(np.float32)

    if mode == "full":
        return no_drums(), dict(source="mix_no_drums", piano_share=piano_share,
                                note="Transcribed the whole accompaniment as a piano arrangement.")
    if mode == "piano":
        return stems["piano"], dict(source="piano", piano_share=piano_share,
                                    note="Transcribed the isolated piano.")
    # auto
    if piano_share_pitched >= 0.80 and drums_share < 0.08:
        return accompaniment, dict(source="accompaniment", piano_share=piano_share_pitched,
                                   note="Piano carries the accompaniment; transcribed it directly.")
    if piano_share_pitched >= 0.12:
        return stems["piano"], dict(source="piano", piano_share=piano_share_pitched,
                                    note="Isolated the piano from the band before transcribing.")
    return no_drums(), dict(source="mix_no_drums", piano_share=piano_share_pitched,
                            note="No clear piano part found, so the accompaniment was arranged for piano.")
