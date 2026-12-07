"""Piano transcription with hFT-Transformer (Sony, ISMIR 2023) — used in the High and Maximum ensembles.

The published checkpoint is a pickled model. It is loaded with a strict allow-list unpickler:
only PyTorch layer classes, tensor rebuild helpers and the hFT model classes can be created,
and tensor bytes go through ``torch.load(weights_only=True)``. Nothing else can execute.
"""
from __future__ import annotations

import io
import logging
import pickle
from pathlib import Path

import numpy as np

from .runtime import ModelLoadError, free_memory, get_device

log = logging.getLogger("keyscribe.hft")

CONFIG = {
    "feature": {"sr": 16000, "hop_sample": 256, "mel_bins": 256, "n_bins": 256, "fft_bins": 2048,
                "window_length": 2048, "log_offset": 1e-8, "pad_mode": "constant"},
    "input": {"margin_b": 32, "margin_f": 32, "num_frame": 128, "min_value": float(np.log(1e-8))},
    "midi": {"note_min": 21, "note_max": 108, "num_note": 88},
}

_TORCH_CLASSES = {
    ("torch.nn.modules.activation", "Sigmoid"), ("torch.nn.modules.container", "ModuleList"),
    ("torch.nn.modules.conv", "Conv2d"), ("torch.nn.modules.dropout", "Dropout"),
    ("torch.nn.modules.linear", "Linear"), ("torch.nn.modules.normalization", "LayerNorm"),
    ("torch.nn.modules.sparse", "Embedding"),
}
_HFT_CLASSES = {"DecoderLayer", "DecoderLayer_Zero", "Decoder_SPEC2MIDI", "EncoderLayer", "Encoder_SPEC2MIDI",
                "Model_SPEC2MIDI", "MultiHeadAttentionLayer", "PositionwiseFeedforwardLayer"}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        import importlib

        import torch

        if module == "model.model_spec2midi" and name in _HFT_CLASSES:
            from . import hft_model

            return getattr(hft_model, name)
        if (module, name) in _TORCH_CLASSES:
            return getattr(importlib.import_module(module), name)
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return torch._utils._rebuild_parameter
        if (module, name) == ("collections", "OrderedDict"):
            import collections

            return collections.OrderedDict
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
        raise pickle.UnpicklingError(f"Blocked unexpected object in model file: {module}.{name}")


def load_model(path: Path, device):
    import torch

    try:
        with open(path, "rb") as f:
            model = _SafeUnpickler(f).load()
    except Exception as exc:
        raise ModelLoadError("The hFT-Transformer model is damaged or incomplete.") from exc
    if type(model).__name__ != "Model_SPEC2MIDI":
        raise ModelLoadError("The hFT-Transformer model file is not the expected model.")
    # the pickled modules remember the training device; point everything at ours
    for mod in model.modules():
        for key, val in list(vars(mod).items()):
            if key == "device":
                setattr(mod, key, device)
            elif isinstance(val, torch.Tensor) and not isinstance(val, torch.nn.Parameter):
                setattr(mod, key, val.to(device))
    return model.to(device).eval()


class HFTTranscriber:
    def __init__(self, checkpoint: Path, device_pref: str = "auto"):
        self.device = get_device(device_pref)
        self.model = load_model(Path(checkpoint), self.device)

    def _features(self, audio: np.ndarray, sr: int):
        import torch
        import torchaudio

        from ..audio_io import resample

        f = CONFIG["feature"]
        mono = audio.mean(0) if audio.ndim == 2 else audio
        x = torch.from_numpy(resample(mono.astype(np.float32), sr, f["sr"]))
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=f["sr"], n_fft=f["fft_bins"],
                                                   win_length=f["window_length"], hop_length=f["hop_sample"],
                                                   pad_mode=f["pad_mode"], n_mels=f["mel_bins"], norm="slaney")
        return torch.log(mel(x) + f["log_offset"]).T.numpy()

    def _posteriors(self, feat: np.ndarray, progress=None):
        """Model outputs per frame (second-hierarchy 'B' heads, as used in the paper)."""
        import torch

        cfg_in, n_note = CONFIG["input"], CONFIG["midi"]["num_note"]
        nf, mb, mf = cfg_in["num_frame"], cfg_in["margin_b"], cfg_in["margin_f"]
        n_bins = CONFIG["feature"]["n_bins"]
        total = feat.shape[0]
        len_s = int(np.ceil(total / nf) * nf) - total
        pad_b = np.full([mb, n_bins], cfg_in["min_value"], dtype=np.float32)
        pad_f = np.full([len_s + mf, n_bins], cfg_in["min_value"], dtype=np.float32)
        x = torch.from_numpy(np.concatenate([pad_b, feat.astype(np.float32), pad_f], axis=0))
        out = {k: np.zeros((total + len_s, n_note), dtype=np.float32) for k in ("onset", "offset", "mpe")}
        vel = np.zeros((total + len_s, n_note), dtype=np.int16)
        steps = list(range(0, total, nf))
        batch = 8 if self.device.type == "cuda" else 2
        with torch.inference_mode():
            for bi in range(0, len(steps), batch):
                group = steps[bi:bi + batch]
                inp = torch.stack([x[i:i + mb + nf + mf].T for i in group]).to(self.device)
                res = self.model(inp)
                on_b, off_b, mpe_b, vel_b = res[5], res[6], res[7], res[8]
                for k, i in enumerate(group):
                    out["onset"][i:i + nf] = on_b[k].float().cpu().numpy()
                    out["offset"][i:i + nf] = off_b[k].float().cpu().numpy()
                    out["mpe"][i:i + nf] = mpe_b[k].float().cpu().numpy()
                    vel[i:i + nf] = vel_b[k].argmax(-1).cpu().numpy()
                if progress:
                    progress(min(0.95, (bi + len(group)) / len(steps)))
        return out["onset"][:total], out["offset"][:total], out["mpe"][:total], vel[:total]

    def transcribe(self, audio: np.ndarray, sr: int, progress=None) -> list[dict]:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak < 1e-4:
            return []
        feat = self._features(audio * (0.9 / peak), sr)
        onset, offset, mpe, vel = self._posteriors(feat, progress)
        notes = posteriors_to_notes(onset, offset, mpe, vel)
        if progress:
            progress(1.0)
        return notes

    def close(self):
        self.model = None
        free_memory()


def _peaks(a: np.ndarray, thr: float) -> list[tuple[int, float]]:
    """Local maxima above thr with sub-frame interpolation (hFT 'mpe2note' rules, vectorised)."""
    hop = CONFIG["feature"]["hop_sample"] / CONFIG["feature"]["sr"]
    out = []
    idx = np.nonzero(a >= thr)[0]
    n = len(a)
    for i in idx:
        v = a[i]
        # nearest different value to the left / right decides whether i is a peak (plateaus allowed)
        left_ok = True
        j = i - 1
        while j >= 0 and a[j] == v:
            j -= 1
        if j >= 0 and a[j] > v:
            left_ok = False
        right_ok = True
        j = i + 1
        while j < n and a[j] == v:
            j += 1
        if j < n and a[j] > v:
            right_ok = False
        if not (left_ok and right_ok):
            continue
        if i == 0 or i == n - 1 or a[i - 1] == a[i + 1]:
            t = i * hop
        elif a[i - 1] > a[i + 1]:
            t = i * hop - hop * 0.5 * (a[i - 1] - a[i + 1]) / max(1e-9, (v - a[i + 1]))
        else:
            t = i * hop + hop * 0.5 * (a[i + 1] - a[i - 1]) / max(1e-9, (v - a[i - 1]))
        out.append((int(i), float(t)))
    return out


def posteriors_to_notes(onset, offset, mpe, vel, thr_on=0.5, thr_off=0.5, thr_mpe=0.5) -> list[dict]:
    hop = CONFIG["feature"]["hop_sample"] / CONFIG["feature"]["sr"]
    notes = []
    n_frames = onset.shape[0]
    for j in range(onset.shape[1]):
        ons = _peaks(onset[:, j], thr_on)
        if not ons:
            continue
        offs = _peaks(offset[:, j], thr_off)
        off_locs = np.array([o[0] for o in offs]) if offs else np.array([], dtype=int)
        pitch = j + CONFIG["midi"]["note_min"]
        last = None
        for k, (loc, t_on) in enumerate(ons):
            if k + 1 < len(ons):
                loc_next, t_next = ons[k + 1]
            else:
                loc_next, t_next = n_frames, (n_frames - 1) * hop
            # offset head
            loc_off, t_off, has_off = loc + 1, None, False
            later = np.nonzero(off_locs > loc)[0]
            if len(later):
                loc_off, t_off = offs[later[0]]
                has_off = True
            if loc_off > loc_next:
                loc_off, t_off = loc_next, t_next
            # frame activity (mpe) end
            seg = mpe[loc + 1:loc_next, j]
            below = np.nonzero(seg < thr_mpe)[0]
            has_mpe = len(below) > 0
            loc_mpe = loc + 1 + int(below[0]) if has_mpe else loc + 1
            t_mpe = loc_mpe * hop
            if not has_off and not has_mpe:
                end = t_next
            elif has_off and not has_mpe:
                end = t_off
            elif has_mpe and not has_off:
                end = t_mpe
            else:
                end = t_off if loc_off <= loc_mpe else t_mpe
            v = int(vel[loc, j])
            if v <= 0:
                continue
            note = {"start": float(t_on), "end": float(max(end, t_on + 0.02)), "pitch": int(pitch), "velocity": v}
            if last is not None and note["start"] < last["end"]:
                last["end"] = note["start"]
            notes.append(note)
            last = note
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    return notes
