"""Piano transcription with Transkun v2 (Yan & Duan, ISMIR 2024)."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from .runtime import free_memory, get_device

log = logging.getLogger("keyscribe.piano")


def _transkun_files():
    import transkun

    base = Path(transkun.__file__).resolve().parent / "pretrained"
    return base / "2.0.pt", base / "2.0.conf"


def transkun_available() -> bool:
    try:
        w, c = _transkun_files()
        return w.is_file() and c.is_file()
    except Exception:
        return False


class PianoTranscriber:
    def __init__(self, device_pref: str = "auto", weight: Path | None = None, conf: Path | None = None):
        import moduleconf
        import torch

        dw, dc = _transkun_files()
        weight = Path(weight or dw)
        conf_path = Path(conf or dc)
        self.device = get_device(device_pref)
        manager = moduleconf.parseFromFile(str(conf_path))
        TransKun = manager["Model"].module.TransKun
        model = TransKun(conf=manager["Model"].config)
        ckpt = torch.load(str(weight), map_location="cpu", weights_only=False)
        state = ckpt.get("best_state_dict") or ckpt.get("state_dict")
        model.load_state_dict(state, strict=False)
        model.eval()
        self.model = model.to(self.device)
        self.fs = int(model.fs)

    def transcribe(self, audio: np.ndarray, sr: int, progress=None, shift: float = 0.0, gain: float = 0.9,
                   hop: float | None = None):
        """audio: [C, N] float32. Returns (notes, pedals).

        notes: list of dicts {start, end, pitch, velocity}
        pedals: list of dicts {start, end, kind: 'sustain'|'soft', value}

        shift/gain/hop give a slightly different view of the same audio for test-time augmentation:
        shift pads silence in front (moving every segment boundary), gain sets the peak level,
        hop overrides the segment hop size (seconds).
        """
        import torch

        from ..audio_io import resample

        if audio.ndim == 1:
            audio = audio[None]
        x = resample(audio, sr, self.fs)
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak < 1e-4:
            return [], []
        x = (x * (gain / peak)).astype(np.float32)
        lead = int(round(max(0.0, shift) * self.fs))
        if lead:
            x = np.concatenate([np.zeros((x.shape[0], lead), np.float32), x], axis=1)
        shift = lead / self.fs

        model = self.model
        step = float(hop) if hop else model.segmentHopSizeInSecond
        seg = model.segmentSizeInSecond
        pad = seg - step
        n_samples = x.shape[1] + 2 * math.ceil(pad * self.fs)
        step_samples = math.ceil(step * self.fs / model.hopSize) * model.hopSize
        expected = max(1, math.ceil(n_samples / step_samples))
        original = model.transcribeFrames
        count = [0]

        def wrapped(*a, **k):
            r = original(*a, **k)
            count[0] += 1
            if progress:
                progress(min(0.99, count[0] / expected))
            return r

        model.transcribeFrames = wrapped
        try:
            with torch.inference_mode():
                t = torch.from_numpy(x.T.copy()).to(self.device)
                if hop:
                    events = model.transcribe(t, stepInSecond=step, segmentSizeInSecond=seg, discardSecondHalf=False)
                else:
                    events = model.transcribe(t, discardSecondHalf=False)
        finally:
            try:
                del model.transcribeFrames
            except AttributeError:
                pass
        notes, pedals = [], []
        for e in events:
            start, end = float(e.start) - shift, float(e.end) - shift
            if end <= 0:
                continue
            start = max(0.0, start)
            if end <= start:
                end = start + 0.03
            if e.pitch > 0:
                notes.append({"start": start, "end": end, "pitch": int(e.pitch),
                              "velocity": int(max(1, min(127, round(e.velocity))))})
            elif e.pitch in (-64, -67):
                pedals.append({"start": start, "end": end,
                               "kind": "sustain" if e.pitch == -64 else "soft",
                               "value": int(e.velocity)})
        notes.sort(key=lambda n: (n["start"], n["pitch"]))
        pedals.sort(key=lambda p: p["start"])
        if progress:
            progress(1.0)
        return notes, pedals

    def close(self):
        self.model = None
        free_memory()
