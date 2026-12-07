"""Beat and downbeat tracking with Beat This! (Foscarin, Schlüter & Widmer, ISMIR 2024).

A signal-processing fallback (librosa) is used if the neural model is unavailable.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .runtime import free_memory, get_device

log = logging.getLogger("keyscribe.beats")

FPS = 50


class BeatTracker:
    """checkpoint: one path or a list of paths. With several Beat This! models (trained with
    different seeds) their frame-wise predictions are averaged before peak picking."""

    def __init__(self, checkpoint, device_pref: str = "auto"):
        self.models = []
        self.device = get_device(device_pref)
        if checkpoint is None:
            ckpts = []
        elif isinstance(checkpoint, (list, tuple)):
            ckpts = list(checkpoint)
        else:
            ckpts = [checkpoint]
        for ck in ckpts:
            if not Path(ck).is_file():
                continue
            try:
                from beat_this.inference import Audio2Frames

                self.models.append(Audio2Frames(checkpoint_path=str(ck), device=str(self.device), float16=False))
            except Exception as exc:  # damaged checkpoint: use the others (or the fallback tracker)
                log.warning("Beat model %s unavailable (%s)", Path(ck).name, exc)

    @property
    def model(self):
        return self.models[0] if self.models else None

    def track(self, audio: np.ndarray, sr: int, progress=None) -> dict:
        mono = audio.mean(0) if audio.ndim == 2 else audio
        if self.models:
            try:
                return self._track_neural(mono, sr, progress)
            except Exception as exc:  # pragma: no cover - exercised only on model failure
                log.warning("Neural beat tracker failed (%s); using fallback", exc)
        return track_fallback(mono, sr)

    def _track_neural(self, mono, sr, progress):
        import torch
        from beat_this.model.postprocessor import Postprocessor

        if progress:
            progress(0.05)
        x = mono.astype(np.float32)
        beat_sum = down_sum = None
        used = 0
        for i, model in enumerate(self.models):
            try:
                b, d = model(x, sr)
            except Exception as exc:
                log.warning("Beat model %d failed (%s)", i, exc)
                continue
            beat_sum = b if beat_sum is None else beat_sum + b
            down_sum = d if down_sum is None else down_sum + d
            used += 1
            if progress:
                progress(0.05 + 0.85 * (i + 1) / len(self.models))
        if not used:
            raise RuntimeError("no beat model could run")
        beat_logits, downbeat_logits = beat_sum / used, down_sum / used
        beats, downbeats = Postprocessor(type="minimal", fps=FPS)(beat_logits, downbeat_logits)
        beat_act = torch.sigmoid(beat_logits).cpu().numpy()
        down_act = torch.sigmoid(downbeat_logits).cpu().numpy()
        if progress:
            progress(1.0)
        return dict(beats=np.asarray(beats, dtype=float), downbeats=np.asarray(downbeats, dtype=float),
                    beat_act=beat_act, downbeat_act=down_act, fps=FPS, source="beat_this", models=used)

    def close(self):
        self.models = []
        free_memory()


def track_fallback(mono: np.ndarray, sr: int) -> dict:
    import librosa

    from ..audio_io import resample

    y = resample(mono.astype(np.float32), sr, 22050)
    hop = 441  # 50 fps at 22.05 kHz
    env = librosa.onset.onset_strength(y=y, sr=22050, hop_length=hop, aggregate=np.median)
    tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=22050, hop_length=hop,
                                            tightness=120, trim=False)
    beats = librosa.frames_to_time(frames, sr=22050, hop_length=hop)
    act = env / (env.max() + 1e-9)
    return dict(beats=np.asarray(beats, dtype=float), downbeats=np.array([], dtype=float),
                beat_act=act, downbeat_act=None, fps=FPS, source="fallback")
