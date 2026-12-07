"""Vocal melody: pitch tracking with CREPE and note segmentation driven by sung syllables."""
from __future__ import annotations

import logging
import math

import numpy as np

from .runtime import free_memory, get_device

log = logging.getLogger("keyscribe.melody")

HOP_S = 0.01  # 10 ms frames


def track_pitch(vocals: np.ndarray, sr: int, device_pref: str = "auto", progress=None) -> dict:
    """Return f0 (MIDI float, NaN when unvoiced), periodicity and RMS per 10 ms frame."""
    import torch
    import torchcrepe

    from ..audio_io import resample

    mono = vocals.mean(0) if vocals.ndim == 2 else vocals
    x = resample(mono.astype(np.float32), sr, 16000)
    device = get_device(device_pref)
    n_frames = len(x) // 160 + 1
    rms = _frame_rms(x, 160, 640)
    if np.max(rms) < 1e-4:
        return dict(f0=np.full(n_frames, np.nan), periodicity=np.zeros(n_frames), rms=rms)
    audio = torch.from_numpy(x)[None]
    batch = 2048 if device.type == "cuda" else 512
    chunk = 16000 * 30
    f0s, pers = [], []
    total = max(1, math.ceil(len(x) / chunk))
    with torch.inference_mode():
        for i in range(total):
            seg = audio[:, i * chunk:(i + 1) * chunk]
            if seg.shape[1] < 1024:
                seg = torch.nn.functional.pad(seg, (0, 1024 - seg.shape[1]))
            f0, per = torchcrepe.predict(seg, 16000, hop_length=160, fmin=60.0, fmax=1100.0, model="full",
                                         decoder=torchcrepe.decode.viterbi, return_periodicity=True,
                                         batch_size=batch, device=device, pad=True)
            f0s.append(f0[0].cpu().numpy())
            pers.append(per[0].cpu().numpy())
            if progress:
                progress((i + 1) / total)
    f0 = np.concatenate(f0s)[:n_frames]
    per = np.concatenate(pers)[:n_frames]
    per = _median(per, 3)
    rms = rms[:len(f0)]
    if len(rms) < len(f0):
        rms = np.pad(rms, (0, len(f0) - len(rms)))
    peak_db = 20 * np.log10(np.max(rms) + 1e-9)
    db = 20 * np.log10(rms + 1e-9)
    voiced = (per > 0.45) & (db > max(-50.0, peak_db - 38.0))
    midi = 69 + 12 * np.log2(np.maximum(f0, 1e-3) / 440.0)
    midi[~voiced] = np.nan
    free_memory()
    return dict(f0=midi, periodicity=per, rms=rms)


def _frame_rms(x, hop, win):
    n = len(x) // hop + 1
    pad = np.pad(x, (win // 2, win // 2))
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        seg = pad[i * hop:i * hop + win]
        out[i] = math.sqrt(float(np.mean(seg * seg))) if len(seg) else 0.0
    return out


def _median(a, k):
    if len(a) < k:
        return a
    pad = k // 2
    p = np.pad(a, (pad, pad), mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    return np.median(sliding_window_view(p, k), axis=1)


def _nanmedian_filter(a, k):
    if len(a) < k:
        return a
    pad = k // 2
    p = np.pad(a, (pad, pad), mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(sliding_window_view(p, k), axis=1)


def tuning_offset(f0: np.ndarray) -> float:
    v = f0[~np.isnan(f0)]
    if len(v) < 50:
        return 0.0
    dev = v - np.round(v)
    # circular mean of deviations in [-0.5, 0.5)
    ang = dev * 2 * np.pi
    return float(np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi))


def _segments_in(f0, a, b, offset, min_frames=10):
    """Stable-pitch segments of the contour between frames a..b. Returns [(fa, fb, midi)]."""
    seg = f0[a:b]
    if len(seg) == 0:
        return []
    sm = _nanmedian_filter(seg, 7) - offset
    q = np.round(sm)
    out = []
    i = 0
    n = len(q)
    while i < n:
        if np.isnan(q[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and (q[j + 1] == q[i]):
            j += 1
        out.append([a + i, a + j + 1, int(q[i])])
        i = j + 1
    # merge short wobbles into neighbours
    merged = []
    for s in out:
        if merged and (s[1] - s[0] < min_frames) and abs(s[2] - merged[-1][2]) <= 2:
            merged[-1][1] = s[1]
            continue
        if merged and merged[-1][1] - merged[-1][0] < min_frames and abs(s[2] - merged[-1][2]) <= 2:
            merged[-1][1], merged[-1][2] = s[1], s[2]
            continue
        if merged and merged[-1][2] == s[2] and s[0] - merged[-1][1] < 6:
            merged[-1][1] = s[1]
            continue
        merged.append(s)
    return [tuple(m) for m in merged if m[1] - m[0] >= max(3, min_frames // 2)]


def _pitch_near(f0, t, offset, radius=0.6):
    a = max(0, int((t - radius) / HOP_S))
    b = min(len(f0), int((t + radius) / HOP_S))
    v = f0[a:b]
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return None
    return int(round(float(np.median(v)) - offset))


def notes_from_syllables(pitch: dict, syllables: list[dict]) -> list[dict]:
    """Create vocal notes, one or more per sung syllable (melismas become extra notes).

    syllables: [{start, end, text, syllabic}] in seconds.
    Returns notes: [{start, end, pitch, lyric, syllabic, extend}]
    """
    f0 = pitch["f0"]
    off = tuning_offset(f0)
    notes = []
    last_pitch = None
    for k, syl in enumerate(syllables):
        a = max(0, int(syl["start"] / HOP_S))
        b = min(len(f0), max(a + 1, int(syl["end"] / HOP_S)))
        segs = _segments_in(f0, a, b, off)
        if not segs:
            p = _pitch_near(f0, (syl["start"] + syl["end"]) / 2, off) or last_pitch
            if p is None:
                continue
            notes.append(dict(start=syl["start"], end=max(syl["end"], syl["start"] + 0.12), pitch=p,
                              lyric=syl["text"], syllabic=syl.get("syllabic", "single"), extend=False))
            last_pitch = p
            continue
        # the first sung segment starts at the syllable onset (consonants are unvoiced)
        first = True
        for (fa, fb, p) in segs:
            s = syl["start"] if first else fa * HOP_S
            e = fb * HOP_S if (fa, fb, p) != segs[-1] else max(fb * HOP_S, syl["end"])
            notes.append(dict(start=s, end=e, pitch=int(p), lyric=syl["text"] if first else None,
                              syllabic=syl.get("syllabic", "single") if first else None, extend=False))
            first = False
            last_pitch = p
        if len(segs) > 1:
            # mark the melisma extender on the syllable's first note
            for n in reversed(notes):
                if n["lyric"] is not None:
                    n["extend"] = syl.get("syllabic", "single") in ("single", "end")
                    break
    # no overlaps, keep order
    notes.sort(key=lambda n: n["start"])
    for i in range(len(notes) - 1):
        if notes[i]["end"] > notes[i + 1]["start"]:
            notes[i]["end"] = notes[i + 1]["start"]
    return [n for n in notes if n["end"] - n["start"] > 0.03]


def notes_without_lyrics(pitch: dict, min_dur: float = 0.2) -> list[dict]:
    """Melody notes from the pitch contour alone (used when no words are found)."""
    f0 = pitch["f0"]
    off = tuning_offset(f0)
    segs = _segments_in(f0, 0, len(f0), off, min_frames=12)
    notes = []
    for fa, fb, p in segs:
        s, e = fa * HOP_S, fb * HOP_S
        if e - s >= min_dur:
            notes.append(dict(start=s, end=e, pitch=int(p), lyric=None, syllabic=None, extend=False))
    return notes


def vocal_activity(pitch: dict) -> float:
    """Fraction of frames that are voiced (used to decide whether a song has vocals)."""
    f0 = pitch["f0"]
    return float(np.mean(~np.isnan(f0))) if len(f0) else 0.0
