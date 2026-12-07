"""Singing for the voice + piano benchmark.

``sing_world`` turns real recorded speech (two LibriSpeech utterances, CC BY 4.0) into singing with
the WORLD vocoder: each sung note takes the next syllable of the speech, keeps its consonant and
vowel colour, stretches the vowel to the note length and replaces the speaking pitch with the
melody (glides, vibrato, small drifts). Because the voice timbre, consonants and breath are real,
a vocal separation model treats it as a singer, so separation leaves realistic artefacts and
leftover voice in the accompaniment, which is what the benchmark measures.

``sing`` is a fallback additive synthesizer (vowel formants on a glottal source). Separation models
do not recognise it as a voice, so it is only used when pyworld or the speech files are missing.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

SR = 44100

# vowel formants (Hz) and bandwidths, roughly for a female voice; male voices scale them by 0.85
VOWELS = {
    "a": ((800, 1150, 2900, 3900), (80, 90, 120, 130)),
    "e": ((400, 1600, 2700, 3300), (60, 80, 120, 150)),
    "i": ((350, 1700, 2700, 3700), (50, 100, 120, 150)),
    "o": ((450, 800, 2830, 3800), (70, 80, 100, 130)),
    "u": ((325, 700, 2700, 3800), (50, 60, 170, 180)),
}
FORMANT_GAIN_DB = (0, -6, -14, -20)


def _resonator(x: np.ndarray, f: float, bw: float) -> np.ndarray:
    r = np.exp(-np.pi * bw / SR)
    th = 2 * np.pi * f / SR
    a = [1.0, -2 * r * np.cos(th), r * r]
    b = [1 - r]  # roughly unity gain at the centre frequency
    return lfilter(b, a, x)


def _formants(x: np.ndarray, vowel: str, scale: float) -> np.ndarray:
    fs, bws = VOWELS[vowel]
    y = np.zeros_like(x)
    for f, bw, g in zip(fs, bws, FORMANT_GAIN_DB):
        y += (10 ** (g / 20)) * _resonator(x, f * scale, bw)
    return y


def sing(notes: list[dict], duration: float, seed: int = 0, male: bool = False) -> np.ndarray:
    """notes: [{start, end, pitch, lyric?}] -> mono float32 audio of ``duration`` seconds."""
    rng = np.random.default_rng(seed)
    n_total = int(duration * SR) + SR
    out = np.zeros(n_total, dtype=np.float64)
    notes = sorted(notes, key=lambda n: n["start"])
    scale = 0.85 if male else 1.0
    vowel_cycle = list("aeoiau")
    prev_hz = None
    prev_end = -1.0
    for k, n in enumerate(notes):
        t0, t1 = float(n["start"]), float(n["end"])
        if t1 - t0 < 0.05:
            continue
        hz = 440.0 * 2 ** ((n["pitch"] - 69) / 12)
        pad = 0.07
        a0 = max(0, int((t0 - 0.01) * SR))
        a1 = min(n_total, int((t1 + pad) * SR))
        m = a1 - a0
        t = np.arange(m) / SR
        # pitch contour: glide from the previous note when legato, vibrato after a short delay
        f = np.full(m, hz)
        if prev_hz is not None and t0 - prev_end < 0.08:
            glide = np.exp(-t / 0.035)
            f = hz * (prev_hz / hz) ** glide
        vib_rate = 5.3 + 0.5 * rng.random()
        vib_depth = np.clip((t - 0.22) / 0.3, 0, 1) * (0.25 + 0.15 * rng.random())  # semitones
        jitter = np.cumsum(rng.normal(0, 0.002, m))
        jitter -= np.convolve(jitter, np.ones(2205) / 2205, mode="same")
        f = f * 2 ** ((vib_depth * np.sin(2 * np.pi * vib_rate * t) + jitter) / 12)
        phase = 2 * np.pi * np.cumsum(f) / SR
        kmax = int(min(40, 9000 / hz))
        src = np.zeros(m)
        for h in range(1, kmax + 1):
            src += np.sin(h * phase) / h ** 1.05
        src += rng.normal(0, 0.03, m)  # aspiration
        lyric = (n.get("lyric") or "").lower()
        vowel = next((c for c in lyric if c in VOWELS), vowel_cycle[k % len(vowel_cycle)])
        y = _formants(src, vowel, scale)
        # amplitude envelope with a soft attack and release
        env = np.minimum(1.0, t / 0.04) * np.clip((t1 + pad - (a0 / SR + t)) / pad, 0, 1)
        env *= 0.85 + 0.15 * np.cos(2 * np.pi * 0.7 * t)  # slow swell
        y *= env * (0.8 + 0.25 * rng.random())
        # consonant burst at most syllable starts
        if rng.random() < 0.7 and (t0 - prev_end) > 0.02:
            nb = int(0.045 * SR)
            burst = rng.normal(0, 1, nb) * np.hanning(nb)
            burst = burst - lfilter([1.0], [1.0, -0.95], burst) * 0.9  # high-pass-ish
            b0 = max(0, int((t0 - 0.035) * SR))
            out[b0:b0 + nb] += 0.06 * burst[: max(0, min(nb, n_total - b0))]
        out[a0:a1] += y
        prev_hz, prev_end = hz, t1
    peak = np.max(np.abs(out)) or 1.0
    return (out / peak * 0.8).astype(np.float32)[: int(duration * SR)]


# --------------------------------------------------------------------------------------------
# WORLD: speech syllables re-sung on the melody

def _speech_units(path, fs_target=22050):
    import pyworld as pw
    import soundfile as sf

    x, fs = sf.read(str(path), dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != fs_target:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(fs, fs_target)
        x = resample_poly(x, fs_target // g, fs // g)
        fs = fs_target
    period = 5.0
    f0, t = pw.harvest(x, fs, frame_period=period, f0_floor=70, f0_ceil=500)
    sp = pw.cheaptrick(x, f0, t, fs)
    ap = pw.d4c(x, f0, t, fs)
    voiced = f0 > 0
    units = []
    i, n = 0, len(f0)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        if (j - i) * period >= 90:
            lead = max(0, i - 12)  # up to 60 ms of the consonant before the vowel
            units.append((lead, i, j))
        i = j
    return {"sp": sp, "ap": ap, "f0": f0, "units": units, "fs": fs, "period": period}


def sing_world(notes: list[dict], duration: float, speech_files, seed: int = 0, male: bool = False,
               out_sr: int = SR) -> np.ndarray:
    import pyworld as pw

    rng = np.random.default_rng(seed)
    banks = [_speech_units(p) for p in speech_files]
    bank = banks[0] if not male or len(banks) == 1 else banks[1]
    fs, period = bank["fs"], bank["period"]
    n_frames = int(duration * 1000 / period) + 1
    sp_dim = bank["sp"].shape[1]
    f0 = np.zeros(n_frames)
    sp = np.tile(bank["sp"].min(0) * 0.01, (n_frames, 1))
    ap = np.ones((n_frames, sp_dim))
    units = bank["units"]
    notes = sorted(notes, key=lambda n: n["start"])
    k = int(rng.integers(len(units)))
    prev_hz, prev_end = None, -1.0
    for n in notes:
        t0, t1 = float(n["start"]), float(n["end"])
        if t1 - t0 < 0.06:
            continue
        lead, v0, v1 = units[k % len(units)]
        k += 1
        hz = 440.0 * 2 ** ((n["pitch"] - 69) / 12)
        a = int(t0 * 1000 / period)
        b = min(n_frames, int(t1 * 1000 / period))
        if b <= a:
            continue
        # consonant: natural speed, just before the beat
        cons = v0 - lead
        if cons and t0 - prev_end > 0.04:
            c0 = max(0, a - cons)
            m = a - c0
            sp[c0:a] = bank["sp"][v0 - m:v0]
            ap[c0:a] = bank["ap"][v0 - m:v0]
            f0[c0:a] = 0.0
        # vowel: stretched over the note (edges at natural speed, the middle held)
        length = b - a
        src = np.arange(v0, v1)
        if len(src) >= length:
            idx = src[:length]
        else:
            edge = min(len(src) // 3, length // 3)
            mid = np.linspace(v0 + edge, v1 - 1 - edge, max(1, length - 2 * edge)).round().astype(int)
            idx = np.concatenate([src[:edge], mid, src[len(src) - edge:]])[:length]
        sp[a:b] = bank["sp"][idx]
        ap[a:b] = bank["ap"][idx]
        tt = np.arange(length) * period / 1000.0
        cont = np.full(length, hz)
        if prev_hz is not None and t0 - prev_end < 0.08:
            cont = hz * (prev_hz / hz) ** np.exp(-tt / 0.04)
        depth = np.clip((tt - 0.25) / 0.35, 0, 1) * (0.2 + 0.15 * rng.random())
        rate = 5.2 + 0.6 * rng.random()
        drift = np.cumsum(rng.normal(0, 0.004, length))
        f0[a:b] = cont * 2 ** ((depth * np.sin(2 * np.pi * rate * tt) + drift) / 12)
        # release: let the vowel die over 50 ms
        rel = min(10, n_frames - b)
        if rel > 0:
            sp[b:b + rel] = bank["sp"][idx[-1]] * np.linspace(1, 0.01, rel)[:, None]
            ap[b:b + rel] = bank["ap"][idx[-1]]
            f0[b:b + rel] = f0[b - 1]
        prev_hz, prev_end = hz, t1
    y = pw.synthesize(f0, np.ascontiguousarray(sp), np.ascontiguousarray(ap), fs, period)
    from scipy.signal import resample_poly

    y = resample_poly(y, out_sr // 50, fs // 50) if fs != out_sr else y
    y = y[: int(duration * out_sr)]
    y = np.pad(y, (0, max(0, int(duration * out_sr) - len(y))))
    peak = np.max(np.abs(y)) or 1.0
    return (y / peak * 0.8).astype(np.float32)
