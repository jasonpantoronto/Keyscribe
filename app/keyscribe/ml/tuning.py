"""How far a recording's tuning is from concert pitch (A = 440 Hz), and transcribing it anyway.

The transcription models were trained on well-tuned concert grands. A home piano that has gone
flat, a recording that was sped up or slowed down, or a song tuned to A = 432 or 444 Hz sits
between the keys the models know, and they start missing notes: on our benchmark a piano 30 cents
flat loses 4 to 5% of its notes and one 45 cents off over 90% (docs/ACCURACY.md). So the tuning is measured first, and a
recording that is clearly off is resampled to concert pitch for the transcribers (which makes it a
little faster or slower, by under 3%); the note times are scaled back afterwards.

Measuring: spectral peaks between 110 and 1100 Hz (where a piano's partials are nearly harmonic),
each peak's distance from the nearest equal-tempered pitch, and the circular mean of those
distances weighted by loudness.
"""
from __future__ import annotations

import numpy as np

SR = 22050
NFFT = 8192
HOP = 4096
F_LO, F_HI = 110.0, 1100.0
THRESHOLD = 12.0        # cents: below this the recording is left alone
MIN_CONFIDENCE = 0.3    # ...as is a recording whose peaks do not agree on a tuning


def estimate_tuning(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """(cents, confidence). cents in [-50, 50): how far above (+) or below (-) concert pitch the
    recording is. confidence in 0..1: how sharply the peaks agree (0 = no pitched content)."""
    from ..audio_io import resample

    x = audio.mean(0) if audio.ndim == 2 else audio
    x = resample(np.asarray(x, dtype=np.float32), sr, SR)
    if len(x) < NFFT * 2:
        return 0.0, 0.0
    n = 1 + (len(x) - NFFT) // HOP
    n = min(n, 1500)                                    # about four and a half minutes is plenty
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    win = np.hanning(NFFT).astype(np.float32)
    mag = np.abs(np.fft.rfft(x[idx] * win, axis=1)).astype(np.float32)
    lo, hi = int(F_LO * NFFT / SR), int(F_HI * NFFT / SR)
    m = mag[:, lo - 1:hi + 2]
    c = m[:, 1:-1]
    peak = (c > m[:, :-2]) & (c >= m[:, 2:]) & (c > 0.05 * c.max(axis=1, keepdims=True) + 1e-9)
    fr, k = np.nonzero(peak)
    if len(k) < 50:
        return 0.0, 0.0
    a, b, d = np.log(m[fr, k] + 1e-9), np.log(c[fr, k] + 1e-9), np.log(m[fr, k + 2] + 1e-9)
    off = 0.5 * (a - d) / (a - 2 * b + d - 1e-12)       # parabolic refinement of the peak position
    f = (k + lo + np.clip(off, -0.5, 0.5)) * SR / NFFT
    dev = 12 * np.log2(f / 440.0)
    dev = dev - np.round(dev)                           # semitones from the nearest pitch, -0.5..0.5
    w = c[fr, k]
    z = np.sum(w * np.exp(2j * np.pi * dev)) / (np.sum(w) + 1e-12)
    return float(np.angle(z) / (2 * np.pi) * 100.0), float(np.abs(z))


def to_concert_pitch(audio: np.ndarray, sr: int, cents: float) -> tuple[np.ndarray, float]:
    """Resample so that the music sounds ``cents`` lower (bringing it to concert pitch).
    Returns (audio, k): a time t in the result is k * t in the original."""
    from fractions import Fraction

    from scipy.signal import resample_poly

    ratio = Fraction(2.0 ** (cents / 1200.0)).limit_denominator(600)   # > 1: the recording is sharp
    if ratio == 1:
        return audio, 1.0
    # a sharp recording is stretched (more samples, played at the same rate: lower and slower)
    out = resample_poly(audio, ratio.numerator, ratio.denominator, axis=-1).astype(np.float32)
    return out, float(ratio.denominator / ratio.numerator)
