"""How clearly a given piano key is struck at a given moment, measured straight from the audio.

This is not a transcriber. It answers one question for a candidate note: "does the spectrum show
this pitch's overtones appearing at this moment?" The repetition check (music/consistency.py)
asks it at the same spot of several repeats of a passage: a note the transcriber missed in one
repeat, but that sounds there as clearly as in the others, is put back; a note it found in only
one repeat that does not sound there is dropped. The mix check (ml/fusion.py) uses it too.

Method, for a pitch p at time t: a 0.15 s spectrum just after t and a 0.07 s one just before it
(16k-point FFTs). For each of the first six overtones of p (with the slight
stretch of piano strings), the level just after t must stand out (a) above the level just before
t (a new attack, not a note still ringing) and (b) above the spectrum a quarter tone either side
(a peak at this pitch, not the broadband thump of a neighbouring key). The smaller of the two
gains, averaged over the overtones, is the strength, capped by the average over the odd overtones
alone (the even ones are shared with the note an octave higher). In our benchmark: about 0.5 for
a played note and 0.1 where nothing starts; real notes against neighbouring keys AUC 0.93, against
the octave below a played note 0.89, against other moments 0.90. (A frame-wise onset measure we
tried first could not tell a note from its neighbour at all, AUC 0.4.) A note an octave above a
played one cannot be told apart this way (AUC 0.5): every overtone it has, the lower note has too.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 22050
WIN = 0.15          # the spectrum after the moment
WIN_BEFORE = 0.07   # ...and before it (short, so an earlier note of the same key is not in it)
GAP = 0.012
NFFT = 16384
HARMONICS = 6


class NoteEvidence:
    def __init__(self, audio: np.ndarray, sr: int, cents: float = 0.0):
        """cents: the recording's tuning relative to concert pitch (ml/tuning.py)."""
        self.tune = 2.0 ** (float(cents or 0.0) / 1200.0)
        from ..audio_io import resample

        x = audio.mean(0) if audio.ndim == 2 else audio
        self.x = resample(np.asarray(x, dtype=np.float32), sr, SR)
        self.n = int(WIN * SR)
        self.nb = int(WIN_BEFORE * SR)
        self.gap = int(GAP * SR)
        self.win = np.hanning(self.n).astype(np.float32)
        self.win_b = np.hanning(self.nb).astype(np.float32)
        # a steady tone must read the same in both windows: scale by the window sums
        self.scale_b = float(self.win.sum() / self.win_b.sum())
        self._cache: dict[tuple, np.ndarray] = {}

    def _spec(self, a: int, before: bool = False) -> np.ndarray:
        key = (a, before)
        m = self._cache.get(key)
        if m is not None:
            return m
        n, win = (self.nb, self.win_b) if before else (self.n, self.win)
        lo, hi = max(0, a), min(len(self.x), a + n)
        seg = np.zeros(n, dtype=np.float32)
        if hi > lo:
            seg[lo - a:hi - a] = self.x[lo:hi]
        mag = np.abs(np.fft.rfft(seg * win, NFFT)) * (self.scale_b if before else 1.0)
        m = np.log1p(1000.0 * mag).astype(np.float32)
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = m
        return m

    @staticmethod
    def _at(m: np.ndarray, f: np.ndarray) -> np.ndarray:
        b = f / (SR / NFFT)
        lo = np.clip(np.floor(b).astype(int), 0, len(m) - 2)
        fr = np.clip(b - lo, 0.0, 1.0)
        return m[lo] * (1 - fr) + m[lo + 1] * fr

    def strength(self, pitch: int, t: float) -> float:
        i = int(round(t * SR))
        after = self._spec(i + self.gap)
        before = self._spec(i - self.gap - self.nb, before=True)
        f0 = 440.0 * self.tune * 2 ** ((int(pitch) - 69) / 12)
        beta = 1e-4 * min(3.0, max(0.3, (int(pitch) - 20) / 30.0))
        h = np.arange(1, HARMONICS + 1)
        fh = f0 * h * np.sqrt(1 + beta * h * h)
        ok = fh < SR / 2 - 300
        if not ok.any():
            return 0.0
        fh, h = fh[ok], h[ok]
        w = 1.0 / np.sqrt(h)
        near = [2 ** (c / 12) for c in (-0.2, -0.1, 0.0, 0.1, 0.2)]
        pa = np.max([self._at(after, fh * c) for c in near], axis=0)
        pb = np.max([self._at(before, fh * c) for c in near], axis=0)
        base = 0.5 * (self._at(after, fh * 2 ** (-0.5 / 12)) + self._at(after, fh * 2 ** (0.5 / 12)))
        gain = np.minimum(np.clip(pa - base, 0, None), np.clip(pa - pb, 0, None))
        every = float(np.sum(w * gain) / np.sum(w))
        # the even overtones are shared with the note an octave up: the odd ones must agree too
        odd = h % 2 == 1
        return min(every, 1.5 * float(np.sum((w * gain)[odd]) / np.sum(w[odd])))


def from_file(path, cents: float = 0.0) -> NoteEvidence | None:
    """Evidence for a saved audio file (e.g. the project's audio/piano.flac), or None."""
    try:
        from ..audio_io import read_audio

        p = Path(path)
        if not p.exists():
            return None
        return NoteEvidence(read_audio(p), 44100, cents)
    except Exception:
        return None


def strength(ev: NoteEvidence | None, pitch: int, t: float) -> float:
    """Strength of ``pitch`` starting at ``t`` seconds (0 without evidence)."""
    if ev is None:
        return 0.0
    return ev.strength(pitch, t)
