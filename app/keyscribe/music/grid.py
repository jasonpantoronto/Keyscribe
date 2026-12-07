"""Beat grid: tempo, meter, downbeats and the mapping from seconds to musical time."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np


@dataclass
class Grid:
    beats: list            # beat times in seconds (regular, extended over the whole piece)
    bar_start: int         # index in `beats` of the first beat of bar 1 (may be a pickup bar start)
    beats_per_bar: int
    pickup_beats: int      # beats in the pickup (anacrusis) bar, 0 if none
    ts_num: int
    ts_den: int
    compound: bool
    subdivision: str       # 'binary' or 'ternary'
    bpm: float             # tempo of the beat (dotted quarter in compound meters)
    source: str = "beat_this"
    notes: dict = field(default_factory=dict)

    # -- derived -------------------------------------------------------------------
    @property
    def beat_ql(self) -> Fraction:
        """Length of one beat in quarter notes."""
        if self.compound:
            return Fraction(3, 2)
        return Fraction(4, self.ts_den)

    @property
    def bar_ql(self) -> Fraction:
        return self.beat_ql * self.beats_per_bar

    @property
    def quarter_bpm(self) -> float:
        return self.bpm * float(self.beat_ql)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["beats"] = [round(float(b), 4) for b in self.beats]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Grid":
        d = dict(d)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    # -- time mapping ----------------------------------------------------------------
    def beat_pos(self, t):
        """Seconds -> beat position relative to the start of bar 1 (float or array)."""
        beats = np.asarray(self.beats, dtype=float)
        idx = np.arange(len(beats), dtype=float)
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        pos = np.interp(t_arr, beats, idx)
        # linear extrapolation outside the tracked range
        if len(beats) >= 2:
            ibi0 = beats[1] - beats[0]
            ibi1 = beats[-1] - beats[-2]
            lo = t_arr < beats[0]
            hi = t_arr > beats[-1]
            pos[lo] = (t_arr[lo] - beats[0]) / ibi0
            pos[hi] = len(beats) - 1 + (t_arr[hi] - beats[-1]) / ibi1
        pos = pos - (self.bar_start + self.pickup_beats)
        return pos if np.ndim(t) else float(pos[0])

    def time_of_beat(self, pos):
        """Beat position (relative to bar 1 downbeat) -> seconds."""
        beats = np.asarray(self.beats, dtype=float)
        idx = np.arange(len(beats), dtype=float)
        p = np.atleast_1d(np.asarray(pos, dtype=float)) + self.bar_start + self.pickup_beats
        t = np.interp(p, idx, beats)
        if len(beats) >= 2:
            ibi0 = beats[1] - beats[0]
            ibi1 = beats[-1] - beats[-2]
            lo = p < 0
            hi = p > len(beats) - 1
            t[lo] = beats[0] + p[lo] * ibi0
            t[hi] = beats[-1] + (p[hi] - (len(beats) - 1)) * ibi1
        return t if np.ndim(pos) else float(t[0])


# ----------------------------------------------------------------------------------------
# construction


def _regular_fill(b: np.ndarray) -> np.ndarray:
    out = [b[0]]
    med = float(np.median(np.diff(b)))
    for t in b[1:]:
        gap = t - out[-1]
        k = int(round(gap / med))
        if k >= 2 and gap > 1.55 * med:
            step = gap / k
            for j in range(1, k):
                out.append(out[-1] + step)
        out.append(t)
    return np.array(out)


def regularize(beats: np.ndarray) -> np.ndarray:
    b = np.unique(np.asarray(beats, dtype=float))
    if len(b) < 4:
        return b
    for _ in range(2):
        med = float(np.median(np.diff(b)))
        keep = [b[0]]
        for t in b[1:]:
            if t - keep[-1] < 0.55 * med:
                continue
            keep.append(t)
        b = _regular_fill(np.array(keep))
    return b


def extend_beats(b: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    """Extrapolate beats so they cover [t_min, t_max] (+1 beat of margin)."""
    if len(b) < 2:
        return b
    n = min(8, len(b) - 1)
    ibi_start = float(np.median(np.diff(b[: n + 1])))
    ibi_end = float(np.median(np.diff(b[-(n + 1):])))
    pre = []
    t = b[0] - ibi_start
    while t > t_min - ibi_start:
        pre.append(t)
        t -= ibi_start
    post = []
    t = b[-1] + ibi_end
    while t < t_max + 2 * ibi_end:
        post.append(t)
        t += ibi_end
    return np.concatenate([np.array(pre[::-1]), b, np.array(post)])


def synthetic_beats(t_end: float, bpm: float = 100.0) -> np.ndarray:
    step = 60.0 / bpm
    return np.arange(0.0, t_end + 2 * step, step)


def _activation_at(act, fps, times, radius=2):
    if act is None or len(act) == 0:
        return np.zeros(len(times))
    idx = np.clip(np.round(np.asarray(times) * fps).astype(int), 0, len(act) - 1)
    out = np.zeros(len(idx))
    for i, k in enumerate(idx):
        lo, hi = max(0, k - radius), min(len(act), k + radius + 1)
        out[i] = float(np.max(act[lo:hi]))
    return out


def _note_evidence(beats: np.ndarray, notes: list[dict]) -> np.ndarray:
    """Per-beat downbeat evidence from the transcription: bass onsets + harmonic change."""
    n = len(beats)
    if n < 2 or not notes:
        return np.zeros(n)
    starts = np.array([x["start"] for x in notes])
    pitches = np.array([x["pitch"] for x in notes])
    vel = np.array([x.get("velocity", 64) for x in notes], dtype=float)
    ibi = np.median(np.diff(beats))
    tol = 0.18 * ibi
    bass = np.zeros(n)
    chroma = np.zeros((n, 12))
    for i, t in enumerate(beats):
        near = np.abs(starts - t) < tol
        if near.any():
            low = pitches[near].min()
            bass[i] = (1.0 if low < 55 else 0.5) * (vel[near].max() / 127.0) + 0.15 * near.sum() ** 0.5
        end = beats[i + 1] if i + 1 < n else t + ibi
        span = (starts >= t - tol) & (starts < end - tol)
        for p, v in zip(pitches[span], vel[span]):
            chroma[i, p % 12] += v
    norm = np.linalg.norm(chroma, axis=1) + 1e-9
    c = chroma / norm[:, None]
    change = np.zeros(n)
    change[1:] = 1.0 - np.sum(c[1:] * c[:-1], axis=1)
    def z(x):
        s = x.std()
        return (x - x.mean()) / s if s > 1e-9 else x * 0
    return z(bass) + 0.7 * z(change)


def _subdivision(beats: np.ndarray, notes: list[dict]) -> str:
    if len(beats) < 4 or len(notes) < 8:
        return "binary"
    idx = np.arange(len(beats), dtype=float)
    pos = np.interp([x["start"] for x in notes], beats, idx)
    frac = pos - np.floor(pos)
    tol = 0.055
    def near(c):
        return np.abs(frac - c) < tol
    binary = (near(0.25) | near(0.5) | near(0.75)).sum()
    ternary = (near(1 / 3) | near(2 / 3)).sum()
    if ternary >= max(6, 0.08 * len(frac)) and ternary > 1.4 * binary:
        return "ternary"
    return "binary"


def build_grid(beat_info: dict, notes: list[dict], duration: float, overrides: dict | None = None) -> Grid:
    """Create the beat grid from tracker output + transcribed notes.

    overrides may contain: bpm (float), time_signature ('3/4'...), bar_offset (int beats).
    """
    overrides = overrides or {}
    raw = np.asarray(beat_info.get("beats", []), dtype=float)
    source = beat_info.get("source", "unknown")
    note_starts = [n["start"] for n in notes]
    t_first = min(note_starts) if note_starts else 0.0
    t_last = max((n["end"] for n in notes), default=duration)
    t_last = max(t_last, t_first + 1.0)

    if len(raw) < 4:
        beats = synthetic_beats(max(duration, t_last), 100.0)
        source = "constant"
    else:
        beats = regularize(raw)

    # tempo octave: keep the beat between ~50 and ~165 BPM for readable notation
    med = float(np.median(np.diff(beats)))
    bpm = 60.0 / med
    # the signal-processing fallback often locks onto the eighth-note pulse
    limit = 165 if source == "beat_this" else 135
    if bpm > limit and len(beats) >= 8:
        # use every other beat; choose the phase with stronger note evidence
        ev = _note_evidence(beats, notes)
        phase = 0 if ev[0::2].mean() >= ev[1::2].mean() else 1
        beats = beats[phase::2]
    elif bpm < 48:
        mids = (beats[:-1] + beats[1:]) / 2
        beats = np.sort(np.concatenate([beats, mids]))

    beats = extend_beats(beats, min(0.0, t_first), max(duration, t_last))
    med = float(np.median(np.diff(beats)))
    bpm = 60.0 / med

    subdivision = _subdivision(beats, notes)

    # ---- meter (beats per bar) and downbeat phase ----------------------------------
    down = np.asarray(beat_info.get("downbeats", []), dtype=float)
    fps = beat_info.get("fps", 50)
    act = beat_info.get("downbeat_act")
    act = np.asarray(act, dtype=float) if act is not None else None
    evidence = _note_evidence(beats, notes)
    if act is not None and len(act):
        a = _activation_at(act, fps, beats)
        s = a.std()
        evidence = evidence * 0.35 + ((a - a.mean()) / s if s > 1e-9 else a * 0) * 1.0
    elif len(down) >= 2:
        is_down = np.zeros(len(beats))
        for d in down:
            j = int(np.argmin(np.abs(beats - d)))
            if abs(beats[j] - d) < 0.25 * med:
                is_down[j] = 1.0
        evidence = evidence * 0.35 + (is_down - is_down.mean()) / (is_down.std() + 1e-9)

    # only consider the musical region
    lo = int(np.searchsorted(beats, t_first - 0.5 * med))
    hi = int(np.searchsorted(beats, t_last)) + 1
    region = np.arange(max(0, lo), min(len(beats), hi))
    candidates = {4: 0.12, 3: 0.0, 2: -0.10}
    if len(down) >= 3:
        counts = []
        for d0, d1 in zip(down[:-1], down[1:]):
            counts.append(int(round((d1 - d0) / med)))
        counts = [c for c in counts if 2 <= c <= 7]
        if counts:
            vals, freq = np.unique(counts, return_counts=True)
            mode = int(vals[np.argmax(freq)])
            if freq.max() >= 0.5 * len(counts):
                candidates[mode] = candidates.get(mode, 0.0) + 0.6
    best = None
    for bpb, prior in candidates.items():
        for phase in range(bpb):
            sel = region[(region - phase) % bpb == 0]
            if len(sel) == 0:
                continue
            other = region[(region - phase) % bpb != 0]
            score = evidence[sel].mean() - (evidence[other].mean() if len(other) else 0.0) + prior
            if best is None or score > best[0]:
                best = (score, bpb, phase)
    _, bpb, phase = best if best else (0, 4, 0)

    ts = overrides.get("time_signature")
    compound = subdivision == "ternary" and bpb in (2, 3, 4)
    if ts:
        num, den = (int(x) for x in str(ts).split("/"))
        compound = den == 8 and num % 3 == 0 and num > 3
        new_bpb = num // 3 if compound else num
        if new_bpb != bpb:
            phase = phase % new_bpb
            bpb = new_bpb
        ts_num, ts_den = num, den
    elif compound:
        ts_num, ts_den = bpb * 3, 8
    else:
        ts_num, ts_den = bpb, 4
    if compound:
        subdivision = "ternary"

    bar_offset = int(overrides.get("bar_offset") or 0)
    phase = (phase + bar_offset) % bpb

    # first downbeat at or before the first note
    first_note_beat = int(np.floor(np.interp(t_first, beats, np.arange(len(beats))) + 0.25))
    first_down = phase + ((first_note_beat - phase) // bpb) * bpb
    while first_down > first_note_beat:
        first_down -= bpb
    pickup = 0
    # if the music starts in the second half of the bar, treat the start as a pickup
    offset_in_bar = first_note_beat - first_down
    if offset_in_bar > 0 and offset_in_bar >= bpb / 2:
        pickup = bpb - offset_in_bar
        bar_start = first_note_beat
    else:
        bar_start = first_down
    if bar_start < 0:
        # prepend beats so indices stay valid
        extra = -bar_start
        step = beats[1] - beats[0]
        beats = np.concatenate([beats[0] - step * np.arange(extra, 0, -1), beats])
        bar_start = 0

    if overrides.get("bpm"):
        # The user forced a tempo: keep the tracked positions (for alignment with the
        # recording) but report the requested marking.
        bpm = float(overrides["bpm"])

    return Grid(beats=[float(x) for x in beats], bar_start=int(bar_start), beats_per_bar=int(bpb),
                pickup_beats=int(pickup), ts_num=int(ts_num), ts_den=int(ts_den), compound=bool(compound),
                subdivision=subdivision, bpm=float(round(bpm, 1)), source=source)
