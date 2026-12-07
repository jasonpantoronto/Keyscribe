"""Snap performed note times onto the notation grid."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .grid import Grid


@dataclass
class QNote:
    on: Fraction       # quarter-length offset from the start of the score
    off: Fraction
    pitch: int
    velocity: int
    t_on: float        # original time in seconds (for reference)
    t_off: float

    @property
    def dur(self) -> Fraction:
        return self.off - self.on


def _choose_subdivision(xs: np.ndarray, options: tuple[int, ...], triplet_option: int | None) -> int:
    """Pick the grid density for one beat given onset positions (fractional beats)."""
    base = options[0]
    if len(xs) == 0 or triplet_option is None:
        return base
    def err(s):
        q = np.round(xs * s) / s
        return np.abs(xs - q)
    e_base = err(base)
    e_tri = err(triplet_option)
    if len(xs) >= 2 and e_tri.sum() < 0.55 * e_base.sum() and e_tri.max() < 0.085:
        return triplet_option
    return base


def subdivision_plan(grid: Grid, detail: str = "full"):
    """Return (default subdivision per beat, alternative subdivision or None)."""
    if grid.compound or grid.subdivision == "ternary":
        # beat = dotted quarter (3 eighths); 16ths allowed in full detail
        return (6, None) if detail == "full" else (3, None)
    return (4, 3) if detail == "full" else (2, 3)


def quantize_positions(pos_on: np.ndarray, pos_off: np.ndarray, grid: Grid, detail: str = "full"):
    """Quantize beat positions (floats, from score start) to (num, den) fractions of beats."""
    base, alt = subdivision_plan(grid, detail)
    n_beats = int(np.ceil(max(pos_off.max() if len(pos_off) else 1, 1))) + 2
    # decide the grid per beat from the onsets that fall into it
    per_beat = np.full(n_beats + 1, base, dtype=int)
    if alt is not None and len(pos_on):
        beat_idx = np.floor(pos_on + 0.5 / base).astype(int)
        for k in np.unique(beat_idx):
            if 0 <= k < len(per_beat):
                xs = pos_on[beat_idx == k] - k
                per_beat[k] = _choose_subdivision(xs, (base,), alt)

    def snap(x):
        k = int(np.floor(x + 0.5 / base))
        k = min(max(k, 0), len(per_beat) - 1)
        s = int(per_beat[k])
        val = Fraction(int(round(x * s)), s)
        return val, s

    ons, offs = [], []
    for x0, x1 in zip(pos_on, pos_off):
        q0, s = snap(x0)
        q1, s1 = snap(x1)
        min_len = Fraction(1, s)
        if q1 - q0 < min_len:
            q1 = q0 + min_len
        ons.append(q0)
        offs.append(q1)
    return ons, offs, per_beat


def quantize_notes(notes: list[dict], grid: Grid, detail: str = "full") -> list[QNote]:
    if not notes:
        return []
    starts = np.array([n["start"] for n in notes], dtype=float)
    ends = np.array([max(n["end"], n["start"] + 0.02) for n in notes], dtype=float)
    pos_on = np.asarray(grid.beat_pos(starts)) + grid.pickup_beats
    pos_off = np.asarray(grid.beat_pos(ends)) + grid.pickup_beats
    # notes that started before the score origin are clipped to it
    pos_on = np.maximum(pos_on, 0.0)
    pos_off = np.maximum(pos_off, pos_on + 0.05)
    ons, offs, _ = quantize_positions(pos_on, pos_off, grid, detail)
    bq = grid.beat_ql
    out: dict[tuple, QNote] = {}
    for n, b0, b1 in zip(notes, ons, offs):
        on, off = b0 * bq, b1 * bq
        key = (on, n["pitch"])
        vel = int(n.get("velocity", 64))
        if key in out:
            q = out[key]
            q.off = max(q.off, off)
            q.velocity = max(q.velocity, vel)
            continue
        out[key] = QNote(on=on, off=off, pitch=int(n["pitch"]), velocity=vel,
                         t_on=float(n["start"]), t_off=float(n["end"]))
    result = sorted(out.values(), key=lambda q: (q.on, q.pitch))
    # same pitch must not overlap: cut the earlier note
    last: dict[int, QNote] = {}
    for q in result:
        prev = last.get(q.pitch)
        if prev is not None and prev.off > q.on:
            prev.off = q.on
        last[q.pitch] = q
    return [q for q in result if q.off > q.on]
