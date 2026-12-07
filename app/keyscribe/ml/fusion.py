"""Fuse the transcription of the separated accompaniment with a transcription of the original mix.

Taking the singer out of a song leaves the piano track slightly muffled, and the transcriber then
writes down what the muffled track sounds like: a soft inner note goes missing, a smeared chord
gains a neighbour. The original mix still has the piano at full quality, but the singer is in it
too. So the two transcriptions fail in different ways:

* a note found in both is almost certainly right;
* a note found only in the mix is either a piano note the separation damaged, or the singer
  (or one of her overtones) mistaken for a piano note. The vocal pitch contour tells the two
  apart: a note that sits on the sung pitch, or an octave/twelfth above it, while she sings is
  the voice. Anything else that the mix found clearly is put back;
* a note found only in the accompaniment is kept, unless it sits on the sung pitch, was played
  softly, and the mix (where the piano is undamaged) has no attack there: that is singing that
  leaked through the separation.

This is written for songs with one singer and a piano, the case Keyscribe is made for. It is an
experimental option ("Recover muffled notes" in the Adjust panel), off by default: on our voice +
piano benchmark (tests/bench_vp.py, docs/ACCURACY.md) the separated piano was clean enough that
the check never found a note the separated track had lost, and every note it added was wrong.
The settings below are cautious (note F1 98.59 with the check against 98.64 without it); real
recordings, where the separation muffles the piano more, are what it is for.
"""
from __future__ import annotations

import numpy as np

HOP_S = 0.01            # pitch contour frame (ml/melody.py)
ONSET_TOL = 0.05
# relations (in semitones above the sung pitch) at which a transcriber hears the voice:
# the fundamental and its 2nd, 3rd and 4th harmonics
VOICE_REL = (0, 12, 19, 24)

PARAMS = {
    "restore_vel": 30,       # a mix-only note this loud (Transkun velocity) or louder is put back...
    "restore_acc_ev": 0.8,   # ...if it is struck in the separated track at least this clearly (vs. typical)
    "voice_frac": 0.4,       # share of a note's first 150 ms that must sit on the voice to be "the voice"
    "voice_near": 1.2,       # how close (semitones) to the sung pitch or its overtones counts as on the voice
    "ghost": (12, 24),       # reject a mix-only note this far above a note of the separated track
    "bleed_vel": 40,         # an accompaniment-only note on the voice softer than this...
    "bleed_mix_ev": 0.4,     # ...whose attack in the mix is weaker than this (relative) is leakage
}


def _match(a: list[dict], b: list[dict], tol: float = ONSET_TOL):
    """Greedy one-to-one matching of notes with equal pitch and onsets within ``tol``.
    Returns (pairs [(i, j)], a_only [i], b_only [j])."""
    by_pitch: dict[int, list[int]] = {}
    for j, n in enumerate(b):
        by_pitch.setdefault(int(n["pitch"]), []).append(j)
    used = set()
    pairs = []
    a_only = []
    for i in sorted(range(len(a)), key=lambda k: a[k]["start"]):
        n = a[i]
        best = None
        for j in by_pitch.get(int(n["pitch"]), ()):
            if j in used:
                continue
            d = abs(float(b[j]["start"]) - float(n["start"]))
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best is None:
            a_only.append(i)
        else:
            used.add(best[1])
            pairs.append((i, best[1]))
    b_only = [j for j in range(len(b)) if j not in used]
    return pairs, a_only, b_only


def voice_share(f0: np.ndarray | None, start: float, end: float, pitch: int,
                rels=VOICE_REL, span: float = 0.15, tol: float = 0.6) -> float:
    """Share of the frames in the first ``span`` seconds of a note in which the singer's pitch
    (or one of ``rels`` above it) is on the note's pitch."""
    if f0 is None or not len(f0):
        return 0.0
    a = max(0, int(start / HOP_S))
    b = min(len(f0), max(a + 1, int(min(end, start + span) / HOP_S) + 1))
    seg = f0[a:b]
    if not len(seg):
        return 0.0
    hit = np.zeros(len(seg), dtype=bool)
    ok = ~np.isnan(seg)
    for r in rels:
        hit |= ok & (np.abs(np.where(ok, seg, -99) + r - pitch) < tol)
    return float(hit.mean())


def _ev_strength(ev, pitch, t):
    from .evidence import strength

    return max(strength(ev, pitch, t + d) for d in (-0.02, 0.0, 0.02))


def _typical(ev, notes) -> float | None:
    """How clearly the notes both transcriptions agree on are struck (the yardstick for the rest)."""
    if ev is None or not notes:
        return None
    step = max(1, len(notes) // 300)
    vals = [_ev_strength(ev, n["pitch"], n["start"]) for n in notes[::step]]
    v = float(np.median(vals)) if vals else 0.0
    return v if v > 0 else None


def fuse(acc: list[dict], mix: list[dict], f0: np.ndarray | None, ev_mix=None,
         params: dict | None = None, stats: dict | None = None, ev_acc=None) -> list[dict]:
    """Combine accompaniment notes ``acc`` (the primary transcription) with mix notes ``mix``.

    ``f0`` is the vocal contour in MIDI numbers per 10 ms (NaN when not singing); ``ev_mix`` and
    ``ev_acc`` the note evidence (ml/evidence.py) of the mix and of the separated track."""
    p = dict(PARAMS, **(params or {}))
    pairs, acc_only, mix_only = _match(acc, mix)
    out = [dict(acc[i]) for i, _ in pairs]
    kept_acc = dropped_acc = restored = rejected = 0
    agreed = [acc[i] for i, _ in pairs]
    ref = _typical(ev_mix, agreed)
    ref_acc = _typical(ev_acc, agreed) if p["restore_acc_ev"] > 0 else None
    for i in acc_only:
        n = acc[i]
        on_voice = voice_share(f0, n["start"], n["end"], n["pitch"], rels=(0, 12)) >= p["voice_frac"]
        if on_voice and int(n.get("velocity", 64)) < p["bleed_vel"]:
            weak = True
            if ev_mix is not None and ref:
                weak = _ev_strength(ev_mix, n["pitch"], n["start"]) < p["bleed_mix_ev"] * ref
            if weak:
                dropped_acc += 1
                continue
        out.append(dict(n))
        kept_acc += 1
    by_pitch: dict[int, list[dict]] = {}
    for o in out:
        by_pitch.setdefault(int(o["pitch"]), []).append(o)
    for j in mix_only:
        n = mix[j]
        pitch, t = int(n["pitch"]), float(n["start"])
        if int(n.get("velocity", 64)) < p["restore_vel"]:
            rejected += 1
            continue
        if voice_share(f0, t, n["end"], pitch, tol=p["voice_near"]) >= p["voice_frac"]:
            rejected += 1
            continue
        # not while the same key is still sounding in the separated track's notes
        if any(o["start"] - ONSET_TOL < t < o["end"] - 0.03 for o in by_pitch.get(pitch, ())):
            rejected += 1
            continue
        if p["ghost"] and any(abs(o["start"] - t) <= 0.06 for d in p["ghost"] for o in by_pitch.get(pitch - d, ())):
            rejected += 1
            continue
        if ref_acc and _ev_strength(ev_acc, pitch, t) < p["restore_acc_ev"] * ref_acc:
            rejected += 1
            continue
        m = dict(n, fused="mix")
        out.append(m)
        by_pitch.setdefault(pitch, []).append(m)
        restored += 1
    out.sort(key=lambda n: (n["start"], n["pitch"]))
    if stats is not None:
        stats.update(both=len(pairs), acc_kept=kept_acc, acc_dropped=dropped_acc,
                     mix_restored=restored, mix_rejected=rejected)
    return out
