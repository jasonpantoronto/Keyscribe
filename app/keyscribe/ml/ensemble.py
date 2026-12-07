"""Note-level voting between several transcriptions of the same audio.

Each source is a list of notes {start, end, pitch, velocity}. Notes of the same pitch whose onsets
fall within ``tol`` seconds of each other are treated as one candidate (at most one note per
source). A candidate is kept when the summed weight of the sources that found it reaches the
threshold. This removes notes that only one view or model "hallucinated" and keeps the ones the
models agree on.
"""
from __future__ import annotations

import numpy as np

ONSET_TOL = 0.05


def _clusters(events: list[tuple[float, float, int, int]], tol: float):
    """events sorted by onset: (start, end, velocity, source). Returns lists of event indices."""
    clusters: list[dict] = []
    open_: list[dict] = []
    for i, (start, _end, _vel, src) in enumerate(events):
        open_ = [c for c in open_ if start - c["anchor"] <= tol]
        best = None
        for c in open_:
            if src in c["srcs"]:
                continue
            d = abs(start - c["anchor"])
            if best is None or d < best[0]:
                best = (d, c)
        if best is None:
            c = {"anchor": start, "srcs": {src}, "items": [i]}
            clusters.append(c)
            open_.append(c)
        else:
            best[1]["srcs"].add(src)
            best[1]["items"].append(i)
    return clusters


def vote(sources: list[list[dict]], weights: list[float] | None = None, threshold: float | None = None,
         tol: float = ONSET_TOL, timing: int | None = 0, offsets: int | None = None, keep_end=None) -> list[dict]:
    """Weighted majority vote. ``timing`` names the source whose onset/offset is used when it took
    part in a candidate (the most precise model); otherwise medians are used. ``offsets``
    optionally names a different source to take note ends from when it found the note."""
    k = len(sources)
    if k == 0:
        return []
    if k == 1:
        return [dict(n) for n in sources[0]]
    weights = list(weights or [1.0] * k)
    if threshold is None:
        threshold = sum(weights) / 2 + 1e-6
    by_pitch: dict[int, list] = {}
    for s, notes in enumerate(sources):
        for n in notes:
            by_pitch.setdefault(int(n["pitch"]), []).append(
                (float(n["start"]), float(n["end"]), int(n.get("velocity", 64)), s))
    out = []
    for pitch, events in by_pitch.items():
        events.sort(key=lambda e: (e[0], e[3]))
        for c in _clusters(events, tol):
            members = [events[i] for i in c["items"]]
            score = sum(weights[e[3]] for e in members)
            if score + 1e-9 < threshold:
                continue
            ref = next((e for e in members if timing is not None and e[3] == timing), None)
            if ref is not None:
                start, end = ref[0], ref[1]
            else:
                start = float(np.median([e[0] for e in members]))
                end = float(np.median([e[1] for e in members]))
            off_ref = next((e for e in members if offsets is not None and e[3] == offsets), None)
            if off_ref is not None and not (keep_end and ref is not None and keep_end(start, end, off_ref[1])):
                end = off_ref[1]
            vel = int(round(np.mean([e[2] for e in members])))
            out.append({"start": start, "end": max(end, start + 0.03), "pitch": pitch,
                        "velocity": max(1, min(127, vel)), "support": round(score / sum(weights), 3)})
    # same-pitch notes must not overlap
    out.sort(key=lambda n: (n["pitch"], n["start"]))
    for a, b in zip(out, out[1:]):
        if a["pitch"] == b["pitch"] and a["end"] > b["start"]:
            a["end"] = max(a["start"] + 0.02, b["start"])
    out.sort(key=lambda n: (n["start"], n["pitch"]))
    return out


def agreement(a: list[dict], b: list[dict], tol: float = ONSET_TOL) -> float:
    """Onset-level F1 between two transcriptions (0..1), used to detect a model that went wrong."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    matched = len(vote([a, b], threshold=2, tol=tol))
    return 2 * matched / (len(a) + len(b))


def pedal_down(pedals: list[dict] | None):
    """A test 'is the sustain pedal down at time t?' from Transkun's pedal events."""
    spans = sorted((p["start"], p["end"]) for p in (pedals or []) if p.get("kind", "sustain") == "sustain")
    starts = np.array([a for a, _ in spans]) if spans else np.zeros(0)
    ends = np.array([b for _, b in spans]) if spans else np.zeros(0)

    def down(t: float) -> bool:
        if not len(starts):
            return False
        i = np.searchsorted(starts, t + 0.05) - 1
        return bool(i >= 0 and ends[i] >= t - 0.05)
    return down


def combine(tk_runs: list[list[dict]], hft: list[dict] | None = None, aria: list[dict] | None = None,
            extra_votes: bool = False, pedals: list[dict] | None = None) -> list[dict]:
    """Merge the transcriptions of one accuracy setting.

    tk_runs are Transkun passes on slightly different views of the audio (the first is the plain
    pass). Each pass carries 1/k of a vote; hFT-Transformer and Aria-AMT carry half a pass's vote
    each when ``extra_votes`` is set (Maximum), otherwise none (High). A note needs one full vote:
      - found by every Transkun pass (unanimity removed most false notes in our tests), or
      - found by all but one pass and confirmed by both other models.
    So Maximum keeps everything High keeps and only adds notes three models agree on.
    Onsets come from the plain Transkun pass; note ends come from hFT-Transformer whenever it
    found the note (its offsets matched the true note lengths far better in our tests), except
    while the sustain pedal is down: hFT was trained to end notes where the pedal lifts, Transkun
    where the key is let go, and a sheet notates the key (the pedal has its own marks).
    """
    k = len(tk_runs)
    if k == 1 and hft is None and aria is None:
        return [dict(n) for n in tk_runs[0]]
    sources = list(tk_runs)
    weights = [1.0 / k] * k
    offsets = None
    for extra in (hft, aria):
        if extra is None:
            continue
        sources.append(extra)
        weights.append(0.5 / k if extra_votes else 0.0)
        if extra is hft:
            offsets = len(sources) - 1
    down = pedal_down(pedals)

    def keep_end(start, tk_end, hft_end):
        return hft_end > tk_end + 0.05 and down(hft_end)

    return vote(sources, weights=weights, threshold=1.0 - 1e-6, timing=0, offsets=offsets, keep_end=keep_end)
