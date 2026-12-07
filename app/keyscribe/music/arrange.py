"""Turn quantized notes into a readable two-hand piano score specification."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .grid import Grid
from .quantize import QNote
from .theory import Key, recognise_chord


@dataclass
class NEvent:
    on: Fraction
    off: Fraction
    pitches: list
    velocity: int = 64
    lyric: str | None = None
    syllabic: str | None = None    # single | begin | middle | end
    extend: bool = False           # lyric melisma continues

    @property
    def dur(self) -> Fraction:
        return self.off - self.on


@dataclass
class ScoreSpec:
    title: str
    composer: str
    key: Key
    ts_num: int
    ts_den: int
    compound: bool
    bpm: float
    pickup_ql: Fraction
    total_ql: Fraction
    staves: dict = field(default_factory=dict)          # name -> list[NEvent]
    chords: list = field(default_factory=list)          # (on, label, kind, root_pc, bass_pc)
    dynamics: list = field(default_factory=list)        # (on, mark)
    pedals: list = field(default_factory=list)          # (on, off)
    measure_times: list = field(default_factory=list)   # seconds at each measure start
    subtitle: str = ""
    lyricist: str = ""

    @property
    def bar_ql(self) -> Fraction:
        return Fraction(4 * self.ts_num, self.ts_den)

    @property
    def beat_ql(self) -> Fraction:
        return Fraction(3, 2) if self.compound else Fraction(4, self.ts_den)

    def measure_starts(self) -> list:
        starts = []
        pos = Fraction(0)
        if self.pickup_ql > 0:
            starts.append(pos)
            pos += self.pickup_ql
        while pos < self.total_ql:
            starts.append(pos)
            pos += self.bar_ql
        return starts


# ---------------------------------------------------------------------------------------
# hands


class _HandState:
    __slots__ = ("cost", "last", "last_on", "held", "prev_hand", "path")

    def __init__(self):
        self.cost = 0.0
        self.last = {"r": 67.0, "l": 50.0}          # recent mean pitch per hand
        self.last_on = {"r": -99.0, "l": -99.0}     # onset (ql) of each hand's last note
        self.held = {"r": [], "l": []}              # (pitch, off) still sounding
        self.prev_hand = None                       # hand(s) used by the previous onset group
        self.path = []

    def copy(self):
        s = _HandState()
        s.cost = self.cost
        s.last = dict(self.last)
        s.last_on = dict(self.last_on)
        s.held = {"r": list(self.held["r"]), "l": list(self.held["l"])}
        s.prev_hand = self.prev_hand
        s.path = self.path  # shared, extended copy-on-write below
        return s


def _group_cost(st: _HandState, o: float, lo: list, hi: list, beat: float, prior=None, prior_w: float = 0.0) -> float:
    cost = 0.0
    if prior is not None and prior_w:
        # learned evidence (P(left hand) per note) from the hand-separation network
        for q in lo:
            cost -= prior_w * float(np.log(min(0.98, max(0.02, prior.get(id(q), 0.5)))))
        for q in hi:
            cost -= prior_w * float(np.log(min(0.98, max(0.02, 1.0 - prior.get(id(q), 0.5)))))
    for hand, ns in (("l", lo), ("r", hi)):
        if not ns:
            continue
        ps = [q.pitch for q in ns]
        held = [p for p, off in st.held[hand] if off > o + 1e-6]
        allp = ps + held
        span_now = max(ps) - min(ps)
        span_all = max(allp) - min(allp)
        cost += max(0, span_now - 12) * 1.5 + max(0, span_all - 14) * 1.2
        mean = float(np.mean(ps))
        # register: left hand rarely above G4, right hand rarely below F3
        if hand == "l":
            cost += sum(max(0, p - 67) for p in ps) * 0.5
        else:
            cost += sum(max(0, 53 - p) for p in ps) * 0.5
        # melodic continuity, weighted by how recently the hand played
        gap = o - st.last_on[hand]
        w = 0.22 if gap <= beat * 1.01 else 0.12 if gap <= 2 * beat else 0.05
        cost += w * abs(mean - st.last[hand])
        # crossing the other hand's sounding notes
        other = "r" if hand == "l" else "l"
        other_held = [p for p, off in st.held[other] if off > o + 1e-6]
        if other_held:
            if hand == "l" and max(ps) > min(other_held):
                cost += 4.0
            if hand == "r" and min(ps) < max(other_held):
                cost += 4.0
    allg = lo + hi
    # rhythmic stream: a single-note figure tends to continue in the same hand
    if len(allg) == 1 and st.prev_hand in ("l", "r"):
        cur = "l" if lo else "r"
        if cur == st.prev_hand and o - st.last_on[cur] <= beat * 0.75 + 1e-6:
            cost -= 0.5
    # an idle hand that was just playing right next to one of these notes "wants" it
    for hand, part in (("l", lo), ("r", hi)):
        if part or len(allg) < 2:
            continue
        if o - st.last_on[hand] <= 2 * beat:
            near = min(abs(q.pitch - st.last[hand]) for q in allg)
            if near <= 4:
                cost += 0.9
    # keep low octave doublings (bass octaves) in one hand
    if lo and hi:
        lp = {q.pitch for q in lo}
        for q in hi:
            low = q.pitch - 12
            if low in lp and low == max(lp) and low <= 52:
                cost += 2.5
    return cost


def assign_hands(notes: list[QNote], beat_ql: Fraction = Fraction(1), prior: dict | None = None,
                 prior_w: float = 0.0) -> tuple[list[QNote], list[QNote]]:
    """Split notes into right hand / left hand with a beam search over onset groups.

    Costs model hand span, register, melodic continuity, rhythmic streams and
    hand crossing; the cheapest overall path is kept. ``prior`` optionally maps id(note) to the
    probability that the note belongs to the left hand (from the staff network), weighted by
    ``prior_w`` against the hand-written costs.
    """
    if not notes:
        return [], []
    notes = sorted(notes, key=lambda q: (q.on, q.pitch))
    groups: dict = {}
    for q in notes:
        groups.setdefault(q.on, []).append(q)
    onsets = sorted(groups)
    beat = float(beat_ql)
    beam = [_HandState()]
    width = 24
    for o in onsets:
        of = float(o)
        g = sorted(groups[o], key=lambda q: q.pitch)
        cands = []
        for st in beam:
            for k in range(len(g) + 1):
                lo, hi = g[:k], g[k:]
                c = _group_cost(st, of, lo, hi, beat, prior, prior_w)
                cands.append((st.cost + c, st, k, lo, hi))
        cands.sort(key=lambda x: x[0])
        new_beam = []
        seen = set()
        for total, st, k, lo, hi in cands:
            ns = st.copy()
            ns.cost = total
            for hand, part in (("l", lo), ("r", hi)):
                ns.held[hand] = [(p, off) for p, off in ns.held[hand] if off > of + 1e-6]
                if part:
                    ns.last[hand] = float(np.mean([q.pitch for q in part]))
                    ns.last_on[hand] = of
                    ns.held[hand] += [(q.pitch, float(q.off)) for q in part]
            ns.prev_hand = "b" if (lo and hi) else ("l" if lo else "r")
            sig = (round(ns.last["l"]), round(ns.last["r"]), ns.prev_hand, k)
            if sig in seen:
                continue
            seen.add(sig)
            ns.path = st.path + [k]
            new_beam.append(ns)
            if len(new_beam) >= width:
                break
        beam = new_beam
    best = min(beam, key=lambda s: s.cost)
    rh, lh = [], []
    for o, k in zip(onsets, best.path):
        g = sorted(groups[o], key=lambda q: q.pitch)
        lh.extend(g[:k])
        rh.extend(g[k:])
    return rh, lh


def build_events(notes: list[QNote], beat_ql: Fraction, max_notes: int | None = None,
                 fill_gaps: bool = True) -> list[NEvent]:
    """Group a single hand into chord events (one voice), trimming overlaps."""
    if not notes:
        return []
    groups: dict[Fraction, list[QNote]] = {}
    for q in notes:
        groups.setdefault(q.on, []).append(q)
    onsets = sorted(groups)
    events = []
    for idx, on in enumerate(onsets):
        g = groups[on]
        pitches = sorted({q.pitch for q in g})
        if max_notes and len(pitches) > max_notes:
            # keep the outer voices and the loudest inner notes
            inner = sorted(g[1:-1] if len(g) > 2 else [], key=lambda q: -q.velocity)
            keep = {pitches[0], pitches[-1]} | {q.pitch for q in inner[: max(0, max_notes - 2)]}
            pitches = sorted(keep)[:max_notes]
        durs = sorted(q.off - q.on for q in g)
        end = on + durs[len(durs) // 2] if len(durs) > 2 else on + durs[-1]
        nxt = onsets[idx + 1] if idx + 1 < len(onsets) else None
        if nxt is not None:
            if end > nxt:
                end = nxt
            elif fill_gaps and nxt - end <= beat_ql / 2:
                end = nxt
        if end <= on:
            continue
        vel = int(max(q.velocity for q in g))
        events.append(NEvent(on=on, off=end, pitches=pitches, velocity=vel))
    return events


# ---------------------------------------------------------------------------------------
# dynamics, pedal, chords


def dynamics_marks(events: list[NEvent], measure_starts: list, bar_ql: Fraction) -> list:
    if not events:
        return []
    levels = []
    for i, ms in enumerate(measure_starts):
        me = measure_starts[i + 1] if i + 1 < len(measure_starts) else ms + bar_ql
        v = [e.velocity for e in events if ms <= e.on < me]
        levels.append(float(np.median(v)) if v else np.nan)
    arr = np.array(levels)
    if np.all(np.isnan(arr)):
        return []
    # smooth over ~3 bars, ignoring empty bars
    sm = arr.copy()
    for i in range(len(arr)):
        w = arr[max(0, i - 1): i + 2]
        w = w[~np.isnan(w)]
        sm[i] = w.mean() if len(w) else np.nan

    def mark(v):
        if v < 38:
            return "pp"
        if v < 52:
            return "p"
        if v < 66:
            return "mp"
        if v < 82:
            return "mf"
        if v < 98:
            return "f"
        return "ff"

    out = []
    current = None
    order = ["pp", "p", "mp", "mf", "f", "ff"]
    for i, v in enumerate(sm):
        if np.isnan(v):
            continue
        m = mark(v)
        if current is None:
            out.append((measure_starts[i], m))
            current = m
            continue
        # change only when the level moved clearly and stays for 2 bars
        if m != current and abs(order.index(m) - order.index(current)) >= 1:
            nxt = sm[i + 1] if i + 1 < len(sm) else v
            if not np.isnan(nxt) and mark(nxt) == m and abs(v - _center(current)) > 8:
                out.append((measure_starts[i], m))
                current = m
    return out


def _center(mark):
    return {"pp": 30, "p": 45, "mp": 59, "mf": 74, "f": 90, "ff": 105}[mark]


def pedal_marks(pedals: list[dict], grid: Grid, total_ql: Fraction) -> list:
    """Quantize sustain-pedal intervals to the eighth grid and drop pedal 'blips'."""
    sus = sorted((p for p in pedals if p.get("kind", "sustain") == "sustain"), key=lambda p: p["start"])
    if not sus:
        return []
    merged = []
    for p in sus:
        if merged and p["start"] - merged[-1][1] < 0.12:
            merged[-1][1] = max(merged[-1][1], p["end"])
        else:
            merged.append([p["start"], p["end"]])
    bq = grid.beat_ql
    step = Fraction(1, 2) if not grid.compound else Fraction(1, 3)
    out = []
    for t0, t1 in merged:
        b0 = float(grid.beat_pos(t0)) + grid.pickup_beats
        b1 = float(grid.beat_pos(t1)) + grid.pickup_beats
        if b1 - b0 < 0.9:  # shorter than about a beat: not a musical pedal
            continue
        q0 = Fraction(round(b0 / float(step))) * step * bq
        q1 = Fraction(round(b1 / float(step))) * step * bq
        q0 = max(Fraction(0), q0)
        q1 = min(total_ql, q1)
        if q1 - q0 < bq * Fraction(3, 4):
            continue
        if out and q0 < out[-1][1]:
            q0 = out[-1][1]
            if q1 - q0 < bq / 2:
                continue
        out.append((q0, q1))
    return out


def chord_symbols(events_all: list[NEvent], measure_starts: list, bar_ql: Fraction, beat_ql: Fraction,
                  beats_per_bar: int, key: Key) -> list:
    """Recognise one chord per bar, or per half bar when the harmony clearly changes."""
    if not events_all:
        return []

    def analyse(a, b):
        chroma = np.zeros(12)
        early = []      # lowest notes struck near the start of the segment
        sounding = []   # notes already sounding at the segment start
        lows = []
        for e in events_all:
            s, t = max(e.on, a), min(e.off, b)
            if t <= s:
                continue
            w = float(t - s) * (0.4 + e.velocity / 127.0)
            for p in e.pitches:
                chroma[p % 12] += w
            low = min(e.pitches)
            lows.append(low)
            if a <= e.on < a + beat_ql:
                early.append(low)
            elif e.on < a:
                sounding.append(low)
        bass = None
        if early:
            bass = min(early) % 12
        elif sounding:
            bass = min(sounding) % 12
        elif lows:
            bass = min(lows) % 12
        if bass is not None:
            chroma[bass] += 0.25 * chroma.max()
        return recognise_chord(chroma, bass, key)

    out = []
    last_label = None
    half_ok = beats_per_bar in (4, 6, 2) and not (beats_per_bar == 2 and beat_ql == 1)
    for i, ms in enumerate(measure_starts):
        me = measure_starts[i + 1] if i + 1 < len(measure_starts) else ms + bar_ql
        whole = analyse(ms, me)
        chosen = [(ms, whole)]
        if half_ok and me - ms == bar_ql:
            mid = ms + bar_ql / 2
            c1, c2 = analyse(ms, mid), analyse(mid, me)
            if c1 and c2 and (c1.root_pc, c1.suffix) != (c2.root_pc, c2.suffix):
                if whole is None or min(c1.score, c2.score) > whole.score + 0.04:
                    chosen = [(ms, c1), (mid, c2)]
        for on, c in chosen:
            if c is None:
                continue
            label = c.label(key.fifths, key.mode)
            if label == last_label:
                continue
            out.append((on, label, c.kind, c.root_pc, c.bass_pc))
            last_label = label
    return out


# ---------------------------------------------------------------------------------------


def total_length(grid: Grid, last_ql: Fraction) -> Fraction:
    """Round the score length up to whole bars."""
    pickup = grid.pickup_beats * grid.beat_ql
    bar = grid.bar_ql
    body = max(Fraction(0), last_ql - pickup)
    bars = max(1, int(np.ceil(float(body / bar))))
    return pickup + bars * bar


def build_spec(*, title: str, composer: str, grid: Grid, key: Key, piano: list[QNote],
               pedals: list[dict], vocal_events: list[NEvent] | None, detail: str = "full",
               show_chords: bool = True, show_pedal: bool = True, show_dynamics: bool = True,
               layout: str = "vocal_piano", repeat_groups: list | None = None,
               repeat_starts: list | None = None) -> ScoreSpec:
    bq = grid.beat_ql
    from ..ml.staff_gnn import hand_prior

    # learned hand evidence (graph network) + the musical constraints of the beam search
    prior = hand_prior(piano, grid.bar_ql) if piano else None
    rh_notes, lh_notes = assign_hands(piano, bq, prior=prior, prior_w=1.0 if prior else 0.0)
    if repeat_groups:
        from .consistency import unify_hands

        rh_notes, lh_notes = unify_hands(rh_notes, lh_notes, repeat_groups, repeat_starts)
        rh_notes.sort(key=lambda q: (q.on, q.pitch))
        lh_notes.sort(key=lambda q: (q.on, q.pitch))
    simple = detail == "simple"
    rh = build_events(rh_notes, bq, max_notes=4 if simple else None)
    lh = build_events(lh_notes, bq, max_notes=3 if simple else None)
    last = max([e.off for e in rh + lh + (vocal_events or [])], default=grid.bar_ql)
    total = total_length(grid, last)
    spec = ScoreSpec(title=title, composer=composer, key=key, ts_num=grid.ts_num, ts_den=grid.ts_den,
                     compound=grid.compound, bpm=grid.bpm, pickup_ql=grid.pickup_beats * bq, total_ql=total)
    staves = {}
    if vocal_events and layout == "vocal_piano":
        staves["vocal"] = vocal_events
    staves["rh"] = rh
    staves["lh"] = lh
    if vocal_events and layout == "piano":
        attach_lyrics_to_events(rh, vocal_events)
    spec.staves = staves
    starts = spec.measure_starts()
    if show_chords:
        spec.chords = chord_symbols(rh + lh, starts, spec.bar_ql, bq, grid.beats_per_bar, key)
    if show_dynamics:
        spec.dynamics = dynamics_marks(rh + lh, starts, spec.bar_ql)
    if show_pedal:
        spec.pedals = pedal_marks(pedals, grid, total)
    spec.measure_times = [float(grid.time_of_beat(float(s / bq) - grid.pickup_beats)) for s in starts]
    return spec


def attach_lyrics_to_events(events: list[NEvent], vocal: list[NEvent]) -> None:
    """Piano-only layout: put each sung syllable under the nearest right-hand note."""
    if not events:
        return
    ons = np.array([float(e.on) for e in events])
    taken: dict[int, NEvent] = {}
    for v in vocal:
        if not v.lyric:
            continue
        i = int(np.argmin(np.abs(ons - float(v.on))))
        if abs(ons[i] - float(v.on)) > 1.0:
            continue
        if i in taken:
            prev = taken[i]
            prev.lyric = (prev.lyric or "") + ("" if prev.syllabic in ("begin", "middle") else " ") + v.lyric
            if v.syllabic in ("end", "single"):
                prev.syllabic = "single" if prev.syllabic in ("single", "end") else "end"
            continue
        e = events[i]
        e.lyric, e.syllabic = v.lyric, v.syllabic
        taken[i] = e
