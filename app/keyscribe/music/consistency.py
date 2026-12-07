"""Make repeated passages consistent.

Songs repeat: a verse comes back, an accompaniment figure is played bar after bar. A transcriber
hears every repeat separately and makes slightly different mistakes each time (a missed note
here, an extra one there, a note a semitone off). Here the quantized notes of every bar are
compared with the other bars; bars that are close copies of each other form a group, and the
group's consensus decides:

  * a note most of the group has, but one bar lacks, is put back if the audio supports it there
    about as strongly as in the bars where it was heard;
  * a note only one bar of the group has is removed unless it sounds clearly stronger than the
    same spot in the bars without it (a real variation keeps its notes, and a variation that comes
    back in two or more bars is never touched);
  * a note just off the consensus rhythm moves onto it, and note lengths follow the consensus;
  * after hand assignment, every repeat gets the same split between the hands.

The audio evidence (ml/evidence.py) is compared within the same song, at the same pitch, in
copies of the same passage, which makes it a fair yardstick even for muffled separated audio.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from fractions import Fraction

import numpy as np

from .quantize import QNote

MIN_NOTES = 3          # bars with fewer notes are not grouped
GROUP_SIM = 0.6        # Jaccard similarity to the group's centre
RESTORE_RATIO = 0.45   # missing note restored if it sounds at least this strong (vs. where it was heard)
KEEP_RATIO = 2.0       # a minority note survives if it sounds this much stronger than where it is absent
EVIDENCE_FLOOR = 0.15
PAIR_RATIO = 0.5       # in a pair of bars, a missing note must sound at least half as clearly as a typical note
PAIR_KEEP = 0.35       # ...and a note only one of the pair has is dropped only if it sounds weaker than this
LOW_PITCH = 40         # below E2 the overtones crowd together and the evidence is unreliable: bass notes
                       # are never removed (transcribers rarely invent them; they do miss them)


def _bar_of(q: QNote, starts: list[Fraction]) -> int:
    import bisect

    return bisect.bisect_right(starts, q.on) - 1


def _sim(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def find_groups(bars: dict[int, list[QNote]], starts: list[Fraction], lengths: dict[int, Fraction]) -> list[list[int]]:
    """Groups of bars that are close copies of each other (largest first)."""
    sigs = {b: {(q.pitch, q.on - starts[b]) for q in ns} for b, ns in bars.items() if len(ns) >= MIN_NOTES}
    keys = sorted(sigs)
    nb = {b: [c for c in keys if c != b and lengths[c] == lengths[b] and _sim(sigs[b], sigs[c]) >= GROUP_SIM]
          for b in keys}
    groups, used = [], set()
    for b in sorted(keys, key=lambda b: (-len(nb[b]), b)):
        if b in used or not nb[b]:
            continue
        g = [b] + [c for c in nb[b] if c not in used]
        if len(g) < 2:
            continue
        used.update(g)
        groups.append(sorted(g))
    return groups


def _shared_alternative(lack, have, rel, bars, starts) -> bool:
    """Do all the bars lacking a note play the same other note at that moment instead (one the
    other bars do not)? Then they are a variation of the passage (another bass note, another
    chord), not a mistake."""
    if len(lack) < 2:
        return False

    def at(b):
        return {q.pitch for q in bars.get(b, []) if q.on - starts[b] == rel}

    common = set.intersection(*(at(b) for b in lack))
    if not common:
        return False
    usual = Counter(p for b in have for p in at(b))
    return any(usual[p] * 2 <= len(have) for p in common)


def make_consistent(notes: list[QNote], starts: list[Fraction], total: Fraction, time_of_ql, evidence,
                    log: list | None = None) -> tuple[list[QNote], list[list[int]]]:
    """Return the corrected notes and the repeat groups (bar indices)."""
    from ..ml.evidence import strength

    if not notes or len(starts) < 3:
        return notes, []
    ends = starts[1:] + [total]
    lengths = {i: ends[i] - starts[i] for i in range(len(starts))}
    bars: dict[int, list[QNote]] = {}
    for q in notes:
        b = _bar_of(q, starts)
        if b >= 0:
            bars.setdefault(b, []).append(q)
    groups = find_groups(bars, starts, lengths)
    if not groups:
        return notes, []
    removed, added, moved = set(), [], 0
    restored = 0

    # when a bar is played a little early or late, its notes are heard off the grid: measure at
    # the moment the other notes of that beat were really played, and allow a little slack
    when: dict[tuple, float] = {}
    for b, ns in bars.items():
        for q in ns:
            when.setdefault((b, q.on - starts[b]), float(q.t_on))

    def ev_at(pitch, t):
        return max(strength(evidence, pitch, t + d) for d in (-0.03, 0.0, 0.03))

    def ev(pitch, b, rel):
        t = when.get((b, rel))
        return ev_at(pitch, t if t is not None else float(time_of_ql(starts[b] + rel)))

    typical = None
    if evidence is not None:
        sample = sorted(notes, key=lambda q: q.on)[::max(1, len(notes) // 300)]
        typical = float(np.median([ev_at(q.pitch, float(q.t_on)) for q in sample])) if sample else None

    for g in groups:
        n = len(g)
        slots: dict[tuple, list[QNote]] = {}
        for b in g:
            for q in bars.get(b, []):
                slots.setdefault((q.pitch, q.on - starts[b]), []).append(q)
        present = {s: {_bar_of(q, starts) for q in qs} for s, qs in slots.items()}
        for s, members in list(present.items()):
            pitch, rel = s
            have = [b for b in g if b in members]
            lack = [b for b in g if b not in members]
            if not lack:
                continue
            pair = n == 2
            # 1. a note the group has but some bars lack: put back where it sounds as clearly
            #    (in a pair, also clearly in absolute terms, since there is no majority)
            # (when several bars lack the note, they are more likely a real variation)
            if evidence is not None and (len(have) * 2 > n or pair) and len(lack) <= max(1, n // 3) \
                    and not _shared_alternative(lack, have, rel, bars, starts):
                ref = float(np.median([ev_at(q.pitch, float(q.t_on)) for q in slots[s]]))
                need = max(EVIDENCE_FLOOR, RESTORE_RATIO * ref)
                if pair:
                    need = max(need, PAIR_RATIO * (typical or 0.0))
                durs = Counter(q.dur for q in slots[s])
                dur = durs.most_common(1)[0][0]
                vel = int(np.median([q.velocity for q in slots[s]]))
                for b in list(lack):
                    if any(q.pitch == pitch and abs(q.on - (starts[b] + rel)) < Fraction(1, 24) for q in bars.get(b, [])):
                        continue
                    if ev(pitch, b, rel) < need:
                        continue
                    on = starts[b] + rel
                    off = min(on + dur, ends[b] if rel + dur <= lengths[b] else total)
                    t0 = when.get((b, rel), float(time_of_ql(on)))
                    added.append(QNote(on=on, off=off, pitch=pitch, velocity=vel, t_on=t0, t_off=float(time_of_ql(off))))
                    members.add(b)
                    lack.remove(b)
                    restored += 1
                if not lack:
                    continue
            # 2. a note only one bar has (n >= 3), or one bar of a pair has and the other does
            #    not sound: a timing slip of a group note, or a false note, unless it clearly sounds
            if len(have) != 1 or not (n >= 3 or pair):
                continue
            q = slots[s][0]
            b = have[0]
            near = [] if pair else [t for t in present if t[0] == pitch and t != s and len(present[t]) * 2 > n
                                    and b not in present[t] and abs(t[1] - rel) <= Fraction(1, 2)]
            if near:
                target = min(near, key=lambda t: abs(t[1] - rel))
                d = target[1] - rel
                added.append(replace(q, on=q.on + d, off=q.off + d))
                present[target].add(b)
                removed.add(id(q))
                moved += 1
                continue
            if evidence is None or pitch < LOW_PITCH:
                continue  # without audio evidence nothing is removed (nor deep bass: see LOW_PITCH)
            here = ev_at(q.pitch, float(q.t_on))
            absent = float(np.median([ev(pitch, x, rel) for x in lack]))
            if here > KEEP_RATIO * max(EVIDENCE_FLOOR, absent):
                continue
            if pair and here >= PAIR_KEEP * (typical or 0.0):
                continue
            removed.add(id(q))
        # note lengths follow the group (when most of the group agrees on one)
        for s, qs in slots.items():
            durs = Counter(q.dur for q in qs)
            dur, cnt = durs.most_common(1)[0]
            if cnt * 2 > len(qs) and len(durs) > 1:
                for q in qs:
                    if id(q) not in removed and q.dur != dur:
                        b = _bar_of(q, starts)
                        q.off = min(q.on + dur, total)
    out = [q for q in notes if id(q) not in removed] + added
    # no duplicates (same pitch, same onset)
    seen, final = set(), []
    for q in sorted(out, key=lambda q: (q.on, q.pitch, -q.velocity)):
        k = (q.pitch, q.on)
        if k in seen:
            continue
        seen.add(k)
        final.append(q)
    if log is not None:
        log.append({"groups": len(groups), "bars": sum(len(g) for g in groups), "added": restored,
                    "removed": len(removed) - moved, "moved": moved})
    return final, groups


def unify_hands(rh: list[QNote], lh: list[QNote], groups: list[list[int]], starts: list[Fraction]):
    """Every repeat of a passage gets the same left/right split (majority vote per note slot)."""
    if not groups:
        return rh, lh
    hand = {id(q): "rh" for q in rh}
    hand.update({id(q): "lh" for q in lh})
    allq = rh + lh
    by_bar: dict[int, list[QNote]] = {}
    for q in allq:
        by_bar.setdefault(_bar_of(q, starts), []).append(q)
    for g in groups:
        votes: dict[tuple, Counter] = {}
        for b in g:
            for q in by_bar.get(b, []):
                votes.setdefault((q.pitch, q.on - starts[b]), Counter())[hand[id(q)]] += 1
        for b in g:
            for q in by_bar.get(b, []):
                c = votes[(q.pitch, q.on - starts[b])]
                if sum(c.values()) >= 2:
                    top, cnt = c.most_common(1)[0]
                    if cnt * 2 > sum(c.values()):
                        hand[id(q)] = top
    return [q for q in allq if hand[id(q)] == "rh"], [q for q in allq if hand[id(q)] == "lh"]
