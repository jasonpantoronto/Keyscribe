"""The editable score document ("doc"): everything that is printed on the sheet, as plain JSON.

The transcription builds a ScoreSpec (arrange.py) which becomes a doc; once the user edits the
sheet, the doc saved in score/doc.json is the source of truth and the sheet, the "Notes" player
and every export are made from it.

Positions and lengths are quarter notes, stored as fraction strings ("3/2") so they stay exact.
Every element has an id whose first letter tells its kind (n1 = note, d4 = dynamic, ...).

Element kinds
  notes     staff (vocal|rh|lh), voice (1|2), on, dur, pitch (MIDI, as sounding), vel,
            tie (to the next note of the same pitch), spell ({step, alter} or null = automatic),
            artic [staccato, staccatissimo, accent, marcato, tenuto, fermata],
            orn (trill|mordent|inverted-mordent|turn|null), fing ("1".."5"|null), grace (bool),
            arp (bool), lyric ({text, syllabic, extend} | null)
  chords    at, text (+ parsed root_pc / kind / bass_pc)
  dynamics  staff, at, mark (ppp..fff, sf, sfz, fp, rf)
  hairpins  staff, start, end, type (cresc|dim)
  pedals    start, end
  slurs     staff, from, to (note ids)
  ottavas   staff, start, end, shift (8|15|-8|-15; positive = 8va above)
  texts     staff, at, text, kind (expression|tempo|rehearsal)
  changes   at, type: key (fifths, mode) | time (num, den) | clef (staff, clef: G2|F4|G2-8|C3)
  barlines  at (a measure start), type (double|final|dashed|repeat-start|repeat-end)
  endings   start, end (measure starts), number ("1", "2", "1, 2")
  breaks    at (a measure start), type (system|page)
"""
from __future__ import annotations

import copy
import re
from fractions import Fraction

FORMAT = "keyscribe-score"
VERSION = 1
GRID = Fraction(1, 24)          # every position / length is a multiple of this (32nds and triplets)
STAVES = ("vocal", "rh", "lh")
KINDS = {"n": "notes", "c": "chords", "d": "dynamics", "h": "hairpins", "p": "pedals", "s": "slurs",
         "o": "ottavas", "t": "texts", "x": "changes", "b": "barlines", "e": "endings", "k": "breaks"}
PREFIX = {v: k for k, v in KINDS.items()}
ARTICS = ("staccato", "staccatissimo", "accent", "marcato", "tenuto", "fermata")
ORNAMENTS = ("trill", "mordent", "inverted-mordent", "turn")
DYNAMICS = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "sf", "sfz", "fp", "rf")
CLEFS = ("G2", "F4", "G2-8", "C3", "C4")
BARLINES = ("double", "final", "dashed", "repeat-start", "repeat-end")
PITCH_RANGE = {"vocal": (28, 100), "rh": (21, 108), "lh": (21, 108)}
MAX_BARS = 2000


class EditError(ValueError):
    """An edit that cannot be applied (bad id, value out of range, ...)."""


# --------------------------------------------------------------------------- fractions
def q(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int,)):
        return Fraction(x)
    if isinstance(x, float):
        return Fraction(x).limit_denominator(96)
    if isinstance(x, str):
        return Fraction(x.strip())
    raise EditError(f"not a position: {x!r}")


def qs(f) -> str:
    f = q(f)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def snap(f: Fraction) -> Fraction:
    return Fraction(round(q(f) / GRID)) * GRID


# --------------------------------------------------------------------------- structure
def new_doc() -> dict:
    return {"format": FORMAT, "version": VERSION, "meta": {"title": "", "subtitle": "", "composer": "", "lyricist": ""},
            "key": {"fifths": 0, "mode": "major"}, "time": {"num": 4, "den": 4}, "pickup": "0", "total": "4",
            "min_total": "4", "tempo": {"bpm": 100.0, "visible": True}, "staves": ["rh", "lh"],
            "clefs": {"vocal": "G2", "rh": "G2", "lh": "F4"}, "timing": {"beat_ql": "1", "beat_times": []},
            "next_id": 1, **{k: [] for k in KINDS.values()}}


def blank_doc(*, title: str = "", composer: str = "", fifths: int = 0, mode: str = "major", num: int = 4,
              den: int = 4, bpm: float = 100.0, bars: int = 16, pickup_beats: int = 0, voice: bool = False) -> dict:
    """An empty sheet to write on: ``bars`` measures of rests (plus a pickup of whole beats)."""
    if not (1 <= num <= 16 and den in (2, 4, 8, 16)):
        raise EditError("bad time signature")
    if not -7 <= int(fifths) <= 7:
        raise EditError("key signature out of range")
    if not 10 <= float(bpm) <= 400:
        raise EditError("tempo out of range")
    bars = int(min(MAX_BARS, max(1, int(bars))))
    doc = new_doc()
    doc["meta"].update(title=str(title or "")[:200], composer=str(composer or "")[:200])
    doc["key"] = {"fifths": int(fifths), "mode": "minor" if mode == "minor" else "major"}
    doc["time"] = {"num": int(num), "den": int(den)}
    beat = beat_length(num, den)
    pickup = beat * int(pickup_beats) if 0 < int(pickup_beats) * beat < bar_length(num, den) else Fraction(0)
    doc["pickup"] = qs(pickup)
    doc["total"] = qs(pickup + bars * bar_length(num, den))
    doc["min_total"] = qs(pickup + bar_length(num, den))
    doc["tempo"] = {"bpm": float(bpm), "visible": True}
    doc["timing"] = {"beat_ql": qs(beat), "beat_times": []}
    doc["staves"] = (["vocal"] if voice else []) + ["rh", "lh"]
    doc["keep_vocal"] = bool(voice)
    doc["written"] = True          # engraved with room to write in (music/render.py)
    return doc


def follows_recording(doc: dict) -> bool:
    """Is the sheet tied to a recording's beat grid (so its bars cannot move in time)?"""
    return len((doc.get("timing") or {}).get("beat_times") or []) >= 2


def new_id(doc: dict, kind: str) -> str:
    n = int(doc.get("next_id", 1))
    doc["next_id"] = n + 1
    return f"{PREFIX[kind]}{n}"


def kind_of(eid: str) -> str:
    k = KINDS.get(str(eid)[:1])
    if not k:
        raise EditError(f"unknown element {eid!r}")
    return k


def find(doc: dict, eid: str) -> dict:
    for e in doc.get(kind_of(eid), []):
        if e.get("id") == eid:
            return e
    raise EditError(f"no element {eid!r}")


def is_compound(num: int, den: int) -> bool:
    return den == 8 and num % 3 == 0 and num > 3


def bar_length(num: int, den: int) -> Fraction:
    return Fraction(4 * num, den)


def beat_length(num: int, den: int) -> Fraction:
    return Fraction(3, 2) if is_compound(num, den) else Fraction(4, den)


def changes_of(doc: dict, typ: str) -> list[dict]:
    return sorted((c for c in doc.get("changes", []) if c.get("type") == typ), key=lambda c: q(c["at"]))


def measures(doc: dict) -> list[dict]:
    """[{start, end, num, den}] for every measure, honouring time-signature changes."""
    total = q(doc["total"])
    pickup = q(doc.get("pickup", 0))
    num, den = int(doc["time"]["num"]), int(doc["time"]["den"])
    tchanges = [(q(c["at"]), int(c["num"]), int(c["den"])) for c in changes_of(doc, "time")]
    out = []
    pos = Fraction(0)
    if pickup > 0:
        out.append({"start": pos, "end": pickup, "num": num, "den": den})
        pos = pickup
    guard = 0
    while pos < total and guard < 20000:
        guard += 1
        while tchanges and tchanges[0][0] <= pos:
            _, num, den = tchanges.pop(0)
        length = bar_length(num, den)
        out.append({"start": pos, "end": pos + length, "num": num, "den": den})
        pos += length
    return out


def measure_starts(doc: dict) -> list[Fraction]:
    return [m["start"] for m in measures(doc)]


def measure_index(doc: dict, pos) -> int:
    pos = q(pos)
    ms = measures(doc)
    for i, m in enumerate(ms):
        if m["start"] <= pos < m["end"]:
            return i
    return len(ms) - 1


def key_at(doc: dict, pos) -> tuple[int, str]:
    fifths, mode = int(doc["key"]["fifths"]), doc["key"].get("mode", "major")
    for c in changes_of(doc, "key"):
        if q(c["at"]) <= q(pos):
            fifths, mode = int(c["fifths"]), c.get("mode", "major")
    return fifths, mode


def clef_at(doc: dict, staff: str, pos) -> str:
    clef = doc.get("clefs", {}).get(staff) or ("F4" if staff == "lh" else "G2")
    for c in changes_of(doc, "clef"):
        if c.get("staff") == staff and q(c["at"]) <= q(pos):
            clef = c["clef"]
    return clef


# --------------------------------------------------------------------------- chord symbols
_ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_KINDS = [  # (regex for the quality, musicxml kind, display suffix)
    (r"(maj7|M7|Δ7?)", "major-seventh", "maj7"), (r"(m7b5|ø7?|min7b5)", "half-diminished", "m7b5"),
    (r"(m7|min7|-7)", "minor-seventh", "m7"), (r"(dim7|°7)", "diminished-seventh", "dim7"),
    (r"(dim|°)", "diminished", "dim"), (r"(aug|\+)", "augmented", "aug"), (r"(sus4|sus)", "suspended-fourth", "sus4"),
    (r"sus2", "suspended-second", "sus2"), (r"(m6|min6)", "minor-sixth", "m6"), (r"6", "major-sixth", "6"),
    (r"9", "dominant-ninth", "9"), (r"7", "dominant", "7"), (r"(m|min|-)", "minor", "m"), (r"(maj|M)?", "major", ""),
]


def parse_chord(text: str) -> dict | None:
    """'F#m7/C#' -> {root_pc, kind, suffix, bass_pc}; None if it isn't a chord symbol."""
    t = (text or "").strip().replace("♯", "#").replace("♭", "b")
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(.*?)(?:/([A-Ga-g])([#b]?))?", t)
    if not m:
        return None
    root = (_ROOTS[m.group(1).upper()] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)) % 12
    rest = m.group(3) or ""
    for pat, kind, suffix in _KINDS:
        if re.fullmatch(pat, rest):
            bass = None
            if m.group(4):
                bass = (_ROOTS[m.group(4).upper()] + (1 if m.group(5) == "#" else -1 if m.group(5) == "b" else 0)) % 12
            return {"root_pc": root, "kind": kind, "suffix": suffix, "bass_pc": bass}
    return None


# --------------------------------------------------------------------------- from the transcription
def from_spec(spec, beat_times: list, meta: dict | None = None) -> dict:
    """Convert an arrange.ScoreSpec (the automatic arrangement) into a doc."""
    doc = new_doc()
    doc["meta"].update({"title": spec.title or "", "subtitle": getattr(spec, "subtitle", "") or "",
                        "composer": spec.composer or "", "lyricist": getattr(spec, "lyricist", "") or ""})
    if meta:
        doc["meta"].update({k: v for k, v in meta.items() if v is not None})
    doc["key"] = {"fifths": int(spec.key.fifths), "mode": spec.key.mode}
    doc["time"] = {"num": int(spec.ts_num), "den": int(spec.ts_den)}
    doc["pickup"] = qs(spec.pickup_ql)
    doc["total"] = doc["min_total"] = qs(spec.total_ql)
    doc["tempo"] = {"bpm": float(spec.bpm), "visible": True}
    doc["staves"] = [s for s in STAVES if s in spec.staves]
    doc["timing"] = {"beat_ql": qs(spec.beat_ql), "beat_times": [round(float(t), 4) for t in beat_times]}
    for staff, events in spec.staves.items():
        for e in events:
            for i, p in enumerate(sorted(e.pitches)):
                n = {"id": new_id(doc, "notes"), "staff": staff, "voice": 1, "on": qs(e.on), "dur": qs(e.off - e.on),
                     "pitch": int(p), "vel": int(e.velocity or 64), "tie": False, "spell": None, "artic": [],
                     "orn": None, "fing": None, "grace": False, "arp": False, "lyric": None}
                if i == 0 and e.lyric:
                    n["lyric"] = {"text": e.lyric, "syllabic": e.syllabic or "single", "extend": bool(e.extend)}
                doc["notes"].append(n)
    for on, label, kind, root_pc, bass_pc in spec.chords:
        doc["chords"].append({"id": new_id(doc, "chords"), "at": qs(on), "text": label, "root_pc": root_pc,
                              "kind": kind, "bass_pc": bass_pc})
    for on, mark in spec.dynamics:
        doc["dynamics"].append({"id": new_id(doc, "dynamics"), "staff": "rh", "at": qs(on), "mark": mark})
    for a, b in spec.pedals:
        doc["pedals"].append({"id": new_id(doc, "pedals"), "start": qs(a), "end": qs(b)})
    return doc


# --------------------------------------------------------------------------- consistency
def _end(n: dict) -> Fraction:
    return q(n["on"]) + q(n["dur"])


def normalize(doc: dict, touched: set | None = None) -> None:
    """Make the doc consistent after edits: snap to the grid, keep each voice a sequence of
    non-overlapping chords (edited notes win), drop references to deleted notes, extend the length
    to whole measures when notes run past the end."""
    touched = set(touched or ())
    staves = set(doc.get("staves") or STAVES)
    notes = []
    for n in doc.get("notes", []):
        if n.get("staff") not in STAVES:
            continue
        n["on"] = qs(max(Fraction(0), snap(q(n["on"]))))
        n["dur"] = qs(max(GRID, snap(q(n["dur"]))))
        lo, hi = PITCH_RANGE[n["staff"]]
        n["pitch"] = int(min(hi, max(lo, int(n["pitch"]))))
        n["voice"] = 2 if int(n.get("voice") or 1) == 2 else 1
        n["vel"] = int(min(127, max(1, int(n.get("vel") or 64))))
        staves.add(n["staff"])
        notes.append(n)
    # same staff, voice, onset and pitch -> one note
    seen = {}
    for n in sorted(notes, key=lambda n: (n["id"] not in touched,)):
        k = (n["staff"], n["voice"], n["on"], n["pitch"], bool(n.get("grace")))
        if k in seen:
            continue
        seen[k] = n
    notes = list(seen.values())
    for staff in STAVES:
        for voice in (1, 2):
            _resolve_voice([n for n in notes if n["staff"] == staff and n["voice"] == voice and not n.get("grace")],
                           touched, notes)
    notes = [n for n in notes if not n.get("_drop")]
    notes.sort(key=lambda n: (STAVES.index(n["staff"]), n["voice"], q(n["on"]), not n.get("grace"), n["pitch"]))
    doc["notes"] = notes
    by_id = {n["id"]: n for n in notes}
    slurs = []
    for s in doc.get("slurs", []):
        a, b = by_id.get(s.get("from")), by_id.get(s.get("to"))
        if not a or not b or a.get("grace") or b.get("grace"):
            continue
        if q(b["on"]) < q(a["on"]):
            s["from"], s["to"], a, b = s["to"], s["from"], b, a
        if q(b["on"]) > q(a["on"]) and (a["staff"] == "vocal") == (b["staff"] == "vocal"):
            s["staff"] = a["staff"]
            slurs.append(s)
    doc["slurs"] = slurs
    # extend to cover the last note, in whole measures (never shorter than the recording)
    last = max([_end(n) for n in notes] + [q(doc.get("min_total", doc["total"]))], default=q(doc["total"]))
    if last > q(doc["total"]):
        doc["total"] = qs(last)
    ms = measures(doc)
    if ms and ms[-1]["end"] != q(doc["total"]):      # always a whole number of bars
        doc["total"] = qs(ms[-1]["end"])
    total = q(doc["total"])
    # key and time signatures, bar lines, endings and breaks belong to bar lines: after a time
    # signature change they move to the nearest one (time changes first, in order, since each
    # one moves the bar lines after it)
    for c in sorted((c for c in doc.get("changes", []) if c.get("type") in ("time", "key")),
                    key=lambda c: (c["type"] != "time", q(c["at"]))):
        st = measure_starts(doc)
        c["at"] = qs(min(st, key=lambda x: abs(x - q(c["at"]))) if st else Fraction(0))
    seen_changes, kept = set(), []
    for c in reversed(doc.get("changes", [])):   # one key / time change per bar line (the latest wins)
        k = (c.get("type"), c.get("staff"), c["at"]) if c.get("type") in ("time", "key") else id(c)
        if k not in seen_changes:
            seen_changes.add(k)
            kept.append(c)
    doc["changes"] = kept[::-1]
    starts = measure_starts(doc) + [total]

    def to_bar(x):
        return min(starts, key=lambda s: abs(s - x))

    for e in doc.get("barlines", []) + doc.get("breaks", []):
        e["at"] = qs(to_bar(q(e["at"])))
    for e in doc.get("endings", []):
        e["start"], e["end"] = qs(to_bar(q(e["start"]))), qs(to_bar(q(e["end"])))
    for kind in ("hairpins", "ottavas", "pedals", "endings"):
        keep = []
        for e in doc.get(kind, []):
            a, b = max(Fraction(0), snap(q(e["start"]))), min(total, snap(q(e["end"])))
            if b > a:
                e["start"], e["end"] = qs(a), qs(b)
                keep.append(e)
        doc[kind] = keep
    for kind in ("chords", "dynamics", "texts", "changes", "barlines", "breaks"):
        keep = []
        for e in doc.get(kind, []):
            at = max(Fraction(0), snap(q(e["at"])))
            if at < total or (kind == "barlines" and at == total):
                e["at"] = qs(at)
                keep.append(e)
        doc[kind] = keep
    present = [s for s in STAVES if s in staves or s in (doc.get("staves") or [])]
    doc["staves"] = present


def _resolve_voice(group: list[dict], touched: set, all_notes: list[dict]) -> None:
    """Within one voice: chords are notes with the same onset and length; they must not overlap.
    Edited notes win: an edited chord that now covers later notes shortens (or removes) them,
    and a chord that runs into an edited one is cut where that one starts."""
    for _ in range(4 * len(group) + 4):
        live = [n for n in group if not n.get("_drop")]
        by_on: dict[Fraction, list[dict]] = {}
        for n in live:
            by_on.setdefault(q(n["on"]), []).append(n)
        # same onset: one length per chord (an edited note sets it for its chord)
        for ns in by_on.values():
            lens = {q(n["dur"]) for n in ns}
            if len(lens) > 1:
                t = [q(n["dur"]) for n in ns if n["id"] in touched]
                d = max(t) if t else max(lens)
                for n in ns:
                    n["dur"] = qs(d)
        onsets = sorted(by_on)
        fixed = False
        for a, b in zip(onsets, onsets[1:]):
            ga, gb = by_on[a], by_on[b]
            end_a = a + q(ga[0]["dur"])
            if end_a <= b:
                continue
            a_touched = any(n["id"] in touched for n in ga)
            b_touched = any(n["id"] in touched for n in gb)
            if a_touched and not b_touched:
                for n in gb:
                    new_dur = q(n["on"]) + q(n["dur"]) - end_a
                    if new_dur <= 0:
                        n["_drop"] = True
                    else:
                        n["on"], n["dur"] = qs(end_a), qs(new_dur)
            else:
                for n in ga:
                    n["dur"] = qs(b - a)
            fixed = True
            break
        if not fixed:
            return


# --------------------------------------------------------------------------- edit operations
NOTE_FIELDS = {"staff", "voice", "on", "dur", "pitch", "vel", "tie", "spell", "artic", "orn", "fing", "grace", "arp",
               "lyric"}
FIELDS = {
    "notes": NOTE_FIELDS,
    "chords": {"at", "text"},
    "dynamics": {"staff", "at", "mark"},
    "hairpins": {"staff", "start", "end", "type"},
    "pedals": {"start", "end"},
    "slurs": {"staff", "from", "to"},
    "ottavas": {"staff", "start", "end", "shift"},
    "texts": {"staff", "at", "text", "kind"},
    "changes": {"at", "type", "fifths", "mode", "num", "den", "staff", "clef"},
    "barlines": {"at", "type"},
    "endings": {"start", "end", "number"},
    "breaks": {"at", "type"},
}
DEFAULTS = {
    "notes": {"voice": 1, "vel": 72, "tie": False, "spell": None, "artic": [], "orn": None, "fing": None,
              "grace": False, "arp": False, "lyric": None},
    "texts": {"kind": "expression", "staff": "rh"},
    "dynamics": {"staff": "rh"},
    "hairpins": {"staff": "rh", "type": "cresc"},
    "ottavas": {"staff": "rh", "shift": 8},
    "slurs": {},
    "endings": {"number": "1"},
    "breaks": {"type": "system"},
    "barlines": {"type": "double"},
}


def _validate(kind: str, e: dict, doc: dict) -> None:
    def need(cond, msg):
        if not cond:
            raise EditError(msg)

    if "staff" in e and kind != "changes":
        need(e["staff"] in STAVES, f"unknown staff {e['staff']!r}")
    if kind == "notes":
        for f in ("staff", "on", "dur", "pitch"):
            need(f in e, f"a note needs {f}")
        need(q(e["dur"]) > 0, "a note needs a length")
        need(q(e["on"]) >= 0, "a note can't start before the first bar")
        need(isinstance(e["pitch"], int) and 0 <= e["pitch"] <= 127, "pitch out of range")
        e["artic"] = [a for a in (e.get("artic") or []) if a in ARTICS]
        need(e.get("orn") in (None,) + ORNAMENTS, "unknown ornament")
        if e.get("fing") is not None:
            e["fing"] = str(e["fing"])[:5]
        sp = e.get("spell")
        if sp is not None:
            need(isinstance(sp, dict) and sp.get("step") in _ROOTS and int(sp.get("alter", 0)) in (-2, -1, 0, 1, 2),
                 "bad spelling")
            pc = (_ROOTS[sp["step"]] + int(sp.get("alter", 0))) % 12
            if pc != e["pitch"] % 12:
                e["spell"] = None  # the pitch changed: let the key spell it again
        ly = e.get("lyric")
        if ly is not None:
            need(isinstance(ly, dict), "bad lyric")
            text = str(ly.get("text", "")).strip()
            e["lyric"] = None if not text else {"text": text[:40],
                                                "syllabic": ly.get("syllabic") if ly.get("syllabic") in
                                                ("single", "begin", "middle", "end") else "single",
                                                "extend": bool(ly.get("extend"))}
    elif kind == "chords":
        need(str(e.get("text", "")).strip(), "a chord symbol needs text")
        e["text"] = str(e["text"]).strip()[:24]
        p = parse_chord(e["text"])
        e.update(p or {"root_pc": None, "kind": None, "bass_pc": None})
        e.pop("suffix", None)
    elif kind == "dynamics":
        need(e.get("mark") in DYNAMICS, f"unknown dynamic {e.get('mark')!r}")
    elif kind == "hairpins":
        need(e.get("type") in ("cresc", "dim"), "a hairpin is cresc or dim")
    elif kind == "ottavas":
        need(int(e.get("shift", 0)) in (8, 15, -8, -15), "an ottava shifts by 8 or 15")
        e["shift"] = int(e["shift"])
    elif kind == "texts":
        need(str(e.get("text", "")).strip(), "empty text")
        e["text"] = str(e["text"]).strip()[:80]
        need(e.get("kind") in ("expression", "tempo", "rehearsal"), "unknown text kind")
    elif kind == "slurs":
        a, b = find(doc, e["from"]), find(doc, e["to"])
        need(q(a["on"]) != q(b["on"]), "a slur connects notes that come one after the other")
        need((a["staff"] == "vocal") == (b["staff"] == "vocal"), "a slur can't join the voice and the piano")
        if q(b["on"]) < q(a["on"]):
            e["from"], e["to"] = e["to"], e["from"]
        e["staff"] = a["staff"]
    elif kind == "changes":
        t = e.get("type")
        need(t in ("key", "time", "clef"), "unknown change")
        if t == "key":
            need(-7 <= int(e.get("fifths", 99)) <= 7, "key signature out of range")
            e["fifths"] = int(e["fifths"])
            e["mode"] = "minor" if e.get("mode") == "minor" else "major"
        elif t == "time":
            need(1 <= int(e.get("num", 0)) <= 16 and int(e.get("den", 0)) in (2, 4, 8, 16), "bad time signature")
            e["num"], e["den"] = int(e["num"]), int(e["den"])
        else:
            need(e.get("staff") in STAVES and e.get("clef") in CLEFS, "bad clef change")
    elif kind == "barlines":
        need(e.get("type") in BARLINES, "unknown barline")
    elif kind == "breaks":
        need(e.get("type") in ("system", "page"), "unknown break")
    for f in ("start", "end"):
        if f in e:
            e[f] = qs(snap(q(e[f])))
    if "start" in e and "end" in e:
        need(q(e["end"]) > q(e["start"]), "the end must come after the start")


def _to_measure_start(doc: dict, pos) -> Fraction:
    starts = measure_starts(doc)
    pos = q(pos)
    best = min(starts, key=lambda s: abs(s - pos)) if starts else Fraction(0)
    return best


def apply_ops(doc: dict, ops: list[dict]) -> dict:
    """Apply edit operations in place. Returns {"created": [ids], "touched": [ids]}.

    ops: {"op": "add", "kind": <kind>, "item": {...}}
         {"op": "update", "id": <id>, "set": {...}}
         {"op": "delete", "ids": [...]}
         {"op": "clear", "staff", "voice", "start", "end"}     (rest entry: empty a span of a voice)
         {"op": "transpose", "semis": n, "ids": [...] | omitted for everything}
         {"op": "meta", "set": {title, subtitle, composer, lyricist}}
         {"op": "key", "fifths", "mode"}                        (the opening key signature)
         {"op": "time", "num", "den"}                           (only while nothing depends on bar lines)
         {"op": "tempo", "bpm", "visible"}
         {"op": "clef", "staff", "clef"}                        (the opening clef of a staff)
         {"op": "bars", "action": "insert" | "delete", "at": <measure index>, "count": n}
            insert: n empty bars before measure ``at`` (at = number of measures: at the end)
            delete: n bars from measure ``at`` on, with everything in them
    """
    created, touched = [], set()
    for op in ops:
        kind_op = op.get("op")
        if kind_op == "add":
            kind = op.get("kind")
            if kind not in FIELDS:
                raise EditError(f"can't add {kind!r}")
            item = {k: v for k, v in (op.get("item") or {}).items() if k in FIELDS[kind]}
            item = {**copy.deepcopy(DEFAULTS.get(kind, {})), **item}
            if kind in ("barlines", "breaks"):
                item["at"] = qs(_to_measure_start(doc, item.get("at", 0)))
            if kind == "endings":
                item["start"] = qs(_to_measure_start(doc, item.get("start", 0)))
                item["end"] = qs(_to_measure_start(doc, item.get("end", 0)))
                if q(item["end"]) <= q(item["start"]):
                    ms = measures(doc)
                    item["end"] = qs(ms[measure_index(doc, item["start"])]["end"])
            if kind == "changes" and item.get("type") in ("key", "time"):
                item["at"] = qs(_to_measure_start(doc, item.get("at", 0)))
                doc["changes"] = [c for c in doc["changes"] if not (c["type"] == item["type"] and c["at"] == item["at"])]
            _validate(kind, item, doc)
            item["id"] = new_id(doc, kind)
            doc.setdefault(kind, []).append(item)
            created.append(item["id"])
            touched.add(item["id"])
        elif kind_op == "update":
            e = find(doc, op.get("id"))
            kind = kind_of(e["id"])
            new = {**e, **{k: v for k, v in (op.get("set") or {}).items() if k in FIELDS[kind]}}
            _validate(kind, new, doc)
            e.clear()
            e.update(new)
            touched.add(e["id"])
        elif kind_op == "delete":
            for eid in op.get("ids") or []:
                kind = kind_of(eid)
                doc[kind] = [x for x in doc.get(kind, []) if x.get("id") != eid]
        elif kind_op == "clear":
            staff, voice = op.get("staff"), int(op.get("voice") or 1)
            a, b = q(op["start"]), q(op["end"])
            keep = []
            for n in doc["notes"]:
                if n["staff"] != staff or int(n.get("voice", 1)) != voice:
                    keep.append(n)
                    continue
                s, t = q(n["on"]), _end(n)
                if t <= a or s >= b:
                    keep.append(n)
                elif s < a:
                    n["dur"] = qs(a - s)
                    keep.append(n)
                elif t > b:
                    n["on"], n["dur"] = qs(b), qs(t - b)
                    keep.append(n)
            doc["notes"] = keep
        elif kind_op == "transpose":
            semis = int(op.get("semis") or 0)
            ids = set(op.get("ids") or [])
            for n in doc["notes"]:
                if not ids or n["id"] in ids:
                    lo, hi = PITCH_RANGE[n["staff"]]
                    n["pitch"] = int(min(hi, max(lo, n["pitch"] + semis)))
                    n["spell"] = None
                    touched.add(n["id"])
            if not ids:
                transpose_keys(doc, semis)
        elif kind_op == "meta":
            for k, v in (op.get("set") or {}).items():
                if k in ("title", "subtitle", "composer", "lyricist"):
                    doc["meta"][k] = str(v or "")[:200]
        elif kind_op == "key":
            f = int(op.get("fifths", 0))
            if not -7 <= f <= 7:
                raise EditError("key signature out of range")
            doc["key"] = {"fifths": f, "mode": "minor" if op.get("mode") == "minor" else "major"}
            for n in doc["notes"]:
                n["spell"] = None
        elif kind_op == "time":
            num, den = int(op.get("num", 4)), int(op.get("den", 4))
            if not (1 <= num <= 16 and den in (2, 4, 8, 16)):
                raise EditError("bad time signature")
            doc["time"] = {"num": num, "den": den}
        elif kind_op == "tempo":
            if op.get("bpm") is not None:
                bpm = float(op["bpm"])
                if not 10 <= bpm <= 400:
                    raise EditError("tempo out of range")
                doc["tempo"]["bpm"] = bpm
            if op.get("visible") is not None:
                doc["tempo"]["visible"] = bool(op["visible"])
        elif kind_op == "clef":
            if op.get("staff") not in STAVES or op.get("clef") not in CLEFS:
                raise EditError("bad clef")
            doc.setdefault("clefs", {})[op["staff"]] = op["clef"]
        elif kind_op == "bars":
            _edit_bars(doc, op)
        else:
            raise EditError(f"unknown operation {kind_op!r}")
    normalize(doc, touched)
    return {"created": created, "touched": sorted(touched)}


def _edit_bars(doc: dict, op: dict) -> None:
    """Insert empty bars or delete bars; everything after moves along.

    A sheet that follows a recording keeps its bars in step with the audio, so there bars can only
    be added after the end of the music and trailing empty bars past the recording removed."""
    ms = measures(doc)
    action = op.get("action")
    count = int(op.get("count") or 1)
    at = int(op.get("at", len(ms)))
    if count < 1 or not 0 <= at <= len(ms):
        raise EditError("no such bar")
    total = q(doc["total"])
    pickup = q(doc.get("pickup", 0))
    recorded = follows_recording(doc)
    first_full = 1 if pickup > 0 else 0

    def shift(pos0: Fraction, delta: Fraction, drop_to: Fraction | None = None):
        """Move everything at or after pos0 by delta; with drop_to, first delete [pos0, drop_to)."""
        hi = drop_to if drop_to is not None else pos0
        notes = []
        for n in doc["notes"]:
            on, end = q(n["on"]), _end(n)
            if on >= hi:
                n["on"] = qs(on + delta)
            elif on >= pos0:
                continue                                   # inside the deleted bars
            elif end > pos0:
                n["dur"] = qs(pos0 - on)                   # rings into the gap: cut at the bar line
                n["tie"] = False
            notes.append(n)
        doc["notes"] = notes
        for kind in ("chords", "dynamics", "texts", "changes", "barlines", "breaks"):
            keep = []
            for e in doc.get(kind, []):
                at_ = q(e["at"])
                if at_ >= hi:
                    e["at"] = qs(at_ + delta)
                elif at_ >= pos0 and not (kind == "barlines" and at_ == pos0):
                    continue
                keep.append(e)
            doc[kind] = keep
        for kind in ("hairpins", "ottavas", "pedals", "endings"):
            keep = []
            for e in doc.get(kind, []):
                a, b = q(e["start"]), q(e["end"])
                a2 = a + delta if a >= hi else min(a, pos0)
                b2 = b + delta if b >= hi else min(b, pos0)
                if b2 > a2:
                    e["start"], e["end"] = qs(a2), qs(b2)
                    keep.append(e)
            doc[kind] = keep

    if action == "insert":
        if len(ms) + count > MAX_BARS:
            raise EditError("that is more bars than a sheet can hold")
        if at < first_full and len(ms) > first_full:
            raise EditError("bars cannot go before the pickup")
        ref = ms[at - 1] if at > 0 else ms[0]      # the time signature in force just before
        length = bar_length(ref["num"], ref["den"]) * count
        pos0 = ms[at]["start"] if at < len(ms) else total
        if recorded and pos0 < total:
            last = max([_end(n) for n in doc["notes"]], default=Fraction(0))
            if pos0 < last:
                raise EditError("This sheet follows a recording, so bars can only be added after the music ends.")
        shift(pos0, length)
        doc["total"] = qs(total + length)
    elif action == "delete":
        if at >= len(ms):
            raise EditError("no such bar")
        count = min(count, len(ms) - at)
        if at < first_full:
            raise EditError("the pickup bar cannot be deleted")
        if len(ms) - count < first_full + 1:
            raise EditError("a sheet needs at least one bar")
        a, b = ms[at]["start"], ms[at + count - 1]["end"]
        if recorded:
            if b < total or a < q(doc.get("min_total", 0)):
                raise EditError("This sheet follows a recording, so only empty bars after the recording can be removed.")
        shift(a, -(b - a), drop_to=b)
        doc["total"] = qs(total - (b - a))
        doc["min_total"] = qs(min(q(doc.get("min_total", doc["total"])), q(doc["total"])))
    else:
        raise EditError("unknown bar operation")


# --------------------------------------------------------------------------- transposition
def _transpose_fifths(fifths: int, semis: int) -> int:
    # moving the tonic up a semitone is +7 on the line of fifths; keep the signature readable
    f = fifths + 7 * semis
    while f > 6:
        f -= 12
    while f < -6:
        f += 12
    return f


def transpose_keys(doc: dict, semis: int) -> None:
    """Key signatures and chord symbols follow a transposition of every note."""
    if not semis:
        return
    doc["key"]["fifths"] = _transpose_fifths(int(doc["key"]["fifths"]), semis)
    for c in doc.get("changes", []):
        if c["type"] == "key":
            c["fifths"] = _transpose_fifths(int(c["fifths"]), semis)
    from .theory import pretty_name

    for c in doc.get("chords", []):
        if c.get("root_pc") is None:
            continue
        c["root_pc"] = (c["root_pc"] + semis) % 12
        if c.get("bass_pc") is not None:
            c["bass_pc"] = (c["bass_pc"] + semis) % 12
        fifths, mode = key_at(doc, c["at"])
        p = parse_chord(c["text"]) or {}
        text = pretty_name(c["root_pc"], fifths, mode) + (p.get("suffix") or "")
        if c.get("bass_pc") is not None and c["bass_pc"] != c["root_pc"]:
            text += "/" + pretty_name(c["bass_pc"], fifths, mode)
        c["text"] = text


# --------------------------------------------------------------------------- playback / export helpers
def time_map(doc: dict):
    """Quarter-note position -> seconds in the recording (linear past the ends)."""
    import numpy as np

    bq = float(q(doc["timing"].get("beat_ql") or 1))
    bt = np.asarray(doc["timing"].get("beat_times") or [], dtype=float)
    if len(bt) < 2:
        spq = 60.0 / (float(doc["tempo"]["bpm"]) * bq)
        return lambda x: np.asarray(x, dtype=float) * spq
    qs_ = np.arange(len(bt)) * bq

    def f(x):
        x = np.asarray(x, dtype=float)
        t = np.interp(x, qs_, bt)
        t = np.where(x < qs_[0], bt[0] + (x - qs_[0]) * (bt[1] - bt[0]) / bq, t)
        t = np.where(x > qs_[-1], bt[-1] + (x - qs_[-1]) * (bt[-1] - bt[-2]) / bq, t)
        return t
    return f


def tied_chains(doc: dict) -> dict:
    """note id -> id of the note it is tied to (same staff and pitch, starting where it ends)."""
    starts: dict[tuple, str] = {}
    for n in doc["notes"]:
        starts.setdefault((n["staff"], n["pitch"], n["on"]), n["id"])
    out = {}
    for n in doc["notes"]:
        if n.get("tie") and not n.get("grace"):
            nxt = starts.get((n["staff"], n["pitch"], qs(_end(n))))
            if nxt and nxt != n["id"]:
                out[n["id"]] = nxt
    return out


def performed_notes(doc: dict, staves=("rh", "lh")) -> list[tuple]:
    """Sounding notes (start s, end s, pitch, velocity) with ties merged and grace notes placed
    just before their beat. Used by the Notes player and the MIDI export."""
    to_t = time_map(doc)
    ties = tied_chains(doc)
    tied_to = set(ties.values())
    by_id = {n["id"]: n for n in doc["notes"]}
    out = []
    for n in doc["notes"]:
        if n["staff"] not in staves or n["id"] in tied_to:
            continue
        end = _end(n)
        cur = n
        guard = 0
        while cur["id"] in ties and guard < 64:
            cur = by_id[ties[cur["id"]]]
            end = _end(cur)
            guard += 1
        a, b = (float(x) for x in to_t([float(q(n["on"])), float(end)]))
        if n.get("grace"):
            a, b = a - 0.09, a - 0.01
        if "staccato" in (n.get("artic") or []) or "staccatissimo" in (n.get("artic") or []):
            b = a + max(0.06, (b - a) * (0.4 if "staccato" in n["artic"] else 0.25))
        vel = int(n.get("vel") or 64)
        if "accent" in (n.get("artic") or []) or "marcato" in (n.get("artic") or []):
            vel = min(127, vel + 18)
        out.append((max(0.0, a), max(a + 0.03, b), int(n["pitch"]), vel))
    out.sort()
    return out


def performed_pedals(doc: dict) -> list[tuple[float, float]]:
    to_t = time_map(doc)
    out = []
    for p in doc.get("pedals", []):
        a, b = (float(x) for x in to_t([float(q(p["start"])), float(q(p["end"]))]))
        if b > a:
            out.append((a, b))
    return sorted(out)


def timing_json(doc: dict) -> dict:
    """What the player needs to follow the sheet (score/timing.json)."""
    import numpy as np

    to_t = time_map(doc)
    starts = measure_starts(doc)
    bq = q(doc["timing"].get("beat_ql") or 1)
    bt = doc["timing"].get("beat_times") or []
    first = measures(doc)
    num, den = (first[0]["num"], first[0]["den"]) if first else (4, 4)
    return {
        "measure_times": [round(float(t), 3) for t in np.atleast_1d(to_t([float(s) for s in starts]))],
        "measure_ql": [float(s) for s in starts],
        "bpm": float(doc["tempo"]["bpm"]),
        "quarter_bpm": float(doc["tempo"]["bpm"]) * float(beat_length(num, den)),
        "pickup": float(q(doc.get("pickup", 0))),
        "beat_ql": float(bq),
        "beat_times": list(bt),
    }
