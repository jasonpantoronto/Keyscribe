"""MusicXML 4.0 writer for a score doc (score.py): vocal staff + piano grand staff, two voices per staff."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from fractions import Fraction
from xml.sax.saxutils import escape

from . import score as S
from .theory import spell

DIVISIONS = 24  # per quarter note: supports 32nds and triplet 16ths

BINARY_TYPES = {
    Fraction(4): ("whole", 0), Fraction(3): ("half", 1), Fraction(2): ("half", 0),
    Fraction(3, 2): ("quarter", 1), Fraction(1): ("quarter", 0), Fraction(3, 4): ("eighth", 1),
    Fraction(1, 2): ("eighth", 0), Fraction(3, 8): ("16th", 1), Fraction(1, 4): ("16th", 0),
    Fraction(1, 8): ("32nd", 0), Fraction(6): ("whole", 1),
}
TRIPLET_TYPES = {Fraction(4, 3), Fraction(2, 3), Fraction(1, 3), Fraction(1, 6), Fraction(1, 12)}
BEAM_LEVEL = {"eighth": 1, "16th": 2, "32nd": 3}
STEP_ORDER_SHARPS = ["F", "C", "G", "D", "A", "E", "B"]


@dataclass
class Chunk:
    start: Fraction            # offset within the measure
    dur: Fraction
    pitches: list              # empty = rest
    tie_start: bool = False
    tie_stop: bool = False
    event: object = None           # the Ev (chord) this chunk belongs to
    first_of_event: bool = False
    tuplet: str | None = None  # 'start' | 'stop' | 'both' | None
    in_tuplet: bool = False
    beams: dict = field(default_factory=dict)
    measure_rest: bool = False


# ---------------------------------------------------------------------------------------
# duration splitting


def _is_binary(d: Fraction) -> bool:
    return d in BINARY_TYPES


def _is_triplet(d: Fraction) -> bool:
    return d in TRIPLET_TYPES


def beat_is_triplet(boundaries: list, beat_start: Fraction, beat_len: Fraction) -> bool:
    """True if any boundary inside the beat sits on a triplet (not a binary) subdivision."""
    for b in boundaries:
        if beat_start < b < beat_start + beat_len:
            x = (b - beat_start) / beat_len
            binary = (x * 8).denominator == 1
            if not binary and ((x * 3).denominator == 1 or (x * 6).denominator == 1):
                return True
    return False


def split_span(p: Fraction, end: Fraction, beat: Fraction, compound: bool, triplet_beats: set,
               measure_len: Fraction, is_rest: bool) -> list:
    """Split [p, end) (measure-relative) into notatable durations."""
    out = []
    guard = 0
    while p < end and guard < 200:
        guard += 1
        r = end - p
        beat_idx = int(p // beat)
        b0 = beat_idx * beat
        next_beat = b0 + beat
        in_trip = beat_idx in triplet_beats and not compound
        on_beat = p == b0
        cands = []
        if in_trip and not on_beat or (in_trip and on_beat and r < beat):
            # inside a triplet beat: triplet values that stay within the beat
            lim = min(r, next_beat - p)
            for d in (Fraction(2, 3) * beat, Fraction(1, 3) * beat, Fraction(1, 6) * beat):
                rel = (p - b0)
                if d <= lim and (not is_rest or (rel % d) == 0):
                    cands.append(d)
            # fall back to binary values if the span is binary (e.g., quarter on the beat)
            if not cands:
                cands = [d for d in BINARY_TYPES if d <= lim]
        elif on_beat:
            for d in sorted(BINARY_TYPES, reverse=True):
                if d > r:
                    continue
                if is_rest:
                    dotted = d in (Fraction(3), Fraction(3, 2), Fraction(3, 4), Fraction(3, 8), Fraction(6))
                    if compound:
                        ok = (d == beat and p % beat == 0) or (d == 2 * beat and p % (2 * beat) == 0) \
                            or (d < beat and not dotted and p % d == 0)
                    else:
                        ok = not dotted and p % d == 0
                    if ok:
                        cands.append(d)
                else:
                    if compound and d > beat and d % beat != 0:
                        continue  # e.g. no half note crossing a dotted-quarter beat
                    if compound and d == Fraction(1) and p % beat == 0 and r >= beat:
                        continue  # prefer the dotted quarter
                    cands.append(d)
                if cands:
                    break
        else:
            rel = p - b0
            lim = next_beat - p
            if not is_rest and not compound and beat == 1 and rel == Fraction(1, 2):
                # eighth-note syncopation: allow quarter / dotted quarter across the beat
                for d in (Fraction(3, 2), Fraction(1), Fraction(1, 2)):
                    if d <= r:
                        cands.append(d)
                        break
            elif not is_rest and compound and rel == Fraction(1, 2) and r >= 1:
                cands.append(Fraction(1))
            if not cands:
                for d in sorted(BINARY_TYPES, reverse=True):
                    if d <= min(r, lim) and (not is_rest or rel % d == 0):
                        cands.append(d)
                        break
        if not cands:
            # last resort: the largest binary piece that fits
            fits = [d for d in BINARY_TYPES if d <= r]
            d = max(fits) if fits else r
        else:
            d = max(cands)
        out.append((p, d))
        p += d
    return out


# ---------------------------------------------------------------------------------------


def _measure_chunks(events: list, ms: Fraction, me: Fraction, beat: Fraction, compound: bool, rests: bool = True):
    length = me - ms
    segs = []
    for e in events:
        if e.off <= ms or e.on >= me:
            continue
        s, t = max(e.on, ms), min(e.off, me)
        segs.append((s - ms, t - ms, e, e.on < ms, e.off > me))
    segs.sort(key=lambda x: x[0])
    if not segs:
        return [Chunk(start=Fraction(0), dur=length, pitches=[], measure_rest=True)] if rests else []
    bounds = []
    for s, t, *_ in segs:
        bounds += [s, t]
    n_beats = int(-(-length // beat))
    triplet_beats = {k for k in range(n_beats) if beat_is_triplet(bounds, k * beat, beat)}
    chunks = []
    pos = Fraction(0)
    for s, t, e, cont_before, cont_after in segs:
        if s < pos:
            s = pos
        if t <= s:
            continue
        if s > pos:
            for p, d in split_span(pos, s, beat, compound, triplet_beats, length, True):
                chunks.append(Chunk(start=p, dur=d, pitches=[]))
        pieces = split_span(s, t, beat, compound, triplet_beats, length, False)
        for i, (p, d) in enumerate(pieces):
            c = Chunk(start=p, dur=d, pitches=list(e.pitches), event=e)
            c.tie_stop = i > 0 or cont_before
            c.tie_start = i < len(pieces) - 1 or cont_after
            c.first_of_event = i == 0 and not cont_before
            chunks.append(c)
        pos = t
    if pos < length:
        for p, d in split_span(pos, length, beat, compound, triplet_beats, length, True):
            chunks.append(Chunk(start=p, dur=d, pitches=[]))
    _mark_tuplets(chunks, beat, compound)
    _mark_beams(chunks, beat, compound)
    return chunks


def _mark_tuplets(chunks, beat, compound):
    if compound:
        return
    groups: dict[int, list[Chunk]] = {}
    for c in chunks:
        if _is_triplet(c.dur) and not _is_binary(c.dur):
            c.in_tuplet = True
            groups.setdefault(int(c.start // beat), []).append(c)
    for g in groups.values():
        g[0].tuplet = "start"
        g[-1].tuplet = "stop" if len(g) > 1 else "both"


def _note_type(c: Chunk):
    if c.in_tuplet:
        return BINARY_TYPES.get(c.dur * Fraction(3, 2), ("eighth", 0))
    return BINARY_TYPES.get(c.dur, ("quarter", 0))


def _mark_beams(chunks, beat, compound):
    group_len = beat
    groups: dict[int, list[Chunk]] = {}
    for c in chunks:
        groups.setdefault(int(c.start // group_len), []).append(c)
    for g in groups.values():
        run: list[Chunk] = []
        def flush():
            if len(run) >= 2:
                levels = [BEAM_LEVEL.get(_note_type(x)[0], 0) for x in run]
                max_level = max(levels)
                for lvl in range(1, max_level + 1):
                    for i, x in enumerate(run):
                        if levels[i] < lvl:
                            continue
                        prev_ok = i > 0 and levels[i - 1] >= lvl
                        next_ok = i < len(run) - 1 and levels[i + 1] >= lvl
                        if lvl == 1:
                            x.beams[1] = "begin" if i == 0 else "end" if i == len(run) - 1 else "continue"
                        elif prev_ok and next_ok:
                            x.beams[lvl] = "continue"
                        elif next_ok:
                            x.beams[lvl] = "begin"
                        elif prev_ok:
                            x.beams[lvl] = "end"
                        else:
                            x.beams[lvl] = "forward hook" if i == 0 else "backward hook"
            run.clear()
        for c in g:
            t = _note_type(c)[0]
            if c.pitches and t in BEAM_LEVEL:
                run.append(c)
            else:
                flush()
        flush()


# ---------------------------------------------------------------------------------------
# XML helpers


def _dur(d: Fraction) -> int:
    v = d * DIVISIONS
    return int(round(float(v)))


def _key_alters(fifths: int) -> dict:
    alters = {s: 0 for s in "CDEFGAB"}
    if fifths > 0:
        for s in STEP_ORDER_SHARPS[:fifths]:
            alters[s] = 1
    elif fifths < 0:
        for s in reversed(STEP_ORDER_SHARPS[fifths:]):
            alters[s] = -1
    return alters


ACC_NAMES = {2: "double-sharp", 1: "sharp", 0: "natural", -1: "flat", -2: "flat-flat"}
CLEF_XML = {"G2": ("G", 2, 0), "F4": ("F", 4, 0), "G2-8": ("G", 2, -1), "C3": ("C", 3, 0), "C4": ("C", 4, 0)}
ORN_XML = {"trill": "trill-mark", "mordent": "mordent", "inverted-mordent": "inverted-mordent", "turn": "turn"}
ARTIC_XML = {"staccato": "staccato", "staccatissimo": "staccatissimo", "accent": "accent",
             "marcato": "strong-accent", "tenuto": "tenuto"}
HARMONY_TEXT = {"major": "", "minor": "m", "dominant": "7", "major-seventh": "maj7", "minor-seventh": "m7",
                "diminished": "dim", "diminished-seventh": "dim7", "suspended-fourth": "sus4",
                "suspended-second": "sus2", "augmented": "aug", "half-diminished": "m7b5", "major-sixth": "6",
                "minor-sixth": "m6", "dominant-ninth": "9"}


@dataclass
class Ev:
    """One chord of one voice: doc notes sharing onset and length (plus grace notes before it)."""
    on: Fraction
    off: Fraction
    notes: list
    graces: list = field(default_factory=list)

    @property
    def pitches(self):
        return [n["pitch"] for n in self.notes]


def _voice_events(notes: list[dict]) -> list[Ev]:
    groups: dict[tuple, list] = {}
    graces: dict[Fraction, list] = {}
    for n in notes:
        if n.get("grace"):
            graces.setdefault(S.q(n["on"]), []).append(n)
        else:
            groups.setdefault((S.q(n["on"]), S.q(n["dur"])), []).append(n)
    evs = [Ev(on=on, off=on + d, notes=sorted(ns, key=lambda n: n["pitch"])) for (on, d), ns in groups.items()]
    evs.sort(key=lambda e: e.on)
    by_on = {e.on: e for e in evs}
    for on, gs in graces.items():
        host = by_on.get(on)
        if host is None:  # a grace note needs a main note; without one it is dropped from the sheet
            continue
        host.graces = sorted(gs, key=lambda n: n["pitch"])
    return evs


class _Accidentals:
    """Accidentals within one staff and measure (both voices share them)."""

    def __init__(self, fifths):
        self.key = _key_alters(fifths)
        self.state = {}

    def needs(self, step, octave, alter, tied_continuation):
        cur = self.state.get((step, octave), self.key[step])
        self.state[(step, octave)] = alter
        if tied_continuation:
            return None
        return ACC_NAMES[alter] if cur != alter else None


def _spelled(n: dict, fifths: int, mode: str):
    sp = n.get("spell")
    if sp:
        step, alter = sp["step"], int(sp.get("alter", 0))
        octave = (n["pitch"] - alter - S._ROOTS[step]) // 12 - 1
        return step, alter, octave
    return spell(n["pitch"], fifths, mode)


def _spelling_map(doc: dict, ties: dict) -> dict:
    """note id -> (step, alter, octave): spelled in the key where the note starts; a tied note keeps
    the spelling of the note it continues (also across a key change)."""
    out = {}
    src_of = {v: k for k, v in ties.items()}
    for n in sorted(doc["notes"], key=lambda n: S.q(n["on"])):
        src = src_of.get(n["id"])
        if src in out and not n.get("spell"):
            out[n["id"]] = out[src]
        else:
            fifths, mode = S.key_at(doc, n["on"])
            out[n["id"]] = _spelled(n, fifths, mode)
    return out


def _direction(content: str, placement: str, staff: int | None, offset_div: int = 0, sound: str = "",
               voice: int | None = None):
    s = f'<direction placement="{placement}"><direction-type>{content}</direction-type>'
    if offset_div:
        s += f"<offset>{offset_div}</offset>"
    if voice:
        s += f"<voice>{voice}</voice>"
    if staff:
        s += f"<staff>{staff}</staff>"
    s += sound + "</direction>"
    return s


def _harmony_xml(c: dict, fifths: int, mode: str, offset_div: int) -> tuple[str, str]:
    """(xml, mei class): a <harmony> when the text parses as a chord, else plain words."""
    if c.get("root_pc") is None or not c.get("kind"):
        return _direction(f"<words>{escape(c.get('text', ''))}</words>", "above", None, offset_div), "dir"
    step, alter, _ = spell(60 + c["root_pc"], fifths, mode)
    kind = c["kind"]
    text = HARMONY_TEXT.get(kind, "")
    x = ['<harmony print-frame="no">', f"<root><root-step>{step}</root-step>"]
    if alter:
        x.append(f"<root-alter>{alter}</root-alter>")
    x.append("</root>")
    x.append(f'<kind text="{text}">{kind}</kind>')
    if c.get("bass_pc") is not None and c["bass_pc"] != c["root_pc"]:
        bstep, balter, _ = spell(60 + c["bass_pc"], fifths, mode)
        x.append(f"<bass><bass-step>{bstep}</bass-step>")
        if balter:
            x.append(f"<bass-alter>{balter}</bass-alter>")
        x.append("</bass>")
    if offset_div:
        x.append(f"<offset>{offset_div}</offset>")
    x.append("</harmony>")
    return "".join(x), "harm"


def _type_xml(dur: Fraction, triplet: bool = False):
    if triplet:
        return BINARY_TYPES.get(dur * Fraction(3, 2), ("eighth", 0))
    return BINARY_TYPES.get(dur, ("quarter", 0))


# ---------------------------------------------------------------------------------------
# the writer


class Emitted:
    """Ids of the sheet elements Verovio does not keep (chord symbols, dynamics, ...), per measure and
    in document order, so render.py can give them their doc ids back in the SVG."""

    def __init__(self):
        self.by_measure: dict[int, list[tuple[str, str]]] = {}

    def add(self, mi: int, cls: str, eid: str):
        self.by_measure.setdefault(mi, []).append((cls, eid))


def piano_lyrics(doc: dict) -> dict:
    """Piano-only layout: each sung syllable goes under the nearest right-hand chord."""
    rh = {}
    for n in doc["notes"]:
        if n["staff"] == "rh" and not n.get("grace"):
            on = S.q(n["on"])
            if on not in rh or n["pitch"] > rh[on]["pitch"]:
                rh[on] = n
    if not rh:
        return {}
    ons = sorted(rh)
    out: dict[str, dict] = {}
    import bisect

    for v in doc["notes"]:
        if v["staff"] != "vocal" or not v.get("lyric"):
            continue
        on = S.q(v["on"])
        i = bisect.bisect_left(ons, on)
        cands = [ons[j] for j in (i - 1, i) if 0 <= j < len(ons)]
        best = min(cands, key=lambda o: abs(o - on))
        if abs(best - on) > 1:
            continue
        host = rh[best]["id"]
        ly = dict(v["lyric"])
        if host in out:
            prev = out[host]
            sep = "" if prev.get("syllabic") in ("begin", "middle") else " "
            prev["text"] = prev["text"] + sep + ly["text"]
            if ly.get("syllabic") in ("end", "single"):
                prev["syllabic"] = "single" if prev.get("syllabic") in ("single", "end") else "end"
            continue
        out[host] = ly
    return out


def write_musicxml(doc: dict, path=None, *, layout: str = "vocal_piano", show_chords: bool = True,
                   show_pedal: bool = True, show_dynamics: bool = True, emitted: Emitted | None = None) -> str:
    emitted = emitted or Emitted()
    meas = S.measures(doc)
    staves_present = doc.get("staves") or ["rh", "lh"]
    vocal_notes = [n for n in doc["notes"] if n["staff"] == "vocal"]
    # (a sheet written from scratch keeps its empty voice staff, to be written on)
    has_vocal = layout == "vocal_piano" and "vocal" in staves_present and (bool(vocal_notes) or bool(doc.get("keep_vocal")))
    top = "vocal" if has_vocal else "rh"
    lyr_map = piano_lyrics(doc) if not has_vocal else {}
    ties = S.tied_chains(doc)
    tie_targets = set(ties.values())
    spelling = _spelling_map(doc, ties)

    # per staff and voice: chord events
    events: dict[tuple[str, int], list[Ev]] = {}
    for staff in S.STAVES:
        for voice in (1, 2):
            ns = [n for n in doc["notes"] if n["staff"] == staff and int(n.get("voice", 1)) == voice]
            events[(staff, voice)] = _voice_events(ns)

    # slurs: note id -> [(number, 'start'|'stop', slur id)]
    slur_marks: dict[str, list] = {}
    active: dict[str, list[tuple[Fraction, int]]] = {}
    note_by_id = {n["id"]: n for n in doc["notes"]}
    for s in sorted(doc.get("slurs", []), key=lambda s: S.q(note_by_id[s["from"]]["on"])):
        a, b = note_by_id[s["from"]], note_by_id[s["to"]]
        staff = a["staff"]
        used = [num for end, num in active.get(staff, []) if end >= S.q(a["on"])]
        num = next(i for i in range(1, 7) if i not in used) if len(used) < 6 else 1
        active.setdefault(staff, []).append((S._end(b), num))
        slur_marks.setdefault(a["id"], []).append((num, "start", s["id"]))
        slur_marks.setdefault(b["id"], []).append((num, "stop", s["id"]))

    out = ['<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
           '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">',
           '<score-partwise version="4.0">']
    meta = doc.get("meta", {})
    out.append(f"<work><work-title>{escape(meta.get('title') or 'Untitled')}</work-title></work>")
    out.append("<identification>")
    if meta.get("composer"):
        out.append(f'<creator type="composer">{escape(meta["composer"])}</creator>')
    if meta.get("lyricist"):
        out.append(f'<creator type="lyricist">{escape(meta["lyricist"])}</creator>')
    out.append("<encoding><software>Keyscribe</software>"
               f"<encoding-date>{_dt.date.today().isoformat()}</encoding-date></encoding>")
    out.append("</identification>")
    out.append("<part-list>")
    if has_vocal:
        out.append('<score-part id="P1"><part-name>Voice</part-name><part-abbreviation>Vo.</part-abbreviation>'
                   '<score-instrument id="P1-I1"><instrument-name>Voice</instrument-name></score-instrument>'
                   '<midi-instrument id="P1-I1"><midi-channel>2</midi-channel><midi-program>54</midi-program>'
                   '</midi-instrument></score-part>')
    out.append('<score-part id="P2"><part-name>Piano</part-name><part-abbreviation>Pno.</part-abbreviation>'
               '<score-instrument id="P2-I1"><instrument-name>Piano</instrument-name></score-instrument>'
               '<midi-instrument id="P2-I1"><midi-channel>1</midi-channel><midi-program>1</midi-program>'
               '</midi-instrument></score-part>')
    out.append("</part-list>")

    ctx = dict(pieces={}, spelling=spelling, doc=doc, meas=meas, events=events, ties=ties, tie_targets=tie_targets, slur_marks=slur_marks,
               lyr_map=lyr_map, emitted=emitted, top=top, show_chords=show_chords, show_pedal=show_pedal,
               show_dynamics=show_dynamics, has_vocal=has_vocal)
    if has_vocal:
        out.append('<part id="P1">')
        for mi in range(len(meas)):
            out.append(_measure(ctx, mi, [("vocal", 1)]))
        out.append("</part>")
    out.append('<part id="P2">')
    for mi in range(len(meas)):
        out.append(_measure(ctx, mi, [("rh", 1), ("lh", 2)]))
    out.append("</part>")
    out.append("</score-partwise>")
    xml = "\n".join(out)
    if path is not None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
    return xml


def _measure(ctx, mi: int, staves: list[tuple[str, int]]) -> str:
    doc, meas = ctx["doc"], ctx["meas"]
    m = meas[mi]
    ms, me = m["start"], m["end"]
    num, den = m["num"], m["den"]
    compound = S.is_compound(num, den)
    beat = S.beat_length(num, den)
    fifths, mode = S.key_at(doc, ms)
    pickup = S.q(doc.get("pickup", 0)) > 0
    number = mi if pickup else mi + 1
    implicit = ' implicit="yes"' if (mi == 0 and pickup) else ""
    x = [f'<measure number="{number}"{implicit}>']
    first_part = staves[0][0] in ("vocal",) or not ctx["has_vocal"]
    multi = len(staves) > 1

    # system / page breaks
    for b in doc.get("breaks", []):
        if S.q(b["at"]) == ms and mi > 0:
            x.append('<print new-page="yes"/>' if b["type"] == "page" else '<print new-system="yes"/>')
    # attributes
    attrs = []
    if mi == 0:
        attrs.append(f"<divisions>{DIVISIONS}</divisions>")
    key_change = mi > 0 and S.key_at(doc, meas[mi - 1]["start"]) != (fifths, mode)
    if mi == 0 or key_change:
        attrs.append(f"<key><fifths>{fifths}</fifths><mode>{mode}</mode></key>")
    prev = meas[mi - 1] if mi > 0 else None
    time_change = prev is not None and (prev["num"], prev["den"]) != (num, den)
    if mi == 0 or time_change:
        attrs.append(f"<time><beats>{num}</beats><beat-type>{den}</beat-type></time>")
    if mi == 0:
        if multi:
            attrs.append(f"<staves>{len(staves)}</staves>")
        for staff, k in staves:
            attrs.append(_clef_xml(S.clef_at(doc, staff, 0), k if multi else None))
    else:
        for staff, k in staves:
            for c in S.changes_of(doc, "clef"):
                if c["staff"] == staff and S.q(c["at"]) == ms:
                    attrs.append(_clef_xml(c["clef"], k if multi else None))
    if attrs:
        x.append("<attributes>" + "".join(attrs) + "</attributes>")
    # left barline: repeat start / ending start
    endings = [e for e in doc.get("endings", []) if S.q(e["start"]) == ms]
    rep_start = any(b["type"] == "repeat-start" and S.q(b["at"]) == ms for b in doc.get("barlines", []))
    if endings or rep_start:
        s = '<barline location="left">'
        if rep_start:
            s += "<bar-style>heavy-light</bar-style>"
        for e in endings[:1]:
            num_txt = escape(str(e["number"]))
            s += f'<ending number="{num_txt}" type="start">{num_txt}.</ending>'
        if rep_start:
            s += '<repeat direction="forward"/>'
        x.append(s + "</barline>")
    if mi == 0 and first_part and doc.get("tempo", {}).get("visible", True):
        x.append(_tempo_direction(doc, num, den, staves[0][1] if multi else None))
        ctx["emitted"].add(mi, "tempo", "tempo")

    for si, (staff, k) in enumerate(staves):
        if si > 0:
            x.append(f"<backup><duration>{_dur(me - ms)}</duration></backup>")
        x.extend(_staff_measure(ctx, mi, staff, k if multi else None, fifths, mode, beat, compound))
    # right barline
    style = None
    rep_end = False
    for b in doc.get("barlines", []):
        if S.q(b["at"]) == me or (b["type"] == "final" and mi == len(meas) - 1 and S.q(b["at"]) >= me):
            if b["type"] == "repeat-end":
                rep_end = True
            else:
                style = {"double": "light-light", "final": "light-heavy", "dashed": "dashed"}.get(b["type"], style)
    if mi == len(meas) - 1 and style is None and not rep_end:
        style = "light-heavy"
    end_stop = [e for e in doc.get("endings", []) if S.q(e["end"]) == me]
    if style or rep_end or end_stop:
        s = '<barline location="right">'
        s += f"<bar-style>{'light-heavy' if rep_end else style}</bar-style>"
        for e in end_stop:
            s += f'<ending number="{escape(str(e["number"]))}" type="{"stop" if rep_end else "discontinue"}"/>'
        if rep_end:
            s += '<repeat direction="backward"/>'
        x.append(s + "</barline>")
    x.append("</measure>")
    return "".join(x)


def _clef_xml(clef: str, number: int | None) -> str:
    sign, line, octave = CLEF_XML.get(clef, CLEF_XML["G2"])
    n = f' number="{number}"' if number else ""
    oc = f"<clef-octave-change>{octave}</clef-octave-change>" if octave else ""
    return f"<clef{n}><sign>{sign}</sign><line>{line}</line>{oc}</clef>"


def _tempo_direction(doc, num, den, staff):
    bpm = float(doc.get("tempo", {}).get("bpm") or 100)
    compound = S.is_compound(num, den)
    unit = "<beat-unit>quarter</beat-unit><beat-unit-dot/>" if compound else (
        "<beat-unit>quarter</beat-unit>" if den == 4 else
        "<beat-unit>eighth</beat-unit>" if den == 8 else "<beat-unit>half</beat-unit>" if den == 2 else
        "<beat-unit>16th</beat-unit>")
    qbpm = bpm * float(S.beat_length(num, den))
    content = f'<metronome parentheses="no">{unit}<per-minute>{int(round(bpm))}</per-minute></metronome>'
    return _direction(content, "above", staff, sound=f'<sound tempo="{qbpm:.2f}"/>')


def _staff_measure(ctx, mi, staff, staff_no, fifths, mode, beat, compound) -> list[str]:
    """Both voices of one staff in one measure, with the directions anchored to this staff."""
    m = ctx["meas"][mi]
    ms, me = m["start"], m["end"]
    v1 = _measure_chunks(ctx["events"][(staff, 1)], ms, me, beat, compound)
    v2 = _measure_chunks(ctx["events"][(staff, 2)], ms, me, beat, compound, rests=False)
    two = any(c.pitches for c in v2)
    if two:
        v2 = _measure_chunks(ctx["events"][(staff, 2)], ms, me, beat, compound)  # now with its rests
    else:
        v2 = []
    # accidentals in time order across both voices
    acc = _Accidentals(fifths)
    marks: dict[tuple[int, int, int], str | None] = {}
    order = sorted([(c.start, 0, i) for i, c in enumerate(v1)] + [(c.start, 1, i) for i, c in enumerate(v2)])
    for _, vi, ci in order:
        c = (v1, v2)[vi][ci]
        if not c.pitches:
            continue
        for j, n in enumerate(c.event.notes):
            step, alter, octave = ctx["spelling"][n["id"]]
            cont = c.tie_stop or (c.first_of_event and n["id"] in ctx["tie_targets"])
            marks[(vi, ci, j)] = acc.needs(step, octave, alter, cont)
    # directions belonging to this staff
    dirs = _directions_for(ctx, mi, staff, staff_no, ms, me, fifths, mode)
    voice_no = {"vocal": (1, 2), "rh": (1, 2), "lh": (5, 6)}[staff]
    x = []
    x.extend(_voice_xml(ctx, mi, staff, staff_no, voice_no[0], v1, 0, marks, dirs, ms, fifths, mode,
                        stem="up" if two else None))
    if two:
        x.append(f"<backup><duration>{_dur(me - ms)}</duration></backup>")
        x.extend(_voice_xml(ctx, mi, staff, staff_no, voice_no[1], v2, 1, marks, [], ms, fifths, mode, stem="down"))
    return x


def _directions_for(ctx, mi, staff, staff_no, ms, me, fifths, mode):
    """[(position, order, xml, mei class, id)] for the directions drawn on this staff in this measure."""
    doc = ctx["doc"]
    d = []
    if staff == ctx["top"] and ctx["show_chords"]:
        for c in doc.get("chords", []):
            at = S.q(c["at"])
            if ms <= at < me:
                cls = "harm" if c.get("root_pc") is not None and c.get("kind") else "dir"
                d.append((at, 0, ("harmony", c), cls, c["id"]))
    for t in doc.get("texts", []):
        at = S.q(t["at"])
        if t.get("staff", "rh") == staff and ms <= at < me:
            d.append((at, 1, ("text", t), "reh" if t.get("kind") == "rehearsal" else "dir", t["id"]))
    last = mi == len(ctx["meas"]) - 1

    def ends_here(b):
        # a line that ends on a bar line is closed at the start of the next measure, so Verovio never
        # sees it start and end on the same note
        return (ms <= b < me and b > ms) or (b == ms and mi > 0) or (last and b == me)

    for item in ctx.setdefault("carry", {}).pop((staff, mi), []):
        d.append((ms, -1, item, None, item[1]["id"]))
    if ctx["show_dynamics"]:
        for dy in doc.get("dynamics", []):
            at = S.q(dy["at"])
            if dy.get("staff", "rh") == staff and ms <= at < me:
                d.append((at, 2, ("dyn", dy), "dynam", dy["id"]))
        for h in doc.get("hairpins", []):
            a, b = S.q(h["start"]), S.q(h["end"])
            if h.get("staff", "rh") == staff:
                if ms <= a < me:
                    d.append((a, 3, ("wedge", h, "start"), None, h["id"]))
                if ends_here(b):
                    d.append((b, -1, ("wedge", h, "stop"), None, h["id"]))
    for o in doc.get("ottavas", []):
        a, b = S.q(o["start"]), S.q(o["end"])
        if o.get("staff", "rh") == staff:
            if ms <= a < me:
                d.append((a, 4, ("octave", o, "start"), "octave", o["id"]))
            if ends_here(b):
                d.append((b, -1, ("octave", o, "stop"), None, o["id"]))
    if staff == "lh" and ctx["show_pedal"]:
        for p in doc.get("pedals", []):
            a, b = S.q(p["start"]), S.q(p["end"])
            if ms <= a < me:
                d.append((a, 5, ("pedal", p, "start"), "pedal", p["id"] + ":a"))
            if ms < b <= me:
                d.append((b, -2, ("pedal", p, "stop"), "pedal", p["id"] + ":b"))
    for c in S.changes_of(doc, "clef"):
        at = S.q(c["at"])
        if c["staff"] == staff and ms < at < me:
            d.append((at, -3, ("clef", c), None, c["id"]))
    d.sort(key=lambda t: (t[0], t[1]))
    return d


def _dir_xml(item, staff_no, offset_div, fifths, mode, voice_no):
    kind = item[0]
    if kind == "harmony":
        return _harmony_xml(item[1], fifths, mode, offset_div)[0]
    if kind == "text":
        t = item[1]
        if t.get("kind") == "rehearsal":
            content = f'<rehearsal enclosure="square">{escape(t["text"])}</rehearsal>'
        elif t.get("kind") == "tempo":
            content = f'<words font-weight="bold">{escape(t["text"])}</words>'
        else:
            content = f'<words font-style="italic">{escape(t["text"])}</words>'
        return _direction(content, "above", staff_no, offset_div)
    if kind == "dyn":
        return _direction(f"<dynamics><{item[1]['mark']}/></dynamics>", "below", staff_no, offset_div)
    if kind == "wedge":
        h, typ = item[1], item[2]
        if typ == "start":
            w = "crescendo" if h.get("type") == "cresc" else "diminuendo"
            return _direction(f'<wedge type="{w}" id="{h["id"]}"/>', "below", staff_no, offset_div)
        return _direction('<wedge type="stop"/>', "below", staff_no, offset_div)
    if kind == "octave":
        o, typ = item[1], item[2]
        size = abs(int(o.get("shift", 8)))
        size = 15 if size == 15 else 8
        if typ == "start":
            t = "down" if int(o["shift"]) > 0 else "up"
            return _direction(f'<octave-shift type="{t}" size="{size}"/>', "above" if int(o["shift"]) > 0 else "below",
                              staff_no, offset_div)
        return _direction(f'<octave-shift type="stop" size="{size}"/>', "above", staff_no, offset_div)
    if kind == "pedal":
        return _direction(f'<pedal type="{item[2]}" line="no"/>', "below", staff_no, offset_div)
    if kind == "clef":
        return "<attributes>" + _clef_xml(item[1]["clef"], staff_no) + "</attributes>"
    return ""


def _voice_xml(ctx, mi, staff, staff_no, voice, chunks, vi, marks, dirs, ms, fifths, mode, stem=None) -> list[str]:
    x = []
    pending = list(dirs)
    me = ctx["meas"][mi]["end"]
    rest_k = 0
    for ci, c in enumerate(chunks):
        c_abs = ms + c.start
        c_end = c_abs + c.dur
        while pending and pending[0][0] < c_end:
            pos, order, item, cls, eid = pending.pop(0)
            off = _dur(max(Fraction(0), pos - c_abs))
            if item[0] == "clef" and off:
                pending.insert(0, (pos, order, item, cls, eid))  # wait until the chunk that starts there
                break
            if item[0] in ("wedge", "octave") and item[2] == "stop" and pos > c_abs:
                # a line can't end inside the note it started on: end it after this note
                if c_end >= me and mi < len(ctx["meas"]) - 1:
                    ctx.setdefault("carry", {}).setdefault((staff, mi + 1), []).append(item)
                else:
                    pending.append((c_end, order, item, cls, eid))
                    pending.sort(key=lambda t: (t[0], t[1]))
                continue
            x.append(_dir_xml(item, staff_no, off, fifths, mode, voice))
            if cls:
                ctx["emitted"].add(mi, cls, eid)
        if not c.pitches:
            # rest ids carry staff, voice and position so the editor knows where a click landed
            rid = f"r_{staff}{voice}_{S.qs(c_abs).replace('/', '-')}"
            rest_k += 1
            x.append(_rest_xml(c, rid, staff_no, voice))
            continue
        x.append(_chord_xml(ctx, c, vi, ci, marks, staff, staff_no, voice, fifths, mode, stem, ms))
    for pos, _, item, cls, eid in pending:  # at the bar line, after the last note
        if pos <= me:
            x.append(_dir_xml(item, staff_no, 0, fifths, mode, voice))
            if cls:
                ctx["emitted"].add(mi, cls, eid)
    return x


def _rest_xml(c: Chunk, rid: str, staff_no, voice) -> str:
    dur = _dur(c.dur)
    staff_xml = f"<staff>{staff_no}</staff>" if staff_no else ""
    if c.measure_rest:
        return f'<note id="{rid}"><rest measure="yes"/><duration>{dur}</duration><voice>{voice}</voice>{staff_xml}</note>'
    t, dots = _type_xml(c.dur, c.in_tuplet)
    s = f'<note id="{rid}"><rest/><duration>{dur}</duration><voice>{voice}</voice><type>{t}</type>' + "<dot/>" * dots
    s += _time_mod(c) + staff_xml + _tuplet_notations(c) + "</note>"
    return s


def _chord_xml(ctx, c: Chunk, vi, ci, marks, staff, staff_no, voice, fifths, mode, stem, ms) -> str:
    ev = c.event
    dur = _dur(c.dur)
    t, dots = _type_xml(c.dur, c.in_tuplet)
    staff_xml = f"<staff>{staff_no}</staff>" if staff_no else ""
    parts = []
    # grace notes come right before the first piece of their chord
    if c.first_of_event and ev.graces:
        gt, _ = _type_xml(S.q(ev.graces[0]["dur"]))
        if gt not in ("eighth", "16th", "32nd", "quarter"):
            gt = "eighth"
        for gi, g in enumerate(ev.graces):
            step, alter, octave = ctx["spelling"][g["id"]]
            s = [f'<note id="{g["id"]}"><grace slash="yes"/>']
            if gi > 0:
                s.append("<chord/>")
            s.append(f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "") +
                     f"<octave>{octave}</octave></pitch>")
            s.append(f"<voice>{voice}</voice><type>{gt}</type>")
            if alter:
                s.append(f"<accidental>{ACC_NAMES[alter]}</accidental>")
            s.append(staff_xml)
            s.append("</note>")
            parts.append("".join(s))
    artics = []
    for n in ev.notes:
        for a in n.get("artic") or []:
            if a not in artics:
                artics.append(a)
    orn = next((n.get("orn") for n in ev.notes if n.get("orn")), None)
    arp = any(n.get("arp") for n in ev.notes)
    last_piece = not c.tie_start
    for j, n in enumerate(ev.notes):
        step, alter, octave = ctx["spelling"][n["id"]]
        if c.first_of_event:
            nid = n["id"]
        else:  # a tied continuation of the same note (across a beat or a bar line): id~position
            nid = f"{n['id']}~{S.qs(ms + c.start).replace('/', '-')}"
        s = [f'<note id="{nid}">']
        if j > 0:
            s.append("<chord/>")
        s.append(f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "") +
                 f"<octave>{octave}</octave></pitch>")
        s.append(f"<duration>{dur}</duration>")
        tie_stop = c.tie_stop or (c.first_of_event and n["id"] in ctx["tie_targets"])
        tie_start = c.tie_start or (last_piece and n["id"] in ctx["ties"])
        if tie_stop:
            s.append('<tie type="stop"/>')
        if tie_start:
            s.append('<tie type="start"/>')
        s.append(f"<voice>{voice}</voice><type>{t}</type>" + "<dot/>" * dots)
        acc = marks.get((vi, ci, j))
        if acc:
            s.append(f"<accidental>{acc}</accidental>")
        s.append(_time_mod(c))
        if stem:
            s.append(f"<stem>{stem}</stem>")
        s.append(staff_xml)
        if j == 0:
            for lvl in sorted(c.beams):
                s.append(f'<beam number="{lvl}">{c.beams[lvl]}</beam>')
        nots = []
        if tie_stop:
            nots.append('<tied type="stop"/>')
        if tie_start:
            nots.append('<tied type="start"/>')
        for num, typ, sid in ctx["slur_marks"].get(n["id"], []):
            if (typ == "start" and c.first_of_event) or (typ == "stop" and last_piece):
                idattr = f' id="{sid}"' if typ == "start" else ""
                nots.append(f'<slur{idattr} type="{typ}" number="{num}"/>')
        if j == 0 and c.tuplet:
            if c.tuplet == "both":
                nots.append('<tuplet type="start" bracket="yes"/><tuplet type="stop"/>')
            else:
                br = ' bracket="yes"' if c.tuplet == "start" else ""
                nots.append(f'<tuplet type="{c.tuplet}"{br}/>')
        if arp and c.first_of_event:
            nots.append("<arpeggiate/>")
        if j == 0 and c.first_of_event:
            arts = [ARTIC_XML[a] for a in artics if a in ARTIC_XML]
            if arts:
                nots.append("<articulations>" + "".join(f"<{a}/>" for a in arts) + "</articulations>")
            if orn:
                nots.append(f"<ornaments><{ORN_XML[orn]}/></ornaments>")
        if j == 0 and last_piece and "fermata" in artics:
            nots.append(f'<fermata id="{n["id"]}:ferm" type="upright"/>')
        if n.get("fing") and c.first_of_event:
            nots.append(f"<technical><fingering>{escape(str(n['fing']))}</fingering></technical>")
        if nots:
            s.append("<notations>" + "".join(nots) + "</notations>")
        if j == 0 and c.first_of_event:
            ly = n.get("lyric") if staff == "vocal" or not ctx["lyr_map"] else ctx["lyr_map"].get(n["id"])
            if ly is None and staff == "vocal":
                ly = next((m.get("lyric") for m in ev.notes if m.get("lyric")), None)
            if ly and ly.get("text"):
                syl = ly.get("syllabic") or "single"
                ls = f'<lyric number="1"><syllabic>{syl}</syllabic><text>{escape(ly["text"])}</text>'
                if ly.get("extend"):
                    ls += "<extend/>"
                s.append(ls + "</lyric>")
        s.append("</note>")
        parts.append("".join(s))
    return "".join(parts)


def _time_mod(c):
    if not c.in_tuplet:
        return ""
    return "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"


def _tuplet_notations(c):
    if not c.tuplet:
        return ""
    if c.tuplet == "both":
        return '<notations><tuplet type="start" bracket="yes"/><tuplet type="stop"/></notations>'
    br = ' bracket="yes"' if c.tuplet == "start" else ""
    return f'<notations><tuplet type="{c.tuplet}"{br}/></notations>'
