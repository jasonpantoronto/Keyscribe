"""MusicXML 4.0 writer for a ScoreSpec (vocal staff + piano grand staff)."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from fractions import Fraction
from xml.sax.saxutils import escape

from .arrange import NEvent, ScoreSpec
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
    event: NEvent | None = None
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


def _measure_chunks(events: list[NEvent], ms: Fraction, me: Fraction, beat: Fraction, compound: bool):
    length = me - ms
    segs = []
    for e in events:
        if e.off <= ms or e.on >= me:
            continue
        s, t = max(e.on, ms), min(e.off, me)
        segs.append((s - ms, t - ms, e, e.on < ms, e.off > me))
    segs.sort(key=lambda x: x[0])
    if not segs:
        return [Chunk(start=Fraction(0), dur=length, pitches=[], measure_rest=True)]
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


class _Accidentals:
    def __init__(self, fifths, mode="major"):
        self.fifths = fifths
        self.mode = mode
        self.key = _key_alters(fifths)
        self.state = {}

    def reset(self):
        self.state = {}

    def needs(self, step, octave, alter, tied_continuation):
        cur = self.state.get((step, octave), self.key[step])
        if tied_continuation:
            self.state[(step, octave)] = alter
            return None
        self.state[(step, octave)] = alter
        if cur != alter:
            return ACC_NAMES[alter]
        return None


def _harmony_xml(label_kind, root_pc, bass_pc, fifths, mode, offset_div):
    kind_map = {"major": ("major", ""), "minor": ("minor", "m"), "dominant": ("dominant", "7"),
                "major-seventh": ("major-seventh", "maj7"), "minor-seventh": ("minor-seventh", "m7"),
                "diminished": ("diminished", "dim"), "suspended-fourth": ("suspended-fourth", "sus4"),
                "suspended-second": ("suspended-second", "sus2"), "augmented": ("augmented", "aug"),
                "half-diminished": ("half-diminished", "m7b5"), "major-sixth": ("major-sixth", "6")}
    kind, text = kind_map.get(label_kind, ("major", ""))
    step, alter, _ = spell(60 + root_pc, fifths, mode)
    x = ['<harmony print-frame="no">', f"<root><root-step>{step}</root-step>"]
    if alter:
        x.append(f"<root-alter>{alter}</root-alter>")
    x.append("</root>")
    x.append(f'<kind text="{text}">{kind}</kind>')
    if bass_pc is not None and bass_pc != root_pc:
        bstep, balter, _ = spell(60 + bass_pc, fifths, mode)
        x.append(f"<bass><bass-step>{bstep}</bass-step>")
        if balter:
            x.append(f"<bass-alter>{balter}</bass-alter>")
        x.append("</bass>")
    if offset_div:
        x.append(f"<offset>{offset_div}</offset>")
    x.append("</harmony>")
    return "".join(x)


def _direction(content: str, placement: str, staff: int | None, offset_div: int = 0, sound: str = ""):
    s = f'<direction placement="{placement}"><direction-type>{content}</direction-type>'
    if offset_div:
        s += f"<offset>{offset_div}</offset>"
    if staff:
        s += f"<staff>{staff}</staff>"
    s += sound + "</direction>"
    return s


# ---------------------------------------------------------------------------------------


def write_musicxml(spec: ScoreSpec, path=None) -> str:
    beat = spec.beat_ql
    starts = spec.measure_starts()
    ends = starts[1:] + [spec.total_ql]
    fifths, mode = spec.key.fifths, spec.key.mode
    has_vocal = "vocal" in spec.staves
    top_staff = "vocal" if has_vocal else "rh"

    # pre-compute chunks per staff per measure
    staff_chunks = {}
    for name, events in spec.staves.items():
        staff_chunks[name] = [_measure_chunks(events, ms, me, beat, spec.compound) for ms, me in zip(starts, ends)]

    out = ['<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
           '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">',
           '<score-partwise version="4.0">']
    out.append(f"<work><work-title>{escape(spec.title)}</work-title></work>")
    out.append("<identification>")
    if spec.composer:
        out.append(f'<creator type="composer">{escape(spec.composer)}</creator>')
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

    tempo_xml = _tempo_direction(spec)

    if has_vocal:
        out.append('<part id="P1">')
        acc = _Accidentals(fifths, mode)
        for mi, (ms, me) in enumerate(zip(starts, ends)):
            out.append(_measure_open(mi, spec, ms, me))
            if mi == 0:
                out.append(_attributes(spec, staves=1, clefs=[("G", 2)]))
                out.append(tempo_xml.replace("<staff>1</staff>", ""))
            acc.reset()
            chords = [c for c in spec.chords if ms <= c[0] < me] if top_staff == "vocal" else []
            out.extend(_staff_notes(staff_chunks["vocal"][mi], acc, 1, None, chords, [], [], ms, fifths, mode,
                                    lyrics=True))
            if mi == len(starts) - 1:
                out.append('<barline location="right"><bar-style>light-heavy</bar-style></barline>')
            out.append("</measure>")
        out.append("</part>")

    out.append('<part id="P2">')
    acc_r, acc_l = _Accidentals(fifths, mode), _Accidentals(fifths, mode)
    for mi, (ms, me) in enumerate(zip(starts, ends)):
        out.append(_measure_open(mi, spec, ms, me))
        if mi == 0:
            out.append(_attributes(spec, staves=2, clefs=[("G", 2), ("F", 4)]))
            if not has_vocal:
                out.append(tempo_xml)
        acc_r.reset()
        acc_l.reset()
        chords = [c for c in spec.chords if ms <= c[0] < me] if top_staff == "rh" else []
        dyn = [d for d in spec.dynamics if ms <= d[0] < me]
        ped_events = []
        for p0, p1 in spec.pedals:
            if ms <= p0 < me:
                ped_events.append((p0, "start"))
            if ms < p1 <= me:
                ped_events.append((p1, "stop"))
        out.extend(_staff_notes(staff_chunks["rh"][mi], acc_r, 1, 1, chords, dyn, [], ms, fifths, mode,
                                lyrics=not has_vocal))
        out.append(f"<backup><duration>{_dur(me - ms)}</duration></backup>")
        out.extend(_staff_notes(staff_chunks["lh"][mi], acc_l, 2, 5, [], [], ped_events, ms, fifths, mode,
                                lyrics=False, measure_end=me))
        if mi == len(starts) - 1:
            out.append('<barline location="right"><bar-style>light-heavy</bar-style></barline>')
        out.append("</measure>")
    out.append("</part>")
    out.append("</score-partwise>")
    xml = "\n".join(out)
    if path is not None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
    return xml


def _measure_open(mi, spec, ms, me):
    implicit = ' implicit="yes"' if (mi == 0 and spec.pickup_ql > 0) else ""
    number = 0 if spec.pickup_ql > 0 else 1
    return f'<measure number="{mi + number}"{implicit}>'


def _attributes(spec, staves, clefs):
    x = [f"<attributes><divisions>{DIVISIONS}</divisions>"]
    x.append(f"<key><fifths>{spec.key.fifths}</fifths><mode>{spec.key.mode}</mode></key>")
    x.append(f"<time><beats>{spec.ts_num}</beats><beat-type>{spec.ts_den}</beat-type></time>")
    if staves > 1:
        x.append(f"<staves>{staves}</staves>")
    for i, (sign, line) in enumerate(clefs, start=1):
        num = f' number="{i}"' if staves > 1 else ""
        x.append(f"<clef{num}><sign>{sign}</sign><line>{line}</line></clef>")
    x.append("</attributes>")
    return "".join(x)


def _tempo_direction(spec):
    bpm = int(round(spec.bpm))
    unit = "<beat-unit>quarter</beat-unit><beat-unit-dot/>" if spec.compound else (
        "<beat-unit>quarter</beat-unit>" if spec.ts_den == 4 else
        "<beat-unit>eighth</beat-unit>" if spec.ts_den == 8 else "<beat-unit>half</beat-unit>")
    qbpm = spec.bpm * float(spec.beat_ql)
    content = f'<metronome parentheses="no">{unit}<per-minute>{bpm}</per-minute></metronome>'
    return _direction(content, "above", 1, sound=f'<sound tempo="{qbpm:.2f}"/>')


def _staff_notes(chunks, acc, staff, voice, chords, dynamics, pedal_events, ms, fifths, mode,
                 lyrics=False, measure_end=None):
    x = []
    pending_chords = sorted(chords, key=lambda c: c[0])
    pending_dyn = sorted(dynamics, key=lambda d: d[0])
    pending_ped = sorted(pedal_events, key=lambda p: (p[0], 0 if p[1] == "stop" else 1))
    for c in chunks:
        c_abs = ms + c.start
        c_end = c_abs + c.dur
        while pending_chords and pending_chords[0][0] < c_end:
            on, label, kind, root_pc, bass_pc = pending_chords.pop(0)
            x.append(_harmony_xml(kind, root_pc, bass_pc, fifths, mode, _dur(max(Fraction(0), on - c_abs))))
        while pending_dyn and pending_dyn[0][0] < c_end:
            on, m = pending_dyn.pop(0)
            x.append(_direction(f"<dynamics><{m}/></dynamics>", "below", staff,
                                _dur(max(Fraction(0), on - c_abs))))
        while pending_ped and pending_ped[0][0] < c_end:
            on, typ = pending_ped.pop(0)
            x.append(_direction(f'<pedal type="{typ}" line="no"/>', "below", staff,
                                _dur(max(Fraction(0), on - c_abs))))
        x.append(_note_xml(c, acc, staff, voice, lyrics))
    # pedal changes that fall exactly on the barline (after the last note)
    for on, typ in pending_ped:
        if measure_end is not None and on <= measure_end:
            x.append(_direction(f'<pedal type="{typ}" line="no"/>', "below", staff, 0))
    return [s for s in x if s]


def _note_xml(c: Chunk, acc, staff, voice, lyrics):
    dur = _dur(c.dur)
    staff_xml = f"<staff>{staff}</staff>" if voice is not None else ""
    voice_xml = f"<voice>{voice or 1}</voice>"
    if not c.pitches:
        if c.measure_rest:
            return f'<note><rest measure="yes"/><duration>{dur}</duration>{voice_xml}{staff_xml}</note>'
        t, dots = _note_type(c)
        s = f"<note><rest/><duration>{dur}</duration>{voice_xml}<type>{t}</type>" + "<dot/>" * dots
        s += _time_mod(c) + staff_xml + _tuplet_notations(c, None) + "</note>"
        return s
    t, dots = _note_type(c)
    parts = []
    for i, midi in enumerate(sorted(c.pitches)):
        step, alter, octave = spell(midi, acc.fifths, acc.mode)
        accidental = acc.needs(step, octave, alter, c.tie_stop)
        n = ["<note>"]
        if i > 0:
            n.append("<chord/>")
        n.append(f"<pitch><step>{step}</step>")
        if alter:
            n.append(f"<alter>{alter}</alter>")
        n.append(f"<octave>{octave}</octave></pitch>")
        n.append(f"<duration>{dur}</duration>")
        if c.tie_stop:
            n.append('<tie type="stop"/>')
        if c.tie_start:
            n.append('<tie type="start"/>')
        n.append(voice_xml)
        n.append(f"<type>{t}</type>" + "<dot/>" * dots)
        if accidental:
            n.append(f"<accidental>{accidental}</accidental>")
        n.append(_time_mod(c))
        n.append(staff_xml)
        if i == 0:
            for lvl in sorted(c.beams):
                n.append(f'<beam number="{lvl}">{c.beams[lvl]}</beam>')
        n.append(_notations(c, i == 0))
        if i == 0 and lyrics and c.event is not None and c.first_of_event and c.event.lyric:
            n.append(_lyric_xml(c.event))
        n.append("</note>")
        parts.append("".join(n))
    return "".join(parts)


def _time_mod(c):
    if not c.in_tuplet:
        return ""
    return "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"


def _tuplet_notations(c, _):
    if not c.tuplet:
        return ""
    if c.tuplet == "both":
        return '<notations><tuplet type="start" bracket="yes"/><tuplet type="stop"/></notations>'
    br = ' bracket="yes"' if c.tuplet == "start" else ""
    return f'<notations><tuplet type="{c.tuplet}"{br}/></notations>'


def _notations(c, first):
    items = []
    if c.tie_stop:
        items.append('<tied type="stop"/>')
    if c.tie_start:
        items.append('<tied type="start"/>')
    if first and c.tuplet:
        if c.tuplet == "both":
            items.append('<tuplet type="start" bracket="yes"/><tuplet type="stop"/>')
        else:
            br = ' bracket="yes"' if c.tuplet == "start" else ""
            items.append(f'<tuplet type="{c.tuplet}"{br}/>')
    if not items:
        return ""
    return "<notations>" + "".join(items) + "</notations>"


def _lyric_xml(e: NEvent):
    syl = e.syllabic or "single"
    s = f'<lyric number="1"><syllabic>{syl}</syllabic><text>{escape(e.lyric)}</text>'
    if e.extend:
        s += "<extend/>"
    return s + "</lyric>"
